from math import isfinite
from statistics import mean
from typing import Any, Dict, Literal, Optional

from pydantic import Field

from eval_harness.report import compare
from eval_harness.suite import digest_json
from harness.diagnostic_context import DiagnosticHint, DiagnosticReport
from harness.schemas import CheckedModel, OptimizerPolicy


class AcceptanceCriteria(CheckedModel):
    gate_mode: Literal["fixed", "noise_aware"] = "fixed"
    calibration_seeds: int = Field(default=5, ge=2, le=30)
    noise_quantile: float = Field(default=0.90, ge=0.5, le=1)
    additional_seeds: int = Field(default=2, ge=1, le=10)
    confirmation_noise_threshold: Optional[float] = Field(default=None, ge=0)
    noise_threshold: Optional[float] = Field(default=None, ge=0)
    min_training_saving: float = Field(default=0.20, gt=0, le=1)
    best_retained_score: Optional[float] = None
    train_limit: Optional[int] = Field(default=None, ge=1)
    min_mean_validation_gain: float = Field(default=0.01, ge=0, le=1)
    max_case_validation_regression: float = Field(default=0.02, ge=0)
    max_extra_train_calls: int = Field(default=0, ge=0)
    max_extra_tool_calls: int = Field(default=0, ge=0)
    max_mean_extra_tokens: int = Field(default=1500, ge=0)
    max_mean_extra_seconds: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    max_baseline_validation_diff: float = Field(default=1e-9, ge=0, le=1)
    # 验证增益严格大于 0 的 case 占比下限;0 表示不启用,保持旧行为。
    min_positive_case_fraction: float = Field(default=0.0, ge=0, le=1)
    # 扣除基线漂移后的平均净增益下限;None 表示不启用,保持旧行为。
    min_mean_net_validation_gain: Optional[float] = Field(default=None, ge=0, le=1)


class PolicyPatch(CheckedModel):
    patch_id: str
    parent_policy_version: str
    target: Literal["po_proposal", "joint_harness"] = "po_proposal"
    reason: str
    changes: OptimizerPolicy
    expected_effect: str
    validation_criteria: AcceptanceCriteria
    diagnostic: Optional[DiagnosticHint] = None
    selection_suite_sha256: str
    rule: Literal["single_change", "single_change_avoid_noop", "skip_repeated_po", "llm_proposal"] = "single_change"
    parent_policy: Optional[OptimizerPolicy] = None
    feedback: Optional[Dict[str, Any]] = None


def propose(report: DiagnosticReport, suite, parent: OptimizerPolicy, criteria: AcceptanceCriteria,
            history=(), *, avoid_noop=False):
    scope = {"task": suite.task, "dataset": suite.dataset, "city": suite.city, "model": suite.model,
             "metric": suite.metric_name, "higher_is_better": suite.higher_is_better}
    finding = next((entry for entry in report.findings
                    if entry.diagnostic_id.startswith("multi_parameter_regression-")
                    and entry.module == "po_proposal" and entry.stage == "optimize_po"
                    and entry.llm_model == suite.llm_model and entry.scope.model_dump() == scope
                    and entry.supporting_partitions >= 2 and entry.evidence), None)
    if finding is None:
        raise ValueError("No matching multi-parameter regression diagnosis supports a PO patch.")
    suite_hash = digest_json(suite.model_dump(mode="json"))
    relevant = [item for item in history if item["selection_suite_sha256"] == suite_hash]
    tried = {item["policy_rule"] for item in relevant if item["parent_policy_version"] == parent.policy_version}
    feedback = relevant[-1] if relevant else None
    noop_failures = sum(
        (item.get("candidate_tool_failures") or {}).get("po_no_change", 0)
        for item in relevant
        if item["parent_policy_version"] == parent.policy_version
        and item.get("acceptance_status") == "rejected"
    )
    if avoid_noop:
        rule = "single_change_avoid_noop"
        if parent.avoid_noop_po or rule in tried:
            return None
        change = {"max_effective_changes": 1, "avoid_noop_po": True}
        reason = "Test isolated parameter changes with explicit parent-value and prior-attempt guidance."
        expected = "Reduce no-op proposals while preserving gains from isolated changes."
    elif parent.max_effective_changes is None and "single_change" not in tried:
        rule = "single_change"
        change = {"max_effective_changes": 1}
        reason = finding.observation
        expected = "Test whether isolated changes improve validation Recall@5."
    elif noop_failures > 0 and not parent.avoid_noop_po and "single_change_avoid_noop" not in tried:
        rule = "single_change_avoid_noop"
        change = {"max_effective_changes": 1, "avoid_noop_po": True}
        reason = (f"Previous round was rejected with {noop_failures} po_no_change tool failure(s). "
                  "Add explicit parent-value and prior-attempt guidance while keeping single-parameter isolation.")
        expected = "Eliminate no-op proposals caused by the single-change guard while preserving validation gains."
    elif not parent.skip_repeated_po and "skip_repeated_po" not in tried:
        rule = "skip_repeated_po"
        change = {"skip_repeated_po": True}
        observed = (feedback or {}).get("active_repeated_trials")
        reason = (f"Previous round was {feedback['acceptance_status']}. " if feedback else "")
        reason += (f"The active arm repeated {observed} effective PO configurations. " if observed is not None else "")
        repeated = [entry.diagnostic_id for entry in report.findings
                    if entry.diagnostic_id.startswith("repeated_non_improving_action-")
                    and entry.llm_model == suite.llm_model and entry.scope.model_dump() == scope]
        reason += (f"Diagnosis reports {len(repeated)} recurring repeated non-improving action finding(s). "
                   if repeated else "")
        reason += "Evaluate a separate constraint that preserves budget for unexplored configurations."
        expected = "Test whether skipping already evaluated configurations improves validation within the same budget."
    else:
        return None
    patch_key = digest_json([parent.policy_version, finding.model_dump(mode="json"), suite_hash,
                             criteria.model_dump(mode="json"), change])[:20]
    patch_id = f"patch-{patch_key}"
    return PolicyPatch(
        patch_id=patch_id, parent_policy_version=parent.policy_version, target="po_proposal",
        reason=reason, expected_effect=expected, rule=rule, parent_policy=parent, feedback=feedback,
        diagnostic=finding, validation_criteria=criteria, selection_suite_sha256=suite_hash,
        changes=OptimizerPolicy.model_validate({
            **parent.model_dump(), **change, "policy_version": f"po-{patch_key}",
            "parent_policy_version": parent.policy_version, "patch_id": patch_id,
        }),
    )


def check_suite_roles(diagnosis, selection, final, monitoring=None):
    if diagnosis.purpose not in (None, "diagnosis"):
        raise ValueError("Expected a diagnosis suite.")
    if selection.purpose != "policy_selection" or selection.mode not in ("po", "joint") or final.purpose != "final_test":
        raise ValueError("Supply a PO or joint policy-selection suite and a separate final-test suite.")
    suites = (diagnosis, selection, final) if monitoring is None else (diagnosis, selection, final, monitoring)
    if monitoring is not None and monitoring.purpose != "post_release":
        raise ValueError("The monitoring suite must use the post_release purpose.")
    datasets = [{getattr(suite, field) for suite in suites}
                for field in ("data_sha256", "task", "dataset", "model", "city", "metric_name", "higher_is_better")]
    if any(len(values) != 1 for values in datasets):
        raise ValueError("All suites must describe the same underlying task and data.")
    settings = ("mode", "llm_model", "budget", "llm_tool_mode", "llm_extra_body")
    if selection.model == "MulT-TTE":
        from eval_harness.porto import protocol, tier_for
        spec = protocol()
        tier = tier_for(selection)
        for suite in suites[:3]:
            expected = spec["final_budget"] if suite is final else spec[tier][suite.purpose]
            if (tier_for(suite) != tier or suite.budget.stage_turns != spec[tier].get("stage_turns", 2)
                    or suite.budget.epochs != expected["epochs"]
                    or suite.budget.sample_sequences != expected.get("sample_sequences")
                    or {c.seed for c in suite.cases} != set(spec["seeds"][suite.purpose])):
                raise ValueError("Unexpected Porto budget or seeds.")
        settings = tuple(k for k in settings if k != "budget")
    for other in suites[2:]:
        if any(getattr(other, key) != getattr(selection, key) for key in settings):
            raise ValueError("Selection, final and monitoring suites must use the same experiment settings.")
    used = set()
    for suite in suites:
        cohort = {user for case in suite.cases for user in case.partition.user_ids}
        if used & cohort:
            raise ValueError("Evaluation cohorts for different purposes must be disjoint.")
        used.update(cohort)


def parent_signature(row):
    trials = row["po_trials"]
    if not trials or not trials[0]["parent_sessions_sha256"] or trials[0]["parent_config"] is None:
        return None
    key = ("parent_sessions_sha256", "parent_config", "parent_validation")
    signature = [trials[0][field] for field in key]
    return signature if all([trial[field] for field in key] == signature for trial in trials) else None


def initial_parent_signature(row):
    trials = row["po_trials"]
    if not trials or not trials[0]["parent_sessions_sha256"] or trials[0]["parent_config"] is None:
        return None
    key = ("parent_sessions_sha256", "parent_config", "parent_validation")
    return [trials[0][field] for field in key]


def parent_signatures_match(left_sig, right_sig, max_validation_diff: float = 1e-9) -> bool:
    if left_sig is None or right_sig is None or left_sig[:2] != right_sig[:2]:
        return False
    left_val, right_val = left_sig[2], right_sig[2]
    if left_val is None or right_val is None:
        return left_val == right_val
    return abs(left_val - right_val) <= max_validation_diff


def count_repeated_trials(case):
    completed = [(trial["parent_exp_id"], digest_json(trial["effective_changes"])) for trial in case["po_trials"]
                 if trial["status"] == "success" and trial["effective_changes"] is not None]
    return len(completed) - len(set(completed))


def adaptive_verdict(result, criteria, net, train_left, train_right, confirmed):
    """Called only after protocol, reliability and cost checks pass."""
    noise = (criteria.confirmation_noise_threshold if confirmed and criteria.confirmation_noise_threshold is not None
             else criteria.noise_threshold)
    result["applied_noise_threshold"] = noise
    if noise is None or not net or len(net) != len(result["cases"]):
        return "rejected", "Missing calibration or baseline evidence."
    gain = mean(net)
    saving = 1 - train_right / train_left if train_left else 0
    result["training_saving_fraction"] = saving
    positive = result["positive_case_fraction"] >= criteria.min_positive_case_fraction
    if gain > noise and positive and (noise > 0 or confirmed):
        return "accepted", "Net validation gain exceeds calibrated noise."
    # A zero empirical band may reflect a deterministic or underpowered A/A run.
    efficient = saving >= criteria.min_training_saving - 1e-12 and gain >= 0 and result["mean_validation_gain"] >= 0
    if confirmed:
        if efficient:
            return "accepted", "Confirmed non-declining validation and the required training savings."
        return "rejected", "Pooled evidence did not confirm improvement above noise."
    if efficient or (gain > 0 and positive):
        return "reevaluate", "Confirm marginal gain or training savings on fresh paired seeds."
    return "rejected", "Insufficient gain, positive coverage or training savings."


def select(patch: PolicyPatch, reference, candidate, *, confirmation=None):
    reasons = []
    result = {
        "patch_id": patch.patch_id, "candidate_policy_version": patch.changes.policy_version,
        "parent_policy_version": patch.parent_policy_version,
        "reference_evaluation_id": reference["evaluation_id"], "candidate_evaluation_id": candidate["evaluation_id"],
        "acceptance_status": "rejected", "reasons": reasons, "cases": [],
        "validation_criteria": patch.validation_criteria.model_dump(mode="json"),
    }
    if any(report.get("suite_purpose") != "policy_selection"
           or report.get("suite_config_sha256") != patch.selection_suite_sha256
           for report in (reference, candidate)):
        reasons.append("Both reports must use the policy-selection suite frozen in the patch.")
        return result
    parent = reference.get("policy") or {}
    matched = (OptimizerPolicy.model_validate(parent) == patch.parent_policy if parent and patch.parent_policy
               else parent.get("policy_version") == patch.parent_policy_version and parent.get("max_effective_changes") is None)
    if not matched:
        reasons.append("The reference did not execute the expected parent policy.")
    switching = parent.get("da_enabled", True) != patch.changes.da_enabled
    if switching:
        excluded = {"policy_version", "parent_policy_version", "patch_id", "da_enabled"}
        if (patch.target != "joint_harness" or not patch.parent_policy
                or patch.parent_policy.model_dump(exclude=excluded) != patch.changes.model_dump(exclude=excluded)):
            reasons.append("DA switching must be an isolated joint policy change.")
    candidate_policy = candidate.get("policy")
    if not candidate_policy or OptimizerPolicy.model_validate(candidate_policy) != patch.changes:
        reasons.append("The candidate did not execute the expected policy patch.")
    try:
        comparison = compare(reference, candidate, kind="po_policy", include_test=False)
    except ValueError as error:
        reasons.append(str(error))
        return result
    criteria = patch.validation_criteria
    adaptive = criteria.gate_mode == "noise_aware"
    if adaptive and (criteria.noise_threshold is None or criteria.train_limit is None):
        reasons.append("Adaptive selection needs measured A/A noise and a frozen stage budget.")
        return result
    if adaptive:
        rows = reference["cases"] + candidate["cases"]
        if not rows or any(r["status"] != "done" or r.get("baseline_validation") is None
                           or not isfinite(r["validation"]) or not isfinite(r["baseline_validation"]) for r in rows):
            reasons.append("Incomplete or invalid paired validation data.")
            return result
        # Track the high-water mark on the original seeds only, never on a different confirmation mix.
        direction = 1 if reference["higher_is_better"] else -1
        incumbent = mean(direction * r["validation"] for r in reference["cases"])
        proposed = mean(direction * r["validation"] for r in candidate["cases"])
        best = max(incumbent, criteria.best_retained_score) if criteria.best_retained_score is not None else incumbent
        result.update(reference_score=incumbent, candidate_score=proposed, stability_floor=best - criteria.noise_threshold)
        if proposed < result["stability_floor"]:
            reasons.append("Candidate falls below the best retained score minus calibrated noise.")
    if confirmation is not None:
        from .calibration import pool_confirmation
        try:
            reference, candidate, comparison = pool_confirmation(
                patch, reference, candidate, comparison, *confirmation)
        except ValueError as error:
            reasons.append(str(error))
            return result
    if comparison["excluded"] or not comparison["pairs"]:
        reasons.append("At least one required pair did not complete successfully.")
    higher_is_better = (patch.diagnostic.scope.higher_is_better if patch.diagnostic is not None
                        else reference.get("higher_is_better", True))
    direction = 1 if higher_is_better else -1
    by_case = {case["case_id"]: case for case in reference["cases"]}
    candidates = {case["case_id"]: case for case in candidate["cases"]}
    baseline_deltas = []
    net_gains = []
    for pair in comparison["pairs"]:
        case_id = pair["case_id"]
        left, right = by_case[case_id], candidates[case_id]
        gain = direction * pair["validation"]
        tool_delta = right["tool_calls"] - left["tool_calls"]
        left_base, right_base = left.get("baseline_validation"), right.get("baseline_validation")
        base_delta = (direction * (right_base - left_base)
                      if left_base is not None and right_base is not None else None)
        net_gain = gain - base_delta if base_delta is not None else None
        if base_delta is not None:
            baseline_deltas.append(base_delta)
            net_gains.append(net_gain)
        case_entry = {
            "case_id": case_id, "reference_run_id": left["run_id"], "candidate_run_id": right["run_id"],
            "validation_gain": gain, "train_calls_delta": pair["train_attempts"], "tool_calls_delta": tool_delta,
            "reference_tool_failures": left["tool_failures"], "candidate_tool_failures": right["tool_failures"],
            "reference_training_failures": left["training_failures"], "candidate_training_failures": right["training_failures"],
        }
        if base_delta is not None:
            case_entry["baseline_validation_delta"] = base_delta
            case_entry["net_validation_gain"] = net_gain
        result["cases"].append(case_entry)
        if gain < -criteria.max_case_validation_regression:
            reasons.append(f"{case_id}: case validation regression exceeds the predeclared limit.")
        if adaptive:
            # Formatting, preprocessing and baseline take three mandatory tool calls.
            for arm in (left, right):
                if not 1 <= arm["train_attempts"] <= criteria.train_limit or arm["tool_calls"] > criteria.train_limit + 2:
                    reasons.append(f"{case_id}: shared training or tool budget exceeded.")
            if left["training_failures"] or right["training_failures"]:
                reasons.append(f"{case_id}: training failure in adaptive comparison.")
            if (not isfinite(gain) or base_delta is None or not isfinite(base_delta)
                    or abs(base_delta) > criteria.max_baseline_validation_diff):
                reasons.append(f"{case_id}: missing or mismatched baselines.")
        elif pair["train_attempts"] > criteria.max_extra_train_calls or tool_delta > criteria.max_extra_tool_calls:
            reasons.append(f"{case_id}: training or tool call budget increased beyond the limit.")
        unexpected_failures = [
            sum(count for kind, count in row["tool_failures"].items()
                if kind not in ("po_duplicate", "da_duplicate"))
            for row in (left, right)
        ]
        if right["training_failures"] > left["training_failures"] or unexpected_failures[1] > unexpected_failures[0]:
            reasons.append(f"{case_id}: tool or training failures increased.")

        if patch.target == "joint_harness":
            for arm, enabled in ((left, parent.get("da_enabled", True)), (right, patch.changes.da_enabled)):
                if switching or not enabled:
                    da = arm.get("da_trials") or []
                    if (arm.get("effective_mode") != ("joint" if enabled else "po")
                            or (not enabled and da)
                            or (enabled and not any(t["status"] == "success" for t in da))
                            or not any(t["status"] == "success" for t in arm["po_trials"])):
                        reasons.append(f"{case_id}: executed stages disagree with DA policy.")
            if (left_base is not None and right_base is not None
                    and abs(left_base - right_base) > criteria.max_baseline_validation_diff):
                reasons.append(f"{case_id}: joint arms did not start from the same baseline validation.")
            if patch.changes.allowed_da_operators:
                allowed = set(patch.changes.allowed_da_operators)
                da_ok = [t for t in right.get("da_trials") or [] if t.get("status") == "success"]
                if any((t.get("augmentation") or {}).get("operator") not in allowed for t in da_ok):
                    reasons.append(f"{case_id}: the candidate executed a disallowed DA operator.")
        elif patch.changes.po_parent_mode == "best_overall":
            baseline_parent = initial_parent_signature(left)
            if not parent_signatures_match(baseline_parent, initial_parent_signature(right),
                                           criteria.max_baseline_validation_diff):
                reasons.append(f"{case_id}: PO did not start from the same baseline configuration and data.")
        else:
            baseline_parent = parent_signature(left)
            if not parent_signatures_match(baseline_parent, parent_signature(right),
                                           criteria.max_baseline_validation_diff):
                reasons.append(f"{case_id}: PO did not use the same fixed parent configuration and data.")
        successful = [trial for trial in right["po_trials"] if trial["status"] == "success"]
        limit = patch.changes.max_effective_changes
        if limit is not None and (
                not successful or any(not (1 <= len(trial["effective_changes"] or []) <= limit) for trial in successful)):
            if limit == 1:
                reasons.append(f"{case_id}: the candidate did not demonstrate the single-change rule.")
            else:
                reasons.append(f"{case_id}: the candidate violated the effective-change limit ({limit}).")
        if patch.changes.skip_repeated_po and count_repeated_trials(right):
            reasons.append(f"{case_id}: the candidate retrained an already evaluated configuration.")

    if comparison["mean_delta"]:
        delta = comparison["mean_delta"]
        mean_gain = direction * delta["validation"]
        result.update(mean_validation_gain=mean_gain, mean_token_delta=delta["input_tokens"] + delta["output_tokens"],
                      mean_seconds_delta=delta["seconds"])
        if baseline_deltas:
            result["mean_baseline_validation_delta"] = sum(baseline_deltas) / len(baseline_deltas)
            result["mean_net_validation_gain"] = sum(net_gains) / len(net_gains)
        if mean_gain < criteria.min_mean_validation_gain:
            reasons.append("Mean validation gain did not reach the predeclared improvement threshold.")
        if criteria.min_mean_net_validation_gain is not None:
            if len(net_gains) != len(result["cases"]) or not net_gains:
                reasons.append("Net validation gain is required but baseline validation values are missing.")
            elif result["mean_net_validation_gain"] < criteria.min_mean_net_validation_gain:
                reasons.append("Mean net validation gain (baseline drift removed) did not reach the predeclared threshold.")
        if (adaptive or criteria.min_positive_case_fraction > 0) and result["cases"]:
            use_net = len(net_gains) == len(result["cases"])
            gain_key = "net_validation_gain" if use_net else "validation_gain"
            positive = sum(1 for entry in result["cases"] if entry[gain_key] > 0)
            fraction = positive / len(result["cases"])
            result["positive_case_fraction"] = fraction
            result["positive_case_metric"] = gain_key
            if not adaptive and fraction < criteria.min_positive_case_fraction:
                reasons.append(f"Only {positive}/{len(result['cases'])} cases improved ({gain_key}); "
                               "the predeclared positive-case fraction was not reached.")
        if result["mean_token_delta"] > criteria.max_mean_extra_tokens:
            reasons.append("Mean token cost exceeded the predeclared limit.")
        limit = criteria.max_mean_extra_seconds
        if limit is not None and result["mean_seconds_delta"] > limit:
            reasons.append("Mean wall-clock cost exceeded the predeclared limit.")
    if adaptive and not reasons:
        result["acceptance_status"], reason = adaptive_verdict(
            result, criteria, net_gains, sum(c["train_attempts"] for c in by_case.values()),
            sum(c["train_attempts"] for c in candidates.values()), confirmation is not None)
        reasons.append(reason)
        return result
    if not reasons:
        result["acceptance_status"] = "accepted"
        reasons.append("All predeclared validation, reliability and cost checks passed.")
    return result
