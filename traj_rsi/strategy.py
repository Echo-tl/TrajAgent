from typing import Any, Dict, Literal, Optional

from pydantic import Field

from eval_harness.report import compare
from eval_harness.suite import digest_json
from harness.diagnostic_context import DiagnosticHint, DiagnosticReport
from harness.schemas import CheckedModel, OptimizerPolicy


class AcceptanceCriteria(CheckedModel):
    # 扣除基线漂移后的平均净增益下限；缺少基线验证值时用原始增益。
    min_mean_net_validation_gain: float = Field(default=0.01, ge=0)
    max_case_validation_regression: float = Field(default=0.02, ge=0)
    max_baseline_validation_diff: float = Field(default=1e-9, ge=0, le=1)
    # 严格改善的案例比例下限。0 表示不启用。
    min_positive_case_fraction: float = Field(default=0.0, ge=0, le=1)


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
    shared = diagnosis == selection and selection.purpose == "diagnosis"
    if (not shared and selection.purpose != "policy_selection"
            or selection.mode not in ("po", "joint") or final.purpose != "final_test"):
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
            role = "policy_selection" if shared and suite is not final else suite.purpose
            expected = spec["final_budget"] if suite is final else spec[tier][role]
            if (tier_for(suite) != tier or suite.budget.stage_turns != spec[tier].get("stage_turns", 2)
                    or suite.budget.epochs != expected["epochs"]
                    or suite.budget.sample_sequences != expected.get("sample_sequences")
                    or {c.seed for c in suite.cases} != set(spec["seeds"][role])):
                raise ValueError("Unexpected Porto budget or seeds.")
        settings = tuple(k for k in settings if k != "budget")
    for other in suites[2:]:
        if any(getattr(other, key) != getattr(selection, key) for key in settings):
            raise ValueError("Selection, final and monitoring suites must use the same experiment settings.")
    used = set()
    for suite in (suites[1:] if shared else suites):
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


def reliability_totals(rows):
    policy_checks = {"po_duplicate", "da_duplicate", "po_change_limit", "po_no_change"}
    training = tools = 0
    for row in rows:
        training += row["training_failures"]
        # Older reports lack the experiment linkage needed to remove overlapping errors.
        failures = row.get("non_training_tool_failures", row["tool_failures"])
        tools += sum(count for kind, count in failures.items() if kind not in policy_checks)
    return {"training_failures": training, "unexpected_tool_failures": tools}


def select(patch: PolicyPatch, reference, candidate, *, shared_evolve=False):
    reasons = []
    result = {
        "patch_id": patch.patch_id, "candidate_policy_version": patch.changes.policy_version,
        "parent_policy_version": patch.parent_policy_version,
        "reference_evaluation_id": reference["evaluation_id"], "candidate_evaluation_id": candidate["evaluation_id"],
        "acceptance_status": "rejected", "reasons": reasons, "cases": [],
        "validation_criteria": patch.validation_criteria.model_dump(mode="json"),
    }
    expected_purpose = "diagnosis" if shared_evolve else "policy_selection"
    if any(report.get("suite_purpose") != expected_purpose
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
    if comparison["excluded"] or not comparison["pairs"]:
        reasons.append("At least one required pair did not complete successfully.")
    higher_is_better = reference.get("higher_is_better", patch.diagnostic.scope.higher_is_better
                                     if patch.diagnostic is not None else True)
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

    paired_ids = [pair["case_id"] for pair in comparison["pairs"]]
    previous = reliability_totals(by_case[key] for key in paired_ids)
    proposed = reliability_totals(candidates[key] for key in paired_ids)
    result["reliability"] = {"reference": previous, "candidate": proposed}
    for key, label in (("training_failures", "training failures"),
                       ("unexpected_tool_failures", "unexpected tool failures")):
        if proposed[key] > previous[key]:
            reasons.append(f"Total {label} increased across paired cases ({previous[key]} to {proposed[key]}).")

    if comparison["mean_delta"]:
        delta = comparison["mean_delta"]
        mean_gain = direction * delta["validation"]
        result.update(mean_validation_gain=mean_gain, mean_token_delta=delta["input_tokens"] + delta["output_tokens"],
                      mean_seconds_delta=delta["seconds"])
        if baseline_deltas:
            result["mean_baseline_validation_delta"] = sum(baseline_deltas) / len(baseline_deltas)
            result["mean_net_validation_gain"] = sum(net_gains) / len(net_gains)
        has_all_net = bool(net_gains) and len(net_gains) == len(result["cases"])
        gain_key = "net_validation_gain" if has_all_net else "validation_gain"
        if (result["mean_net_validation_gain"] if has_all_net else mean_gain) < criteria.min_mean_net_validation_gain:
            reasons.append("Mean net validation gain (baseline drift removed) did not reach the predeclared threshold.")
        if criteria.min_positive_case_fraction > 0 and result["cases"]:
            positive = sum(1 for entry in result["cases"] if entry[gain_key] > 0)
            result["positive_case_fraction"] = positive / len(result["cases"])
            result["positive_case_metric"] = gain_key
            if result["positive_case_fraction"] < criteria.min_positive_case_fraction:
                reasons.append(f"Only {positive}/{len(result['cases'])} cases improved ({gain_key}); "
                               "the predeclared positive-case fraction was not reached.")
    if not reasons:
        result["acceptance_status"] = "accepted"
        reasons.append("All predeclared validation and reliability checks passed.")
    return result
