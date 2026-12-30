"""Complete search competition followed by independent paired RC validation."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
import shutil
from uuid import uuid4

from eval_harness.report import read_jsonl
from eval_harness.runner import run_case, run_with_retry
from eval_harness.suite import digest_file
from harness.policy_registry import read_json
from harness.llm_provider import ToolCall
from harness.conditional_policy import resolve
from harness.search_rules import apply_rules, valid_edit
from harness.state import write_json
from .fork_audit import active
from .proposer import policy_diff
from .writeback import read_gated
from . import v29_evaluation as v29
from .v29_evaluation import POOLED_T_MIN, STAGE_MIN_WINS, STAGE_T_MIN

SEEDS = 3
MAX_ROUNDS = 3
PATIENCE = 3
ROLLOUT_SEED = 1000
RECHECK_SEED = 2000
EVIDENCE_SEED = 200
PREVIEW_SEED = 3000
# Policy fields whose effect on a decision `triggered` can evaluate from the recorded context.
TRACKED = {"rules", "po_parent_mode", "parent_overrides", "parameter_priority", "search_strategy", "failure_recovery",
           "max_effective_changes",
           "system_guidance", "tool_description_hint"}


def competition_cost(turns, candidates):
    """One shared baseline per seed, the reference search and every candidate search."""
    return SEEDS * (1 + (1 + candidates) * turns)


def round_budget(turns, candidates):
    """Trainings needed to compare all candidates and still recheck the leader on new seeds."""
    return competition_cost(turns, candidates) + competition_cost(turns, 1)


# Median within-candidate SD across 28 MHSA trials was .00604 (three seeds).
MHSA_MIN_GAIN = 0.0035


def settings(minimum_gain=None, *, mhsa=False, v29=False):
    if v29:
        return dict(protocol="v29", competition_seed=ROLLOUT_SEED, recheck_seed=RECHECK_SEED,
                    seeds=SEEDS, references_in_recheck=1, patience=PATIENCE,
                    competition_memory="round_start_frozen_snapshot", recheck_memory="round_start_frozen_snapshot",
                    acceptance_gate="scale_free_paired_t_or_noninferior_efficiency",
                    stage_min_wins=STAGE_MIN_WINS, stage_t_threshold=STAGE_T_MIN, pooled_t_threshold=POOLED_T_MIN,
                    same_objective_both_stages=True, ranking_tolerance="paired_difference_se",
                    efficiency_min_recheck_nonlosses=STAGE_MIN_WINS,
                    efficiency_noninferiority="recheck_and_pooled_mean_nonnegative")
    return dict(protocol="full_search_rc_v4", competition_seed=ROLLOUT_SEED,
                recheck_seed=RECHECK_SEED, seeds=SEEDS,
                references_in_recheck=1, patience=PATIENCE,
                recheck_memory="round_start_frozen_snapshot",
                minimum_gain=minimum_gain,
                acceptance_gate=("both_stages_min_gain_one_se_two_wins_loo_half_gain" if mhsa
                                 else "independent_and_frozen_memory_min_gain_loo_and_positive_ci95"))


def triggered(parent, candidate, ctx):
    """Whether the edit can matter here. Two parent modes that pick the same trial are not a difference."""
    if ctx["fixed_parent_id"] == ctx["best_parent_id"]:
        same = dict(po_parent_mode=parent.po_parent_mode, parent_overrides=parent.parent_overrides)
        candidate = candidate.model_copy(update=same)
    return active(parent, candidate, ctx)


def search_states(directory):
    """Every optimize_po decision of the latest ordinary searches, as the policy saw it, with the edit it led to."""
    states = []
    for case in read_json(directory / "report.json")["cases"]:
        trials = {t["step_id"]: t for t in case.get("po_trials", []) if t["status"] == "success" and t.get("step_id")}
        for ctx in case.get("policy_contexts", []):
            if ctx["stage_name"] == "optimize_po":
                trial = trials.get(ctx.get("step_id"))
                states.append(dict(ctx, seed=case["seed"], edit=trial and dict(
                    parent=trial["parent_exp_id"], changes=trial["effective_changes"],
                    validation_delta=trial.get("validation_delta"))))
    return states


def permits(parent, policy, ctx):
    """Whether the matching rule allows exactly the edit this decision made without a rule."""
    edit = ctx.get("edit")
    if not edit or "rule_state" not in ctx:
        return False
    def applied(p):
        return apply_rules(p, resolve(p, **ctx["signals"]), ctx["rule_state"], ctx["fixed_parent_id"], ctx["best_parent_id"])
    # Relaxing a rule always permits what the stricter one led to. That does not show the agent would repeat it.
    if "allowed" in applied(parent):
        return False
    rule = applied(policy)
    return bool("allowed" in rule and edit["parent"] == rule["rule_parent_id"]
                and (rule["limit"] is None or len(edit["changes"]) <= rule["limit"])
                    and valid_edit(rule["allowed"], edit["changes"], rule.get("requirements")))


def replay_summary(parent, candidate, states, higher_is_better):
    """Exposure and restrictions on recorded states, never inferred counterfactual scores."""
    report = dict(states=0, changed_contexts=0, excluded_edits=0, excluded_parent_improvements=0,
                  single_choice=0, fired={}, skipped={})
    for ctx in states:
        if "rule_state" not in ctx:
            continue
        report["states"] += 1
        decision = apply_rules(candidate, resolve(candidate, **ctx["signals"]), ctx["rule_state"],
                               ctx["fixed_parent_id"], ctx["best_parent_id"])
        for name in decision.get("skipped_rules", ()):
            report["skipped"][name] = report["skipped"].get(name, 0) + 1
        if not triggered(parent, candidate, ctx):
            continue
        report["changed_contexts"] += 1
        allowed = decision.get("allowed")
        if allowed:
            name = decision["rule_id"]
            report["fired"][name] = report["fired"].get(name, 0) + 1
            if len(allowed) == 1 and len(next(iter(allowed.values())).get("choices", [])) == 1:
                report["single_choice"] += 1
        parent_id = decision.get("rule_parent_id") or (
            ctx["best_parent_id"] if decision["parent_mode"] == "best_overall" else ctx["fixed_parent_id"])
        edit = ctx.get("edit")
        if edit and (edit["parent"] != parent_id or
                     (decision["limit"] is not None and len(edit["changes"]) > decision["limit"]) or
                     (allowed and not valid_edit(allowed, edit["changes"], decision.get("requirements")))):
            report["excluded_edits"] += 1
            delta = edit.get("validation_delta")
            if delta is not None and (delta if higher_is_better else -delta) > 0:
                report["excluded_parent_improvements"] += 1
    return report


def idle(parent, candidate, states):
    """Whether the edit leaves every recorded decision as it was, so a competition can at best tie by chance."""
    if any(field.split(".")[0] != "rules" for field in policy_diff(parent, candidate)):
        return bool(states) and not any(triggered(parent, candidate, ctx) for ctx in states)
    return bool(states) and not any(triggered(parent, candidate, ctx) and not permits(parent, candidate, ctx) for ctx in states)


def evidence_suite(suite, index):
    """The same diagnosis cohort on seeds no other step uses. Repeating the old seeds reproduces the old runs."""
    count = len(suite.cases)
    return suite.model_copy(update=dict(cases=[
        case.model_copy(update=dict(seed=(seed := EVIDENCE_SEED + (index - 1) * count + n),
                                    case_id=f"{case.case_id.rsplit('-', 1)[0]}-{seed}"))
        for n, case in enumerate(suite.cases)]))


def same_search(left, right):
    """Compare actual full-search edits, including the configuration they were applied to."""
    def edits(row):
        return [(t["parent_config"], t["effective_changes"]) for t in row["po_trials"]
                if t["status"] == "success"]
    if "po_trials" not in left or "po_trials" not in right:
        return None
    return edits(left) == edits(right)


class SharedPrefix:
    """Repeat the reference decisions of one seed until the edited policy first changes the decision context.

    Before that turn both prompts are identical. Asking the LLM twice would credit its sampling noise to the policy.
    """

    def __init__(self, reference, parent, policy):
        self.calls = {e["turn"]: e for e in read_jsonl(Path(reference["run_dir"]) / "trace.jsonl")
                      if e["event"] == "decision" and e["stage"] == "optimize_po"}
        self.parent, self.policy = parent, policy
        self.digests = {ctx["turn"]: ctx["request_digest"] for ctx in reference.get("policy_contexts", [])
                        if ctx.get("request_digest")}
        if policy.meta_policy:
            self.live = not self.digests
            return
        self.live = not {field.split(".")[0] for field in policy_diff(parent, policy)} <= TRACKED

    def call(self, turn, context):
        if self.policy.meta_policy:
            self.live = (self.live or turn not in self.calls or turn not in self.digests
                         or self.digests[turn] != context.get("request_digest"))
        else:
            self.live = self.live or turn not in self.calls or triggered(self.parent, self.policy, context)
        if self.live:
            return None
        event = self.calls[turn]
        arguments = event.get("arguments")
        if arguments is not None and event.get("reason") is not None:
            arguments = {**arguments, "reason": event["reason"]}
        citations = event.get("agent_report", {}).get("cited_experience_ids")
        if self.policy.meta_policy and citations and arguments is not None:
            arguments = {**arguments, "experience_ids": citations}
        return ToolCall(event["tool"], arguments, source="shared_prefix")


def comparison(reference, candidate, sign):
    """Pair independent full searches by training seed. Positive gains always favor C."""
    pairs, errors = [], []
    trials = {row["seed"]: row for row in candidate}
    seeds = {row["seed"] for row in reference}
    if len(reference) != SEEDS or len(candidate) != SEEDS or len(seeds) != SEEDS or seeds != set(trials):
        errors.append("Three distinct matched training seeds are required.")
    for ref in reference:
        trial = trials.get(ref["seed"])
        if trial is None:
            continue
        if any(r["status"] != "done" or any(r.get(k) is None or not isfinite(r[k])
               for k in ("validation", "baseline_validation")) for r in (ref, trial)):
            errors.append(f"Invalid search on seed {ref['seed']}")
            continue
        if not ref.get("baseline_weights_sha256") or any(
                trial.get(k) != ref.get(k) for k in
                ("partition_sha256", "baseline_weights_sha256", "baseline_validation", "llm_seed")):
            errors.append(f"Unmatched starting conditions on seed {ref['seed']}")
            continue
        gain = sign * (trial["validation"] - ref["validation"])
        pairs.append(dict(seed=ref["seed"], reference=ref["validation"], candidate=trial["validation"],
                          reference_training_failures=ref["training_failures"],
                          candidate_training_failures=trial["training_failures"],
                          reference_run=ref["run_dir"], candidate_run=trial["run_dir"],
                          same_search=same_search(ref, trial), gain=gain, cr_gain=gain))
    gains = [pair["gain"] for pair in pairs]
    average = mean(gains) if gains else None
    error = stdev(gains) / sqrt(len(gains)) if len(gains) > 1 else None
    wins = sum(g > 0 for g in gains)
    changed = sum(pair["same_search"] is False for pair in pairs)
    complete = len(gains) == SEEDS and not errors
    return dict(pairs=pairs, errors=errors, complete=complete, mean_gain=average, wins=wins,
                standard_error=error, behavior_changed=bool(changed), changed_seeds=changed)


def verdict(competition, recheck):
    """Legacy CRR compares two cohorts under the same retrieval regime."""
    new_gains = [pair["gain"] for pair in recheck["pairs"]]
    wins = sum(g > 0 for g in new_gains)
    losses = sum(g < 0 for g in new_gains)
    gains = [pair["gain"] for pair in competition["pairs"] + recheck["pairs"]]
    pooled = dict(count=len(gains), wins=sum(g > 0 for g in gains), losses=sum(g < 0 for g in gains),
                  ties=sum(g == 0 for g in gains),
                  mean_gain=mean(gains) if gains else None,
                  standard_error=stdev(gains) / sqrt(len(gains)) if len(gains) > 1 else None)
    reasons = list(recheck["errors"])
    if not (competition["complete"] and recheck["complete"]):
        reasons.append("Both cohorts need complete matched searches.")
    else:
        if competition["mean_gain"] <= 0:
            reasons.append("No mean gain in the competition.")
        if recheck["mean_gain"] <= 0:
            reasons.append("No mean gain on the new seeds.")
        if pooled["wins"] <= pooled["losses"]:
            reasons.append("Wins must exceed losses over all six pairs.")
        if wins < losses:
            reasons.append("More losses than wins on the new seeds.")
    if not recheck["behavior_changed"]:
        reasons.append("No observed change in successful parameter edits on the new seeds.")
    return dict(recheck, wins=wins, losses=losses, ties=len(new_gains) - wins - losses,
                pooled=pooled, passed=not reasons, reasons=reasons)


def promotable_review(final):
    issues = final.get("issues", [])
    return ("issues" in final and not final.get("reference", {}).get("insufficient_coverage")
            and not any(i.startswith(("target:", "support:")) for i in issues))


def stage_verdict(raw, minimum, *, mhsa=False):
    """Apply the same prespecified checks before spending recheck budget and at promotion."""
    if not isfinite(minimum) or minimum <= 0:
        raise ValueError("A positive finite model gain threshold is required.")
    gains = sorted(pair["gain"] for pair in raw["pairs"])
    stats = dict(count=len(gains), wins=sum(g > 0 for g in gains), losses=sum(g < 0 for g in gains),
                 ties=sum(g == 0 for g in gains), mean_gain=raw.get("mean_gain"),
                 standard_error=raw.get("standard_error"))
    reasons = list(raw["errors"])
    if not raw["complete"] or len(gains) != SEEDS or not raw["behavior_changed"]:
        return stats, reasons + ["incomplete pairs or unchanged search."]
    average, error = stats["mean_gain"], stats["standard_error"]
    if average is None or not isfinite(average) or error is None or not isfinite(error) or error < 0:
        return stats, reasons + ["invalid paired estimates."]
    stats["mean_over_se"] = average / error if error > 0 else None
    stats["worst_leave_one_out"] = mean(gains[:-1])
    # Two-sided Student t interval (df=2). Diagnostic only for the MHSA pilot-sized cohorts.
    radius = 4.302652729749464 * error
    stats["ci95"] = [average - radius, average + radius]
    if average < minimum:
        reasons.append(f"below model minimum gain {minimum}.")
    if mhsa:
        if average <= error:
            reasons.append("gain must exceed one paired standard error.")
    elif stats["ci95"][0] <= 0:
        reasons.append("paired 95% interval includes zero.")
    if stats["wins"] < 2 or stats["worst_leave_one_out"] < (average / 2 if mhsa else minimum):
        reasons.append("improvement depends on a single seed.")
    return stats, reasons


def joint_verdict(competition, recheck, minimum, promotion_eligible, with_memory, *, mhsa=False):
    independent, first = stage_verdict(competition, minimum, mhsa=mhsa)
    joint, second = stage_verdict(recheck, minimum, mhsa=mhsa)
    reasons = [f"competition: {reason}" for reason in first] + [f"recheck: {reason}" for reason in second]
    if not with_memory:
        reasons.append("No frozen memory was available for joint validation.")
    if not promotion_eligible:
        reasons.append("Exploration only: resolve insufficient evidence before promotion.")
    return dict(recheck, wins=joint["wins"], losses=joint["losses"], ties=joint["ties"],
                independent=independent, confirmation=joint, minimum_gain=minimum,
                recheck_mode="frozen_memory" if with_memory else "empty_memory_fallback",
                memory_sha256=recheck.get("memory_sha256"), memory_frozen=with_memory,
                passed=not reasons, promotion_eligible=promotion_eligible, reasons=reasons)


class Comparer:
    trajectory_policy = False
    v29 = False

    def __init__(self, options, suite, root, initial):
        self.v29 = getattr(options, "v29", False)
        self.trajectory_policy = self.v29 or getattr(options, "trajectory_policy", False)
        self.options, self.suite, self.root = options, suite, Path(root)
        self.sign = 1 if suite.higher_is_better else -1
        self.data = Path(read_json(Path(initial["cases"][0]["run_dir"]) / "state.json")["config"]["formatted_input"])
        self.used = 0
        self.completed_rollouts = []

    def cohort(self, role, policy, first, distilled, parent=None, reference=()):
        memory_confirmation = role in ("recheck_reference", "recheck_candidate") and distilled is not None
        isolated = self.trajectory_policy and not self.v29 and role != "normal" and not memory_confirmation
        experience_enabled = (bool(distilled is not None or role == "normal")
                              if self.trajectory_policy else bool(getattr(self.options, "experience_retrieval", False)))
        options = vars(self.options).copy()
        options["trajectory_policy"] = self.trajectory_policy
        if isolated:
            options.update(experience_retrieval=False)
            distilled = None
        elif self.trajectory_policy:
            options.update(experience_retrieval=experience_enabled)
            if not experience_enabled:
                distilled = None
        experience_enabled = bool(options.get("experience_retrieval"))
        options["distilled_experiences"] = distilled
        directory = self.root / str(first) / role / policy.policy_version
        evaluation = uuid4().hex

        matched = {row["seed"]: row for row in reference if row["status"] == "done"}

        def run(seed):
            case = self.suite.cases[0].model_copy(update=dict(seed=seed, case_id=f"search-{seed}"))
            llm_seed = seed
            args = Namespace(**{**options, "llm_seed": llm_seed})
            def attempt():
                args.shared_prefix = (SharedPrefix(matched[seed], parent, policy)
                                      if seed in matched and (self.v29 or not memory_confirmation) else None)
                return run_case(args, self.suite, case, self.data, directory, evaluation, self.suite.llm_model, policy)
            row = run_with_retry(args, case, directory, attempt)
            if isolated and (row["retrieval_hits"] or any(
                    ctx.get("retrieval_enabled") or ctx.get("injected") for ctx in row["policy_contexts"])):
                raise ValueError("Long-term memory detected during isolated trajectory-policy evaluation.")
            if self.v29 and row["status"] == "done":
                # Training is complete. Keep outer scores out of the optimizer's prompts.
                outer = read_json(Path(row["run_dir"]) / "outer_metrics.json")
                for trial in row["po_trials"]:
                    trial["outer_validation"] = outer.get(trial["exp_id"], {}).get(self.suite.metric_name)
            return dict(row, llm_seed=llm_seed)

        seeds = range(first, first + SEEDS)
        workers = min(SEEDS, getattr(self.options, "parallel", None) or 1)
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(run, seeds))
        self.used += sum(r["physical_train_calls"] for r in rows)
        report = dict(evaluation_id=evaluation, version=policy.policy_version, llm_model=self.suite.llm_model,
                      suite_purpose="diagnosis", single_outer=True, cases=rows)
        if self.trajectory_policy:
            report.update(trajectory_policy="v29" if self.v29 else "v1", role=role,
                          experience_retrieval=experience_enabled,
                          distilled_experiences_sha256=digest_file(distilled) if distilled else None)
        write_json(directory / "report.json", report)
        self.completed_rollouts.append((role, directory, report))
        return rows

    def observe(self, policy, distilled, index, first=ROLLOUT_SEED):
        """Search with the kept policy and current memory without comparing it to anything."""
        self.completed_rollouts.clear()
        start = self.used
        rows = self.cohort("reference", policy, first + (index - 1) * SEEDS, distilled)
        return all(row["status"] == "done" for row in rows), self.used - start

    def memory_pair(self, policy, first, catalog):
        """Two independent decisions under one policy. Never copy a memory-guided prefix."""
        self.completed_rollouts.clear()
        start = self.used
        normal = self.cohort("normal", policy, first, catalog)
        reference = self.cohort("reference", policy, first, None)
        result = comparison(reference, normal, self.sign)
        activity = []
        for row in normal:
            steps = row["experience_steps"]
            links = [link for step in steps for link in step.get("links", [])]
            activity.append(dict(seed=row["seed"], injections=sum(len(s["injected"]) for s in steps),
                                 citations=sum(link["agent_cited"] for link in links),
                                 cited_matches=sum(link["agent_cited"] and link["action_matches"] for link in links)))
        return dict(result, policy=policy.policy_version, activity=activity, train_calls=self.used - start,
                    catalog_sha256=digest_file(catalog) if catalog else None,
                    status="paired" if result["complete"] else "invalid")

    shadow_memory = None

    def _shadow(self):
        if self.v29 and self.shadow_memory:
            return self.shadow_memory(self.completed_rollouts[-1])
        return {}

    def _compare(self, refs, rows, reference_memory):
        result = comparison(refs, rows, self.sign)
        if self.v29:
            candidate_memory = self._shadow()
            changes = {key: candidate_memory[key] - value for key, value in reference_memory.items()}
            # Count independently verified evidence, not citations or rejected entries.
            gain = sum(changes.get(key, 0) for key in ("verified", "upgraded", "discovered", "resolved"))
            delta = dict(reference=reference_memory, candidate=candidate_memory, changes=changes, gain=gain)
            v29.objectives(result, refs, rows, self.suite.budget.stage_turns, self.sign, delta)
        return result

    def compete(self, parent, candidates, distilled, index, remaining, *, prepared_reference=None):
        self.completed_rollouts.clear()
        start = self.used
        turns = self.suite.budget.stage_turns
        first = ROLLOUT_SEED + (index - 1) * SEEDS
        results = {}
        outcome = dict(competition=results, winner=None, accepted=False, budget_spent=False)
        # Reserve the recheck first. Otherwise a full competition could be paid for and never confirmed.
        qualified = {p.patch_id for p in candidates if self.v29 or not self.trajectory_policy or self._promotion_eligible(p)}
        reserved = competition_cost(turns, len(candidates)) + (competition_cost(turns, 1) if qualified else 0)
        if prepared_reference is not None:
            reserved -= competition_cost(turns, 0)
        if reserved > remaining:
            return dict(outcome, budget_spent=True, reasons=["Insufficient budget for a competition and its recheck."])
        frozen_memory = None
        if self.v29:
            if len(candidates) != 3 or len(qualified) != 3:
                raise ValueError("V29 requires three distinct candidates.")
            if prepared_reference is not None or distilled is None:
                raise ValueError("V29 requires a fresh reference and a frozen catalog.")
            frozen_memory = self._freeze_memory(distilled)
            distilled = frozen_memory
        elif self.trajectory_policy and qualified and distilled is not None and read_gated(distilled):
            frozen_memory = self._freeze_memory(distilled)
        memory_hash = digest_file(frozen_memory) if frozen_memory else None
        if self.v29:
            outcome["memory_sha256"] = memory_hash
        if prepared_reference is None:
            refs = self.cohort("reference", parent, first, distilled)
            if self.v29 and digest_file(distilled) != memory_hash:
                raise ValueError("Frozen memory changed during reference competition.")
        else:
            role, _, report = prepared_reference
            refs = report["cases"]
            if (not self.trajectory_policy or role != "reference" or report["experience_retrieval"]
                    or report["version"] != parent.policy_version
                    or [r["seed"] for r in refs] != list(range(first, first + SEEDS))):
                raise ValueError("Invalid precomputed memory-free reference.")
            self.completed_rollouts.append(prepared_reference)
        reference_memory = self._shadow()
        for patch in candidates:
            rows = self.cohort("candidate", patch.changes, first, distilled, parent, refs)
            if self.v29 and digest_file(distilled) != memory_hash:
                raise ValueError("Frozen memory changed during V29 competition.")
            results[patch.patch_id] = self._compare(refs, rows, reference_memory)
        eligible = [key for key, result in results.items() if result["complete"]]
        if not eligible:
            return dict(outcome, reasons=["No complete matched competition."])
        mhsa = getattr(self.suite, "model", None) == "MHSA"
        if self.trajectory_policy:
            outcome["pending_validation"] = [p.patch_id for p in candidates if p.patch_id not in qualified]
            screen = outcome["promotion_screen"] = {}
            for key in eligible:
                if self.v29:
                    route, reasons = v29.screen(results[key])
                    stats = {k: v for k, v in results[key].items() if k != "pairs"}
                    screen[key] = dict(stats=stats, reasons=reasons, outcome=route)
                    if route == "Pending-M":
                        outcome["pending_validation"].append(key)
                    continue
                stats, reasons = stage_verdict(results[key], self.options.policy_min_gain, mhsa=mhsa)
                if key not in qualified:
                    reasons.append("Exploration only.")
                if not frozen_memory:
                    reasons.append("Missing frozen memory.")
                screen[key] = dict(stats=stats, reasons=reasons)
                if reasons and key in qualified and stats["mean_gain"] > 0:
                    outcome["pending_validation"].append(key)
            ready = [key for key in eligible if not screen[key]["reasons"]]
            if not ready:
                # Record a rejected round for diagnosis/write-back without selecting a recheck winner.
                leader = max(eligible, key=lambda k: results[k]["mean_gain"])
                if self.v29:
                    if outcome["pending_validation"]:
                        leader = v29.rank(results, outcome["pending_validation"])
                    outcome["promotion_outcome"] = screen[leader]["outcome"]
                return dict(outcome, diagnostic_leader=leader, recheck_skipped=True,
                            reasons=["No candidate eligible for recheck.", *screen[leader]["reasons"]])
            eligible = ready
        if self.v29:
            winner = v29.rank(results, eligible)
        else:
            winner = max(eligible, key=lambda key: (results[key]["mean_gain"], -results[key]["standard_error"]))
        outcome["winner"] = winner
        policy = next(p.changes for p in candidates if p.patch_id == winner)
        if not self.v29 and results[winner]["mean_gain"] <= 0:
            return dict(outcome, reasons=["No candidate improved on the reference in the competition."])
        if self.used - start + competition_cost(turns, 1) > remaining:
            if self.v29:
                outcome.update(promotion_outcome="Pending", recheck_skipped=True)
                outcome["pending_validation"].append(winner)
            return dict(outcome, budget_spent=True, reasons=["Insufficient budget for independent RC validation."])
        first = RECHECK_SEED + (index - 1) * SEEDS
        catalog = frozen_memory if self.trajectory_policy else distilled
        reference = self.cohort("recheck_reference", parent, first, catalog)
        if frozen_memory and digest_file(frozen_memory) != memory_hash:
            raise ValueError("Frozen memory changed during reference recheck.")
        recheck_memory = self._shadow()
        candidate = self.cohort("recheck_candidate", policy, first, catalog, parent, reference)
        if frozen_memory and digest_file(frozen_memory) != memory_hash:
            raise ValueError("Frozen memory changed during candidate recheck.")
        joint = self._compare(reference, candidate, recheck_memory)
        if self.v29:
            check = v29.decide(results[winner], joint)
        elif self.trajectory_policy:
            selected = next(p for p in candidates if p.patch_id == winner)
            eligible = self._promotion_eligible(selected)
            minimum = self.options.policy_min_gain
            check = joint_verdict(results[winner], joint, minimum, eligible, frozen_memory is not None, mhsa=mhsa)
            check["memory_conflict_risk"] = "memory_conflict" in selected.feedback["execution_review"]["final"]["issues"]
        else:
            check = verdict(results[winner], joint)
        check["memory_sha256"] = memory_hash
        check["memory_frozen"] = bool(self.trajectory_policy and frozen_memory)
        if self.trajectory_policy and frozen_memory:
            activity = {}
            for role, rows in (("reference", reference), ("candidate", candidate)):
                activity[role] = [dict(seed=row["seed"],
                    eligible=sum(ctx.get("eligible", 0) for ctx in row.get("policy_contexts", [])),
                    injections=sum(len(ctx.get("selected_ids", [])) for ctx in row.get("policy_contexts", [])),
                    cited_matches=sum(bool(link["agent_cited"] and link["action_matches"])
                                      for step in row.get("experience_steps", []) for link in step.get("links", [])),
                    citations=sum(bool(link["agent_cited"]) for step in row.get("experience_steps", [])
                                  for link in step.get("links", []))) for row in rows]
            check["memory_activity"] = activity
            covered = [{r["seed"] for r in arm if r["injections"]} for arm in activity.values()]
            check["memory_paired_seeds"] = sorted(set.intersection(*covered))
            if len(check["memory_paired_seeds"]) < 2:
                check["reasons"].append("Insufficient paired distilled memory exposure on recheck.")
                check["passed"] = False
        check["joint_validation"] = bool(self.trajectory_policy and frozen_memory
                                         and len(check["memory_paired_seeds"]) >= 2)
        if self.v29:
            if not check["joint_validation"] and check["outcome"] != "Rejected":
                check["outcome"] = "Pending"
            outcome["promotion_outcome"] = check["outcome"]
            if check["outcome"].startswith("Pending"):
                outcome["pending_validation"].append(winner)
        elif self.trajectory_policy and not check["passed"] and joint["complete"] and joint["mean_gain"] > 0:
            if winner not in outcome["pending_validation"]:
                outcome["pending_validation"].append(winner)

        success = ("Both frozen-memory cohorts passed paired validation." if self.v29 else
                   "Independent and frozen-memory gains passed the paired promotion gate."
                   if self.trajectory_policy else "Positive gains and consistent paired wins on competition and recheck.")
        return dict(outcome, recheck=check, accepted=check["passed"], reasons=check["reasons"] or [success])

    @staticmethod
    def _freeze_memory(distilled):
        if distilled is None:
            return None
        source = Path(distilled)
        checksum = digest_file(source)
        snapshot = source.with_name(f"crr-frozen-{checksum}.json")
        if not snapshot.is_file() or digest_file(snapshot) != checksum:
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            temporary = snapshot.with_name(snapshot.name + f".{uuid4().hex}.tmp")
            try:
                shutil.copyfile(source, temporary)
                if digest_file(temporary) != checksum:
                    raise ValueError("Memory changed while taking the round snapshot.")
                temporary.replace(snapshot)
            finally:
                temporary.unlink(missing_ok=True)
        return snapshot

    @staticmethod
    def _promotion_eligible(patch):
        final = patch.feedback.get("execution_review", {}).get("final", {})
        return final.get("admission") == "qualified" and promotable_review(final)
