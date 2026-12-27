"""Complete search competition followed by independent paired RC validation."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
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


def settings():
    return dict(protocol="full_search_rc_v2", competition_seed=ROLLOUT_SEED,
                recheck_seed=RECHECK_SEED, seeds=SEEDS,
                references_in_recheck=1, patience=PATIENCE, acceptance_gate="paired_win_loss_consistency")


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
        self.live = not {field.split(".")[0] for field in policy_diff(parent, policy)} <= TRACKED

    def call(self, turn, context):
        self.live = self.live or turn not in self.calls or triggered(self.parent, self.policy, context)
        if self.live:
            return None
        event = self.calls[turn]
        arguments = event.get("arguments")
        if arguments is not None and event.get("reason") is not None:
            arguments = {**arguments, "reason": event["reason"]}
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
    """Require a winning balance overall and at least an even balance on new seeds."""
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


class Comparer:
    trajectory_policy = False

    def __init__(self, options, suite, root, initial):
        self.trajectory_policy = getattr(options, "trajectory_policy", False)
        self.options, self.suite, self.root = options, suite, Path(root)
        self.sign = 1 if suite.higher_is_better else -1
        self.data = Path(read_json(Path(initial["cases"][0]["run_dir"]) / "state.json")["config"]["formatted_input"])
        self.used = 0
        self.completed_rollouts = []

    def cohort(self, role, policy, first, distilled, parent=None, reference=()):
        isolated = self.trajectory_policy and role != "normal"
        options = vars(self.options).copy()
        if isolated:
            options.update(experience_retrieval=False)
            distilled = None
        elif self.trajectory_policy:
            options.update(experience_retrieval=True)
        directory = self.root / str(first) / role / policy.policy_version
        evaluation = uuid4().hex

        matched = {row["seed"]: row for row in reference if row["status"] == "done"}

        def run(seed):
            case = self.suite.cases[0].model_copy(update=dict(seed=seed, case_id=f"search-{seed}"))
            llm_seed = seed
            args = Namespace(**options, distilled_experiences=distilled, llm_seed=llm_seed)
            def attempt():
                args.shared_prefix = SharedPrefix(matched[seed], parent, policy) if seed in matched else None
                return run_case(args, self.suite, case, self.data, directory, evaluation, self.suite.llm_model, policy)
            row = run_with_retry(args, case, directory, attempt)
            if isolated and (row["retrieval_hits"] or any(
                    ctx.get("retrieval_enabled") or ctx.get("injected") for ctx in row["policy_contexts"])):
                raise ValueError("Long-term memory detected during isolated trajectory-policy evaluation.")
            return dict(row, llm_seed=llm_seed)

        seeds = range(first, first + SEEDS)
        workers = min(SEEDS, getattr(self.options, "parallel", None) or 1)
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(run, seeds))
        self.used += sum(r["physical_train_calls"] for r in rows)
        report = dict(evaluation_id=evaluation, version=policy.policy_version, llm_model=self.suite.llm_model,
                      suite_purpose="diagnosis", single_outer=True, cases=rows)
        if self.trajectory_policy:
            report.update(trajectory_policy="v1", role=role, experience_retrieval=not isolated,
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

    def compete(self, parent, candidates, distilled, index, remaining, *, prepared_reference=None):
        self.completed_rollouts.clear()
        start = self.used
        turns = self.suite.budget.stage_turns
        first = ROLLOUT_SEED + (index - 1) * SEEDS
        results = {}
        outcome = dict(competition=results, winner=None, accepted=False, budget_spent=False)
        # Reserve the recheck first. Otherwise a full competition could be paid for and never confirmed.
        reserved = round_budget(turns, len(candidates))
        if prepared_reference is not None:
            reserved -= competition_cost(turns, 0)
        if reserved > remaining:
            return dict(outcome, budget_spent=True, reasons=["Insufficient budget for a competition and its recheck."])
        if prepared_reference is None:
            refs = self.cohort("reference", parent, first, distilled)
        else:
            role, _, report = prepared_reference
            refs = report["cases"]
            if (not self.trajectory_policy or role != "reference" or report["experience_retrieval"]
                    or report["version"] != parent.policy_version
                    or [r["seed"] for r in refs] != list(range(first, first + SEEDS))):
                raise ValueError("Invalid precomputed memory-free reference.")
            self.completed_rollouts.append(prepared_reference)
        for patch in candidates:
            rows = self.cohort("candidate", patch.changes, first, distilled, parent, refs)
            results[patch.patch_id] = comparison(refs, rows, self.sign)
        eligible = [key for key, result in results.items() if result["complete"]]
        if not eligible:
            return dict(outcome, reasons=["No complete matched competition."])
        if self.trajectory_policy:
            eligible = [k for k in eligible if results[k]["behavior_changed"]] or eligible
        winner = max(eligible, key=lambda key: (results[key]["mean_gain"], -results[key]["standard_error"]))
        outcome["winner"] = winner
        if self.trajectory_policy and not results[winner]["behavior_changed"]:
            return dict(outcome, reasons=["No candidate changed the effective search actions."])
        policy = next(p.changes for p in candidates if p.patch_id == winner)
        if results[winner]["mean_gain"] <= 0:
            return dict(outcome, reasons=["No candidate improved on the reference in the competition."])
        if self.used - start + competition_cost(turns, 1) > remaining:
            return dict(outcome, budget_spent=True, reasons=["Insufficient budget for independent RC validation."])
        first = RECHECK_SEED + (index - 1) * SEEDS
        reference = self.cohort("recheck_reference", parent, first, distilled)
        candidate = self.cohort("recheck_candidate", policy, first, distilled, parent, reference)
        check = verdict(results[winner], comparison(reference, candidate, self.sign))
        return dict(outcome, recheck=check, accepted=check["passed"],
                    reasons=check["reasons"] or ["Positive gains and consistent paired wins on competition and recheck."])
