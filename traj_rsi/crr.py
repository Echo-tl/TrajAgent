"""Complete search competition followed by independent paired RC validation."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
from uuid import uuid4

from eval_harness.report import read_jsonl
from eval_harness.runner import run_case
from harness.policy_registry import read_json
from harness.llm_provider import ToolCall
from harness.conditional_policy import resolve
from harness.search_rules import apply_rules, valid_edit
from harness.state import write_json
from .fork_audit import active
from .proposer import policy_diff

SEEDS = 3
NOISE_FACTOR = 2
MAX_ROUNDS = 3
PATIENCE = 3
ROLLOUT_SEED = 1000
RECHECK_SEED = 2000
EVIDENCE_SEED = 200
PREVIEW_SEED = 3000
# Policy fields whose effect on a decision `triggered` can evaluate from the recorded context.
TRACKED = {"rules", "po_parent_mode", "parent_overrides", "parameter_priority", "search_strategy", "failure_recovery",
           "max_effective_changes", "retrieval_triggers", "experience_selection_mode", "experience_top_k",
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
                references_in_recheck=1, patience=PATIENCE)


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
                states.append(dict(ctx, edit=trial and dict(
                    parent=trial["parent_exp_id"], changes=trial["effective_changes"])))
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
                and valid_edit(rule["allowed"], edit["changes"]))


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
        if any(r["status"] != "done" or r["training_failures"] or r.get("validation") is None
               or not isfinite(r["validation"]) for r in (ref, trial)):
            errors.append(f"Invalid search on seed {ref['seed']}")
            continue
        if not ref.get("baseline_weights_sha256") or any(
                trial.get(k) != ref.get(k) for k in
                ("partition_sha256", "baseline_weights_sha256", "baseline_validation", "llm_seed")):
            errors.append(f"Unmatched starting conditions on seed {ref['seed']}")
            continue
        gain = sign * (trial["validation"] - ref["validation"])
        pairs.append(dict(seed=ref["seed"], reference=ref["validation"], candidate=trial["validation"],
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
    """Accept a policy that gains on new seeds and beats the noise of all six matched searches.

    Three seeds alone cannot decide. A search that never reaches the policy's condition ties, so one more tie
    rejects a policy that never lost, while one lucky seed can lift the mean just above its standard error.
    """
    gains = [pair["gain"] for pair in competition["pairs"] + recheck["pairs"]]
    pooled = dict(count=len(gains), wins=sum(g > 0 for g in gains), losses=sum(g < 0 for g in gains),
                  mean_gain=mean(gains) if gains else None,
                  standard_error=stdev(gains) / sqrt(len(gains)) if len(gains) > 1 else None)
    reasons = list(recheck["errors"])
    if not (competition["complete"] and recheck["complete"]):
        reasons.append("Both cohorts need complete matched searches.")
    elif recheck["mean_gain"] <= 0:
        reasons.append("No mean gain on the new seeds.")
    elif pooled["mean_gain"] <= NOISE_FACTOR * pooled["standard_error"]:
        reasons.append(f"Mean gain over both cohorts must exceed {NOISE_FACTOR} standard errors.")
    if not recheck["behavior_changed"]:
        reasons.append("No observed change in successful parameter edits on the new seeds.")
    return dict(recheck, pooled=pooled, passed=not reasons, reasons=reasons)


class Comparer:
    def __init__(self, options, suite, root, initial):
        self.options, self.suite, self.root = options, suite, Path(root)
        self.sign = 1 if suite.higher_is_better else -1
        self.data = Path(read_json(Path(initial["cases"][0]["run_dir"]) / "state.json")["config"]["formatted_input"])
        self.used = 0
        self.completed_rollouts = []

    def cohort(self, role, policy, first, distilled, parent=None, reference=()):
        directory = self.root / str(first) / role / policy.policy_version
        evaluation = uuid4().hex

        matched = {row["seed"]: row for row in reference if row["status"] == "done"}

        def run(seed):
            case = self.suite.cases[0].model_copy(update=dict(seed=seed, case_id=f"search-{seed}"))
            llm_seed = seed
            args = Namespace(**vars(self.options), distilled_experiences=distilled, llm_seed=llm_seed,
                             shared_prefix=SharedPrefix(matched[seed], parent, policy) if seed in matched else None)
            row = run_case(args, self.suite, case, self.data, directory, evaluation, self.suite.llm_model, policy)
            return dict(row, llm_seed=llm_seed)

        seeds = range(first, first + SEEDS)
        workers = min(SEEDS, getattr(self.options, "parallel", None) or 1)
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(run, seeds))
        self.used += sum(r["physical_train_calls"] for r in rows)
        report = dict(evaluation_id=evaluation, version=policy.policy_version, llm_model=self.suite.llm_model,
                      suite_purpose="diagnosis", single_outer=True, cases=rows)
        write_json(directory / "report.json", report)
        self.completed_rollouts.append((role, directory, report))
        return rows

    def observe(self, policy, distilled, index, first=ROLLOUT_SEED):
        """Search with the kept policy and current memory without comparing it to anything."""
        self.completed_rollouts.clear()
        start = self.used
        rows = self.cohort("reference", policy, first + (index - 1) * SEEDS, distilled)
        return all(row["status"] == "done" for row in rows), self.used - start

    def compete(self, parent, candidates, distilled, index, remaining):
        self.completed_rollouts.clear()
        start = self.used
        turns = self.suite.budget.stage_turns
        first = ROLLOUT_SEED + (index - 1) * SEEDS
        results = {}
        outcome = dict(competition=results, winner=None, accepted=False, budget_spent=False)
        # Reserve the recheck first. Otherwise a full competition could be paid for and never confirmed.
        if round_budget(turns, len(candidates)) > remaining:
            return dict(outcome, budget_spent=True, reasons=["Insufficient budget for a competition and its recheck."])
        refs = self.cohort("reference", parent, first, distilled)
        for patch in candidates:
            rows = self.cohort("candidate", patch.changes, first, distilled, parent, refs)
            results[patch.patch_id] = comparison(refs, rows, self.sign)
        eligible = [key for key, result in results.items() if result["complete"]]
        if not eligible:
            return dict(outcome, reasons=["No complete matched competition."])
        winner = max(eligible, key=lambda key: (results[key]["mean_gain"], -results[key]["standard_error"]))
        outcome["winner"] = winner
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
                    reasons=check["reasons"] or ["The gain holds on new seeds and exceeds the noise over both cohorts."])
