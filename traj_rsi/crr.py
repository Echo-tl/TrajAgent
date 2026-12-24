"""Complete search competition followed by independent paired RC validation."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
from uuid import uuid4

from eval_harness.runner import run_case
from harness.policy_registry import read_json
from harness.state import write_json
from .fork_audit import active

SEEDS = 3
ROUND_BUDGET = 78
MAX_ROUNDS = 3
PATIENCE = 3
ROLLOUT_SEED = 1000
RECHECK_SEED = 2000
EVIDENCE_SEED = 200


def settings():
    return dict(protocol="full_search_rc_v1", competition_seed=ROLLOUT_SEED,
                recheck_seed=RECHECK_SEED, seeds=SEEDS, round_budget=ROUND_BUDGET,
                references_in_recheck=1, patience=PATIENCE)


def triggered(parent, candidate, ctx):
    """Whether the edit can matter here. Two parent modes that pick the same trial are not a difference."""
    if ctx["fixed_parent_id"] == ctx["best_parent_id"]:
        same = dict(po_parent_mode=parent.po_parent_mode, parent_overrides=parent.parent_overrides)
        candidate = candidate.model_copy(update=same)
    return active(parent, candidate, ctx)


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
    reasons = list(errors)
    if wins <= SEEDS // 2:
        reasons.append(f"Candidate improved on {wins}/{SEEDS} seeds. A majority is required.")
    if error is None or average <= error:
        reasons.append("Mean paired gain must exceed the sample standard error.")
    if not changed:
        reasons.append("No observed change in successful parameter edits on matched seeds.")
    return dict(pairs=pairs, errors=errors, complete=complete, mean_gain=average, wins=wins,
                standard_error=error, behavior_changed=bool(changed), changed_seeds=changed,
                passed=complete and not reasons, reasons=reasons)


class Comparer:
    def __init__(self, options, suite, root, initial):
        self.options, self.suite, self.root = options, suite, Path(root)
        self.sign = 1 if suite.higher_is_better else -1
        self.data = Path(read_json(Path(initial["cases"][0]["run_dir"]) / "state.json")["config"]["formatted_input"])
        self.used = 0
        self.completed_rollouts = []

    def cohort(self, role, policy, first, distilled):
        directory = self.root / str(first) / role / policy.policy_version
        evaluation = uuid4().hex

        def run(seed):
            case = self.suite.cases[0].model_copy(update=dict(seed=seed, case_id=f"search-{seed}"))
            llm_seed = seed
            args = Namespace(**vars(self.options), distilled_experiences=distilled, llm_seed=llm_seed)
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

    def compete(self, parent, candidates, distilled, index, remaining):
        self.completed_rollouts.clear()
        start = self.used
        limit = min(ROUND_BUDGET, remaining)
        turns = self.suite.budget.stage_turns
        first = ROLLOUT_SEED + (index - 1) * SEEDS
        results = {}
        outcome = dict(competition=results, winner=None, accepted=False, budget_spent=False)
        if SEEDS * (1 + (1 + len(candidates)) * turns) > limit:
            return dict(outcome, budget_spent=True, reasons=["Insufficient budget for all competitors."])
        refs = self.cohort("reference", parent, first, distilled)
        for patch in candidates:
            rows = self.cohort("candidate", patch.changes, first, distilled)
            results[patch.patch_id] = comparison(refs, rows, self.sign)
        eligible = [key for key, result in results.items() if result["complete"]]
        if not eligible:
            return dict(outcome, reasons=["No complete matched competition."])
        winner = max(eligible, key=lambda key: (results[key]["mean_gain"], -results[key]["standard_error"]))
        outcome["winner"] = winner
        policy = next(p.changes for p in candidates if p.patch_id == winner)
        if self.used - start + SEEDS * (1 + 2 * turns) > limit:
            return dict(outcome, budget_spent=True, reasons=["Insufficient budget for independent RC validation."])
        first = RECHECK_SEED + (index - 1) * SEEDS
        reference = self.cohort("recheck_reference", parent, first, distilled)
        candidate = self.cohort("recheck_candidate", policy, first, distilled)
        check = comparison(reference, candidate, self.sign)
        return dict(outcome, recheck=check, accepted=check["passed"],
                    reasons=check["reasons"] or ["All three independent RC acceptance conditions passed."])
