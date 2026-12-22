"""Compare a candidate policy C with the active policy R at the same search states.

Each state is a point on a trajectory produced by R. Both policies decide from it several times.
Only decisions that differ are trained, always on the same seeds for both sides, and the gain
has to exceed the noise measured from repeated decisions, states and seeds.
"""
from argparse import Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev, variance
from threading import Lock
from uuid import uuid4

from eval_harness.report import read_jsonl
from eval_harness.runner import run_case
from eval_harness.suite import digest_json
from harness.llm_provider import ToolCall
from harness.policy_registry import read_json
from harness.profile import load_profile
from harness.shared_baseline import BaselinePool

from .fork_audit import INVALID_ACTIONS, ReferencePrefix, active

SAMPLES = 3            # decisions per policy at one state
PILOT_STATES = 4       # states per candidate in the pilot
PILOT_MIN_DIFFERENT = 2  # pilot states with different decisions required before anything is trained
CONFIRM_STATES = 4     # differing states scored in the confirmation
CONFIRM_RUNS = 3       # fresh R trajectories per confirmation
MIN_DIFFERENT = 3      # states with different decisions required for acceptance
EXTRA_SEEDS = (30, 31)  # added to the trajectory seed when scoring
ROUND_BUDGET = 90      # physical trainings per round
PILOT_BUDGET = 45      # part of the round budget the pilots may use, the rest is kept for the confirmation
EVIDENCE_SEED = 200    # first seed for extra diagnosis runs
PATIENCE = 3           # rounds without an accepted policy before stopping


def settings():
    return dict(samples=SAMPLES, pilot_states=PILOT_STATES, pilot_min_different=PILOT_MIN_DIFFERENT, confirm_states=CONFIRM_STATES, confirm_runs=CONFIRM_RUNS,
                min_different_states=MIN_DIFFERENT, extra_seeds=list(EXTRA_SEEDS),
                round_budget=ROUND_BUDGET, pilot_budget=PILOT_BUDGET, evidence_seed=EVIDENCE_SEED, value="direct_outer", patience=PATIENCE)


class BudgetSpent(Exception):
    pass


class Fixed:
    """Submit one known configuration, then finish."""
    model = "fixed"

    def __init__(self, overrides):
        self.overrides = overrides

    def complete(self, messages, tools, turn, timeout):
        if turn == 1 and self.overrides:
            return ToolCall("try_parameters", {"overrides": self.overrides}, source="fixed")
        return ToolCall("finish_stage", {}, source="fixed")


def spread(items, count):
    """Pick evenly spaced items so early and late turns are both represented."""
    if len(items) <= count:
        return list(items)
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def triggered(parent, candidate, ctx):
    """Whether the edit can matter here. Two parent modes that pick the same trial are not a difference."""
    if ctx["fixed_parent_id"] == ctx["best_parent_id"]:
        same = dict(po_parent_mode=parent.po_parent_mode, parent_overrides=parent.parent_overrides)
        candidate = candidate.model_copy(update=same)
    return active(parent, candidate, ctx)


def most_common(answers):
    counts = Counter(a["key"] for a in answers)
    best = max(counts.values())
    return next(a for a in answers if counts[a["key"]] == best)


def noise(states):
    """Return the mean gain and its error from three views. The largest error is used.

    states: standard error across states. seeds: standard error across the shared seeds.
    decisions: error left after averaging the repeated answers of R (RR) and C (CC).
    """
    gains = [s["gain"] for s in states]
    k = len(gains)
    result = dict(mean_gain=mean(gains) if gains else None, states=None, seeds=None, decisions=None,
                  rr=None, cc=None, error=None)
    if k < 2:
        return result
    seeds = list(zip(*(s["seed_gains"] for s in states)))
    rr = [variance(s["r_values"]) / len(s["r_values"]) for s in states]
    cc = [variance(s["c_values"]) / len(s["c_values"]) for s in states]
    result.update(states=stdev(gains) / sqrt(k),
                  seeds=stdev(map(mean, seeds)) / sqrt(len(seeds)) if len(seeds) > 1 else 0.0,
                  rr=sqrt(sum(rr)) / k, cc=sqrt(sum(cc)) / k, decisions=sqrt(sum(rr) + sum(cc)) / k)
    result["error"] = max(result["states"], result["seeds"], result["decisions"])
    return result


def verdict(states):
    """Accept only when C beats R on average, beyond the noise, and in more states than it loses."""
    stats = noise(states)
    wins, losses = (sum(s["gain"] > 0 for s in states), sum(s["gain"] < 0 for s in states))
    reasons = []
    if len(states) < MIN_DIFFERENT:
        reasons.append(f"Insufficient evidence: {len(states)} differing states were measured, {MIN_DIFFERENT} required.")
    elif stats["mean_gain"] <= 0:
        reasons.append("Candidate decisions were not better than the reference on average.")
    elif stats["mean_gain"] <= stats["error"]:
        reasons.append("Mean gain did not exceed its noise.")
    if states and wins <= losses:
        reasons.append(f"Candidate won {wins} states and lost {losses}.")
    return dict(accepted=not reasons, reasons=reasons or ["Mean gain exceeded its noise and most differing states improved."],
                wins=wins, losses=losses, noise=stats)


class Comparer:
    def __init__(self, options, suite, root, delta):
        self.options, self.suite, self.root, self.delta = options, suite, Path(root), delta
        if getattr(options, "baseline_pool", None) is None:
            options.baseline_pool = BaselinePool()
        self.sign = 1 if suite.higher_is_better else -1
        parameters = load_profile(suite.task, suite.dataset, suite.model, mode=suite.mode)[1]["parameters"]
        self.defaults = {name: spec["default"] for name, spec in parameters.items() if "default" in spec}
        self.scores = {}
        self.answers = {}
        self.round_used = self.used = 0
        self.source = None
        self.lock = Lock()

    # Budget -------------------------------------------------------------
    def new_round(self, remaining, pilot=False):
        self.round_used = 0
        self.round_limit = min(ROUND_BUDGET, remaining)
        self.limit = min(PILOT_BUDGET, self.round_limit) if pilot else self.round_limit

    def run(self, case, folder, policy, *, reserve, **changes):
        if reserve and self.round_used + reserve > self.limit:
            raise BudgetSpent
        args = Namespace(**{**vars(self.options), **changes})
        row = run_case(args, self.suite, case, self.data, self.root / folder, uuid4().hex, self.suite.llm_model, policy)
        with self.lock:
            self.round_used += row["physical_train_calls"]
            self.used += row["physical_train_calls"]
        return row

    def map(self, function, items):
        """Apply function to every item in order, several at a time when the options allow it."""
        workers = getattr(self.options, "parallel", None) or 1
        if workers < 2 or len(items) < 2:
            return [function(item) for item in items]
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(function, items))

    # Reference trajectories ----------------------------------------------
    def use(self, report, distilled):
        """Use an evaluation of the active policy as the state source for later pilots."""
        self.source = self.trajectory(report["cases"], distilled)

    def trajectory(self, rows, distilled):
        items = []
        for row in rows:
            root = Path(row["run_dir"])
            self.data = Path(read_json(root / "state.json")["config"]["formatted_input"])
            self.remember(row)
            case = next((c for c in self.suite.cases if c.case_id == row["case_id"]), None) or self.suite.cases[0]
            items.append(dict(root=root, row=row, distilled=distilled,
                              case=case.model_copy(update=dict(seed=row["seed"], case_id=row["case_id"]))))
        return items

    def remember(self, row):
        """Index inner and outer scores of every configuration trained in a run."""
        root = Path(row["run_dir"])
        if not (root / "outer_metrics.json").is_file():
            return {}
        outer = read_json(root / "outer_metrics.json")
        found = {}
        for record in read_jsonl(root / "ledger.jsonl"):
            if record["status"] != "success" or record["exp_id"] not in outer:
                continue
            pair = (record["validation"][self.suite.metric_name], outer[record["exp_id"]][self.suite.metric_name])
            if all(isfinite(v) for v in pair):
                key = self.key(record["overrides"])
                self.scores.setdefault((key, row["seed"]), pair)
                found[record["exp_id"]] = key
        return found

    def key(self, overrides):
        return tuple(sorted((k, v) for k, v in (overrides or {}).items() if self.defaults.get(k) != v))

    def states(self, sources, parent, candidate, force=False):
        result = []
        for item in sources:
            for ctx in item["row"]["policy_contexts"]:
                if ctx["stage_name"] == "optimize_po" and (force or triggered(parent, candidate, ctx)):
                    result.append(dict(item, turn=ctx["turn"], signals=ctx["signals"]))
        return sorted(result, key=lambda s: (s["turn"], s["case"].seed))

    # Decisions ------------------------------------------------------------
    def incumbent(self, state):
        prefix = ReferencePrefix(state["root"], state["turn"])
        return self.key(prefix.records[prefix.snapshot["best_exp_id"]]["overrides"])

    def ask(self, state, policy, count):
        prefix = ReferencePrefix(state["root"], state["turn"])
        prefix.samples = count
        row = self.run(state["case"], "decisions", policy, reserve=0, fork=prefix,
                       distilled_experiences=state["distilled"])
        if row["status"] == "failed":
            raise ValueError(f"Decision replay failed: {row['error']}")
        incumbent = self.incumbent(state)
        answers = []
        for event in read_jsonl(Path(row["run_dir"]) / "trace.jsonl"):
            if event["event"] != "decision_sample":
                continue
            if event["ok"]:
                key = self.key(event["overrides"]) if event["tool"] == "try_parameters" else incumbent
            elif event["error_type"] in INVALID_ACTIONS:
                key = incumbent
            else:
                raise ValueError(f"Unusable decision: {event['error_type']}")
            answers.append(dict(key=key, tool=event["tool"], invalid=event["error_type"]))
        # Replay copies the earlier weights. Nothing was trained here, so the copies are disposable.
        for path in Path(row["run_dir"]).glob("artifacts/experiments/*/weights.pt"):
            path.unlink()
        if len(answers) != count:
            raise ValueError("Missing decision samples.")
        return answers

    def reference_answers(self, state, parent):
        """The decision recorded on the trajectory counts as the first of the R answers."""
        slot = (state["root"].name, state["turn"], parent.policy_version)
        if slot not in self.answers:
            step = next((e for e in read_jsonl(state["root"] / "trace.jsonl")
                         if e["event"] == "step_result" and e["turn"] == state["turn"]), None)
            if step is None:
                raise ValueError("The reference decision is missing.")
            seen = step["observation"]
            if step["exp_id"] and seen["ok"]:
                record = ReferencePrefix(state["root"], state["turn"]).records[step["exp_id"]]
                key = self.key(record["overrides"])
            elif step["exp_id"] or not (seen["ok"] or seen["error_type"] in INVALID_ACTIONS):
                raise ValueError("The reference training failed at this state.")
            else:
                key = self.incumbent(state)
            first = dict(key=key, tool=seen["tool"], invalid=seen["error_type"])
            self.answers[slot] = [first, *self.ask(state, parent, SAMPLES - 1)]
        return self.answers[slot]

    def compare(self, states, parent, candidate):
        """Ask both policies at every state. Returns (state, R answers, C answers) rows and the errors."""
        def ask(state):
            try:
                return state, self.reference_answers(state, parent), self.ask(state, candidate, SAMPLES)
            except (ValueError, KeyError, OSError) as error:
                return f"{state['case'].case_id} turn {state['turn']}: {error}"[:300]
        rows = self.map(ask, states)
        return [r for r in rows if not isinstance(r, str)], [r for r in rows if isinstance(r, str)]

    # Scores ---------------------------------------------------------------
    def score(self, key, seed):
        if (key, seed) not in self.scores:
            case = self.suite.cases[0].model_copy(update=dict(seed=seed, case_id=f"score-{seed}"))
            fresh = ((), seed) not in self.scores
            # Runs in one folder share a GPU lock, so every configuration gets its own.
            folder = "scores/" + (digest_json(list(key))[:12] if key else "default")
            row = self.run(case, folder, None, reserve=int(bool(key)) + int(fresh), provider=Fixed(dict(key)),
                           distilled_experiences=None, experience_retrieval=False)
            self.remember(row)
            if (key, seed) not in self.scores:
                raise ValueError(f"Scoring failed: {row['error'] or 'configuration was not trained'}")
        return self.scores[key, seed]

    def prefetch(self, pairs):
        """Train missing (configuration, seed) pairs at the same time. score() then finds them in the cache.

        Only work that fits the remaining budget starts, in the order the caller would need it. A failed
        training is left to score(), which repeats it and reports the error.
        """
        workers = getattr(self.options, "parallel", None) or 1
        missing = [p for p in dict.fromkeys(pairs) if p not in self.scores]
        if workers < 2 or len(missing) < 2:
            return
        room = self.limit - self.round_used
        baselines, configurations = [], []
        for key, seed in missing:
            fresh = ((), seed) not in self.scores and seed not in baselines
            cost = int(fresh) + int(bool(key))
            if cost > room:
                break
            room -= cost
            if fresh:
                baselines.append(seed)
            if key:
                configurations.append((key, seed))

        def train(pair):
            try:
                self.score(*pair)
            except (ValueError, KeyError, OSError, BudgetSpent):
                pass
        with ThreadPoolExecutor(workers) as pool:
            # Every run of a seed reuses its baseline, so baselines come first.
            list(pool.map(train, [((), seed) for seed in baselines]))
            list(pool.map(train, configurations))

    def value(self, key, seed):
        """Outer score of the configuration a decision leads to. Stopping or repeating a trial keeps the incumbent."""
        return self.sign * self.score(key, seed)[1]

    def measure(self, state, left, right, seeds):
        """Compare the configurations chosen by R and C on the same seeds.

        Trials are on average worse than the incumbent, so a policy that only stops would beat one that explores.
        A C answer without a new trial therefore may lose to R, but its gain is capped at zero.
        """
        incumbent = self.incumbent(state)
        r = [[self.value(a["key"], s) for a in left] for s in seeds]
        c = [[self.value(a["key"], s) for a in right] for s in seeds]
        level = [mean(v) for v in r]
        capped = 0
        for n, answer in enumerate(right):
            if (answer["key"] == incumbent and any(a["key"] != incumbent for a in left)
                    and mean(row[n] for row in c) > mean(level)):
                capped += 1
                for row, reference in zip(c, level):
                    row[n] = reference
        gains = [mean(v) - reference for v, reference in zip(c, level)]
        return self.describe(state, left, right, mean(gains), seeds=list(seeds), seed_gains=gains, capped=capped,
                             r_values=[mean(v) for v in zip(*r)], c_values=[mean(v) for v in zip(*c)])

    # Pilot ----------------------------------------------------------------
    def pilot(self, parent, patch, force=False):
        states = spread(self.states(self.source, parent, patch.changes, force), PILOT_STATES)
        record = dict(states=[], triggered=len(states), errors=[], stopped_early=False)
        if not states:
            return dict(record, status="not_triggered", reason="The edit never becomes active at the recorded states.")
        asked, record["errors"] = self.compare(states, parent, patch.changes)
        # The most common answer stands for each policy here. The confirmation uses all answers.
        pairs = [(s, [most_common(r)], [most_common(c)], r, c) for s, r, c in asked]
        same = [self.describe(s, r, c, 0.0, same=True) for s, a, b, r, c in pairs if a[0]["key"] == b[0]["key"]]
        pairs = [p for p in pairs if p[1][0]["key"] != p[2][0]["key"]]
        if not asked:
            return dict(record, status="failed", reason="No pilot state could be compared.")
        if not pairs:
            return dict(record, states=same, mean_gain=0.0, status="same_decisions",
                        reason="The edit was active but did not change any decision.")
        if len(pairs) < PILOT_MIN_DIFFERENT:
            # One differing state cannot separate a better policy from one lucky answer, and a policy that rarely
            # changes a decision would not reach the states the confirmation needs.
            return dict(record, states=same + [self.describe(s, r, c, 0.0, same=False, scored=False)
                                               for s, _, _, r, c in pairs],
                        mean_gain=None, status="few_differences",
                        reason=f"The edit changed the decision at {len(pairs)} of {len(asked)} states, "
                               f"{PILOT_MIN_DIFFERENT} required. Nothing was scored.")

        def rows(extra):
            self.prefetch([(answer["key"], seed) for state, a, b, _, _ in pairs
                           for seed in (state["case"].seed, *extra) for answer in (*a, *b)])
            result = []
            for state, a, b, left, right in pairs:
                try:
                    row = self.measure(state, a, b, (state["case"].seed, *extra))
                    result.append(dict(row, **self.describe(state, left, right, row["gain"], same=False)))
                except (ValueError, KeyError, OSError) as error:
                    record["errors"].append(f"{state['case'].case_id} turn {state['turn']}: {error}"[:300])
            return result

        measured = []
        try:
            measured = rows(())
            # A single seed is noisy, so it only removes clearly worse candidates.
            record["stopped_early"] = bool(measured) and mean(r["gain"] for r in measured) <= -2 * self.delta
            if measured and not record["stopped_early"]:
                measured = rows(EXTRA_SEEDS)
        except BudgetSpent:
            return dict(record, states=measured, status="failed", reason="The pilot training budget was spent.")
        if not measured:
            return dict(record, states=same, status="failed", reason="No differing pilot state could be scored.")
        record.update(states=measured + same, mean_gain=mean(r["gain"] for r in measured + same))
        if record["mean_gain"] <= 0:
            return dict(record, status="no_gain", reason="Different decisions gave no gain over the reference.")
        return dict(record, status="passed", reason=None)

    def describe(self, state, left, right, gain, **extra):
        def show(answers):
            return [dict(overrides=dict(a["key"]), tool=a["tool"], **({"invalid": a["invalid"]} if a["invalid"] else {}))
                    for a in answers]
        return dict(case_id=state["case"].case_id, seed=state["case"].seed, turn=state["turn"],
                    signals=state["signals"], incumbent=dict(self.incumbent(state)),
                    R=show(left), C=show(right), gain=gain, **extra)

    # Confirmation -----------------------------------------------------------
    def confirm(self, parent, patch, distilled, index, force=False):
        """Judge one candidate on fresh trajectories that neither the proposer nor the pilot has seen."""
        cost = self.suite.budget.stage_turns + 1
        count = min(CONFIRM_RUNS, max(0, (self.limit - self.round_used) // cost))
        cases = [self.suite.cases[0].model_copy(update=dict(seed=seed, case_id=f"confirm-{seed}"))
                 for seed in range(40 + (index - 1) * CONFIRM_RUNS, 40 + (index - 1) * CONFIRM_RUNS + count)]
        # All trajectories run, so the states come from several of them instead of mostly the first one.
        rows = self.map(lambda case: self.run(case, "references", parent, reserve=0,
                                              distilled_experiences=distilled), cases)
        runs = [row["run_dir"] for row in rows]
        errors = [f"seed {row['seed']}: {row['error']}"[:300] for row in rows if row["status"] != "done"]
        done = self.trajectory([row for row in rows if row["status"] == "done"], distilled)
        states = [s for item in done for s in self.states([item], parent, patch.changes, force)]
        asked, failed = self.compare(states, parent, patch.changes)
        errors += failed
        different = [row for row in asked if Counter(a["key"] for a in row[1]) != Counter(a["key"] for a in row[2])]
        same = len(asked) - len(different)
        spent = count < CONFIRM_RUNS and len(different) < MIN_DIFFERENT
        chosen = spread(different, CONFIRM_STATES)

        def measure(rows, extra):
            self.prefetch([(answer["key"], seed) for state, left, right in rows
                           for seed in (state["case"].seed, *extra) for answer in (*left, *right)])
            measured = []
            for state, left, right in rows:
                try:
                    measured.append(self.measure(state, left, right, (state["case"].seed, *extra)))
                except (ValueError, KeyError, OSError) as error:
                    errors.append(f"{state['case'].case_id} turn {state['turn']}: {error}"[:300])
            return measured

        measured, stopped = [], False
        try:
            if len(different) >= MIN_DIFFERENT:
                measured = measure(chosen, ())
                # One seed is enough to drop a clearly worse candidate, never to accept one.
                stopped = bool(measured) and mean(s["gain"] for s in measured) <= -2 * self.delta
                if not stopped:
                    measured = measure(chosen, EXTRA_SEEDS)
        except BudgetSpent:
            spent = True
        result = verdict(measured)
        if len(different) < MIN_DIFFERENT:
            result["reasons"] = [f"Insufficient evidence: decisions differed in {len(different)} states, "
                                 f"{MIN_DIFFERENT} required."]
        if stopped:
            result.update(accepted=False, reasons=["Clearly worse after the first seed."])
        if spent:
            result.update(accepted=False, reasons=[*([] if result["accepted"] else result["reasons"]),
                                                   "The round training budget was spent."])
        return dict(result, states=measured, different=len(different), same=same, errors=errors,
                    reference_runs=runs, stopped_early=stopped, budget_spent=spent)


def evidence_suite(suite, index):
    """The same diagnosis cohort on seeds no other step uses. Repeating the old seeds reproduces the old runs."""
    count = len(suite.cases)
    return suite.model_copy(update=dict(cases=[
        case.model_copy(update=dict(seed=(seed := EVIDENCE_SEED + (index - 1) * count + n),
                                    case_id=f"{case.case_id.rsplit('-', 1)[0]}-{seed}"))
        for n, case in enumerate(suite.cases)]))


def feedback_states(states, limit=4):
    """Compact state results for the next proposal. Largest effects come first."""
    def counts(answers):
        tally = Counter((str(a["overrides"] or ""), a["tool"], a.get("invalid")) for a in answers)
        return [dict(changes=k[0], tool=k[1], count=n, **({"invalid": k[2]} if k[2] else {})) for k, n in tally.items()]
    ranked = sorted(states, key=lambda s: -abs(s["gain"]))[:limit]
    return [dict(turn=s["turn"], signals=s["signals"], incumbent=s["incumbent"], active_policy=counts(s["R"]),
                 candidate=counts(s["C"]),
                 gain=None if s.get("scored") is False else round(s["gain"], 6)) for s in ranked]

