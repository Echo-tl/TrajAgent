"""One-step PO comparisons on the live reference prefix, isolated from selection."""
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from statistics import mean

from eval_harness.report import read_jsonl
from eval_harness.runner import run_case
from harness.conditional_policy import memory_trigger, resolve
from harness.policy_registry import read_json
from harness.schemas import ExperimentRecord
from harness.state import write_json


def active(parent, candidate, ctx):
    signals = ctx["signals"]
    if resolve(parent, **signals) != resolve(candidate, **signals):
        return True
    for field in ("system_guidance", "tool_description_hint", "experience_top_k",
                  "experience_selection_mode", "recent_trials_window"):
        if getattr(parent, field) != getattr(candidate, field):
            return True

    def trigger(policy):
        return memory_trigger(policy.retrieval_triggers, signals, ctx["error"], ctx["repeated"])

    return trigger(parent) != trigger(candidate)


class ReferencePrefix:
    def __init__(self, root, turn):
        self.root = root
        self.turn = turn
        events = read_jsonl(root / "trace.jsonl")
        self.steps = [e for e in events if e["event"] == "step_result" and e["turn"] < turn]
        self.records = {r["exp_id"]: r for r in read_jsonl(root / "ledger.jsonl")}
        self.snapshot = next(e["snapshot"] for e in events
                             if e["event"] == "working_memory" and e["turn"] == turn)

    def restore(self, loop):
        state = loop.state
        pool = state.baseline_pool
        observations = []
        for step in self.steps:
            eid = step["exp_id"]
            if eid:
                record = ExperimentRecord.model_validate(self.records[eid])
                if record.status != "success":
                    raise ValueError("Cannot replay a failed training prefix.")
                key = pool.trial_keys[self.root.name, eid]
                validation, _, artifacts = pool.restore_trial(state, eid, key, prefix=True)
                artifacts["sessions"] = state.records[0].artifacts["sessions"]
                before = loop._memory(step["turn"], loop.runner.remaining(),
                                      observations[-1]["error_type"] if observations else None)
                state.record(record.model_copy(update=dict(artifacts=artifacts, validation=validation,
                                                           run_id=state.run_id, duration_seconds=0)))
                after = loop._memory(step["turn"] + 1, loop.runner.remaining(), None, moment="after")
                loop.experiences.observe(state.task, after.attempts[-1],
                                         state.config.model_dump(mode="json"), before.problem_type)
            observations.append(step["observation"])
        restored = loop._memory(self.turn, loop.runner.remaining(),
                                observations[-1]["error_type"] if observations else None)
        actual = restored.model_dump(mode="json")
        expected = deepcopy(self.snapshot)
        for snapshot in (actual, expected):
            for field in ("run_id", "snapshot_id", "seconds_remaining"):
                snapshot.pop(field, None)
            for trial in snapshot["attempts"]:
                trial.pop("run_id", None)
        if actual != expected:
            raise ValueError("Restored PO state differs from reference.")
        state.trace("fork_restored", reference_run=self.root.name, turn=self.turn)
        return observations


def outcome(root, turn, metric, incumbent):
    events = read_jsonl(root / "trace.jsonl")
    step = next((e for e in events if e["event"] == "step_result" and e["turn"] == turn), None)
    if not step or not step["observation"]["ok"] or not (root / "outer_metrics.json").exists():
        return None
    eid = step["exp_id"]
    scores = read_json(root / "outer_metrics.json")
    return dict(run_id=root.name, tool=step["observation"]["tool"],
                config=read_json(root / "artifacts/experiments" / eid / "model.json") if eid else None,
                score=scores[eid or incumbent][metric])


def audit(options, suite, reference, parent, candidate, root):
    """R1 is the original decision. R2 and C each issue one fresh provider call."""
    folder = root / "forks"
    rows = []
    logical = physical = 0
    direction = 1 if suite.higher_is_better else -1
    cases = {case.case_id: case for case in suite.cases}
    for row in reference["cases"]:
        origin = Path(row["run_dir"])
        source = Path(read_json(origin / "state.json")["config"]["formatted_input"])
        case = cases[row["case_id"]]
        for ctx in row["policy_contexts"]:
            if ctx["stage_name"] != "optimize_po" or not active(parent, candidate, ctx):
                continue
            turn = ctx["turn"]
            prefix = ReferencePrefix(origin, turn)
            incumbent = prefix.snapshot["best_exp_id"]
            item = dict(case_id=case.case_id, seed=case.seed, turn=turn, signals=ctx["signals"],
                        R1=outcome(origin, turn, suite.metric_name, incumbent), errors={})
            rows.append(item)
            for role, policy in (("R2", parent), ("C", candidate)):
                args = Namespace(**vars(options), fork=prefix)
                branch = run_case(args, suite, case, source, folder / str(turn) / role,
                                  f"{root.name}-{turn}-{role}", suite.llm_model, policy)
                logical += branch["train_attempts"]
                physical += branch["physical_train_calls"]
                item[role] = outcome(Path(branch["run_dir"]), turn, suite.metric_name, incumbent)
                if branch["status"] == "failed":
                    item[role] = None
                if item[role] is None:
                    item["errors"][role] = branch["error"] or "Invalid action or missing score"
            if not all(item[k] for k in ("R1", "R2", "C")):
                item["status"] = "excluded"
                continue
            left, repeat, proposed = (item[k] for k in ("R1", "R2", "C"))
            item["status"] = "done"
            item["incumbent_score"] = read_json(origin / "outer_metrics.json")[incumbent][suite.metric_name]
            for role in ("R1", "R2", "C"):
                item[role]["gain"] = direction * (item[role]["score"] - item["incumbent_score"])
            item["rr_gap"] = abs(left["score"] - repeat["score"])
            item["gain_vs_r_mean"] = direction * (proposed["score"] - mean([left["score"], repeat["score"]]))
            for role in ("R1", "R2"):
                same = proposed["config"] == item[role]["config"]
                item["same_as_" + role] = same
                item["gain_vs_" + role] = 0 if same else direction * (proposed["score"] - item[role]["score"])
    valid = [r for r in rows if r["status"] == "done"]
    summary = dict(states=len(rows), completed=len(valid), excluded=len(rows) - len(valid),
                   logical_trials=logical, physical_train_calls=physical,
                   mean_rr_gap=mean(r["rr_gap"] for r in valid) if valid else None,
                   mean_gain=mean(r["gain_vs_r_mean"] for r in valid) if valid else None)
    result = dict(metric=suite.metric_name, higher_is_better=suite.higher_is_better,
                  summary=summary, states=rows)
    write_json(root / "fork_audit.json", result)
    return result
