import argparse
import json
from pathlib import Path

from harness.experience import ExperienceMemory
from harness.memory import read_run, working_memory
from harness.schemas import Stage

from .report import read_jsonl


def replay_run(root, case_id, experiences):
    state, task, records = read_run(root)
    run_id = state["run_id"]
    ledger = {record.exp_id: record for record in records}
    events = read_jsonl(root / "trace.jsonl")
    completed = []
    steps = []
    active = None
    last_error = None

    def finish_step():
        nonlocal active, last_error
        if active is None:
            return
        decision = active["decision"]
        stage, turn = Stage(decision["stage"]), decision["turn"]
        tool_result = active.get("tool_result")
        trial = active.get("trial")
        if "arguments" in decision:
            arguments, origin = decision["arguments"], "trace"
        elif trial and decision["tool"] == "try_augmentation" and trial.augmentation:
            arguments = {key: value for key, value in trial.augmentation.items() if key != "operator"}
            origin = "ledger_effective"
        elif trial and decision["tool"] == "try_parameters":
            arguments, origin = {"overrides": trial.overrides}, "ledger_effective"
        else:
            arguments, origin = None, "unrecorded"
        last_error = tool_result.get("error_type") if tool_result else (
            "no_tool_call" if not decision["tool"] else "missing_tool_result")
        after = working_memory(task, run_id, completed, stage, turn + 1, state["config"]["stage_turns"],
                               None, last_error, state["config"].get("target_validation"), moment="after")
        steps.append({
            "case_id": case_id, "run_id": run_id, "step_id": f"{stage.value}:{turn}",
            "state_before": active["before"].model_dump(mode="json"),
            "retrieval_replayed": active["retrieval"],
            "recorded_feedback": active.get("recorded_feedback"),
            "decision": {**decision, "arguments": arguments, "arguments_origin": origin},
            "tool_result": tool_result, "training_started": active.get("training_started", False),
            "experiment": None if trial is None else {
                "exp_id": trial.exp_id, "parent_exp_id": trial.parent_exp_id, "status": trial.status,
                "validation": trial.validation, "duration_seconds": trial.duration_seconds,
                "log": trial.artifacts.get("log"),
            },
            "state_after": after.model_dump(mode="json"),
        })
        if trial is not None and experiences is not None:
            experiences.observe(task, after.attempts[-1], state["config"], active["before"].problem_type)
        active = None

    for event in events:
        kind, stage = event["event"], event["stage"]
        if kind == "stage_start":
            last_error = None
        elif kind == "decision":
            finish_step()
            before = working_memory(task, run_id, completed, Stage(stage), event["turn"],
                                    state["config"]["stage_turns"], None, last_error,
                                    state["config"].get("target_validation"))
            matches = experiences.retrieve(before) if experiences is not None else []
            active = {"before": before, "retrieval": {
                "trigger": before.problem_type,
                "items": [entry.model_dump(mode="json") for entry in matches],
            }, "decision": event}
        elif kind == "training_start" and active is not None:
            active["training_started"] = True
        elif kind == "experiment_end":
            trial = ledger[event["exp_id"]]
            if trial.stage.value != stage or trial.status != event["status"] or trial.validation != event["validation"]:
                raise ValueError(f"Trace and ledger disagree for {trial.exp_id}.")
            completed.append(trial)
            if active is not None:
                active["trial"] = trial
        elif kind == "tool_end" and active is not None:
            if event["tool"] != active["decision"]["tool"]:
                raise ValueError("Decision and tool result disagree.")
            active["tool_result"] = event
        elif kind == "experience_feedback" and active is not None:
            active["recorded_feedback"] = event
        elif kind == "stage_end":
            finish_step()
    finish_step()
    if [record.exp_id for record in completed] != list(ledger):
        raise ValueError("Trace does not account for all experiments in the ledger.")
    # Retrieval is emitted before the decision in live traces.
    by_step = {event["step_id"]: event for event in events
               if event["event"] == "experience_retrieval" and "step_id" in event}
    snapshots = {event["step_id"]: event["snapshot"] for event in events
                 if event["event"] == "working_memory" and "step_id" in event}
    for step in steps:
        step["recorded_retrieval"] = by_step.get(step["step_id"])
        step["recorded_state_before"] = snapshots.get(step["step_id"])
    return steps


def replay_report(report, output):
    manifest = json.loads(report.read_text(encoding="utf-8"))
    experiences = ExperienceMemory()
    steps = []
    for case in manifest["cases"]:
        if case["status"] != "done":
            raise ValueError(f"Replay expects a completed case: {case['case_id']}")
        root = report.parent / "cases" / case["case_id"] / case["run_id"]
        steps.extend(replay_run(root, case["case_id"], experiences))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for step in steps:
            stream.write(json.dumps(step, ensure_ascii=False, allow_nan=False) + "\n")
    return len(steps)


def main():
    parser = argparse.ArgumentParser(description="Replay Optim Agent decisions from an evaluation report.")
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = replay_report(args.report, args.output)
    print(f"Replayed {count} decisions: {args.output.resolve()}")


if __name__ == "__main__":
    main()
