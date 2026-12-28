import json
from typing import Any, Dict, List, Optional

from .schemas import CheckedModel, ExperimentRecord, Stage, TaskSpec


class Trial(CheckedModel):
    run_id: str
    exp_id: str
    stage: Stage
    status: str
    parent_exp_id: Optional[str]
    arguments: Dict[str, Any]
    validation_score: Optional[float]
    change_from_parent: Optional[float]
    step_id: Optional[str] = None
    parent_augmentation: Optional[Dict[str, Any]] = None


class WorkingMemory(CheckedModel):
    snapshot_id: str
    run_id: str
    task: str
    dataset: str
    city: str
    model: str
    metric: str
    higher_is_better: bool
    stage: Stage
    turn: int
    turns_remaining: int
    seconds_remaining: Optional[float]
    target_gap: Optional[float]
    best_validation: Optional[float]
    best_exp_id: Optional[str]
    parent_exp_id: Optional[str]
    epochs: Optional[int] = None
    protocol_sha256: Optional[str] = None
    parent_augmentation: Optional[Dict[str, Any]]
    last_error_type: Optional[str]
    problem_type: str
    attempts: List[Trial]
    last_action: Optional[Dict[str, Any]] = None
    gain_from_parent: Optional[float] = None
    gain_from_best: Optional[float] = None
    consecutive_non_improvements: int = 0
    repeated_action: Optional[bool] = None
    capacity_level: Optional[str] = None
    capacity_width: Optional[int] = None
    best_epoch: Optional[int] = None
    best_optimizer_step: Optional[int] = None
    early_stopped: Optional[bool] = None
    training_progress: Optional[str] = None
    training_steps: Optional[int] = None
    training_steps_budgeted: Optional[int] = None


def summarize_trials(task, run_id, records):
    record_by_id = {record.exp_id: record for record in records}
    scores = {record.exp_id: record.validation.get(task.metric_name) for record in records}
    baseline = next((record.exp_id for record in records if record.stage == Stage.BASELINE), None)
    trials = []
    direction = 1 if task.higher_is_better else -1
    for record in records:
        parent_id = record.parent_exp_id or (baseline if record.stage == Stage.OPTIMIZE_DA else None)
        arguments = record.overrides
        if record.stage == Stage.OPTIMIZE_DA and record.augmentation:
            arguments = record.augmentation
        score = scores[record.exp_id]
        parent_score = scores.get(parent_id)
        trials.append(Trial(run_id=run_id, exp_id=record.exp_id, stage=record.stage, status=record.status,
                            step_id=record.step_id, parent_exp_id=parent_id, arguments=arguments,
                            parent_augmentation=record_by_id[parent_id].augmentation if parent_id in record_by_id else None,
                            validation_score=score,
                            change_from_parent=direction * (score - parent_score)
                            if score is not None and parent_score is not None else None))
    return trials


def working_memory(task, run_id, records, stage, turn, total_turns, seconds,
                   last_error=None, target=None, moment="before"):
    trials = summarize_trials(task, run_id, records)
    valid = [trial for trial in trials if trial.status == "success" and trial.validation_score is not None]
    ranked = sorted(valid, key=lambda trial: trial.validation_score, reverse=task.higher_is_better)
    parents = [trial for trial in ranked if trial.stage in (Stage.BASELINE, Stage.OPTIMIZE_DA)]
    if stage == Stage.OPTIMIZE_DA:
        parents = [trial for trial in parents if trial.stage == Stage.BASELINE]
    best = ranked[0].validation_score if ranked else None
    gap = None
    if target is not None and best is not None:
        gap = max(0, target - best if task.higher_is_better else best - target)
    recent = next((trial for trial in reversed(trials) if trial.stage == stage), None)
    problem = ("tool_error" if last_error else
               "stage_entry" if turn == 1 else
               "no_gain" if recent and recent.change_from_parent is not None and recent.change_from_parent <= 0
               else "continue")
    decision_turn = turn if moment == "before" else turn - 1
    # Compare successful trials to the best available BEFORE each measurement.
    direction = 1 if task.higher_is_better else -1
    previous_best = last_gain = None
    streak = 0
    for trial in valid:
        value = direction * trial.validation_score
        gain = value - previous_best if previous_best is not None else None
        if trial is recent:
            last_gain = gain
        if trial.stage == stage and gain is not None:
            streak = streak + 1 if gain <= 0 else 0
        if previous_best is None or value > previous_best:
            previous_best = value
    repeated = None
    if recent:
        repeated = any(t.stage == stage and t.parent_exp_id == recent.parent_exp_id
                       and t.arguments == recent.arguments and t.exp_id != recent.exp_id for t in trials)
    return WorkingMemory(
        training_progress="unknown",
        last_action=recent.arguments if recent else None,
        gain_from_parent=recent.change_from_parent if recent and recent.status == "success" else None,
        gain_from_best=last_gain, consecutive_non_improvements=streak, repeated_action=repeated,
        snapshot_id=f"{run_id}/{stage.value}:{decision_turn}/{moment}",
        run_id=run_id, task=task.task, dataset=task.dataset, city=task.city, model=task.model,
        metric=task.metric_name, higher_is_better=task.higher_is_better, stage=stage, turn=turn,
        turns_remaining=max(0, total_turns - turn + 1), seconds_remaining=seconds, target_gap=gap,
        best_validation=best, best_exp_id=ranked[0].exp_id if ranked else None,
        parent_exp_id=parents[0].exp_id if parents else None,
        parent_augmentation=parents[0].arguments if parents and parents[0].stage == Stage.OPTIMIZE_DA else None,
        last_error_type=last_error, problem_type=problem,
        attempts=[trial for trial in trials if trial.stage != Stage.BASELINE],
    )


def read_run(root):
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    task = TaskSpec.model_validate(state["task"])
    with (root / "ledger.jsonl").open(encoding="utf-8") as stream:
        records = [ExperimentRecord.model_validate_json(line) for line in stream if line.strip()]
    trace = root / "trace.jsonl"
    if trace.is_file() and any(record.step_id is None and record.stage != Stage.BASELINE for record in records):
        legacy_steps = {}
        active = None
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event["event"] == "decision":
                    active = (event["stage"], f'{event["stage"]}:{event["turn"]}')
                elif event["event"] == "experiment_end" and active and event["stage"] == active[0]:
                    legacy_steps[event["exp_id"]] = active[1]
                elif event["event"] in ("stage_start", "stage_end"):
                    active = None
        records = [record.model_copy(update={"step_id": legacy_steps.get(record.exp_id)})
                   if record.step_id is None else record for record in records]
    return state, task, records


def task_key(task):
    metric = task.metric if isinstance(task, WorkingMemory) else task.metric_name
    return (task.task, task.dataset, task.city, task.model, metric, task.higher_is_better)
