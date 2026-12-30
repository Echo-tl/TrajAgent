import json
from time import sleep
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .schemas import ExperimentRecord, Stage


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Windows can briefly lock the snapshot while a reader still has it open.
    for delay in (0.01, 0.03, 0.09, None):
        try:
            temporary.replace(path)
            return
        except PermissionError as exc:
            if delay is None or getattr(exc, "winerror", None) not in (5, 32):
                raise
            sleep(delay)


class RunState:
    def __init__(self, task, config):
        self.task = task
        self.config = config
        self.run_id = uuid4().hex
        self.root = config.runs_dir.resolve() / self.run_id
        self.root.mkdir(parents=True, exist_ok=False)
        self.po_decision = None
        self.stage = Stage.PLAN
        self.step_id = None
        self.snapshot_id = None
        self.records = []
        self.po_winners = {}
        self.data = {}
        self.snapshot()

    def relative(self, path):
        return Path(path).resolve().relative_to(self.root).as_posix()

    def _append(self, filename, data):
        with (self.root / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")

    def trace(self, event, **details):
        if self.step_id is not None:
            details.setdefault("step_id", self.step_id)
        if self.snapshot_id is not None:
            details.setdefault("snapshot_id", self.snapshot_id)
        self._append("trace.jsonl", {
            "time": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id, "stage": self.stage.value, "event": event, **self.policy_links(), **details,
        })

    def log_llm_call(self, **details):
        """Full model input and output for one decision, next to trace.jsonl."""
        from .llm_provider import append_llm_call
        append_llm_call(self.root / "llm_calls.jsonl", {
            "run_id": self.run_id, "stage": self.stage.value, "step_id": self.step_id,
            "snapshot_id": self.snapshot_id, **self.policy_links(), **details,
        })

    def policy_links(self):
        links = {"evaluation_id": self.config.evaluation_id} if self.config.evaluation_id else {}
        if self.config.policy:
            links.update(self.config.policy.model_dump(include={"policy_version", "patch_id", "parent_policy_version"}))
        return links

    def record(self, experiment: ExperimentRecord):
        self.records.append(experiment)
        self._append("ledger.jsonl", {
            **experiment.model_dump(mode="json"), "run_id": self.run_id,
            "snapshot_id": self.snapshot_id, **self.policy_links(),
        })
        self.snapshot()

    def ranked(self):
        candidates = [record for record in self.records if record.status == "success"]
        sign = -1 if self.task.higher_is_better else 1
        return sorted(candidates, key=lambda record: sign * record.validation[self.task.metric_name])

    def snapshot(self):
        ranked = self.ranked()
        write_json(self.root / "state.json", {
            "run_id": self.run_id, "stage": self.stage.value,
            **self.policy_links(),
            "task": self.task.model_dump(mode="json"), "config": self.config.model_dump(mode="json"),
            "experiments": [record.exp_id for record in self.records],
            "best_exp_id": ranked[0].exp_id if ranked else None, "data": self.data,
        })
