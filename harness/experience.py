import hashlib
import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import Field

from .diagnostic_context import DiagnosticScope, EvidenceRef
from .memory import Trial, summarize_trials, task_key
from .schemas import CheckedModel, Stage


class Conditions(CheckedModel):
    task: str
    dataset: str
    city: str
    model: str
    metric: str
    higher_is_better: bool
    stage: Stage
    parent_augmentation: Optional[Dict[str, Any]]


class Evidence(CheckedModel):
    suite_purpose: Optional[Literal["diagnosis", "policy_selection"]] = None
    trial: Trial
    partition_sha256: Optional[str]
    seed: int
    epochs: int
    problem_type: Optional[str] = None
    outcome: Literal["improvement", "regression", "no_gain", "execution_error"]


class Experience(CheckedModel):
    experience_id: str
    conditions: Conditions
    arguments: Dict[str, Any]
    evidence: List[Evidence]
    conclusion: str
    validation_status: Literal["provisional", "corroborated", "mixed"]

    def prompt_item(self):
        return {
            "experience_id": self.experience_id, "arguments": self.arguments,
            "conclusion": self.conclusion, "validation_status": self.validation_status,
            "evidence_count": len(self.evidence),
            "evidence": [item.model_dump(mode="json") for item in self.evidence[-2:]],
        }


class RuleEvidence(EvidenceRef):
    suite_purpose: Optional[Literal["diagnosis", "policy_selection"]] = None
    partition_sha256: Optional[str]
    seed: Optional[int]
    outcome: Literal["improved", "regressed", "tied"]
    validation_gain: float


class DistilledExperience(CheckedModel):
    experience_id: str
    scope: DiagnosticScope
    stage: Stage
    rule: str
    conditions: Dict[str, Any]
    action: Dict[str, Any]
    supporting_evidence: List[RuleEvidence]
    counterexamples: List[RuleEvidence]
    contrasts: List[RuleEvidence]
    supporting_partitions: int
    validation_status: Literal["provisional", "corroborated", "mixed"]
    confidence: Literal["low", "moderate"]
    quality: Literal["helpful", "neutral", "harmful", "unverified"] = "unverified"
    quality_evidence: List[Dict[str, Any]] = Field(default_factory=list)

    def require_diagnosis(self):
        if (not self.supporting_evidence or any(item.suite_purpose != "diagnosis"
                for item in self.supporting_evidence + self.counterexamples + self.contrasts)
                or any(item.get("suite_purpose") != "diagnosis" for item in self.quality_evidence)):
            raise ValueError("Only diagnosis evidence can supply online experiences.")
        return self

    def prompt_item(self):
        return {
            "experience_id": self.experience_id, "source": "distilled", "rule": self.rule,
            "action": self.action, "validation_status": self.validation_status, "quality": self.quality,
            "supporting_partitions": self.supporting_partitions,
            "counterexample_count": len(self.counterexamples),
        }


class ExperienceMemory:
    """Each run owns its catalog. Imported evidence is copied by reference to its run and experiment IDs."""

    def __init__(self):
        self.entries = {}
        self.distilled = []

    def import_distilled(self, path):
        """Load rules that passed the offline gate. Ungated distillation output is refused."""
        catalog = json.loads(path.read_text(encoding="utf-8"))
        if catalog.get("schema_version") != 1 or catalog.get("status") != "gated_online":
            raise ValueError(f"Only gated distilled catalogs can be loaded online: {path}")
        self.distilled = [DistilledExperience.model_validate(raw).require_diagnosis() for raw in catalog["entries"]]

    def observe(self, task, trial, config, problem_type=None):
        if config.get("evaluation_purpose") in ("final_test", "post_release"):
            return None
        if trial.stage not in (Stage.OPTIMIZE_DA, Stage.OPTIMIZE_PO) or not trial.arguments:
            return None
        delta = trial.change_from_parent
        if trial.status != "success":
            outcome = "execution_error"
        elif delta is None:
            return None
        elif delta > 0:
            outcome = "improvement"
        else:
            outcome = "no_gain" if delta == 0 else "regression"

        task_name, dataset, city, model, metric, direction = task_key(task)
        conditions = Conditions(task=task_name, dataset=dataset, city=city, model=model,
                                metric=metric, higher_is_better=direction, stage=trial.stage,
                                parent_augmentation=trial.parent_augmentation)
        partition = config.get("fixed_partition")
        evidence = Evidence(trial=trial, suite_purpose=config.get("evaluation_purpose"), partition_sha256=partition["sha256"] if partition else None,
                            seed=config["seed"], epochs=config["epochs"], outcome=outcome,
                            problem_type=problem_type)
        return self._record(conditions, evidence)

    def _record(self, conditions, observation):
        trial = observation.trial
        payload = {"conditions": conditions.model_dump(mode="json"), "arguments": trial.arguments}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        experience_id = "experience-" + hashlib.sha256(encoded).hexdigest()[:24]
        evidence = list(self.entries[experience_id].evidence) if experience_id in self.entries else []
        if any((item.trial.run_id, item.trial.exp_id) == (trial.run_id, trial.exp_id) for item in evidence):
            return self.entries[experience_id]

        evidence.append(observation)
        outcomes = {item.outcome for item in evidence}
        partitions_by_epoch = {}
        for item in evidence:
            if item.partition_sha256:
                partitions_by_epoch.setdefault(item.epochs, set()).add(item.partition_sha256)
        if len(outcomes) > 1:
            status = "mixed"
        elif any(len(partitions) >= 2 for partitions in partitions_by_epoch.values()):
            status = "corroborated"
        else:
            status = "provisional"
        counts = ", ".join(f"{label}={sum(item.outcome == label for item in evidence)}" for label in sorted(outcomes))
        entry = Experience(experience_id=experience_id, conditions=conditions, arguments=trial.arguments,
                           evidence=evidence, conclusion=f"Observed outcomes relative to the parent: {counts}.",
                           validation_status=status)
        self.entries[experience_id] = entry
        return entry

    def ingest(self, task, run_id, records, config):
        for trial in summarize_trials(task, run_id, records):
            self.observe(task, trial, config)

    def import_run(self, root):
        from .memory import read_run

        meta = json.loads((root / "state.json").read_text(encoding="utf-8"))
        if meta["config"].get("evaluation_purpose") != "diagnosis":
            raise ValueError("Reserved runs cannot supply experience.")
        path = root / "experience_memory.json"
        if path.is_file():
            catalog = json.loads(path.read_text(encoding="utf-8"))
            if catalog["schema_version"] != 1:
                raise ValueError(f"Unsupported experience catalog version: {path}")
            for raw in catalog["entries"]:
                entry = Experience.model_validate(raw)
                for item in entry.evidence:
                    if item.suite_purpose != "diagnosis":
                        raise ValueError("Only diagnosis evidence can be imported.")
                    self._record(entry.conditions, item)
        state, task, records = read_run(root)
        self.ingest(task, state["run_id"], records, state["config"])

    def retrieve(self, memory):
        if memory.problem_type == "continue":
            return []
        scope = task_key(memory)
        matches = [entry for entry in self.entries.values()
                   if (entry.conditions.task, entry.conditions.dataset, entry.conditions.city, entry.conditions.model,
                       entry.conditions.metric, entry.conditions.higher_is_better) == scope
                   and entry.conditions.stage == memory.stage
                   and entry.conditions.parent_augmentation == memory.parent_augmentation]

        def priority(entry):
            outcomes = {item.outcome for item in entry.evidence}
            if memory.problem_type == "tool_error":
                relevant = "execution_error" in outcomes
            elif memory.problem_type == "no_gain":
                relevant = bool({"regression", "no_gain"} & outcomes)
            else:
                relevant = True
            seen_problem = any(item.problem_type == memory.problem_type for item in entry.evidence)
            return (relevant, seen_problem, entry.validation_status != "provisional", len(entry.evidence))

        distilled = [entry for entry in self.distilled
                     if (entry.scope.task, entry.scope.dataset, entry.scope.city, entry.scope.model,
                         entry.scope.metric, entry.scope.higher_is_better) == scope
                     and entry.stage == memory.stage
                     and entry.conditions.get("parent_augmentation") == memory.parent_augmentation]
        # Gated rules come first; without a gated catalog the online order is unchanged.
        return (distilled + sorted(matches, key=priority, reverse=True))[:4]


def cited_ids(value, injected):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if not isinstance(value, list):
        return []
    return [entry.experience_id for entry in injected if entry.experience_id in value]
