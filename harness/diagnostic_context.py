from typing import List, Literal, Optional

from .schemas import CheckedModel, Stage


class DiagnosticScope(CheckedModel):
    task: str
    dataset: str
    city: str
    model: str
    metric: str
    higher_is_better: bool


class EvidenceRef(CheckedModel):
    run_id: str
    step_id: str
    exp_id: Optional[str]
    parent_exp_id: Optional[str]


class DiagnosticHint(CheckedModel):
    diagnostic_id: str
    scope: DiagnosticScope
    stage: Stage
    llm_model: Optional[str]
    module: str
    observation: str
    hypothesis: str
    suggestion: str
    observation_count: int
    supporting_partitions: int
    supporting_seeds: int = 0
    counterexample_count: int
    evidence: List[EvidenceRef]


class DiagnosticReport(CheckedModel):
    schema_version: Literal[1]
    findings: List[DiagnosticHint]

    def for_stage(self, task, stage, llm_model):
        scope = DiagnosticScope(task=task.task, dataset=task.dataset, city=task.city,
                                model=task.model, metric=task.metric_name,
                                higher_is_better=task.higher_is_better)
        return [finding.model_dump(mode="json") for finding in self.findings
                if finding.scope == scope and finding.stage == stage
                and (finding.llm_model is None or finding.llm_model == llm_model)][:2]
