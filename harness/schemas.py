from enum import Enum
from pathlib import Path
from typing import Annotated, Union, Any, Dict, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, model_serializer, model_validator


class CheckedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Stage(str, Enum):
    PLAN = "plan"
    SELECT_MODEL = "select_model"
    FORMAT = "format"
    PREPROCESS = "preprocess"
    BASELINE = "baseline"
    OPTIMIZE_DA = "optimize_da"
    OPTIMIZE_PO = "optimize_po"
    CRITIC = "critic"
    DONE = "done"
    FAILED = "failed"


class TaskSpec(CheckedModel):
    task: str
    dataset: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    city: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    model: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    mode: Literal["baseline", "da", "po", "joint"]
    metric_name: str
    higher_is_better: bool
    request: str = Field(default="", max_length=4000)


class FixedPartition(CheckedModel):
    user_ids: Tuple[int, ...] = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


LEGACY_DA_OPERATOR_NAMES = ("Ti-crop", "Ti-delete", "Ti-reorder", "Ti-replace", "Ti-insert")
PAPER_DA_OPERATOR_NAMES = (
    "Ti-crop", "Ti-insert_unvisited", "Ti-insert_memorybased", "Ti-insert_random",
    "Ti-replace_unvisited", "Ti-replace_memorybased", "Ti-replace_random",
    "Ti-mask", "Ti-reorder", "subset-split",
)
LegacyDAOperatorName = Literal[LEGACY_DA_OPERATOR_NAMES]
PolicyDAOperatorName = Literal[LEGACY_DA_OPERATOR_NAMES + PAPER_DA_OPERATOR_NAMES]


ChangeCount = Annotated[int, Field(strict=True, ge=1, le=5)]
Trigger = Literal["initial", "improving", "non_improving", "regressing", "stagnating", "repeat"]


class ChangeLimits(CheckedModel):
    default: Optional[ChangeCount] = None
    initial: Optional[ChangeCount] = None
    improving: Optional[ChangeCount] = None
    non_improving: Optional[ChangeCount] = None
    regressing: Optional[ChangeCount] = None
    tool_error: Optional[ChangeCount] = None
    final: Optional[ChangeCount] = None


ParameterCategory = Literal["optimization", "training", "regularization", "capacity", "architecture", "model_specific"]


class ParameterPriority(CheckedModel):
    default: Tuple[ParameterCategory, ...] = ()
    initial: Tuple[ParameterCategory, ...] = ()
    improving: Tuple[ParameterCategory, ...] = ()
    non_improving: Tuple[ParameterCategory, ...] = ()
    regressing: Tuple[ParameterCategory, ...] = ()
    tool_error: Tuple[ParameterCategory, ...] = ()
    final: Tuple[ParameterCategory, ...] = ()

    @model_validator(mode="after")
    def unique_categories(self):
        for field in type(self).model_fields:
            values = getattr(self, field)
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate parameter category in {field}.")
        return self


class SearchStrategy(CheckedModel):
    initial: Literal["llm_decide", "explore", "experience_guided", "conservative"] = "llm_decide"
    improving: Literal["llm_decide", "continue_direction", "local_refine", "explore"] = "llm_decide"
    non_improving: Literal["llm_decide", "adjust_direction", "switch_parameter", "local_refine"] = "llm_decide"
    regressing: Literal["llm_decide", "adjust_direction", "switch_parameter", "revert_best", "reduce_step", "explore"] = "llm_decide"
    tool_error: Literal["llm_decide", "conservative", "switch_parameter", "revert_best"] = "llm_decide"
    final: Literal["llm_decide", "exploit_best", "verify_best", "explore"] = "llm_decide"


class ParentOverrides(CheckedModel):
    improving: Optional[Literal["best_overall", "fixed_baseline"]] = None
    non_improving: Optional[Literal["best_overall", "fixed_baseline"]] = None
    regressing: Optional[Literal["best_overall", "fixed_baseline"]] = None
    tool_error: Optional[Literal["best_overall", "fixed_baseline"]] = None
    final: Optional[Literal["best_overall", "fixed_baseline"]] = None


class FailureRecovery(CheckedModel):
    trigger_after: Optional[Annotated[int, Field(strict=True, ge=1, le=3)]] = None
    action: Literal["llm_decide", "revert_best", "switch_parameter", "reduce_step"] = "llm_decide"


PARAMETER_SETS = ("last_parameters", "last_joint_parameters", "best_update_parameters",
                  "untested_joint_members", "untried_parameters", "available_parameters",
                  "increase_available", "decrease_available", "adjacent_available", "failed_parameters")
CATEGORY_SETS = ("last_categories", "best_update_categories", "untried_categories", "available_categories")


class RuleCondition(CheckedModel):
    field: Literal["turn", "remaining_budget", "gain_from_parent", "gain_from_best",
                   "best_gain_over_baseline", "stagnation_count", "same_category_streak",
                   "last_parameter_at_boundary", "untried_count", "last_category", "last_change_count",
                   "last_parameter", "last_direction", "same_parameter_streak", "same_direction_streak",
                   "same_parameter_loss_streak", "last_edit_type", "gain_from_executed_parent",
                   "best_update_change_count", "last_parameters", "last_joint_parameters",
                   "best_update_parameters", "untested_joint_members", "untried_parameters",
                   "available_parameters", "increase_available", "decrease_available", "adjacent_available",
                   "failed_parameters", "last_categories", "best_update_categories", "untried_categories",
                   "available_categories", "capacity_level", "capacity_width", "training_progress",
                   "training_steps", "training_steps_budgeted", "best_epoch", "best_optimizer_step"]
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "contains", "not_contains", "contains_all", "intersects"]
    value: Union[StrictBool, StrictInt, StrictFloat, str, Tuple[str, ...]]

    @model_validator(mode="after")
    def check_type(self):
        if self.field in PARAMETER_SETS + CATEGORY_SETS:
            if self.operator in ("contains", "not_contains"):
                if not isinstance(self.value, str) or not self.value:
                    raise ValueError("Membership requires one name.")
            elif self.operator not in ("contains_all", "intersects") or not isinstance(self.value, tuple) or not self.value:
                raise ValueError("Set tests require contains_all/intersects and a nonempty array.")
        elif self.field in ("last_category", "last_parameter_at_boundary", "last_parameter",
                            "last_direction", "last_edit_type", "capacity_level", "training_progress"):
            if self.field == "capacity_level" and self.value not in ("small", "medium", "large"):
                raise ValueError("Unknown capacity level.")
            if self.field == "training_progress" and self.value not in (
                    "unknown", "improving", "plateau", "regressing", "early_stopped"):
                raise ValueError("Unknown training progress.")
            expected = bool if self.field == "last_parameter_at_boundary" else str
            if type(self.value) is not expected or self.operator not in ("==", "!="):
                raise ValueError("Category and boundary conditions require equality with a matching type.")
            if self.field == "last_direction" and self.value not in ("increase", "decrease"):
                raise ValueError("Direction must be increase or decrease.")
            if self.field == "last_edit_type" and self.value not in ("single", "joint", "none"):
                raise ValueError("Edit type must be single, joint or none.")
        elif type(self.value) not in (float, int) or self.operator not in ("==", "!=", ">", ">=", "<", "<="):
            raise ValueError("Numeric condition requires a number.")
        if self.field in CATEGORY_SETS + ("last_category",):
            from typing import get_args
            names = self.value if isinstance(self.value, tuple) else (self.value,)
            if not set(names) <= set(get_args(ParameterCategory)):
                raise ValueError("Unknown parameter category.")
        return self


class RuleAction(CheckedModel):
    parent: Literal["fixed_baseline", "best_config", "previous_config"] = "best_config"
    parameter_selection: Literal["any", "untried_parameters", "last_changed", "exclude_last_changed",
                                 "untried_categories", "successful_parameters", "available_parameters",
                                 "failed_parameters", "exclude_last_category", "last_joint_members",
                                 "best_update_members", "untested_joint_members", "exclude_repeated_failures"] = "any"
    category: Optional[ParameterCategory] = None
    direction: Literal["llm_decide", "increase", "decrease", "continue", "reverse"] = "llm_decide"
    step_size: Literal["llm_decide", "adjacent", "medium", "large"] = "llm_decide"
    max_changes: Optional[ChangeCount] = None
    min_changes: ChangeCount = 1
    required_parameters: Tuple[str, ...] = ()
    excluded_parameters: Tuple[str, ...] = ()
    required_categories: Tuple[ParameterCategory, ...] = ()
    excluded_categories: Tuple[ParameterCategory, ...] = ()
    loss_threshold: Optional[Annotated[int, Field(strict=True, ge=1)]] = None

    @model_validator(mode="after")
    def check_action(self):
        if self.step_size in ("medium", "large") and self.direction == "llm_decide":
            raise ValueError("Relative steps need an explicit direction.")
        if (self.parameter_selection == "exclude_repeated_failures") != (self.loss_threshold is not None):
            raise ValueError("Set loss_threshold only and always for exclude_repeated_failures.")
        for required, excluded in ((self.required_parameters, self.excluded_parameters),
                                   (self.required_categories, self.excluded_categories)):
            if len(set(required + excluded)) != len(required + excluded):
                raise ValueError("Required and excluded names must be unique and disjoint.")
            if self.max_changes and len(required) > self.max_changes:
                raise ValueError("Required names exceed max_changes.")
        if self.max_changes and self.min_changes > self.max_changes:
            raise ValueError("min_changes exceeds max_changes.")
        if self.category and (self.category in self.excluded_categories or set(self.required_categories) - {self.category}):
            raise ValueError("Conflicting category requirements.")
        return self


RuleTests = Annotated[Tuple[RuleCondition, ...], Field(min_length=1, max_length=8)]


class SearchRule(CheckedModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")
    priority: int = Field(strict=True, ge=0, le=100)
    condition: Dict[Literal["all", "any"], RuleTests] = Field(min_length=1, max_length=1)
    action: RuleAction
    fallback: Tuple[RuleAction, ...] = Field(default=(), max_length=2)


class MetaPolicy(CheckedModel):
    """First applicable rule wins. Exploration is always available as fallback."""
    order: Tuple[Literal["conflict", "stalled", "reliable", "uncertain"], ...] = (
        "conflict", "reliable", "uncertain", "stalled")
    stall_after: StrictInt = Field(default=2, ge=1, le=4)
    max_verify_steps: StrictInt = Field(default=1, ge=0, le=3)
    similar_A_action: Literal["exploit", "verify"] = "exploit"
    similar_B_action: Literal["verify", "explore"] = "verify"
    opening: Literal["adaptive", "explore", "verify"] = "adaptive"
    finish: Literal["refine", "adaptive", "explore"] = "refine"
    parent: Literal["best", "baseline"] = "best"

    @model_validator(mode="after")
    def complete_order(self):
        if len(self.order) != 4 or len(set(self.order)) != 4:
            raise ValueError("Specify each search condition exactly once.")
        return self


class MetaPolicy295(MetaPolicy):
    parameter_priority: Literal["adaptive", "capacity", "optimization", "regularization", "training", "architecture"] = "adaptive"
    continuation: Literal["adaptive", "deepen", "diversify"] = "adaptive"
    low_gain_action: Literal["allow", "downrank", "avoid"] = "downrank"
    exploration_quota: StrictInt = Field(default=0, ge=0, le=2)


class OptimizerPolicy(CheckedModel):
    meta_policy: Optional[Union[MetaPolicy, MetaPolicy295]] = None
    policy_version: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    parent_policy_version: Optional[str] = None
    patch_id: Optional[str] = None
    # PO guardrails
    rules: Tuple[SearchRule, ...] = Field(default=(), max_length=8)
    max_effective_changes: Optional[Union[ChangeCount, ChangeLimits]] = None
    parameter_priority: ParameterPriority = Field(default_factory=ParameterPriority)
    parent_overrides: ParentOverrides = Field(default_factory=ParentOverrides)
    search_strategy: SearchStrategy = Field(default_factory=SearchStrategy)
    failure_recovery: FailureRecovery = Field(default_factory=FailureRecovery)
    # Legacy snapshot metadata only. Runtime retrieval is shared by all policies.
    retrieval_triggers: Tuple[Trigger, ...] = ("initial", "regressing", "repeat", "stagnating")
    experience_selection_mode: Literal["legacy", "similarity_first", "reliability_first"] = "legacy"

    @model_validator(mode="after")
    def check_conditional_policy(self):
        for key in ("id", "priority"):
            if len({getattr(rule, key) for rule in self.rules}) != len(self.rules):
                raise ValueError(f"Duplicate rule {key}.")
        if len(set(self.retrieval_triggers)) != len(self.retrieval_triggers):
            raise ValueError("Repeated retrieval trigger.")
        self.retrieval_triggers = tuple(sorted(self.retrieval_triggers))
        recovery = self.failure_recovery
        if (recovery.trigger_after is None) != (recovery.action == "llm_decide"):
            raise ValueError("Set recovery threshold and action together, or use null and llm_decide.")
        return self

    # Keep legacy snapshots readable, but enforce all PO invariants on load.
    skip_repeated_po: Literal[True] = Field(default=True, frozen=True)
    avoid_noop_po: Literal[True] = Field(default=True, frozen=True)

    @model_validator(mode="before")
    @classmethod
    def upgrade_po_guards(cls, data):
        if isinstance(data, dict):
            data = dict(data)
            # Read older V29 snapshots. New proposals use MetaPolicy directly and reject retired fields.
            meta = data.get("meta_policy")
            if isinstance(meta, dict) and "min_confidence" in meta:
                data["meta_policy"] = {k: v for k, v in meta.items() if k != "min_confidence"}
            data.pop("experience_top_k", None)  # Discard obsolete limits from historical snapshots.
            for field in ("skip_repeated_po", "avoid_noop_po", "include_parent_config"):
                if data.get(field) is False:
                    data[field] = True
        return data

    # DA guardrails & guidance
    da_enabled: bool = Field(default=True, strict=True)
    da_guidance: str = Field(default="", max_length=600)
    allowed_da_operators: Optional[Tuple[PolicyDAOperatorName, ...]] = None
    skip_repeated_da: bool = False
    # Prompt & context assembly
    system_guidance: str = Field(default="", max_length=1200)
    tool_description_hint: str = Field(default="", max_length=400)
    include_parent_config: Literal[True] = Field(default=True, frozen=True)
    include_previous_overrides: bool = False
    # Read old policy snapshots without exposing a window in new policies.
    recent_trials_window: Optional[int] = Field(default=None, ge=1, le=10)
    # Orchestration & experience memory
    po_parent_mode: Literal["fixed_baseline", "best_overall"] = "best_overall"

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if data.get("recent_trials_window") is None:
            data.pop("recent_trials_window", None)
        return data

    @model_validator(mode="after")
    def check_da_operator_set(self):
        names = set(self.allowed_da_operators or ())
        if names - set(LEGACY_DA_OPERATOR_NAMES) and names - set(PAPER_DA_OPERATOR_NAMES):
            raise ValueError("Choose operators from either the five-operator or the paper ten-operator set.")
        return self


class RunConfig(CheckedModel):
    python: Path
    formatted_input: Path
    runs_dir: Path
    epochs: int = Field(default=1, ge=1)
    calibration: bool = False
    early_stopping_patience: Optional[int] = Field(default=None, ge=1)
    fixed_optimizer_updates: Optional[int] = Field(default=None, strict=True, ge=1)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    gpu_id: Optional[int] = Field(default=None, ge=0)
    timeout_seconds: Optional[int] = Field(default=1800, ge=1)
    total_seconds: Optional[int] = Field(default=7200, ge=1)
    stage_turns: int = Field(default=1, ge=1, le=20)
    sample_sequences: Optional[int] = Field(default=None, ge=1)
    sample_users: Optional[int] = Field(default=None, ge=1)
    fixed_partition: Optional[FixedPartition] = None
    sequence_outer_validation: bool = False
    threads: int = Field(default=4, ge=1)
    experience_runs: Tuple[Path, ...] = ()
    experience_retrieval: bool = True
    trajectory_policy: bool = False
    protocol_sha256: Optional[str] = None
    distilled_experiences: Optional[Path] = None
    target_validation: Optional[float] = None
    diagnosis_report: Optional[Path] = None
    policy: Optional[OptimizerPolicy] = None
    save_weights: bool = False
    evaluation_id: Optional[str] = None
    evaluation_purpose: Optional[Literal["diagnosis", "policy_selection", "post_release", "final_test"]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        for field in ("early_stopping_patience", "fixed_optimizer_updates"):
            if data.get(field) is None:
                data.pop(field, None)
        for field in ("calibration", "sequence_outer_validation"):
            if not data.get(field):
                data.pop(field, None)
        return data


class CropArgs(CheckedModel):
    length: int = Field(default=3, strict=True, ge=3, le=100)
    time_sort: Literal["minimum", "maximum"] = "minimum"


class AugmentationArgs(CheckedModel):
    operator: LegacyDAOperatorName = "Ti-crop"
    length: int = Field(default=3, strict=True, ge=3, le=100)
    ratio: float = Field(default=0.2, ge=0.05, le=0.5)
    time_sort: Literal["minimum", "maximum"] = "minimum"


class PaperAugmentationArgs(AugmentationArgs):
    operator: Literal[PAPER_DA_OPERATOR_NAMES] = Field(
        default="Ti-crop",
        description="Unvisited excludes the user's training POIs. Memorybased uses training-session co-occurrence. "
                    "Ti-mask hides input locations. subset-split adds train-only subsequences.",
    )

    # A subset split can produce multiple views of one training session.
    subset_split_n_times: Optional[int] = Field(default=None, strict=True, ge=1, le=5)

    @model_validator(mode="after")
    def check_subset_count(self):
        if self.operator == "subset-split":
            if self.subset_split_n_times is None:
                self.subset_split_n_times = 2
        elif self.subset_split_n_times is not None:
            raise ValueError("subset_split_n_times is only used by subset-split.")
        return self


def augmentation_args(policy):
    names = da_operator_names(policy)
    return AugmentationArgs if set(names) - set(PAPER_DA_OPERATOR_NAMES) else PaperAugmentationArgs


def effective_mode(mode, policy):
    if policy and not policy.da_enabled:
        if mode == "da":
            raise ValueError("DA-only mode conflicts with da_enabled=false.")
        if mode == "joint":
            return "po"
    return mode


def da_operator_names(policy=None):
    if policy and not policy.da_enabled:
        return ()
    return (policy.allowed_da_operators if policy else None) or PAPER_DA_OPERATOR_NAMES


class EmptyArgs(CheckedModel):
    pass


class ToolResult(CheckedModel):
    ok: bool = True
    summary: str
    data: Dict[str, Any] = Field(default_factory=dict)
    artifacts: Dict[str, str] = Field(default_factory=dict)
    error_type: Optional[str] = None


class ExperimentRecord(CheckedModel):
    exp_id: str
    run_id: Optional[str] = None
    snapshot_id: Optional[str] = None
    evaluation_id: Optional[str] = None
    policy_version: Optional[str] = None
    patch_id: Optional[str] = None
    parent_policy_version: Optional[str] = None
    step_id: Optional[str] = None
    parent_exp_id: Optional[str] = None
    stage: Stage
    status: Literal["success", "invalid_params", "train_failed", "timeout"]
    augmentation: Optional[Dict[str, Any]] = None
    overrides: Dict[str, Any] = Field(default_factory=dict)
    validation: Dict[str, float] = Field(default_factory=dict)
    test: Dict[str, float] = Field(default_factory=dict)
    artifacts: Dict[str, str] = Field(default_factory=dict)
    error: Optional[str] = None
    duration_seconds: float
