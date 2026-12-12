from time import monotonic

from pydantic import create_model

from .backend import TrainingBackend, config_diff, read_model_config
from .env_runner import ExecutionError
from .profile import parameter_schema
from .schemas import CheckedModel, EmptyArgs, ExperimentRecord, Stage, ToolResult
from .state import write_json
from .tool_base import Tool


def install_experiment_tools(registry, backend: TrainingBackend, model_profile):
    state = registry.state
    policy = state.config.policy
    limit = policy.max_effective_changes if policy else None
    skip_repeats = policy.skip_repeated_po if policy else False
    skip_da_repeats = policy.skip_repeated_da if policy else False
    allowed_da = tuple(policy.allowed_da_operators) if (policy and policy.allowed_da_operators) else None
    parent_mode = policy.po_parent_mode if policy else "fixed_baseline"
    tool_hint = policy.tool_description_hint.strip() if (policy and policy.tool_description_hint) else ""
    model_args = create_model(
        "ParameterProposal", __base__=CheckedModel,
        overrides=(parameter_schema(model_profile), ...),
    )

    def augmentation_spec(action):
        payload = action.model_dump(mode="json", exclude_none=True)
        operator = payload.get("operator") or backend.augmentation.name
        return {"operator": operator, **payload}

    def run_experiment(action=None, overrides=None, parent=None):
        exp_id = f"exp-{len(state.records) + 1:03d}"
        start = monotonic()
        overrides = overrides or {}
        sessions = state.root / parent.artifacts["sessions"] if parent else backend.baseline
        artifacts = {}
        augmentation = parent.augmentation if parent else None
        validation, test = {}, {}
        status, error, error_type = "success", None, None
        try:
            if action:
                augmentation = augmentation_spec(action)
                operator = augmentation["operator"]
                destination = state.root / "artifacts/augmentations" / exp_id / sessions.name
                config_path = destination.parent / "operator.json"
                write_json(config_path, augmentation)
                artifacts["augmentation_config"] = state.relative(config_path)
                state.trace("augmentation_start", exp_id=exp_id, operator=operator)
                outcome = backend.augment(sessions, destination, action)
                state.trace("augmentation_end", exp_id=exp_id, **outcome.data)
                sessions = destination
            state.trace("training_start", exp_id=exp_id)
            validation, test, trained_artifacts = backend.train(exp_id, sessions, overrides)
            artifacts.update(trained_artifacts)
        except (OSError, ValueError, RuntimeError) as exc:
            validation, test = {}, {}
            error = str(exc)[:1800]
            error_type = getattr(exc, "kind", "validation_error" if isinstance(exc, ValueError) else "runtime_error")
            status = {"validation_error": "invalid_params", "timeout": "timeout"}.get(error_type, "train_failed")
            artifacts.update(getattr(exc, "artifacts", {}))
            if action and "augmentation_config" in artifacts and sessions == backend.baseline:
                state.trace("augmentation_error", exp_id=exp_id, error_type=error_type)
            log = state.root / "logs" / (exp_id + ".log")
            if log.is_file():
                artifacts["log"] = state.relative(log)
        artifacts["sessions"] = state.relative(sessions)
        record = ExperimentRecord(
            exp_id=exp_id, step_id=state.step_id, parent_exp_id=parent.exp_id if parent else None,
            stage=state.stage, status=status, augmentation=augmentation,
            overrides=overrides, validation=validation, test=test, artifacts=artifacts, error=error,
            duration_seconds=round(monotonic() - start, 3),
        )
        state.record(record)
        state.trace("experiment_end", exp_id=exp_id, status=status, validation=validation)
        return ToolResult(
            ok=status == "success", summary=error or f"{exp_id} completed training and evaluation.",
            data={"exp_id": exp_id, "validation": validation}, artifacts=artifacts, error_type=error_type,
        )

    def try_parameters(proposal):
        values = proposal.overrides.model_dump(exclude_unset=True)
        if not values or any(value is None for value in values.values()):
            raise ValueError("Provide at least one non-null model parameter override.")
        if parent_mode == "best_overall":
            ranked = [record for record in state.ranked()
                      if record.stage in (Stage.BASELINE, Stage.OPTIMIZE_DA, Stage.OPTIMIZE_PO)]
        else:
            ranked = [record for record in state.ranked() if record.stage in (Stage.BASELINE, Stage.OPTIMIZE_DA)]
        parent = ranked[0]
        effective_overrides = {**(parent.overrides or {}), **values} if parent_mode == "best_overall" else dict(values)
        if limit is not None:
            before = read_model_config(state.root, parent)
            if before is None:
                return ToolResult(ok=False, error_type="policy_configuration_missing",
                                  summary="The parent model configuration is required by the PO policy.")
            changes = config_diff(before, backend.model_configuration(effective_overrides))
            error = ("po_no_change" if not changes else "po_change_limit" if len(changes) > limit else None)
            state.trace("po_proposal_check", parent_exp_id=parent.exp_id, effective_changes=changes,
                        limit=limit, error_type=error)
            if error:
                if limit == 1:
                    msg = f"Change one parameter from its parent value. Effective changes: {len(changes)}."
                else:
                    msg = f"Change between 1 and {limit} parameters from the parent value. Effective changes: {len(changes)}."
                return ToolResult(ok=False, error_type=error, summary=msg)
            if parent_mode == "best_overall":
                effective_overrides = {**(parent.overrides or {}), **{change["parameter"]: change["after"] for change in changes}}
            else:
                effective_overrides = {change["parameter"]: change["after"] for change in changes}
        if skip_repeats:
            config = backend.model_configuration(effective_overrides)
            if parent_mode == "best_overall":
                parent_sessions = parent.artifacts.get("sessions")
                previous = next((record for record in state.records
                                 if record.stage in (Stage.BASELINE, Stage.OPTIMIZE_PO)
                                 and record.status == "success"
                                 and record.artifacts.get("sessions") == parent_sessions
                                 and read_model_config(state.root, record) == config), None)
            else:
                previous = next((record for record in state.records
                                 if record.stage == Stage.OPTIMIZE_PO and record.parent_exp_id == parent.exp_id
                                 and record.status == "success" and read_model_config(state.root, record) == config), None)
            if previous is not None:
                state.trace("po_duplicate_skipped", parent_exp_id=parent.exp_id, previous_exp_id=previous.exp_id)
                return ToolResult(ok=False, error_type="po_duplicate",
                                  summary=f"Configuration already evaluated in {previous.exp_id}. Propose a different one.")
        return run_experiment(overrides=effective_overrides, parent=parent)

    def try_augmentation(action):
        spec = augmentation_spec(action)
        operator = spec["operator"]
        if allowed_da is not None and operator not in allowed_da:
            state.trace("da_proposal_check", operator=operator, allowed=list(allowed_da),
                        error_type="da_operator_disallowed")
            return ToolResult(ok=False, error_type="da_operator_disallowed",
                              summary=f"Operator '{operator}' is not allowed by the active policy. Choose from: {list(allowed_da)}.")
        if skip_da_repeats:
            previous = next((record for record in state.records
                             if record.stage == Stage.OPTIMIZE_DA and record.status == "success"
                             and record.augmentation == spec), None)
            if previous is not None:
                state.trace("da_duplicate_skipped", operator=operator, previous_exp_id=previous.exp_id)
                return ToolResult(ok=False, error_type="da_duplicate",
                                  summary=f"Augmentation already evaluated in {previous.exp_id}. Propose a different operator or parameters.")
        return run_experiment(action=action)

    registry.register(Tool("train_baseline", "Train and evaluate the default model on original trajectories.",
                           EmptyArgs, lambda _: run_experiment()))
    if backend.augmentation is not None and (policy is None or policy.da_enabled):
        da_desc = f"Apply trajectory data augmentation ({backend.augmentation.name}) to training data, then train and evaluate."
        if allowed_da is not None:
            da_desc += f" Allowed operators: {', '.join(allowed_da)}."
        if skip_da_repeats:
            da_desc += " Choose an operator/parameter combination that has not already completed training."
        registry.register(Tool("try_augmentation", da_desc,
                               backend.augmentation.arguments, try_augmentation))
    description = "Train and evaluate with validated model parameter overrides."
    if limit == 1:
        description += " Submit one effective change from the parent configuration per training attempt."
    elif limit is not None:
        description += f" Submit between 1 and {limit} effective changes from the parent configuration per training attempt."
    if skip_repeats:
        description += " Choose a configuration that has not already completed training against this parent."
    if parent_mode == "best_overall":
        description += " Overrides are applied on top of the current best configuration so improvements accumulate."
    if tool_hint:
        description += " " + tool_hint
    registry.register(Tool("try_parameters", description,
                           model_args, try_parameters))
    registry.register(Tool("finish_stage", "Stop this stage when there is enough evidence or no promising proposal.",
                           EmptyArgs, lambda _: ToolResult(summary="Optimization stage finished.", data={"finish": True})))
