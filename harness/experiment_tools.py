from time import monotonic

from pydantic import create_model

from .conditional_policy import resolve
from .search_rules import valid_edit
from .search_space import cited_bundle, legal_config
from .backend import TrainingBackend, config_diff, read_model_config
from .env_runner import ExecutionError
from .profile import parameter_schema, parameter_groups
from .schemas import CheckedModel, EmptyArgs, ExperimentRecord, Stage, ToolResult
from .state import write_json
from .tool_base import Tool


def install_experiment_tools(registry, backend: TrainingBackend, model_profile):
    state = registry.state
    state.parameter_groups = parameter_groups(model_profile)
    state.po_profile = model_profile
    state.po_space = {
        name: {k: spec[k] for k in ("type", "default", "choices", "gt", "ge", "lt", "le") if k in spec}
        for name, spec in model_profile["parameters"].items() if spec.get("tunable", True)
    }
    policy = state.config.policy
    skip_da_repeats = policy.skip_repeated_da if policy else False
    allowed_da = tuple(policy.allowed_da_operators) if (policy and policy.allowed_da_operators) else None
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
            pool = getattr(state, "baseline_pool", None)
            if pool is not None and state.stage == Stage.BASELINE and not (action or parent):
                validation, test, trained_artifacts = pool.train(state, backend, exp_id, sessions)
            elif pool is not None and getattr(pool, "share_po", True) and state.stage == Stage.OPTIMIZE_PO and augmentation is None:
                validation, test, trained_artifacts = pool.train_po(state, backend, exp_id, sessions, overrides)
            else:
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
        decision = getattr(state, "po_decision", None) or resolve(policy, "initial", False, 0)
        limit, parent_mode = decision["limit"], decision["parent_mode"]
        if parent_mode == "best_overall":
            ranked = [record for record in state.ranked()
                      if record.stage in (Stage.BASELINE, Stage.OPTIMIZE_DA, Stage.OPTIMIZE_PO)]
        else:
            ranked = [record for record in state.ranked() if record.stage in (Stage.BASELINE, Stage.OPTIMIZE_DA)]
        parent = ranked[0]
        if "rule_parent_id" in decision:
            parent = next(r for r in ranked if r.exp_id == decision["rule_parent_id"])
        effective_overrides = {**(parent.overrides or {}), **values} if parent_mode == "best_overall" else dict(values)
        before = read_model_config(state.root, parent)
        if before is None:
            return ToolResult(ok=False, error_type="policy_configuration_missing",
                              summary="The parent model configuration is required for PO.")
        config = backend.model_configuration(effective_overrides)
        changes = config_diff(before, config)
        from .meta_policy import action_error
        violation = action_error(decision, changes)
        if violation:
            return ToolResult(ok=False, error_type="po_rule_violation", summary=violation)
        bundle = cited_bundle(decision.get("memory_bundles", {}), getattr(state, "po_citations", ()), changes)
        error = None
        if not changes:
            error = "po_no_change"
        elif bundle and legal_config(state.po_rule_state, config):
            state.trace("memory_bundle_used", experience_id=bundle, effective_changes=changes, limit=limit)
        elif "allowed" in decision and (not valid_edit(decision["allowed"], changes, decision.get("requirements"))
                                        or not legal_config(state.po_rule_state, config)):
            state.trace("rule_violation", rule_id=decision["rule_id"], effective_changes=changes)
            return ToolResult(ok=False, error_type="po_rule_violation",
                              summary=f"Rule {decision['rule_id']} requires step_size={decision.get('step_size', 'llm_decide')}. "
                                      f"Correct the edit using po_decision.allowed and joint requirements: {decision['allowed']}")
        elif limit is not None and len(changes) > limit:
            error = "po_change_limit"
        state.trace("po_proposal_check", parent_exp_id=parent.exp_id, effective_changes=changes,
                    limit=limit, error_type=error)
        if error:
            msg = ("Change at least one parameter from its parent value." if not changes else
                   f"Change at most {limit} parameters from the parent. Effective changes: {len(changes)}.")
            return ToolResult(ok=False, error_type=error, summary=msg)
        previous = next((record for record in state.records
                         if record.status == "success"
                         and record.artifacts.get("sessions") == parent.artifacts["sessions"]
                         and read_model_config(state.root, record) == config), None)
        if previous is not None:
            state.trace("po_duplicate_skipped", parent_exp_id=parent.exp_id, previous_exp_id=previous.exp_id)
            return ToolResult(ok=False, error_type="po_duplicate",
                              summary=f"Configuration already evaluated in {previous.exp_id}. Propose a different one.")
        if limit is not None:
            effective_overrides = dict(parent.overrides or {}) if parent_mode == "best_overall" else {}
            effective_overrides.update({change["parameter"]: change["after"] for change in changes})
        if getattr(state, "dry_run", False):
            # Policy comparison only needs the validated decision here. Scoring happens separately.
            return ToolResult(summary="Validated without training.", data={"overrides": effective_overrides})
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
                           EmptyArgs, lambda _: run_experiment(overrides=getattr(state, "fixed_probe", None))))
    if backend.augmentation is not None and (policy is None or policy.da_enabled):
        da_desc = f"Apply trajectory data augmentation ({backend.augmentation.name}) to training data, then train and evaluate."
        if allowed_da is not None:
            da_desc += f" Allowed operators: {', '.join(allowed_da)}."
        if skip_da_repeats:
            da_desc += " Choose an operator/parameter combination that has not already completed training."
        registry.register(Tool("try_augmentation", da_desc,
                               backend.augmentation.arguments, try_augmentation))
    description = "Train and evaluate with validated model parameter overrides."
    description += " Follow po_decision.limit (null means uncapped). Override the shown parent. Avoid repeats."
    if tool_hint:
        description += " " + tool_hint
    registry.register(Tool("try_parameters", description,
                           model_args, try_parameters))
    registry.register(Tool("finish_stage", "Stop this stage when there is enough evidence or no promising proposal.",
                           EmptyArgs, lambda _: ToolResult(summary="Optimization stage finished.", data={"finish": True})))
