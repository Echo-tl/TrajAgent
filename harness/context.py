import json
from math import isfinite

from .conditional_policy import resolve, signals, GUIDANCE
from .backend import config_diff, read_model_config
from .schemas import Stage


PO_CONSTRAINTS = {
    "TrajCL": "embedding_dim must be divisible by trans_attention_head.",
    "TrajBERT": "hidden_size must be divisible by num_attention_heads.",
    "TrajGPT": "num_heads must divide 2, 3 and 4 times d_embed.",
    "GETNext": "The sum of poi-, user-, time- and cat-embed-dim must be even.",
    "MHSA": "base_emb_size must be divisible by nhead.",
    "STHR": "st_total_key_depth, st_total_value_depth and global_num_hidden must be even.",
    "MM-STGED": "hidden_dim must be divisible by num_heads.",
    "MobilityGPT": "n_embd must be divisible by n_head.",
    "MMTEC": "d_model must be divisible by num_heads.",
}


def training_summary(root, record, metric):
    """Whitelist counts, training diagnostics and inner validation only."""
    relative = record.artifacts.get("split_info")
    if not relative:
        return {}
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        return {}
    info = json.loads(path.read_text(encoding="utf8"))
    fields = ("train", "validation", "gallery", "num_cells", "num_users", "num_pois",
              "num_edges", "steps_per_epoch", "epochs_run", "best_epoch", "early_stopped",
              "optimizer_steps", "optimizer_steps_budgeted", "best_optimizer_step", "fixed_optimizer_updates")
    summary = {k: info[k] for k in fields if isinstance(info.get(k), (int, float))}
    lr = info.get("lr_usage")
    if (isinstance(lr, dict) and lr.get("schedule") in ("constant", "step", "cosine", "plateau")
            and type(lr.get("updates")) is int and type(lr.get("changes")) is int
            and 0 <= lr["changes"] < lr["updates"]
            and all(isinstance(lr.get(k), list) and lr[k] and all(
                type(v) in (int, float) and isfinite(v) and v >= 0 for v in lr[k])
                for k in ("first_rates", "last_rates"))):
        usage = {k: lr[k] for k in ("schedule", "updates", "changes", "first_rates", "last_rates")}
        history = lr.get("history")
        if (isinstance(history, list) and history and all(
                isinstance(item, dict) and type(item.get("update")) is int and item["update"] >= 1
                and isinstance(item.get("rates"), list) and item["rates"]
                and all(type(v) in (int, float) and isfinite(v) and v >= 0 for v in item["rates"])
                for item in history)):
            from hashlib import sha256
            usage["history_sha256"] = sha256(
                json.dumps(history, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
        summary["lr_usage"] = usage
    history = info.get("history")
    if isinstance(history, list):
        summary["last_validation_scores"] = [row[metric] for row in history[-3:]
                                             if isinstance(row, dict) and isinstance(row.get(metric), (int, float))]
        # Validation can occur multiple times per epoch under a fixed update budget.
        steps = info.get("validation_steps")
        losses = info.get("train_losses")
        train = info.get("best_train_metrics")
        best = info.get("best_optimizer_step")
        if (isinstance(steps, list) and isinstance(losses, list) and isinstance(train, dict)
                and len(steps) == len(losses) == len(history) and best is not None and best in steps
                and all(isinstance(x, (int, float)) and isfinite(x) for x in losses)
                and all(isinstance(row, dict) and isinstance(row.get(metric), (int, float)) for row in history)
                and isinstance(train.get(metric), (int, float)) and isfinite(train[metric])):
            i = steps.index(best)
            summary["last_train_losses"] = losses[-3:]
            summary["best_checkpoint"] = dict(train_score=train[metric], validation_score=history[i][metric],
                                              interval_train_loss=losses[i])
    return summary


def training_state(root, record, metric, higher_is_better):
    """Summarize the selected checkpoint using only its inner validation prefix."""
    if not record:
        return {}
    config = read_model_config(root, record) or {}
    info = training_summary(root, record, metric)
    scores = info.get("last_validation_scores", [])
    progress = "unknown"
    if info.get("early_stopped"):
        progress = "early_stopped"
    elif len(scores) >= 2:
        change = (scores[-1] - scores[-2]) * (1 if higher_is_better else -1)
        progress = "improving" if change > 0 else "regressing" if change < 0 else "plateau"
    # MHSA width relative to its 32-dimensional default. Keep raw width for finer rules.
    width = config.get("base_emb_size")
    level = None if width is None else ("small" if width <= 32 else "medium" if width <= 64 else "large")
    return dict(**({"lr_usage": info["lr_usage"]} if "lr_usage" in info else {}),
                capacity_level=level, capacity_width=width, training_progress=progress,
                training_steps=info.get("optimizer_steps"), training_steps_budgeted=info.get("optimizer_steps_budgeted"),
                best_epoch=info.get("best_epoch"), best_optimizer_step=info.get("best_optimizer_step"),
                early_stopped=info.get("early_stopped"))


def search_evidence(state, working, parent):
    """Reconstruct effective changes using only the current prefix and inner validation."""
    metric = state.task.metric_name
    sign = 1 if state.task.higher_is_better else -1
    space = getattr(state, "po_space", {})
    configs, scores, trials, touched = {}, {}, [], set()
    best = None
    training = {}
    for record in state.records:
        if record.status != "success":
            continue
        score = record.validation.get(metric)
        if score is None:
            continue
        eid, pid = record.exp_id, record.parent_exp_id
        configs[eid] = read_model_config(state.root, record)
        scores[eid] = score
        summary = training_summary(state.root, record, metric)
        if summary:
            training[eid] = summary
        if record.stage == Stage.OPTIMIZE_PO:
            diff = config_diff(configs.get(pid), configs[eid])
            changes = None if diff is None else {
                c["parameter"]: [c["before"], c["after"]] for c in diff if c["parameter"] in space}
            touched.update(changes or {})
            trials.append(dict(id=eid, parent=pid, changes=changes, validation=score,
                               gain_vs_parent=sign * (score - scores[pid]) if pid in scores else None,
                               gain_vs_previous_best=sign * (score - best) if best is not None else None))
        if best is None or sign * (score - best) > 0:
            best = score
    return dict(metric=metric, objective="maximize" if sign > 0 else "minimize",
                turns_including_current=working.turns_remaining, turns_after_current=max(0, working.turns_remaining - 1),
                epoch_cap=state.config.epochs, patience=getattr(state.config, "early_stopping_patience", None),
                parent_validation=scores.get(parent.exp_id) if parent else None,
                best_validation=best, training_by_id=training, trials=trials, untried_parameters=sorted(set(space) - touched),
                tunable_parameters=space, constraint=PO_CONSTRAINTS.get(state.task.model))


def build_context(state, stage_instruction, observations, working=None, retrieval=None, diagnostics=None):
    """Expose the current trajectory prefix, including unsuccessful decisions."""
    metric = state.task.metric_name

    def memory(record):
        return {
            "id": record.exp_id, "stage": record.stage.value, "status": record.status,
            "parent": record.parent_exp_id,
            "validation_score": record.validation.get(metric),
            "augmentation": record.augmentation,
            "overrides": record.overrides, "error": record.error[:350] if record.error else None,
        }

    policy = state.config.policy
    system = (
        "You optimize TrajAgent experiments through registered tools. "
        "Use validation scores to decide. Call one available tool per turn. "
        "When available, use train-only data_summary (user/session balance, POI sparsity, gaps, distances, "
        "road-link coverage and travel-time distribution as applicable) "
        "to guide conservative experiments. Verify hypotheses with validation. Follow the scheduled stage. "
        + stage_instruction
    )
    if "ao_loss" in (getattr(state, "po_space", None) or {}):
        from .training_actions import idea
        system += " Optional training hypothesis, not evidence: " + idea(state.task.model, state.po_space)
    if "da_operator" in (getattr(state, "po_space", None) or {}):
        system += " In PO use da_operator to jointly edit CACSR training augmentation and parameters."
    if policy and policy.system_guidance.strip():
        system += " " + policy.system_guidance.strip()
    payload = {
        "task": state.task.model_dump(mode="json"),
        "data_summary": state.data.get("preprocess", {}).get("training_profile"),
        "da_enabled": ("da_operator" in (getattr(state, "po_space", None) or {}) or
                       state.task.mode in ("da", "joint") and (policy is None or policy.da_enabled)),
        "baseline": next((memory(r) for r in state.records if r.stage.value == "baseline"), None),
        "best": [memory(r) for r in state.ranked()[:3]],
        "recent": [memory(r) for r in state.records],
        "observations": observations,
    }
    if working is not None:
        snapshot = working.model_dump(mode="json")
        # Keep per-run identifiers and live timing in the trace. They must not perturb paired prompts.
        snapshot.pop("run_id")
        snapshot.pop("snapshot_id")
        snapshot.pop("seconds_remaining")
        snapshot["attempt_count"] = len(snapshot["attempts"])
        for attempt in snapshot["attempts"]:
            attempt.pop("run_id")
        payload["working_memory"] = snapshot
        payload["retrieved_experience"] = retrieval
        if retrieval and "unverified_transfer" in retrieval:
            system += (" All transferred rules and edits are unverified source-domain hypotheses. "
                       "Do not treat their grades as target evidence or enforce their pruning advice.")
        if retrieval and retrieval.get("cognition"):
            system += (" Cognition is conditional, fallible advice. Check its scope against the current parent. "
                       "Local observations override conflicting transfers. Reconsider avoid rules after state changes.")
        if retrieval and retrieval.get("require_reflection"):
            system += (" For try_parameters include reflection alongside reason and overrides. Give a short factual "
                       "observation comparing previous predicted and actual parent-relative gain when available. "
                       "Use unknown for insufficient evidence. A train/validation gap alone is inconclusive. "
                       "List only locally saturated parameter names in pruned_axes and cited cognition IDs in rule_ids "
                       "(empty arrays allowed). State a testable next_hypothesis and numeric expected_gain "
                       "relative to the shown parent, positive means improvement for either metric direction.")
        if retrieval and any(item.get("source") == "distilled" for item in retrieval["items"]):
            system += (
                " Decide independently whether to use each historical example. Treat it as evidence only. Prefer grade A over B at equal relevance. Positive mean_all_gain (legacy mean_support_gain) means "
                "improvement over the historical parent, even for lower-is-better metrics. Negative examples "
                "warn against repeating the action. Each action edits the configuration of "
                "actions_edit_exp_id when present, otherwise the current parent. Restate that configuration's "
                "own overrides when the current parent differs. Avoid repeats, and prioritize current validation and policy. Cite only IDs actually used."
            )
        if policy and state.stage == Stage.OPTIMIZE_DA:
            if policy.da_guidance.strip():
                system += " " + policy.da_guidance.strip()
            if policy.allowed_da_operators:
                payload["allowed_da_operators"] = list(policy.allowed_da_operators)
            if policy.skip_repeated_da or policy.include_previous_overrides:
                payload["da_previous_actions"] = [
                    trial.arguments for trial in working.attempts if trial.stage == Stage.OPTIMIZE_DA
                ]
        if state.stage == Stage.OPTIMIZE_PO:
            decision = getattr(state, "po_decision", None) or resolve(policy, **signals(working))
            best = decision["parent_mode"] == "best_overall"
            parent_id = decision.get("rule_parent_id") or (working.best_exp_id if best else working.parent_exp_id)
            parent = next((r for r in state.records if r.exp_id == parent_id), None)
            payload["po_parent_exp_id"] = parent_id
            payload["po_parent_configuration"] = read_model_config(state.root, parent)
            payload["po_decision"] = {**signals(working), **decision}
            # Keep routing provenance in the trace only, outside the paired request.
            payload["po_decision"].pop("mode_reason", None)
            system += " Follow po_decision and the effective change limit relative to po_parent_configuration. "
            system += (" Memory action_specificity describes the edit only. Check retrieval_match.state_match"
                       " and parent_diff against po_parent_configuration. For reference_only evidence,"
                       " historical gains are not verified on the current state.")
            if decision.get("search_mode"):
                system += (" Use po_decision.search_mode as a soft search preference. Exploit: use the target"
                           " or refine the best known edit. Verify: test target_memory_id in isolation on the"
                           " stated parent, controlling unrelated changes. Explore: prefer novel untried edits."
                           " Cite used memories in experience_ids. Explain deviations. Respect legality and budget.")
            if policy and hasattr(policy.meta_policy, "continuation"):
                system += (" Follow require_any (change at least one), avoid_parameters and verify_edit "
                           "(apply exactly this joint edit) when present. Prioritize alternatives to low_gain "
                           "and verify conflicting evidence. Compare with po_parent_configuration. "
                           "Increasing dropout strengthens regularization. If validation is still improving, "
                           "justify added regularization with evidence of overfitting.")
            system += GUIDANCE.get(decision["action"], "")
            if decision.get("memory_bundles"):
                system += (" You may follow a complete memory_bundles edit "
                           "exactly and cite its experience_id in experience_ids. Only this exact alternative "
                           "overrides rule direction, step, priority and count. Always respect legality and avoid repeats. Do not mix bundles.")
            if any("ge" in option for option in decision.get("allowed", {}).values()):
                system += " Relative step bounds ge and le are inclusive absolute values after the change."
            if "allowed" in decision:
                if "requirements" in decision:
                    system += (" Satisfy po_decision.requirements jointly on effective changes: include every"
                               " required parameter and at least one member of EACH required category;"
                               " satisfy min_changes even when the parent already has some submitted values.")
                if decision.get("memory_bundles"):
                    system += " The following limits apply only to ordinary edits."
                system += (" Only change parameters in po_decision.allowed. Follow each listed choice set or"
                           " direction relative to po_parent_configuration. These restrictions take priority.")
            groups = getattr(state, "parameter_groups", {})
            payload["po_search"] = search_evidence(state, working, parent)
            payload["parameter_groups"] = groups
            if any("best_checkpoint" in row for row in payload["po_search"]["training_by_id"].values()):
                system += (
                    " Compare train_score and validation_score for the same best checkpoint and metric."
                    " last_train_losses are average training losses between checks, aligned with"
                    " last_validation_scores. Falling loss with worsening validation can suggest overfitting;"
                    " if both improve at the budget limit, more training may help."
                    " Neither early stopping nor a train-validation gap alone establishes overfitting."
                    " Training and validation samples can differ. Do not default to stronger regularization"
                    " based on the gap. Compare matched trials and trends across checkpoints."
                    " If increasing capacity improves both scores, consider whether capacity was limiting."
                    " A sustained training improvement with declining validation strengthens the case for"
                    " regularization. Treat small or isolated fluctuations as inconclusive."
                )
            system += (
                " The observations list covers all prior decisions in this stage. "
                "Check each reason against actual edits and feedback. "
                "Use po_search for the remaining budget and inner validation evidence. Each change shows "
                "[before, after] relative to that trial's actual parent. Positive gains always mean better. "
                "training_by_id reports available sample counts, stopping information and up to three latest "
                "inner validation scores in epoch order. Treat short runs as uncertain. "
                "A joint change does not isolate any one parameter's effect. Compare prior trials before "
                "choosing an untried configuration. Respect the tool schema and cross-parameter constraint."
            )
            ordered = [name for name in decision["parameter_priority"] if groups.get(name)]
            if ordered:
                payload["parameter_priority"] = ordered
                system += (" Prefer parameter categories in the listed order, using the current validation evidence "
                           "and the allowed change limit. Other tunable parameters remain available if justified.")
            if best:
                payload["po_previous_overrides"] = [
                    trial.arguments for trial in working.attempts if trial.stage == Stage.OPTIMIZE_PO
                ]
            else:
                payload["po_previous_overrides"] = [
                    trial.arguments for trial in working.attempts if trial.stage == Stage.OPTIMIZE_PO
                    and trial.parent_exp_id == working.parent_exp_id
                ]
            system += (
                " Submit only the parameters you change. Omitted parameters keep their po_parent_configuration "
                "values. Change at least one legal parameter from its parent value. "
                "Do not repeat a configuration already evaluated on the same data."
            )
    if diagnostics:
        system += " Treat trajectory diagnostics as historical observations and unverified hypotheses."
        payload["trajectory_diagnostics"] = diagnostics
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
