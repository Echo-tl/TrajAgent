import json
from hashlib import sha256
from typing import Tuple

from .skill_manager import stage_knowledge

from .conditional_policy import resolve, signals
from .search_rules import apply_rules, snapshot
from .context import build_context
from .diagnostic_context import DiagnosticReport
from .env_runner import ExecutionError
from .backend import config_diff, read_model_config
from .experience import ExperienceMemory, cited_ids, distilled_trigger, experience_feedback
from .llm_provider import ModelProvider, ToolCall, pop_edit_reason, require_edit_reason
from .memory import working_memory
from .schemas import Stage, ToolResult
from .state import write_json

# Rejections that trained nothing and that the optimizer can repair from the error text.
CORRECTABLE = {"po_duplicate", "po_no_change", "po_change_limit", "po_rule_violation", "validation_error"}


class UnifiedAgentLoop:
    def __init__(self, state, registry, runner, provider: ModelProvider):
        self.state = state
        self.registry = registry
        self.runner = runner
        self.provider = provider
        self.experiences = None
        self.fork = None
        self.shared_prefix = None
        self.initial_overrides = None
        self.initial_reason = None
        path = self.state.config.diagnosis_report
        self.diagnostics = DiagnosticReport.model_validate_json(path.read_text(encoding="utf-8")) if path else None

    def run(self, allowed: Tuple[str, ...], instruction: str):
        observations = []
        if self.experiences is None:
            self.experiences = ExperienceMemory()
            if self.state.config.experience_retrieval:
                for path in self.state.config.experience_runs:
                    self.experiences.import_run(path)
                if self.state.config.distilled_experiences:
                    self.experiences.import_distilled(self.state.config.distilled_experiences)
        knowledge = stage_knowledge(self.state.task, self.state.stage)
        self.state.trace("skill_loaded", documents={k: sha256(v.encode()).hexdigest() for k, v in knowledge.items()})
        instruction += "\nModel notes follow. Active policy and tool schemas take precedence.\n" + "\n".join(knowledge.values())
        self.state.trace("decision_policy", provider=type(self.provider).__name__,
                         model=getattr(self.provider, "model", None))
        turns = range(1, self.state.config.stage_turns + 1)
        if self.fork:
            observations = self.fork.restore(self)
            turns = [self.fork.turn]
        for turn in turns:
            remaining = self.runner.remaining()
            if remaining <= 0:
                raise ExecutionError("timeout", "The run exceeded its time budget.")
            self.state.step_id = f"{self.state.stage.value}:{turn}"
            try:
                result, observation = self._step(allowed, instruction, observations, turn, remaining)
            except Exception as error:
                self.state.trace("step_error", turn=turn, error_type=type(error).__name__)
                raise
            finally:
                self.state.step_id = None
                self.state.snapshot_id = None
            if result.ok and result.data.get("finish"):
                break
            observations.append(observation)

    def _memory(self, turn, remaining, error_type, moment="before"):
        state = self.state
        return working_memory(state.task, state.run_id, state.records, state.stage, turn,
                              state.config.stage_turns, None if remaining == float("inf") else round(max(0, remaining), 3),
                              error_type, state.config.target_validation, moment)

    def _sample(self, allowed, messages, tools, turn, remaining, injected, snapshot_id):
        """Ask for the same decision several times and validate each answer without training."""
        for index in range(1, self.fork.samples + 1):
            call = self.provider.complete(messages, tools, turn, remaining)
            arguments = dict(call.arguments) if call.arguments is not None else None
            reason = pop_edit_reason(call.name, arguments)
            if arguments is not None and injected:
                arguments.pop("experience_ids", None)
            if call.exchange is not None:
                self.state.log_llm_call(kind="inner_decision_sample", turn=turn, sample=index,
                                        decision_snapshot_id=snapshot_id, **call.exchange)
            result = (self.registry.invoke(allowed, call.name, arguments) if call.name else
                      ToolResult(ok=False, error_type="no_tool_call", summary="No tool call found."))
            self.state.trace("decision_sample", turn=turn, sample=index, tool=call.name, arguments=arguments, reason=reason,
                             ok=result.ok, error_type=result.error_type, overrides=result.data.get("overrides"),
                             fallback_model=call.fallback_model)
        return ToolResult(summary="Decision samples recorded.", data={"finish": True}), None

    @staticmethod
    def _unpack(call, injected):
        arguments = dict(call.arguments) if call.arguments is not None else None
        reason = pop_edit_reason(call.name, arguments)
        return arguments, reason, arguments.pop("experience_ids", None) if arguments is not None and injected else None

    def _invoke(self, allowed, call, arguments):
        if call.name:
            return self.registry.invoke(allowed, call.name, arguments)
        return ToolResult(ok=False, error_type="no_tool_call",
                          summary="No tool call found. Reply with one JSON tool call.")

    def _trace_decision(self, call, arguments, reason, reported, raw_citations, turn, before):
        self.state.trace("decision", turn=turn, snapshot_id=before.snapshot_id, tool=call.name,
                         arguments=arguments, source=call.source, reason=reason,
                         agent_report={"cited_experience_ids": reported, "raw_citations": raw_citations},
                         response_model=call.response_model, system_fingerprint=call.system_fingerprint,
                         finish_reason=call.finish_reason, fallback_model=call.fallback_model,
                         input_tokens=call.input_tokens, output_tokens=call.output_tokens)
        if call.exchange is not None:
            self.state.log_llm_call(kind="inner_decision", turn=turn, decision_snapshot_id=before.snapshot_id,
                                    **call.exchange)

    def _step(self, allowed, instruction, observations, turn, remaining):
        before = self._memory(turn, remaining, observations[-1]["error_type"] if observations else None)
        self.state.snapshot_id = before.snapshot_id
        enabled = self.state.config.experience_retrieval
        policy = self.state.config.policy
        top_k = policy.experience_top_k if policy else 2
        context, audit = {}, {}
        triggers, mode, parent_config = None, "legacy", None
        best_config, tested = None, []
        self.state.po_decision = None
        if before.stage == Stage.OPTIMIZE_PO:
            rule_state = snapshot(self.state, before)
            # The progress signals judge the newest edit itself, also when the configured parent is the baseline.
            before = before.model_copy(update={"gain_from_parent": rule_state["facts"]["gain_from_parent"]})
            inputs = signals(before)
            decision = resolve(policy, **inputs)
            fixed_id = before.parent_exp_id
            if policy and policy.rules and not (turn == 1 and self.initial_overrides is not None):
                decision = apply_rules(policy, decision, rule_state, fixed_id, before.best_exp_id)
            self.state.po_decision = decision
            parent_id = decision.get("rule_parent_id") or (
                before.best_exp_id if decision["parent_mode"] == "best_overall" else fixed_id)
            parent = next((r for r in self.state.records if r.exp_id == parent_id), None)
            parent_config = read_model_config(self.state.root, parent)
            if parent:
                before = before.model_copy(update={"parent_exp_id": parent_id, "parent_augmentation": parent.augmentation})
            configs = {r.exp_id: read_model_config(self.state.root, r) for r in self.state.records
                       if r.status == "success"}
            best_config = configs.get(before.best_exp_id)
            tested = [c for c in configs.values() if c is not None]
            if policy:
                triggers, mode = policy.retrieval_triggers, policy.experience_selection_mode
            context = dict(signals=inputs, resolved=decision, parent_id=parent_id, rule_state=rule_state,
                           fixed_parent_id=fixed_id, best_parent_id=before.best_exp_id)
        active = enabled and top_k > 0
        retrieved = self.experiences.retrieve(before, triggers=triggers, mode=mode, parent_config=parent_config,
                                              audit=audit if context else None,
                                              best_config=best_config, tested=tested) if active else []
        injected = retrieved[:top_k]
        matched = distilled_trigger(before, triggers) if active else None
        trigger = (matched or before.problem_type) if active else None
        if context:
            rankings = {k: ids[:top_k] for k, ids in audit.get("ranking_ids", {}).items()}
            context.update(memory_trigger=matched, memory_mode=mode, ranking_ids=rankings,
                           selected_ids=rankings.get(mode, []) if matched else [],
                           eligible=audit.get("eligible", 0), retrieval_enabled=active,
                           repeated=before.repeated_action, error=before.last_error_type)
        retrieval = {"trigger": trigger if injected else None,
                     "items": [entry.prompt_item() for entry in injected]}
        if mode == "best_config_first" and any(i.get("source") == "distilled" for i in retrieval["items"]):
            retrieval["actions_edit_exp_id"] = before.best_exp_id
        # Keep local evidence references stable between equivalent runs.
        for item in retrieval["items"]:
            for evidence in item.get("evidence", []):
                trial = evidence["trial"]
                if trial["run_id"] == self.state.run_id:
                    trial["run_id"] = "current"
        self.state.trace("working_memory", turn=turn, snapshot=before.model_dump(mode="json"))
        self.state.trace("experience_retrieval", turn=turn, enabled=enabled, snapshot_id=before.snapshot_id,
                         trigger=trigger,
                         items=[entry.model_dump(mode="json") for entry in retrieved],
                         injected=retrieval["items"])
        hints = self.diagnostics.for_stage(self.state.task, self.state.stage, getattr(self.provider, "model", None)) if (
            self.diagnostics is not None) else []
        if hints:
            self.state.trace("diagnosis_context", turn=turn, snapshot_id=before.snapshot_id, injected=hints)
        messages = build_context(self.state, instruction, observations, before, retrieval, hints)
        tools = self.registry.definitions(allowed)
        if context:
            for tool in tools:
                if tool["name"] == "try_parameters":
                    require_edit_reason(tool)
                    if decision["limit"] is not None:
                        tool["description"] += f' Submit between 1 and {decision["limit"]} effective changes.'
                    if "allowed" in decision:
                        fields = tool["parameters"]["$defs"]["ModelOverrides"]["properties"]
                        for key in list(fields):
                            if key not in decision["allowed"]:
                                del fields[key]
                            elif "choices" in decision["allowed"][key]:
                                fields[key] = {"enum": decision["allowed"][key]["choices"]}
                    elif decision["parent_mode"] == "best_overall":
                        tool["description"] += " Apply overrides on top of the best configuration."
        if injected:
            for tool in tools:
                tool["parameters"]["properties"]["experience_ids"] = {
                    "type": "array", "items": {"type": "string", "enum": [e.experience_id for e in injected]},
                    "description": "IDs of injected experiences actually relied on for this decision. Omit when unused.",
                }
        payload = json.loads(messages[-1]["content"])
        if context:
            context.update(parameter_groups=getattr(self.state, "parameter_groups", {}),
                           prioritized_categories=payload.get("parameter_priority", []))
        self.state.trace("policy_context", turn=turn, records=len(self.state.records),
                         recent=len(payload["recent"]), injected=len(injected), available=len(retrieved),
                         overrides=len(payload.get("po_previous_overrides", [])),
                         stage_name=self.state.stage.value, **context)
        if self.fork and getattr(self.fork, "samples", 0):
            return self._sample(allowed, messages, tools, turn, remaining, injected, before.snapshot_id)
        # The provider splits the remaining budget across its endpoints (INNER_WAITS).
        if turn == 1 and before.stage == Stage.OPTIMIZE_PO and self.initial_overrides is not None:
            call = ToolCall("try_parameters", {"overrides": self.initial_overrides, "reason": self.initial_reason},
                            source="initial_exploration")
        else:
            call = self.shared_prefix.call(turn, context) if self.shared_prefix and context else None
            if call is None:
                call = self.provider.complete(messages, tools, turn, remaining)
        arguments, reason, raw_citations = self._unpack(call, injected)
        reported = cited_ids(raw_citations, injected)
        self._trace_decision(call, arguments, reason, reported, raw_citations, turn, before)
        result = self._invoke(allowed, call, arguments)
        if context and result.error_type in CORRECTABLE and call.source not in ("shared_prefix", "initial_exploration"):
            # Nothing was trained. Return the error once instead of losing one of very few turns to a slip.
            self.state.trace("decision_rejected", turn=turn, tool=call.name, arguments=arguments, reason=reason,
                             error_type=result.error_type)
            call = self.provider.complete(messages + [
                {"role": "assistant", "content": json.dumps(dict(tool=call.name, arguments=call.arguments))},
                {"role": "user", "content": f"Rejected before training: {result.summary[:450]} Overrides replace values "
                 f"of {parent_id} (po_parent_configuration). To return a parameter to its value there, omit it or "
                 "submit that value. Check that the overrides match your reason. Correct the call, or finish the "
                 "stage if no useful edit remains."}], tools, turn, self.runner.remaining())
            arguments, reason, raw_citations = self._unpack(call, injected)
            reported = cited_ids(raw_citations, injected)
            self._trace_decision(call, arguments, reason, reported, raw_citations, turn, before)
            result = self._invoke(allowed, call, arguments)
        observation = {
            "tool": call.name, "ok": result.ok, "summary": result.summary[:450],
            "validation": result.data.get("validation"), "error_type": result.error_type,
        }
        after = self._memory(turn + 1, self.runner.remaining(), result.error_type, moment="after")
        exp_id = result.data.get("exp_id")
        trial = next((trial for trial in after.attempts if trial.exp_id == exp_id), None)
        learned = self.experiences.observe(self.state.task, trial, self.state.config.model_dump(mode="json"),
                                           before.problem_type) if trial else None
        changes = None
        if trial and trial.stage == Stage.OPTIMIZE_PO and trial.status == "success":
            records = {r.exp_id: r for r in self.state.records}
            changes = config_diff(read_model_config(self.state.root, records.get(trial.parent_exp_id)),
                                  read_model_config(self.state.root, records.get(exp_id)))
        if context:
            observation.update(turn=turn, reason=reason, exp_id=exp_id,
                               parent_exp_id=parent_id, effective_changes=changes)
            if not result.ok:
                observation["attempted_overrides"] = (arguments or {}).get("overrides")
        if context and changes is not None:
            changed = {c["parameter"] for c in changes}
            categories = [name for name, params in context["parameter_groups"].items()
                          if changed.intersection(params)]
            ranked = context["prioritized_categories"]
            self.state.trace("parameter_priority_feedback", turn=turn, exp_id=exp_id,
                             prioritized_categories=ranked, changed_categories=categories,
                             top_category_used=bool(ranked and ranked[0] in categories),
                             validation=trial.validation_score)
        if changes is not None and mode == "best_config_first":
            # These memories describe edits of the best configuration, not of the decision parent.
            changes = config_diff(best_config, read_model_config(self.state.root, records.get(exp_id)))
        links = [experience_feedback(entry, trial, entry.experience_id in reported, changes)
                 for entry in injected]
        self.state.trace("experience_feedback", turn=turn, snapshot_id=before.snapshot_id, exp_id=exp_id,
                         learned_experience_id=learned.experience_id if learned else None,
                         validation=trial.validation_score if trial else None,
                         outcome=learned.evidence[-1].outcome if learned else None,
                         error_type=result.error_type,
                         links=links)
        write_json(self.state.root / "experience_memory.json", {
            "schema_version": 1, "run_id": self.state.run_id,
            "entries": [entry.model_dump(mode="json") for entry in self.experiences.entries.values()],
        })
        self.state.trace("step_result", turn=turn, exp_id=exp_id, snapshot_id=before.snapshot_id,
                         observation=observation, snapshot=after.model_dump(mode="json"))
        return result, observation
