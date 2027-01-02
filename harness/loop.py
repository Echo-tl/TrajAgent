import json
from hashlib import sha256
from typing import Tuple

from .skill_manager import stage_knowledge

from .conditional_policy import resolve, signals
from .search_rules import apply_rules, snapshot
from .context import build_context, training_state
from .diagnostic_context import DiagnosticReport
from .env_runner import ExecutionError
from .backend import config_diff, read_model_config
from .experience import ExperienceMemory, cited_ids, distilled_trigger, experience_feedback
from .llm_provider import ModelProvider, ToolCall, pop_edit_reason, require_edit_reason
from .memory import working_memory
from .schemas import Stage, ToolResult
from .state import write_json
from .token_budget import TokenBudget, estimate


EXPERIENCE_TOKEN_BUDGET = TokenBudget().inner_memory_tokens
PO_MEMORY_TRIGGERS = ("initial", "regressing", "repeat", "stagnating")


class UnifiedAgentLoop:
    def __init__(self, state, registry, runner, provider: ModelProvider):
        self.state = state
        self.registry = registry
        self.runner = runner
        self.provider = provider
        self.experiences = None
        self.shared_prefix = None
        self.fork = None
        self.initial_overrides = None
        self.initial_reason = None
        path = self.state.config.diagnosis_report
        self.diagnostics = DiagnosticReport.model_validate_json(path.read_text(encoding="utf-8")) if path else None

    def run(self, allowed: Tuple[str, ...], instruction: str):
        observations = []
        self.verify_steps = 0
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
            if self.state.stage == Stage.OPTIMIZE_PO and self.state.config.evaluation_purpose == "final_test":
                self.state.po_winners[turn] = self.state.ranked()[0].exp_id
            if result.ok and result.data.get("finish"):
                break
            observations.append(observation)

    def _memory(self, turn, remaining, error_type, moment="before"):
        state = self.state
        memory = working_memory(state.task, state.run_id, state.records, state.stage, turn,
                              state.config.stage_turns, None if remaining == float("inf") else round(max(0, remaining), 3),
                              error_type, state.config.target_validation, moment)
        best = next((r for r in state.records if r.exp_id == memory.best_exp_id), None)
        facts = training_state(state.root, best, memory.metric, memory.higher_is_better)
        return memory.model_copy(update={**facts, "epochs": state.config.epochs,
                                         "protocol_sha256": state.config.protocol_sha256})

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

    def _step(self, allowed, instruction, observations, turn, remaining):
        before = self._memory(turn, remaining, observations[-1]["error_type"] if observations else None)
        self.state.snapshot_id = before.snapshot_id
        enabled = self.state.config.experience_retrieval
        policy = self.state.config.policy
        context, audit = {}, {}
        best_config, tested = None, []
        triggers, parent_config = None, None
        self.state.po_decision = None
        if before.stage == Stage.OPTIMIZE_PO:
            rule_state = snapshot(self.state, before)
            rule_state["assigned"] = turn == 1 and self.initial_overrides is not None
            self.state.po_rule_state = rule_state
            rule_trace = []
            before = before.model_copy(update={"gain_from_parent": rule_state["facts"]["gain_from_parent"]})
            inputs = signals(before)
            decision = resolve(policy, **inputs)
            if policy and policy.meta_policy:
                decision["parent_mode"] = "best_overall" if policy.meta_policy.parent == "best" else "fixed_baseline"
            fixed_id = before.parent_exp_id
            if policy and policy.rules and not (turn == 1 and self.initial_overrides is not None):
                decision = apply_rules(policy, decision, rule_state, fixed_id, before.best_exp_id, rule_trace)
            self.state.po_decision = decision
            parent_id = decision.get("rule_parent_id") or (
                before.best_exp_id if decision["parent_mode"] == "best_overall" else fixed_id)
            parent = next((r for r in self.state.records if r.exp_id == parent_id), None)
            # Both modes apply identical edits only when there are no overrides to inherit.
            if (policy and policy.meta_policy and parent and parent_id == fixed_id == before.best_exp_id
                    and not parent.overrides and "rule_parent_id" not in decision):
                decision["parent_mode"] = "best_overall"
            parent_config = read_model_config(self.state.root, parent)
            if parent:
                parent_state = training_state(self.state.root, parent, before.metric, before.higher_is_better)
                before = before.model_copy(update={**parent_state, "parent_exp_id": parent_id,
                                                   "parent_augmentation": parent.augmentation})
            configs = {r.exp_id: read_model_config(self.state.root, r) for r in self.state.records
                       if r.status == "success"}
            best_config = configs.get(before.best_exp_id)
            tested = [c for c in configs.values() if c is not None]
            triggers = PO_MEMORY_TRIGGERS
            context = dict(signals=inputs, resolved=decision, parent_id=parent_id, rule_state=rule_state,
                           rule_trace=rule_trace,
                           fixed_parent_id=fixed_id, best_parent_id=before.best_exp_id)
        assigned = turn == 1 and before.stage == Stage.OPTIMIZE_PO and self.initial_overrides is not None
        active = enabled and not assigned
        retrieved = self.experiences.retrieve(before, triggers=triggers, parent_config=parent_config,
                                              audit=audit if context else None, best_config=best_config,
                                              tested=tested, meta_policy=bool(context and policy and policy.meta_policy)) if active else []
        if context and policy and policy.meta_policy:
            from .meta_policy import prioritize_evidence
            retrieved = prioritize_evidence(retrieved)
        injected, items = [], []
        memory_budget = getattr(getattr(self.provider, "limits", None), "inner_memory_tokens",
                                EXPERIENCE_TOKEN_BUDGET)
        remaining_tokens = memory_budget
        from .cognition import Reflection, relevant, parse_reflection
        reflect = bool(context and active and getattr(self.experiences, "reflect", False))
        rules, external = [], []
        transfer = context and active and getattr(self.experiences, "transfer", None)
        if transfer or (context and active and getattr(self.experiences, "cognition", None)):
            from .cognition import transfer_advice
            if transfer:
                candidates, examples = transfer_advice(self.experiences, before, parent_config, tested=tested)
            else:
                candidates = relevant(self.experiences, before, observations, parent_config)
                examples = []
            for rule in candidates:
                cost = estimate([{"content": json.dumps(rule, ensure_ascii=False)}])
                if cost <= remaining_tokens:
                    rules.append(rule)
                    remaining_tokens -= cost
            for example in examples:
                cost = estimate([{"content": json.dumps(example, ensure_ascii=False)}])
                if cost <= remaining_tokens:
                    external.append(example)
                    remaining_tokens -= cost
            # Keep matching measured examples ahead of distant references.
            support = {eid for rule in rules for eid in rule["evidence_ids"]}
            retrieved = sorted(retrieved, key=lambda e: (
                getattr(e, "usage", {}).get("_retrieval", {}).get("state_match") != "parent_matched",
                e.experience_id not in support))
        for entry in retrieved:
            item = entry.prompt_item()
            cost = estimate([{"content": json.dumps(item, ensure_ascii=False)}])
            if cost <= remaining_tokens:
                injected.append(entry)
                items.append(item)
                remaining_tokens -= cost
        ids = [item["experience_id"] for item in items if item.get("source") == "distilled"]
        matched = distilled_trigger(before, triggers) if ids else None
        trigger = (matched or before.problem_type) if injected else None
        if context:
            if policy and policy.meta_policy and not assigned:
                from .meta_policy import memory_options, route
                meta_state = dict(turn=turn, remaining=self.state.config.stage_turns - turn + 1,
                                  stagnation=before.consecutive_non_improvements,
                                  verified=self.verify_steps, options=memory_options(items))
                if hasattr(policy.meta_policy, "continuation"):
                    from .meta_policy import action_state
                    meta_state["action_state"] = action_state(
                        rule_state, parent_id, before.best_exp_id, fixed_id, items,
                        self.experiences.action_warnings if active else [], before, decision["limit"])
                decision.update(route(policy.meta_policy, meta_state))
                self.verify_steps += int(decision["search_mode"] == "verify")
                context["meta_state"] = meta_state
            from .search_space import memory_bundles
            bundles = memory_bundles(items, rule_state, parent_id, decision["limit"], decision)
            if bundles:
                decision["memory_bundles"] = bundles
            if items:
                context["bundle_evidence"] = [
                    {k: item.get(k) for k in ("source", "experience_id", "direction", "evidence_grade", "action", "retrieval_match")}
                    for item in items if item.get("evidence_grade") == "A"]
            context.update(memory_trigger=matched, memory_mode="fixed", ranking_ids={"fixed": ids},
                           selected_ids=ids, match_classes=audit.get("match_classes", {}),
                           eligible=audit.get("eligible", 0), retrieval_enabled=active,
                           repeated=before.repeated_action, error=before.last_error_type)
        retrieval = {"trigger": trigger if injected else None, "items": items}
        if transfer:
            retrieval["unverified_transfer"] = external
        if rules or reflect:
            retrieval.update(cognition=rules, require_reflection=reflect)
        # Keep local evidence references stable between equivalent runs.
        for item in retrieval["items"]:
            for evidence in item.get("evidence", []):
                trial = evidence["trial"]
                if trial["run_id"] == self.state.run_id:
                    trial["run_id"] = "current"
        self.state.trace("working_memory", turn=turn, snapshot=before.model_dump(mode="json"))
        self.state.trace("experience_retrieval", turn=turn, enabled=enabled, snapshot_id=before.snapshot_id,
                         applicable_ids=audit.get("applicable_ids", []),
                         trigger=trigger, token_budget=memory_budget,
                         estimated_tokens=memory_budget - remaining_tokens,
                         items=[entry.model_dump(mode="json") for entry in retrieved],
                         cognition=rules, transfer=external, injected=retrieval["items"])
        hints = self.diagnostics.for_stage(self.state.task, self.state.stage, getattr(self.provider, "model", None)) if (
            self.diagnostics is not None) else []
        if hints:
            self.state.trace("diagnosis_context", turn=turn, snapshot_id=before.snapshot_id, injected=hints)
        if parent_config is not None and any(item.get("source") == "distilled" for item in items):
            retrieval["actions_edit_exp_id"] = before.parent_exp_id
        messages = build_context(self.state, instruction, observations, before, retrieval, hints)
        tools = self.registry.definitions(allowed)
        if context:
            for tool in tools:
                if tool["name"] == "try_parameters":
                    require_edit_reason(tool)
                    if reflect:
                        schema = Reflection.model_json_schema()
                        params = tool["parameters"]
                        params.setdefault("$defs", {}).update(schema.pop("$defs", {}))
                        params["properties"]["reflection"] = schema
                        params["required"].append("reflection")
                    if decision["limit"] is not None:
                        minimum = decision.get("requirements", {}).get("min_changes", 1)
                        tool["description"] += f' Submit between {minimum} and {decision["limit"]} effective changes.'
                        if bundles:
                            tool["description"] += " Exception: one exact cited memory_bundles alternative."
                    if "allowed" in decision:
                        fields = tool["parameters"]["$defs"]["ModelOverrides"]["properties"]
                        for key in list(fields):
                            if any(key in edit for edit in bundles.values()):
                                continue
                            if key not in decision["allowed"]:
                                del fields[key]
                            elif "choices" in decision["allowed"][key]:
                                fields[key] = {"enum": decision["allowed"][key]["choices"]}
                            elif "ge" in decision["allowed"][key]:
                                bounds = decision["allowed"][key]
                                fields[key] = {"allOf": [fields[key], {"minimum": bounds["ge"], "maximum": bounds["le"]}]}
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
            if context.get("meta_state"):
                request = json.dumps([messages, tools], sort_keys=True, ensure_ascii=False)
                context["request_digest"] = sha256(request.encode()).hexdigest()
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
        record_count = len(self.state.records)
        for attempt in range(3):
            arguments = dict(call.arguments) if call.arguments is not None else None
            reason = pop_edit_reason(call.name, arguments)
            raw_citations = arguments.pop("experience_ids", None) if arguments is not None and injected else None
            reflection = reflection_error = None
            if reflect and call.name == "try_parameters" and call.source != "shared_prefix":
                reflection, reflection_error = parse_reflection(
                    arguments.pop("reflection", None) if arguments else None, rules, self.state.po_space)
            reported = cited_ids(raw_citations, injected)
            self.state.po_citations = reported
            self.state.trace("decision", turn=turn, snapshot_id=before.snapshot_id, tool=call.name,
                             arguments=arguments, source=call.source, reason=reason, reflection=reflection,
                             agent_report={"cited_experience_ids": reported, "raw_citations": raw_citations},
                             response_model=call.response_model, system_fingerprint=call.system_fingerprint,
                             finish_reason=call.finish_reason, fallback_model=call.fallback_model,
                             input_tokens=call.input_tokens, output_tokens=call.output_tokens)
            if call.exchange is not None:
                self.state.log_llm_call(kind="inner_decision", turn=turn, decision_snapshot_id=before.snapshot_id,
                                        **call.exchange)
            mismatch = None
            if context.get("meta_state", {}).get("action_state") and call.name == "try_parameters":
                from .meta_policy import direction_error
                mismatch = direction_error(reason, (arguments or {}).get("overrides"), parent_config or {})
            if call.finish_reason == "length" and context:
                result = ToolResult(ok=False, error_type="no_tool_call",
                                    summary="Output truncated. Return one short complete tool call.")
            elif reflection_error:
                result = ToolResult(ok=False, error_type="validation_error", summary=reflection_error)
            elif mismatch:
                result = ToolResult(ok=False, error_type="po_rule_violation", summary=mismatch)
            elif call.name:
                result = self.registry.invoke(allowed, call.name, arguments)
            else:
                result = ToolResult(ok=False, error_type="no_tool_call",
                                    summary="No tool call found. Reply with one JSON tool call.")
            if (not context or assigned or call.source == "shared_prefix" or len(self.state.records) != record_count
                    or result.error_type not in {"po_duplicate", "po_no_change", "po_change_limit",
                                                 "po_rule_violation", "validation_error", "no_tool_call"}):
                break
            malformed = result.error_type in ("no_tool_call", "validation_error")
            if attempt >= (2 if malformed else 1):
                if malformed and self.state.config.evaluation_purpose in ("diagnosis", "final_test"):
                    raise ExecutionError("invalid_decision", f"No valid tool call after 3 attempts: {result.summary[:300]}")
                break
            self.state.trace("decision_rejected", turn=turn, tool=call.name, arguments=arguments,
                             reason=reason, error_type=result.error_type)
            if self.runner.remaining() <= 0:
                raise ExecutionError("timeout", "No time left for decision correction.")
            call = self.provider.complete(messages + [
                {"role": "assistant", "content": json.dumps(dict(tool=call.name, arguments=call.arguments))},
                {"role": "user", "content": f"Rejected before training: {result.summary[:450]} Overrides replace values "
                 f"of {parent_id}. Return one tool call with tool and arguments. Correct the call or finish the stage."}
            ], tools, turn, self.runner.remaining())
        observation = {
            "tool": call.name, "ok": result.ok, "summary": result.summary[:450],
            "validation": result.data.get("validation"), "error_type": result.error_type,
        }
        after = self._memory(turn + 1, self.runner.remaining(), result.error_type, moment="after")
        exp_id = result.data.get("exp_id")
        trial = next((trial for trial in after.attempts if trial.exp_id == exp_id), None)
        if reflection and trial and trial.status == "success":
            gain = trial.change_from_parent
            observation.update(reflection=reflection, actual_gain=gain,
                               forecast_error=None if gain is None else gain - reflection["expected_gain"])
        learned = self.experiences.observe(self.state.task, trial, self.state.config.model_dump(mode="json"),
                                           before.problem_type) if trial else None
        changes = None
        if trial and trial.stage == Stage.OPTIMIZE_PO and trial.status == "success":
            records = {r.exp_id: r for r in self.state.records}
            changes = config_diff(read_model_config(self.state.root, records.get(trial.parent_exp_id)),
                                  read_model_config(self.state.root, records.get(exp_id)))
        # Match experience against the same parent used for trial.change_from_parent.
        parent_changes = changes
        if "actual_gain" in observation:
            self.state.trace("reflection_outcome", turn=turn, parent_changes=parent_changes,
                             parent_config=(read_model_config(self.state.root, records.get(trial.parent_exp_id))
                                            if parent_changes else None),
                             **observation)
        if changes is not None and best_config is not None:
            changes = config_diff(best_config, read_model_config(self.state.root, records.get(exp_id)))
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
        links = [experience_feedback(entry, trial, entry.experience_id in reported, parent_changes)
                 for entry in injected]
        if parent_changes is not None and links:
            from .experience import credit_matches, digest
            actual_parent = read_model_config(self.state.root, records.get(trial.parent_exp_id))
            credit_matches(links, digest(actual_parent) if actual_parent is not None else None)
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
