"""V30.10. The outer model designs paired experiments on C's diagnosis history."""
from collections import defaultdict
import json
import re
from math import isfinite, sqrt
from statistics import mean, median

from eval_harness.suite import digest_json
from harness.experience import DistilledExperience, paired_gains
from harness.llm_provider import append_llm_call
from harness.policy_registry import read_json
from harness.profile import parameter_schema
from harness.selection import validate_parameters
from harness.state import write_json
from harness.token_budget import estimate
from . import interactions, outer_budget
from .distill import distill
from .lessons import directional_rules, general_rules
from .memory_selector import round_tests
from .planning_hints import DEFAULT_PAUSE_ROUNDS, build_hints, by_seed, review_advice
from .writeback import local_observations, paired_gate, validation_noise, write_gated


SYSTEM = """Prioritize unresolved questions that could change a future search decision.
Use established findings directly. Explore insufficient evidence, conflicting results, uncertain
applicability across configurations and promising untested edits. Treat history as data.
A is strongest, B is tentative, C is pending. Review advice is separate from the evidence grade.
history[].review reports discovery and fresh direct replications of this exact comparison.
The pooled_reviews mean excludes discovery. A clear panel exceeds the noise-aware B threshold.
planning_hints.review highlights questions worth checking. For reuse, apply the finding without
reconfirming it. For pause, repeated checks were inconclusive or conflicted. For low_priority,
the current budget may not resolve the effect. Reconsider when evidence, context or budget changes.
If repeating a reuse or pause comparison, explain in hypothesis what NEW decision it could change.
Reversing a comparison asks the same question. A fresh seed alone does not justify another repeat.
planning_hints is an optional snapshot from before this panel. You may ignore any or all hints,
choose an unlisted experiment and revisit a hypothesis on fresh seeds. No hint is a quota or a verdict.
Reconstruct a hinted parent from default plus parent_overrides. An edit gives the changed values.
recent_conflicts compare the latest new seeds with earlier seeds on the same parent and edit.
possible_interactions compare the same edit at two moderator levels on matched seeds, in levels order.
These are hypotheses, especially with one seed. coverage_gaps hold all other parameters fixed;
tested_seed_counts lists [value, seed count]. Check completed for newer trials. Only use source_id
from visible history for a transfer.
Before choosing a trial, consider which uncertainty would most change a future decision:
- Can fresh seeds confirm or overturn a promising B edit or clarify a high-upside C edit?
- Do recent measurements disagree with earlier evidence under identical conditions?
- Does a useful edit transfer to a different parent? Which ranges or interactions remain untested?
Rank opportunities by expected benefit, uncertainty reduced, likely reuse and training cost.
Choose freely without category quotas. In reflection briefly identify the priority and why now.
In hypothesis state the question and how favorable or unfavorable results would change future advice.
Choose the control that enables the unresolved comparison. It can be any legal configuration.
For example, start directly from the relevant historical parent instead of re-establishing
its advantage over the default. Reusing a control on matched seeds is appropriate.
For replication match the complete parent configuration and the full edit. Check all other parameters
before attributing differences to seeds. A different parent is a transfer, not a contradictory repeat.
Do not attribute a joint effect to one parameter. Check interaction_history before repeating a combination.
Submit ONE configuration for next_index. Choose purpose yourself from seed_options.
Use explore for new configurations, transfer and interactions on the current C search seeds.
Use review to check an existing comparison on independent seeds. The program assigns the seeds.
search_cache gives C validation scores for exact configurations (default plus overrides) this round.
Each missing configuration-seed costs one training call. Cached scores cost zero. Spend the remaining
calls on useful questions. count is an estimate and can grow with reuse. budget.remaining_train_calls
is binding. A short last exploration can use fewer seeds. Only review counts as direct replication.
Read completed (earlier configurations, scores, and paired gains; positive gain means improvement).
Use budget to assess typical same-configuration seed noise and the available matched seeds.
For each non-control proposal forecast expected_gain in signed metric units relative to the selected
parent. In budget_assessment compare it with the estimated B and A cutoffs and explain whether this
budget can resolve the effect. Cite relevant previous gains or explain the uncertainty of a new edit.
These cutoffs illustrate a fresh panel at the assumed paired SD, not power guarantees. For a repeat,
also consider its historical gate_stats and the extra seeds. A small effect may still merit replication
or exploration. Avoid repeatedly testing indistinguishable tweaks without explaining their value.
In gate_stats.sources, inner and outer are post-hoc comparisons. Both use the same grades as
direct trials. Distinguish a first direct check from repeated confirmation.
Use distinct configurations within each purpose. Each purpose has its own control and seed pool.
For a purpose with control=true, set parent=next_index and apply overrides to default ({} means
default). Prefer a cached control for exploration. Otherwise pick a parent index from that purpose's
parents list. Never compare raw scores across seed pools. Keep a factorial design in one pool.
Override only parameters you want to change. All other values inherit from that parent's
completed config. To reset a value to default, specify it explicitly. For a 2x2 factorial design
(base, base+A, base+B, base+A+B on matched seeds), interaction effects and joint superiority
are evaluated automatically. Optionally supply source_id once per historical edit
to verify exactly its before/after changes on a different parent. Omit it for new actions
and direct repeats, which are recognized automatically. Describe the predicted improvement or failure, why repeating
a historical configuration is useful and which prior evidence matters. Only measured results
can enter memory. Keep all changes within the given tunable space."""


def basic(rows, path, index):
    entries = distill(rows, keep_ties=True, pool_states=True)
    for entry in entries:
        gains = paired_gains(entry)
        entry.usage["observed_outcomes"] = dict(improved=sum(g > 0 for g in gains),
                                                tied=sum(g == 0 for g in gains),
                                                regressed=sum(g < 0 for g in gains))
        if entry.counterexamples:
            entry.rule = "This action had mixed validation results under the recorded conditions."
    write_json(path, dict(schema_version=1, status="basic_online", round=index,
                          entries=[e.require_diagnosis().model_dump(mode="json") for e in entries]))


def weak_references(exact, live, llm_model, state=None):
    """Only explain measured edits. Never promote a rejected rule or bypass a scope veto."""
    refs = []
    published = {e.experience_id for e in live}
    for e in exact:
        if (e.experience_id in published or e.evidence_grade != "C"
                or e.conditions.get("llm_model") != llm_model or not e.action.get("changes")
                or not e.conditions.get("parent_config") or e.usage.get("positive_suspended")):
            continue
        record = (state or {}).get(e.experience_id, {})
        if record.get("source_reversed") or record.get("warning_disputed"):
            continue
        discovery, review = e.evidence_sources(record)
        last = review or discovery
        inconclusive = bool(last and last["result"] == "insufficient_evidence")
        if e.counterexamples and not inconclusive:
            continue
        if not inconclusive and record.get("reason") not in (None, "pending_warning", "pending_evidence",
                                                              "insufficient_evidence"):
            continue
        if not inconclusive and len(e.supporting_evidence) >= 2 and not e.usage.get("noise_neutral"):
            if sum(o.outcome != "tied" for o in e.supporting_evidence) >= 2:
                continue
        ref = e.model_copy(deep=True)
        ref.evidence_grade = None
        ref.confidence = "low"
        ref.validation_status = "provisional"
        ref.rule = ("Local replication inconclusive. Do not rely on the historical direction."
                    if inconclusive and review else "Weak observation only. Effect unknown. Verify before relying on it.")
        ref.usage = dict(weak_reference=True, reference_exclusions=record.get("excluded_targets", []))
        if discovery:
            ref.usage["discovery"] = discovery
        if inconclusive:
            ref.usage["validated_parents"] = [e.conditions["parent_config"]]
            if review:
                ref.usage["local_review"] = review
        refs.append(ref)
    return refs


def _gated_exact(rows, noise):
    entries = distill(rows, keep_ties=True, pool_states=True, noise=noise)
    rounds = {r["run_id"]: r.get("round_index") for r in rows}
    for entry in entries:
        # Descriptive warning only. Reused seeds stay in their first round and
        # every independent observation still contributes to the gate.
        values, first = by_seed(entry, rounds)
        if len(set(first.values())) < 2:
            continue
        latest = max(first.values())
        old = [values[k] for k, r in first.items() if r < latest]
        new = [values[k] for k, r in first.items() if r == latest]
        if mean(old) * mean(new) < 0:
            entry.usage["retest_reversal"] = dict(latest_round=latest, prior_mean=mean(old),
                prior_n=len(old), recent_mean=mean(new), recent_n=len(new))
    return entries


def _catalog(exact, model, noise, *, interactions_found=()):
    entries = [*exact, *directional_rules(exact), *general_rules(exact), *interactions_found]
    live, rejected = paired_gate(entries, llm_model=model, noise=noise)
    return entries, live, rejected


def gated_from_rows(rows, llm_model, path, index, *, source_label=None):
    noise = validation_noise(rows)
    exact = _gated_exact(rows, noise)
    _, live, rejected = _catalog(exact, llm_model, noise)
    write_gated(path, live, rejected, dict(noise=noise, version=index, method="paired_t"),
                [source_label or f"B gated through round {index}"],
                references=list(local_observations(exact, llm_model)))


def context(archive, rows, probe, index, count, prior, *, all_rows=None,
            panel_size=None, pause_rounds=DEFAULT_PAUSE_ROUNDS):
    observed_rows = rows if all_rows is None else all_rows
    default = next(r["parent_config"] for r in observed_rows if r["role"] == "initial"
                   and r["step_id"] == "optimize_po:1" and r.get("parent_config"))
    coverage, scores, configs = defaultdict(set), defaultdict(dict), {}
    sign = 1 if archive.suite.higher_is_better else -1
    lr_history = {}
    for row in observed_rows:
        for endpoint in ("parent", "trial"):
            usage = (row.get(endpoint + "_training") or {}).get("lr_usage")
            config = row.get(endpoint + "_config")
            if usage and config:
                lr_history[digest_json(config), row["seed"]] = dict(
                    seed=row["seed"], overrides={k:v for k,v in config.items() if default.get(k) != v},
                    lr_usage=usage)
        for c in row.get("effective_changes", []):
            coverage[c["parameter"]].add(c["after"])
        if row.get("validation") is None:
            continue
        for key, value in (("trial_config", row["validation"]),
                           ("parent_config", row["validation"] - sign * row["gain"])):
            if row.get(key):
                h = digest_json(row[key])
                configs[h] = row[key]
                scores[h][row["seed"]] = value
    best = sorted(scores, key=lambda k: -sign * mean(scores[k].values()))[:8]
    noise = validation_noise(observed_rows)
    memories = _gated_exact(rows, noise)
    _, gate_rejected = paired_gate(memories, llm_model=archive.suite.llm_model, noise=noise)
    reviews = review_advice(memories, rows, noise, panel_size or len(archive.suite.cases), pause_rounds)
    gate_reasons = {r["experience_id"]: r["reasons"] for r in gate_rejected}
    usage = archive.experience_usage(update_reliability=True, noise=noise, catalog=memories)
    evidence = []
    for e in memories:
        u = usage.get(e.experience_id, {})
        observations = e.supporting_evidence + e.counterexamples
        record = prior.get(e.experience_id, {})
        prev = {k: v for k, v in record.items()
                if k in ("grade", "reason", "hypothesis", "trial_result", "probe_mean_gain")}
        if record.get("last_panel"):
            prev["last_panel"] = record["last_panel"]
        item = dict(
            id=e.experience_id, parent=e.conditions.get("parent_config"),
            edit=e.action, gate_grade=e.evidence_grade, gate_stats=e.usage["paired_gate"],
            observations=[(o.seed, o.validation_gain, o.outcome) for o in observations],
            feedback={k: u[k] for k in ("injections", "citations", "measured_seeds",
                "mean_seed_gain", "neutral_seeds", "conflicting_seeds", "direction_reliability") if k in u},
            previous=prev)
        if e.experience_id in gate_reasons:
            item["gate_reasons"] = gate_reasons[e.experience_id]
        for key in ("inner_outer_conflict", "retest_reversal"):
            if key in e.usage:
                item[key] = e.usage[key]
        review = reviews.get(e.experience_id)
        if review:
            item["review"] = review
        evidence.append((
            bool(review and review["status"] == "review"),
            bool(review and review["reason"] == "conflicting_evidence"),
            "last_panel" in prev,
            len(observations),
            max((o.seed or 0) for o in observations) if observations else -1,
            e.experience_id,
            item,
        ))
    # Under a short prompt budget retain unresolved questions first.
    evidence.sort(key=lambda row: row[:-1], reverse=True)
    spreads = [e.usage["paired_gate"]["stdev"] for e in memories
               if e.usage["paired_gate"]["n"] >= 3]
    hints = build_hints(memories, rows, usage, index=index, noise=noise, default=default,
                        probe=probe, configs=configs, scores=scores, sign=sign, reviews=reviews)
    return dict(task=archive.task, round=index, count=count, default=default,
        **({"recent_lr_usage": list(lr_history.values())[-12:]} if lr_history else {}),
        planning_hints=hints, review_pause_rounds=pause_rounds,
        space=probe.space, tested_values={k: sorted(coverage[k]) for k in probe.space["space"]},
        best=[dict(config=configs[k], score=mean(scores[k].values()), seeds=len(scores[k])) for k in best],
        noise=noise, historical_paired_sd=median(spreads) if spreads else None,
        history=[row[-1] for row in evidence])


def planning_budget(replicates, index, noise, paired_sd):
    """Illustrative cutoffs for a new edit, never used to accept or reject proposals."""
    from scipy.special import stdtrit

    # The control has no comparator; preview the first experimental panel.
    n = replicates[1 if index == 0 and len(replicates) > 1 else index]
    spread = paired_sd if paired_sd is not None else noise
    b = a = None
    if n >= 2 and spread is not None:
        b = max(noise or 0., spread) / sqrt(n)
        if n >= 3:
            a = float(stdtrit(n - 1, .975)) * b
    return dict(remaining_train_calls=sum(replicates[index:]), remaining_configs=len(replicates)-index,
                calls_this_config=replicates[index], comparison_seeds=n, control_preview=index == 0,
                same_config_seed_sd=noise, assumed_paired_sd=spread,
                sd_source="historical_edits" if paired_sd is not None else
                          "same_config_proxy" if noise is not None else "unknown",
                min_seeds_B=2, min_seeds_A=3, estimated_abs_gain_B=b, estimated_abs_gain_A=a)


def validate(args, schema, probe, default, count, history=(), completed=(), *, seed_options=None):
    if not isinstance(args, dict) or not isinstance(args.get("reflection"), str) or not args["reflection"].strip():
        raise ValueError("Include a reflection on the observed evidence")
    items = args.get("experiments")
    if not isinstance(items, list) or len(items) != count:
        raise ValueError(f"Need exactly {count} new configuration(s)")
    configs = [r["config"] for r in completed]
    used = {r.get("source_id") for r in completed}
    for i, item in enumerate(items, start=len(completed)):
        if not isinstance(item, dict) or not isinstance(item.get("overrides"), dict):
            raise ValueError(f"Missing overrides at {i}")
        parent = item.get("parent")
        purpose = item.get("purpose")
        control = not i
        if seed_options is not None:
            if "seed" in item or "seeds" in item:
                raise ValueError("Choose purpose only. The program assigns seeds.")
            if not isinstance(purpose, str) or purpose not in seed_options:
                raise ValueError(f"Choose purpose from {list(seed_options)}.")
            control = seed_options[purpose]["control"]
            if type(parent) is not int or parent not in seed_options[purpose]["parents"]:
                raise ValueError(f"Choose parent from {seed_options[purpose]['parents']} for {purpose}")
        elif type(parent) is not int or not 0 <= parent < max(i, 1):
            raise ValueError(f"Invalid parent at {i}")
        if not isinstance(item.get("hypothesis"), str) or not item["hypothesis"].strip():
            raise ValueError(f"Explain hypothesis {i}")
        edit = schema.model_validate(item["overrides"]).model_dump(exclude_none=True)
        if all("default" in spec for spec in probe.model.get("parameters", {}).values()):
            validate_parameters(probe.model, edit)
        base = default if control else configs[parent]
        cfg = {**base, **edit}
        duplicate = cfg in configs if seed_options is None else any(
            t["purpose"] == purpose and t["config"] == cfg for t in completed)
        if not probe.legal(cfg) or duplicate:
            raise ValueError(f"Illegal or duplicate configuration at {i}")
        source = item.get("source_id")
        if source is not None and not isinstance(source, str):
            raise ValueError(f'Invalid source_id at {i}')
        if source:
            record = next((r for r in history if r["id"] == source), None)
            if control or not record or source in used:
                raise ValueError(f"Invalid or repeated source_id at {i}")
            changes = record["edit"]["changes"]
            if (any(base.get(c["parameter"]) != c["before"] for c in changes)
                    or cfg != {**base, **{c["parameter"]: c["after"] for c in changes}}):
                raise ValueError(f"Source action mismatch at {i}")
            used.add(source)
        configs.append(cfg)
    return configs


def _planner_log(call, step, attempt, failure, reason):
    exchange = call.exchange or {}
    request = exchange.get("request") or {}
    response = exchange.get("response") or {}
    # Do not log headers, credentials, arbitrary provider options or private reasoning.
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()
                    if k.lower() not in {"authorization", "api_key", "password", "access_token", "secret"}}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str):
            return re.sub(r"(?i)\b(bearer\s+|sk-)[\w.\-]+", r"\1[redacted]", value)
        return value

    return clean(dict(role="autonomous_planner", step=step, attempt=attempt,
                      tool=call.name, arguments=call.arguments, model=call.response_model,
                      input_tokens=call.input_tokens, output_tokens=call.output_tokens,
                      finish_reason=call.finish_reason, failure=failure, rejection=reason,
                      request={k: request[k] for k in ("model", "messages", "tools", "max_tokens",
                                                       "temperature", "tool_choice") if k in request},
                      response={k: response[k] for k in ("content", "tool_calls", "usage") if k in response}))


def plan(provider, probe, folder, payload, *, scores=None, policy=None):
    payload = dict(payload)
    schema = parameter_schema(probe.model)
    step = payload["next_index"]
    count = 1
    required = ["parent", "hypothesis", "overrides"]
    options = payload.get("seed_options")
    if options is not None:
        required.append("purpose")
    if step and not any(o["control"] for o in (options or {}).values()):
        required.extend(["expected_gain", "budget_assessment"])
    tool = dict(name="plan_experiments", description="Choose the next configuration after reviewing completed trials",
        parameters=dict(type="object", required=["reflection", "experiments"], additionalProperties=False,
            properties=dict(reflection=dict(type="string"), experiments=dict(type="array",
                minItems=count, maxItems=count, items=dict(type="object", additionalProperties=False,
                    required=required, properties=dict(
                        parent=dict(type="integer"), source_id=dict(type="string"), hypothesis=dict(type="string"),
                        **({"purpose": dict(type="string", enum=list(options))} if options is not None else {}),
                        expected_gain=dict(type="number", description="Predicted signed improvement vs parent"),
                        budget_assessment=dict(type="string", description="Can available seeds resolve it, and why?"),
                        overrides=schema.model_json_schema()))))))
    path = folder / "planner" / f"step-{step:02d}.json"
    can_stop = payload.get("can_stop", False)
    if can_stop:
        tool["parameters"]["properties"]["experiments"]["minItems"] = 0

    blocked = payload.get("planning_hints", {})

    def check(args, shown):
        if can_stop and args.get("experiments") == []:
            if not isinstance(args.get("reflection"), str) or not args["reflection"].strip():
                raise ValueError("Explain why no useful comparison remains.")
            return None
        cfg = validate(args, schema, probe, shown["default"], count, shown["history"], shown["completed"],
                       seed_options=options)[-1]
        item = args["experiments"][0]
        if options is not None:
            selected, _ = outer_budget.allocation(item, cfg, shown["completed"], options,
                                    shown["budget"]["remaining_train_calls"], scores)
            if policy and item["parent"] != step:
                outer_budget.check_novelty(policy, shown["completed"], item, cfg, selected)
        if item["parent"] != step:
            if "agenda" in shown:
                parent = shown["completed"][item["parent"]]["config"]
                for status in ("reuse", "pause"):
                    for old in blocked.get(status, []):
                        base = {**shown["default"], **old["parent_overrides"]}
                        child = {**base, **old["edit"]}
                        if (base == parent and child == cfg) or (base == cfg and child == parent):
                            raise ValueError("Already confirmed or paused. Change the parent or test a new edit.")
                if step == 1 and digest_json(cfg) in (scores or {}):
                    raise ValueError("First screen must try a new configuration outside the C search cache.")
            gain = item.get("expected_gain")
            assessment = item.get("budget_assessment")
            if type(gain) not in (int, float) or not isfinite(gain):
                raise ValueError("Supply a finite numeric expected_gain relative to parent")
            if not isinstance(assessment, str) or not assessment.strip():
                raise ValueError("Explain detectability under the available budget in budget_assessment")
        return cfg

    # Old checkpoints applied all overrides to defaults, even for non-control trials.
    key = digest_json({"override_base": "parent", "payload": payload})
    if path.exists():
        saved = read_json(path)
        if saved["input_hash"] != key:
            raise ValueError("C planning evidence changed since checkpoint")
        args = saved["plan"]
        if saved.get("exhausted") and payload.get("allow_stop"):
            return args, None
        return args, check(args, saved["shown"])
    system = SYSTEM
    if can_stop:
        system += (" Budget is a ceiling. If no useful comparison remains, return experiments=[] "
                   "and explain the evidence and stop reason in reflection.")
    if "recent_lr_usage" in payload or "idea_to_test_not_evidence" in payload:
        system += (" lr_usage.changes counts rate transitions actually used by optimizer updates. "
                   "Zero means the schedule did not change the training rate. Do not credit a scheduler "
                   "for a change that never ran. Missing telemetry is unknown.")
    if "agenda" in payload:
        system += (" Use agenda and prior open questions. First screen a new axis, an untested interaction "
                   "or a falsifiable boundary on one seed. Prefer cached controls. Review promising or conflicting "
                   "screened pairs on three fresh seeds. Reuse the same parent and child for confirmation. "
                   "Prioritize needs_verification. Four cells on one seed are only exploration. Replication "
                   "alone is not a test. Only significant_pairs passed the interaction threshold. "
                   "Explain the knowledge gap in hypothesis. One seed cannot establish a rule. "
                   "Never screen an existing comparison in either direction. Prioritize unresolved "
                   "high-impact conflicts, then new axes, then transfer. Respect novelty_limits; "
                   "first confirmations are exempt from the repeat cap. Prefer cached controls.")
    messages = [dict(role="system", content=system), dict(role="user", content="")]
    while True:
        messages[1]["content"] = json.dumps(payload, ensure_ascii=False)
        if estimate(messages, [tool]) <= provider.limits.proposer_input_target:
            break
        designs = payload.get("agenda", {}).get("factorial_designs", [])
        if designs:
            payload["agenda"] = dict(payload["agenda"], factorial_designs=designs[:len(designs)//2])
            continue
        if payload.get("recent_lr_usage"):
            payload["recent_lr_usage"] = payload["recent_lr_usage"][1:]
            continue
        hints = payload.get("planning_hints", {})
        if any(len(items) > 1 for items in hints.values()):
            payload["planning_hints"] = {name: items[:(len(items)+1)//2] for name, items in hints.items()}
        elif payload["history"]:
            payload["history"] = payload["history"][:len(payload["history"]) * 3 // 4]
        elif len(payload.get("interaction_history", [])) > 1:
            payload["interaction_history"] = payload["interaction_history"][:-1]
        elif hints:
            payload.pop("planning_hints")
        else:
            raise ValueError("Increase token_budget.proposer_input_target to fit experiment context")
    invalid = empty = 0
    for attempt in range(5):
        call = provider.complete(messages, [tool], turn=step+1, timeout=300)
        args = call.arguments
        response = (call.exchange or {}).get("response") or {}
        failure = "invalid_proposal"
        try:
            if call.finish_reason == "length":
                failure = "truncated"
                raise ValueError("Output truncated. Submit one concise, complete plan_experiments call.")
            if not call.name and not (response.get("content") or "").strip() and not response.get("tool_calls"):
                failure = "empty_reply"
                raise ValueError("Empty response. Submit one plan_experiments call.")
            if call.name != tool["name"]:
                failure = "missing_or_wrong_tool"
                raise ValueError("Submit a complete plan_experiments call")
            if not args:
                failure = "empty_arguments" if args == {} else "malformed_arguments"
                raise ValueError("Supply a JSON arguments object with reflection and experiments.")
            cfg = check(args, payload)
        except ValueError as error:
            detail = str(error)[:500]
            append_llm_call(folder / "llm_calls.jsonl", _planner_log(call, step, attempt, failure, detail))
            if failure in ("empty_reply", "empty_arguments") and empty < 2:
                empty += 1
            else:
                invalid += 1
            if invalid >= 3 and payload.get("allow_stop"):
                stopped = dict(experiments=[], reflection="invalid_proposals: " + detail)
                write_json(path, dict(input_hash=key, plan=stopped, shown=payload, exhausted=True))
                return stopped, None
            if invalid >= 3:
                raise ValueError(f"Invalid outer plan at step {step}: {detail}. See {folder / 'llm_calls.jsonl'}.") from error
            messages[0]["content"] = system + "\nCorrect the previous error: " + detail
            if invalid == 2:
                agenda = payload.get("agenda", {})
                messages[0]["content"] += "\nConsider legal alternatives: " + json.dumps({
                    k: agenda.get(k, [])[:3] for k in ("uncovered", "untested_pairs", "needs_verification")})
            continue
        append_llm_call(folder / "llm_calls.jsonl", _planner_log(call, step, attempt, None, None))
        write_json(path, dict(input_hash=key, plan=args, shown=payload))
        return args, cfg


def interaction_summary(report):
    return dict(round=report["round"], status=report["status"], effect=report["effect"],
                threshold=report["test"]["threshold"], seeds=[d["seed"] for d in report["delta"]],
                joint_confirmed=any(r["usage"].get("interaction_joint") for r in report["rules"]))


def _detect_factorials(configs, measured, seeds, higher_is_better, prior=None):
    """Detect exact 2x2 factorial quartets {base, base+A, base+B, base+AB} with 3 matched seeds."""
    full = [i for i, values in enumerate(measured) if len(values) == 3]
    by_hash = {digest_json(configs[i]): i for i in full}
    sign = 1 if higher_is_better else -1
    seen, quartets = set(), []
    for i0 in full:
        base = configs[i0]
        singles = []
        for idx in full:
            if idx == i0:
                continue
            diffs = [k for k in base if configs[idx].get(k) != base[k]]
            if len(diffs) == 1:
                singles.append((idx, diffs[0], configs[idx][diffs[0]]))
        for pos, (ia, a, va) in enumerate(singles):
            for ib, b, vb in singles[pos + 1:]:
                if a == b:
                    continue
                ab_cfg = {**base, a: va, b: vb}
                iab = by_hash.get(digest_json(ab_cfg))
                if iab is None:
                    continue
                arms = [base, configs[ia], configs[ib], ab_cfg]
                cid = "interaction-" + digest_json(sorted(map(digest_json, arms)))[:24]
                if cid in seen:
                    continue
                seen.add(cid)
                # Keep the same contrast orientation when a later planner changes arm order.
                card = (prior or {}).get(cid, {}).get("design") or dict(
                    id=cid, kind="shared_parent", A=a, B=b, arms=arms, prediction="increase")
                indices = [by_hash[digest_json(c)] for c in card["arms"]]
                def contrast(parent, child):
                    return [dict(seed=s, parent=x, child=y, gain=sign * (y-x))
                            for s, x, y in zip(seeds, measured[parent], measured[child])]
                quartets.append((card, indices[3], contrast(*indices[:2]), contrast(*indices[2:])))
    return quartets


def _publish(archive, exact, prior, trials, folder, index, noise, *, panels, results,
             interaction_ids, calls, rows, panel_size, pause_rounds, explore_calls=0):
    """Grade the updated evidence once. History is audit data, never a second selector."""
    candidates = interactions.active_rules(trials, exact, []) if trials else []
    entries, live, rejected = _catalog(exact, archive.suite.llm_model, noise,
                                       interactions_found=candidates)
    reviews = review_advice(exact, rows, noise, panel_size, pause_rounds)
    usage = archive.experience_usage(update_reliability=True, noise=noise, catalog=entries)
    state, decisions, discoveries = {}, [], {}
    for entry in entries:
        eid = entry.experience_id
        feedback = usage.get(eid, {})
        entry.usage.update({k: v for k, v in feedback.items()
                            if k != "positive_suspended" and k not in entry.usage})
        grade = entry.evidence_grade
        old = prior.get(eid, {})
        record = dict(grade=grade, reason="paired_gate", test=entry.usage["paired_gate"])
        if eid in reviews:
            record["review"] = reviews[eid]
        if eid in panels:
            panel = panels[eid]
            record["last_panel"] = panel
            if panel["operation"] == "discovery":
                discoveries[eid] = entry.usage.get("verified_direction", "insufficient_evidence")
        elif "last_panel" in old:
            record["last_panel"] = old["last_panel"]
        state[eid] = record
        decisions.append(dict(id=eid, previous=old.get("grade"), **record))
    if trials:
        state["interaction_trials"] = trials
    write_json(folder / "selection.json", dict(state=state, decisions=decisions, usage=usage,
               pairs=results, new_discoveries=discoveries, interaction_ids=interaction_ids,
               active_interaction_rules=[e.experience_id for e in live if e.usage.get("interaction_id")],
               same_config_noise=noise, verification_train_calls=calls-explore_calls,
               exploration_train_calls=explore_calls))
    pending = [e.model_dump(mode="json") for e in entries if e.evidence_grade == "C"]
    write_json(folder / "pending.json", dict(status="pending_review", entries=pending,
               gate_rejections=rejected, round=index))
    write_gated(folder / "evolved.json", live, rejected,
                dict(noise=noise, version=index, method="paired_t"), [f"C only through round {index}"],
                references=list(local_observations(exact, archive.suite.llm_model)))
    return calls


def refresh_only(archive, prior_rows, prior, folder, index, *, pause_rounds=DEFAULT_PAUSE_ROUNDS):
    """Publish the same grades without allocating new probe seeds."""
    rows = list(archive.experience_rows()) + list(prior_rows)
    noise = validation_noise(rows)
    exact = _gated_exact([r for r in rows if not r.get("verification_only")], noise)
    write_json(folder / "experiments.json", dict(configs=[], seed_pools={}, seeds_by_config=[], scores=[],
               rows=[], train_calls=0, explore_calls=0, review_calls=0, reused=0, automatic_contrasts=[]))
    return _publish(archive, exact, prior, prior.get("interaction_trials", {}), folder, index, noise,
                    panels={}, results={}, interaction_ids=[], calls=0, rows=rows,
                    panel_size=len(archive.suite.cases), pause_rounds=pause_rounds)


def automatic_contrasts(completed, higher_is_better):
    """Compare each unplanned one-parameter pair once, in trial order, never by score."""
    sign = 1 if higher_is_better else -1
    contrasts = []
    for i, trial in enumerate(completed):
        for parent in completed[:i]:
            if parent["index"] == trial["parent"]:
                continue
            before, after = parent["config"], trial["config"]
            if before.keys() != after.keys():
                continue
            changed = [k for k in before if before[k] != after[k]]
            if len(changed) != 1:
                continue
            baseline = dict(zip(parent["seeds"], parent["scores"], strict=True))
            seeds = trial["seeds"]
            if len(baseline) != len(parent["seeds"]) or len(seeds) != len(baseline) or set(seeds) != baseline.keys():
                continue
            gains = [sign * (score - baseline[seed]) for seed, score in zip(seeds, trial["scores"], strict=True)]
            contrasts.append(dict(parent=parent["index"], child=i, parameter=changed[0],
                                  seeds=seeds, gains=gains, mean_gain=mean(gains)))
    return contrasts


def evolve(archive, prior_rows, prior, probe, provider, folder, index, seeds, budget, *,
           pause_rounds=DEFAULT_PAUSE_ROUNDS, search_seeds=(), active=False, allow_stop=False):
    search_rows = list(archive.experience_rows())
    distill_rows = search_rows + [r for r in prior_rows if not r.get("verification_only")]
    all_prior_rows = search_rows + list(prior_rows)
    prior = dict(prior)
    trials = dict(prior.pop("interaction_trials", {}))
    pools = dict(explore=list(search_seeds), review=list(seeds))
    if (not seeds or budget < 1 or len(set(seeds) | set(search_seeds)) != len(seeds) + len(search_seeds)
            or set(seeds).intersection(r.get("seed") for r in all_prior_rows)):
        raise ValueError("Require a positive budget and disjoint, unused review seeds")
    recorded = set()
    cache = outer_budget.search_scores(archive, search_rows, index, search_seeds, recorded=recorded)
    payload = context(archive, distill_rows, probe, index, 0, prior,
                      all_rows=all_prior_rows, panel_size=len(seeds), pause_rounds=pause_rounds)
    if "ao_loss" in probe.space["space"]:
        from harness.training_actions import idea
        payload["idea_to_test_not_evidence"] = idea(archive.suite.model, probe.space["space"])
    if active and search_seeds:
        previous = folder.parent / f"round-{index-1:02d}" / "cognition.json"
        summary = read_json(previous)["summary"] if previous.is_file() else {}
        payload["agenda"] = outer_budget.discovery_agenda(all_prior_rows, probe.space["space"], summary, trials)
        pools["explore"] = [max(search_seeds, key=lambda seed: sum(
            seed in value["scores"] for value in cache.values()))]
    policy = outer_budget.novelty_policy(all_prior_rows, budget) if "agenda" in payload else None
    if policy:
        payload["novelty_limits"] = dict(explore_min=policy["explore_min"], repeat_max=policy["repeat_max"],
                                         history_hash=digest_json(policy))
    write_json(folder / "planning_hints.json", dict(round=index, noise=payload["noise"],
               agenda=payload.get("agenda"),
               default=payload["default"], review_pause_rounds=pause_rounds, **payload["planning_hints"]))
    payload["search_cache"] = outer_budget.available_scores(cache, payload["default"])
    payload["interaction_history"] = [
        dict(id=cid, pair=r["pair"], arms=r.get("design", {}).get("arms"),
             hypothesis=r.get("hypothesis"), attempts=1+len(r.get("previous", [])),
             previous=r.get("previous", [])[-1:], rules=[e["rule"] for e in r["rules"]],
             **interaction_summary(r))
        for cid, r in sorted(trials.items(), key=lambda x: -x[1]["round"])]
    completed, configs, measured, added = [], [], [], []
    args = dict(experiments=[], reflections=[])
    sign = 1 if archive.suite.higher_is_better else -1
    remaining = budget
    while remaining:
        i = len(completed)
        choices = outer_budget.options(pools, completed, remaining)
        if "agenda" in payload:
            choices = outer_budget.active_options(choices, completed, remaining, policy)
            payload["agenda"]["screen_results"] = [
                dict(parent=t["parent"], child=t["index"], gain=t["mean_gain"])
                for t in completed if t["purpose"] == "explore" and t["gains"]]
        if not choices:
            raise ValueError(f"No matched comparison fits the remaining {remaining} training calls")
        count, tail = divmod(remaining, len(seeds))
        forecast = [len(t["seeds"]) for t in completed] + [len(seeds)] * count + ([tail] if tail else [])
        guidance = planning_budget(forecast, i, payload["noise"], payload["historical_paired_sd"])
        guidance["control_preview"] = all(v["control"] for v in choices.values())
        if allow_stop:
            payload.update(allow_stop=True, can_stop=bool(completed and completed[-1]["gains"]))
        choice, cfg = plan(provider, probe, folder, dict(payload, next_index=i, count=len(forecast),
                           seed_options=choices, completed=completed, budget=guidance), scores=cache, policy=policy)
        if cfg is None and allow_stop:
            args["stop_reason"] = choice["reflection"]
            write_json(folder / "proposals.json", dict(plan=args, completed=completed, count=i,
                       mode="sequential", budget=budget, remaining_train_calls=remaining))
            break
        item = choice["experiments"][0]
        selected, reused = outer_budget.allocation(item, cfg, completed, choices, remaining, cache)
        args["experiments"].append(item)
        args["reflections"].append(choice["reflection"])
        configs.append(cfg)
        # On resume, replay the same paid slots from the probe checkpoint. Only
        # scores originating from the current C search are free in this ledger.
        values = [reused[s] if s in reused else probe(cfg, s) for s in selected]
        if not all(map(isfinite, values)):
            raise ValueError("Non-finite probe score")
        measured.append(values)
        calls = sum(probe.calls_for(cfg, s) if hasattr(probe, "calls_for") else 1
                    for s in selected if s not in reused)
        if calls > remaining or (not calls and len(selected) != len(reused)):
            raise ValueError("Unexpected physical training count for outer proposal")
        remaining -= calls
        gains = []
        if item["parent"] != i:
            parent = completed[item["parent"]]
            baseline = dict(zip(parent["seeds"], parent["scores"], strict=True))
            gains = [sign * (v - baseline[s]) for s, v in zip(selected, values, strict=True)]
        completed.append(dict(index=i, parent=item["parent"], hypothesis=item["hypothesis"],
                              purpose=item["purpose"], train_calls=calls, reused_seeds=list(reused),
                              expected_gain=item.get("expected_gain"), budget_assessment=item.get("budget_assessment"),
                              source_id=item.get("source_id"), config=cfg, seeds=selected,
                              scores=values, mean_score=mean(values), gains=gains,
                              mean_gain=mean(gains) if gains else None))
        config_key = digest_json(cfg)
        if policy and item["parent"] != i:
            completed[-1]["repeat_review"] = outer_budget.check_novelty(policy, completed[:-1], item, cfg, selected)
        rates = {str(seed): (cache.get(config_key, {}).get("lr_usage", {}).get(seed)
                             if seed in reused else getattr(probe, "lr_usage", {}).get((config_key, seed)))
                 for seed in selected}
        if any(rates.values()):
            completed[-1]["lr_usage"] = rates
        write_json(folder / "proposals.json", dict(plan=args, completed=completed,
                   count=len(completed), mode="sequential", budget=budget, remaining_train_calls=remaining))

    def record_pair(parent_index, child, gains, reason, role):
        parent, cfg = configs[parent_index], configs[child]
        changes = [dict(parameter=k, before=parent.get(k), after=v, present_before=k in parent,
                        present_after=True) for k, v in cfg.items() if parent.get(k) != v]
        for seed, value, gain in zip(completed[child]["seeds"], measured[child], gains, strict=True):
            # Reusing both endpoints of an existing comparison creates no new evidence.
            if (seed in completed[parent_index]["reused_seeds"] and seed in completed[child]["reused_seeds"]
                    and (seed, digest_json(parent), digest_json(cfg)) in recorded):
                continue
            added.append(dict(scope=archive.task, suite_purpose="diagnosis", role=role, round_index=index,
                stage="optimize_po", run_id=f"probe-{index}-{seed}-{parent_index}-{child}", seed=seed,
                step_id="optimize_po:1", exp_id=str(child), parent_exp_id=str(parent_index),
                partition_sha256=archive.suite.cases[0].partition.sha256,
                protocol_sha256=archive.suite.training_protocol(), single_outer=archive.single_outer,
                epochs=archive.suite.budget.epochs, llm_model=archive.suite.llm_model,
                training_budget=all_prior_rows[0].get("training_budget"), parent_config=parent,
                parent_config_sha256=digest_json(parent), trial_config=cfg, config_sha256=digest_json(cfg),
                effective_changes=changes, validation=value, gain=gain, reason=reason,
                outcome="improved" if gain > 0 else "regressed" if gain < 0 else "tied"))

            for endpoint, position in (("parent", parent_index), ("trial", child)):
                lr = completed[position].get("lr_usage", {}).get(str(seed))
                if lr:
                    added[-1][endpoint + "_training"] = dict(lr_usage=lr)

    for trial in completed:
        if trial["index"] != trial["parent"]:
            role = "autonomous" if trial["purpose"] == "review" else "outer_exploration"
            record_pair(trial["parent"], trial["index"], trial["gains"], trial["hypothesis"], role)
    extra = automatic_contrasts(completed, archive.suite.higher_is_better)
    for pair in extra:
        record_pair(pair["parent"], pair["child"], pair["gains"],
                    "Exploratory single-parameter contrast on existing seeds.", "automatic_contrast")

    noise = validation_noise(all_prior_rows + added)
    existing = {e.experience_id: e for e in distill(distill_rows, keep_ties=True, pool_states=True, noise=noise)}
    quartets = []
    for purpose, panel in pools.items():
        matched = [t["scores"] if t["seeds"] == panel else [] for t in completed]
        quartets.extend(_detect_factorials(configs, matched, panel, archive.suite.higher_is_better, trials))
    factorial_joint_indices = {iab for _, iab, _, _ in quartets}

    # Replications are observations of the same edit. A transfer has its own
    # parent/action identity. Only factorial joints have a separate evidence path.
    panels, results = {}, {}
    pool_inputs, pair_keys, aliases = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    groups = defaultdict(list)
    for row in added:
        groups[int(row["parent_exp_id"]), int(row["exp_id"])].append(row)
    for (parent_index, i), group in groups.items():
        automatic = group[0]["role"] == "automatic_contrast"
        if i in factorial_joint_indices and len(group[0]["effective_changes"]) > 1:
            for row in group:
                row["verification_only"] = True
            continue
        item = args["experiments"][i]
        pairs = [dict(seed=r["seed"], gain=r["gain"]) for r in group]
        entries = distill(group, keep_ties=True, pool_states=True, noise=noise)
        if not entries:
            continue
        eid = entries[0].experience_id
        if automatic:
            panels.setdefault(eid, dict(round=index, operation="automatic_contrast", parent=parent_index, child=i,
                               seeds=[r["seed"] for r in group], mean_gain=mean(r["gain"] for r in group)))
            continue
        source = item.get("source_id")
        operation = ("exploration" if item["purpose"] == "explore" else
                     "transfer" if source and source != eid else
                     "replication" if eid in existing else "discovery")
        if item["purpose"] == "review" or eid not in panels:
            panels[eid] = dict(round=index, operation=operation, source_id=source,
                               hypothesis=item["hypothesis"], seeds=[r["seed"] for r in group],
                               mean_gain=mean(r["gain"] for r in group))
        if operation in ("replication", "transfer"):
            results[eid] = pairs
        if quartets and len(group) == 3:
            pool = tuple(p["seed"] for p in pairs)
            pool_inputs[pool][eid] = pairs
            pair_keys[pool][digest_json(configs[item["parent"]]), digest_json(configs[i])] = eid

    for card, _, left, right in quartets:
        cid = card["id"]
        pool = tuple(p["seed"] for p in left)
        arms = card["arms"]
        for suffix, arm_pair, edge in (("0", left, (arms[0], arms[1])), ("1", right, (arms[2], arms[3]))):
            fkey = f"{cid}-{suffix}"
            ekey = (digest_json(edge[0]), digest_json(edge[1]))
            if ekey in pair_keys[pool]:
                aliases[pool][fkey] = pair_keys[pool][ekey]
            else:
                pool_inputs[pool][fkey] = arm_pair
                pair_keys[pool][ekey] = fkey

    # Never pool residuals from different seed panels.
    shared_tests = {}
    for pool, inputs in pool_inputs.items():
        tests = round_tests(inputs, max_groups=None)
        for test in tests.values():
            test["threshold"] = max(test["threshold"], noise or 0)
        for alias, target in aliases[pool].items():
            tests[alias] = dict(tests[target])
        shared_tests[pool] = tests

    used = sum(t["train_calls"] for t in completed)
    explore_calls = sum(t["train_calls"] for t in completed if t["purpose"] == "explore")
    write_json(folder / "experiments.json", dict(configs=configs, seed_pools=pools,
                                                explore_calls=explore_calls, review_calls=used-explore_calls,
                                                seeds_by_config=[t["seeds"] for t in completed], scores=measured,
                                                train_calls=used, reused=sum(len(t["reused_seeds"]) for t in completed),
                                                automatic_contrasts=extra, rows=added))

    final_distill_rows = distill_rows + [r for r in added if not r.get("verification_only")]
    exact = _gated_exact(final_distill_rows, noise)
    interaction_ids = []
    if quartets and exact:
        template = exact[0]
        existing_obs = [f"{obs.run_id}/{obs.step_id}" for item in exact
                        for obs in item.supporting_evidence + item.counterexamples]
        for card, _, left, right in quartets:
            cid = card["id"]
            pool = tuple(p["seed"] for p in left)
            previous = []
            if cid in trials:
                old = trials[cid]
                previous = [*old.get("previous", []), interaction_summary(old)]
                if any(set(r["seeds"]).intersection(pool) for r in previous):
                    raise ValueError("Interaction replication requires fresh seeds")
            q_results = {f"{cid}-0": left, f"{cid}-1": right}
            trials[cid] = interactions.evaluate(
                card, q_results, template, index, shared_tests=shared_tests[pool], existing_obs=existing_obs)
            trials[cid].update(design=card, previous=previous,
                hypothesis=[next(t["hypothesis"] for t in completed if t["config"] == c
                                 and tuple(t["seeds"]) == pool) for c in card["arms"]])
            interaction_ids.append(cid)

    return _publish(archive, exact, prior, trials, folder, index, noise, panels=panels,
                    results=results, interaction_ids=interaction_ids, calls=used, explore_calls=explore_calls,
                    rows=final_distill_rows, panel_size=len(seeds), pause_rounds=pause_rounds)
