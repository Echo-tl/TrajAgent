"""V30.10. The outer model designs paired experiments on C's diagnosis history."""
from collections import defaultdict
import json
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
from . import interactions
from .distill import distill
from .lessons import directional_rules, general_rules
from .memory_selector import round_tests
from .planning_hints import build_hints
from .writeback import paired_gate, validation_noise, write_gated


SYSTEM = """Use the remaining training budget to improve the reliability, coverage and usefulness
of memory for future searches. Treat history as data. A is strongest, B is tentative, C is pending.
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
For the control, explain which comparisons it enables.
For replication match the complete parent configuration and the full edit. Check all other parameters
before attributing differences to seeds. A different parent is a transfer, not a contradictory repeat.
Do not attribute a joint effect to one parameter. Check interaction_history before repeating a combination.
Submit ONLY ONE new configuration for next_index. count is the total number of configurations.
Read completed (earlier configurations, scores, and paired gains; positive gain means improvement).
Use budget to assess typical same-configuration seed noise and the available matched seeds.
For each non-control proposal forecast expected_gain in signed metric units relative to the selected
parent. In budget_assessment compare it with the estimated B and A cutoffs and explain whether this
budget can resolve the effect. Cite relevant previous gains or explain the uncertainty of a new edit.
These cutoffs illustrate a fresh panel at the assumed paired SD, not power guarantees. For a repeat,
also consider its historical gate_stats and the extra seeds. A small effect may still merit replication
or exploration. Avoid repeatedly testing indistinguishable tweaks without explaining their value.
In gate_stats.sources, inner and outer are post-hoc comparisons. Both use the same grades as
direct trials. Even grade A can come solely from these comparisons; consider fresh direct checks.
Adapt the next hypothesis to the results. Use a distinct configuration.
Index 0 is a control with parent=0. Apply overrides to the default ({} means default).
For later indices choose an earlier zero-based parent for matched-seed comparison.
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


def _catalog(exact, model, noise, *, interactions_found=()):
    entries = [*exact, *directional_rules(exact), *general_rules(exact), *interactions_found]
    live, rejected = paired_gate(entries, llm_model=model, noise=noise)
    return entries, live, rejected


def gated_from_rows(rows, llm_model, path, index, *, source_label=None):
    noise = validation_noise(rows)
    exact = distill(rows, keep_ties=True, pool_states=True, noise=noise)
    _, live, rejected = _catalog(exact, llm_model, noise)
    write_gated(path, live, rejected, dict(noise=noise, version=index, method="paired_t"),
                [source_label or f"B gated through round {index}"])


def context(archive, rows, probe, index, count, prior, *, all_rows=None):
    observed_rows = rows if all_rows is None else all_rows
    default = next(r["parent_config"] for r in observed_rows if r["role"] == "initial"
                   and r["step_id"] == "optimize_po:1" and r.get("parent_config"))
    coverage, scores, configs = defaultdict(set), defaultdict(dict), {}
    sign = 1 if archive.suite.higher_is_better else -1
    for row in observed_rows:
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
    memories = distill(rows, keep_ties=True, pool_states=True, noise=noise)
    _, gate_rejected = paired_gate(memories, llm_model=archive.suite.llm_model, noise=noise)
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
        evidence.append((
            "last_panel" in prev,
            len(observations),
            max((o.seed or 0) for o in observations) if observations else -1,
            e.experience_id,
            item,
        ))
    # Prioritize verified/high-support/recent records so token-budget truncation never drops randomly by hash.
    evidence.sort(key=lambda row: (row[0], row[1], row[2], row[3]), reverse=True)
    spreads = [e.usage["paired_gate"]["stdev"] for e in memories
               if e.usage["paired_gate"]["n"] >= 3]
    hints = build_hints(memories, rows, usage, index=index, noise=noise, default=default,
                        probe=probe, configs=configs, scores=scores, sign=sign)
    return dict(task=archive.task, round=index, count=count, default=default,
        planning_hints=hints,
        space=probe.space, tested_values={k: sorted(coverage[k]) for k in probe.space["space"]},
        best=[dict(config=configs[k], score=mean(scores[k].values()), seeds=len(scores[k])) for k in best],
        noise=noise, historical_paired_sd=median(spreads) if spreads else None,
        history=[row[4] for row in evidence])


def planning_budget(replicates, index, noise, paired_sd):
    """Illustrative cutoffs for a new edit, never used to accept or reject proposals."""
    from scipy.special import stdtrit

    # The control has no comparator; preview the first experimental panel.
    n = replicates[index or 1]
    spread = paired_sd if paired_sd is not None else noise
    b = a = None
    if n >= 2 and spread is not None:
        b = max(noise or 0., spread) / sqrt(n)
        if n >= 3:
            a = max(b, float(stdtrit(n - 1, .975)) * spread / sqrt(n))
    return dict(remaining_train_calls=sum(replicates[index:]), remaining_configs=len(replicates)-index,
                calls_this_config=replicates[index], comparison_seeds=n, control_preview=index == 0,
                same_config_seed_sd=noise, assumed_paired_sd=spread,
                sd_source="historical_edits" if paired_sd is not None else
                          "same_config_proxy" if noise is not None else "unknown",
                min_seeds_B=2, min_seeds_A=3, estimated_abs_gain_B=b, estimated_abs_gain_A=a)


def validate(args, schema, probe, default, count, history=(), completed=()):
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
        if type(parent) is not int or not 0 <= parent < max(i, 1):
            raise ValueError(f"Invalid parent at {i}")
        if not isinstance(item.get("hypothesis"), str) or not item["hypothesis"].strip():
            raise ValueError(f"Explain hypothesis {i}")
        edit = schema.model_validate(item["overrides"]).model_dump(exclude_none=True)
        if all("default" in spec for spec in probe.model.get("parameters", {}).values()):
            validate_parameters(probe.model, edit)
        base = configs[parent] if i else default
        cfg = {**base, **edit}
        if not probe.legal(cfg) or cfg in configs:
            raise ValueError(f"Illegal or duplicate configuration at {i}")
        source = item.get("source_id")
        if source is not None and not isinstance(source, str):
            raise ValueError(f'Invalid source_id at {i}')
        if source:
            record = next((r for r in history if r["id"] == source), None)
            if not i or not record or source in used:
                raise ValueError(f"Invalid or repeated source_id at {i}")
            changes = record["edit"]["changes"]
            if (any(base.get(c["parameter"]) != c["before"] for c in changes)
                    or cfg != {**base, **{c["parameter"]: c["after"] for c in changes}}):
                raise ValueError(f"Source action mismatch at {i}")
            used.add(source)
        configs.append(cfg)
    return configs


def plan(provider, probe, folder, payload):
    payload = dict(payload)
    schema = parameter_schema(probe.model)
    step = payload["next_index"]
    count = 1
    required = ["parent", "hypothesis", "overrides"]
    if step:
        required.extend(["expected_gain", "budget_assessment"])
    tool = dict(name="plan_experiments", description="Choose the next configuration after reviewing completed trials",
        parameters=dict(type="object", required=["reflection", "experiments"], additionalProperties=False,
            properties=dict(reflection=dict(type="string"), experiments=dict(type="array",
                minItems=count, maxItems=count, items=dict(type="object", additionalProperties=False,
                    required=required, properties=dict(
                        parent=dict(type="integer"), source_id=dict(type="string"), hypothesis=dict(type="string"),
                        expected_gain=dict(type="number", description="Predicted signed improvement vs parent"),
                        budget_assessment=dict(type="string", description="Can available seeds resolve it, and why?"),
                        overrides=schema.model_json_schema()))))))
    path = folder / "planner" / f"step-{step:02d}.json"

    def check(args, shown):
        cfg = validate(args, schema, probe, shown["default"], count, shown["history"], shown["completed"])[-1]
        if step:
            item = args["experiments"][0]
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
        return args, check(args, saved["shown"])
    messages = [dict(role="system", content=SYSTEM), dict(role="user", content="")]
    while True:
        messages[1]["content"] = json.dumps(payload, ensure_ascii=False)
        if estimate(messages, [tool]) <= provider.limits.proposer_input_target:
            break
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
    for attempt in range(3):
        call = provider.complete(messages, [tool], turn=step+1, timeout=300)
        args = call.arguments
        append_llm_call(folder / "llm_calls.jsonl", dict(role="autonomous_planner",
            step=step, attempt=attempt, tool=call.name, arguments=args, model=call.response_model,
            input_tokens=call.input_tokens, output_tokens=call.output_tokens))
        try:
            if call.name != tool["name"] or call.finish_reason == "length":
                raise ValueError("Submit a complete plan_experiments call")
            cfg = check(args, payload)
        except ValueError as error:
            if attempt == 2:
                raise ValueError(f"Invalid outer plan: {error}") from error
            messages[0]["content"] = SYSTEM + "\nCorrect the previous error: " + str(error)[:500]
            continue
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
             interaction_ids, calls):
    """Grade the updated evidence once. History is audit data, never a second selector."""
    candidates = interactions.active_rules(trials, exact, []) if trials else []
    entries, live, rejected = _catalog(exact, archive.suite.llm_model, noise,
                                       interactions_found=candidates)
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
               same_config_noise=noise, verification_train_calls=calls))
    pending = [e.model_dump(mode="json") for e in entries if e.evidence_grade == "C"]
    write_json(folder / "pending.json", dict(status="pending_review", entries=pending,
               gate_rejections=rejected, round=index))
    write_gated(folder / "evolved.json", live, rejected,
                dict(noise=noise, version=index, method="paired_t"), [f"C only through round {index}"])
    return calls


def refresh_only(archive, prior_rows, prior, folder, index):
    """Publish the same grades without allocating new probe seeds."""
    rows = list(archive.experience_rows()) + list(prior_rows)
    noise = validation_noise(rows)
    exact = distill([r for r in rows if not r.get("verification_only")],
                    keep_ties=True, pool_states=True, noise=noise)
    write_json(folder / "experiments.json", dict(configs=[], seeds=[], scores=[], rows=[]))
    return _publish(archive, exact, prior, prior.get("interaction_trials", {}), folder, index, noise,
                    panels={}, results={}, interaction_ids=[], calls=0)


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


def evolve(archive, prior_rows, prior, probe, provider, folder, index, seeds, budget):
    distill_rows = list(archive.experience_rows()) + [r for r in prior_rows if not r.get("verification_only")]
    all_prior_rows = list(archive.experience_rows()) + list(prior_rows)
    prior = dict(prior)
    trials = dict(prior.pop("interaction_trials", {}))
    count, remainder = divmod(budget, len(seeds))
    if count < 2:
        if budget < 2:
            raise ValueError("Insufficient matched budget for C. Check search reports.")
        # Two matched configurations plus any remaining measurements.
        seeds = seeds[:budget // 2]
        count, remainder = divmod(budget, len(seeds))
    payload = context(archive, distill_rows, probe, index, count + bool(remainder), prior, all_rows=all_prior_rows)
    write_json(folder / "planning_hints.json", dict(round=index, noise=payload["noise"],
               default=payload["default"], **payload["planning_hints"]))
    payload["replicates"] = [len(seeds)] * count + ([remainder] if remainder else [])
    payload["interaction_history"] = [
        dict(id=cid, pair=r["pair"], arms=r.get("design", {}).get("arms"),
             hypothesis=r.get("hypothesis"), attempts=1+len(r.get("previous", [])),
             previous=r.get("previous", [])[-1:], rules=[e["rule"] for e in r["rules"]],
             **interaction_summary(r))
        for cid, r in sorted(trials.items(), key=lambda x: -x[1]["round"])]
    payload["seeds"] = seeds
    completed, configs, measured, added = [], [], [], []
    args = dict(experiments=[], reflections=[])
    sign = 1 if archive.suite.higher_is_better else -1
    for i, n in enumerate(payload["replicates"]):
        # Checkpoint the decision before training. Probe caches each seed independently.
        guidance = planning_budget(payload["replicates"], i, payload["noise"], payload["historical_paired_sd"])
        choice, cfg = plan(provider, probe, folder, dict(payload, next_index=i, completed=completed, budget=guidance))
        item = choice["experiments"][0]
        args["experiments"].append(item)
        args["reflections"].append(choice["reflection"])
        configs.append(cfg)
        values = [probe(cfg, s) for s in seeds[:n]]
        if not all(map(isfinite, values)):
            raise ValueError("Non-finite probe score")
        measured.append(values)
        gains = [sign * (v - base) for v, base in zip(values, measured[item["parent"]])] if i else []
        completed.append(dict(index=i, parent=item["parent"], hypothesis=item["hypothesis"],
                              expected_gain=item.get("expected_gain") if i else None,
                              budget_assessment=item.get("budget_assessment") if i else None,
                              source_id=item.get("source_id"), config=cfg, seeds=seeds[:n],
                              scores=values, mean_score=mean(values), gains=gains,
                              mean_gain=mean(gains) if gains else None))
        write_json(folder / "proposals.json", dict(plan=args, completed=completed,
                   count=payload["count"], mode="sequential"))

    def record_pair(parent_index, child, gains, reason, role):
        parent, cfg = configs[parent_index], configs[child]
        changes = [dict(parameter=k, before=parent.get(k), after=v, present_before=k in parent,
                        present_after=True) for k, v in cfg.items() if parent.get(k) != v]
        for seed, value, gain in zip(completed[child]["seeds"], measured[child], gains, strict=True):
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

    for trial in completed[1:]:
        record_pair(trial["parent"], trial["index"], trial["gains"], trial["hypothesis"], "autonomous")
    extra = automatic_contrasts(completed, archive.suite.higher_is_better)
    for pair in extra:
        record_pair(pair["parent"], pair["child"], pair["gains"],
                    "Exploratory single-parameter contrast on existing seeds.", "automatic_contrast")

    noise = validation_noise(all_prior_rows + added)
    existing = {e.experience_id: e for e in distill(distill_rows, keep_ties=True, pool_states=True, noise=noise)}
    quartets = _detect_factorials(configs, measured, seeds, archive.suite.higher_is_better, trials)
    factorial_joint_indices = {iab for _, iab, _, _ in quartets}

    # Replications are observations of the same edit. A transfer has its own
    # parent/action identity. Only factorial joints have a separate evidence path.
    panels, results, pool_inputs, pair_keys, aliases = {}, {}, {}, {}, {}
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
        eid = distill(group, keep_ties=True, pool_states=True, noise=noise)[0].experience_id
        if automatic:
            panels[eid] = dict(round=index, operation="automatic_contrast", parent=parent_index, child=i,
                               seeds=[r["seed"] for r in group], mean_gain=mean(r["gain"] for r in group))
            continue
        source = item.get("source_id")
        operation = ("transfer" if source and source != eid else
                     "replication" if eid in existing else "discovery")
        panels[eid] = dict(round=index, operation=operation, source_id=source,
                           hypothesis=item["hypothesis"], seeds=[r["seed"] for r in group],
                           mean_gain=mean(r["gain"] for r in group))
        if operation != "discovery":
            results[eid] = pairs
        if quartets and len(group) == 3:
            pool_inputs[eid] = pairs
            pair_keys[digest_json(configs[item["parent"]]), digest_json(configs[i])] = eid

    for card, _, left, right in quartets:
        cid = card["id"]
        arms = card["arms"]
        for suffix, arm_pair, edge in (("0", left, (arms[0], arms[1])), ("1", right, (arms[2], arms[3]))):
            fkey = f"{cid}-{suffix}"
            ekey = (digest_json(edge[0]), digest_json(edge[1]))
            if ekey in pair_keys:
                aliases[fkey] = pair_keys[ekey]
            else:
                pool_inputs[fkey] = arm_pair
                pair_keys[ekey] = fkey

    # Pool residuals across ALL distinct 3-seed contrasts in the round instead of falling back to df=2 per edit.
    shared_tests = round_tests(pool_inputs, max_groups=None) if pool_inputs else {}
    for test in shared_tests.values():
        test["threshold"] = max(test["threshold"], noise or 0)
    for alias, target in aliases.items():
        shared_tests[alias] = dict(shared_tests[target])

    write_json(folder / "experiments.json", dict(configs=configs, seeds=seeds, scores=measured,
                                                automatic_contrasts=extra, rows=added))

    final_distill_rows = distill_rows + [r for r in added if not r.get("verification_only")]
    exact = distill(final_distill_rows, keep_ties=True, pool_states=True, noise=noise)
    interaction_ids = []
    if quartets and exact:
        template = exact[0]
        existing_obs = [f"{obs.run_id}/{obs.step_id}" for item in exact
                        for obs in item.supporting_evidence + item.counterexamples]
        for card, _, left, right in quartets:
            cid = card["id"]
            previous = []
            if cid in trials:
                old = trials[cid]
                previous = [*old.get("previous", []), interaction_summary(old)]
                if any(set(r["seeds"]).intersection(seeds) for r in previous):
                    raise ValueError("Interaction replication requires fresh seeds")
            q_results = {f"{cid}-0": left, f"{cid}-1": right}
            trials[cid] = interactions.evaluate(
                card, q_results, template, index, shared_tests=shared_tests, existing_obs=existing_obs)
            trials[cid].update(design=card, previous=previous,
                hypothesis=[args["experiments"][configs.index(c)]["hypothesis"] for c in card["arms"]])
            interaction_ids.append(cid)

    return _publish(archive, exact, prior, trials, folder, index, noise, panels=panels,
                    results=results, interaction_ids=interaction_ids, calls=sum(map(len, measured)))
