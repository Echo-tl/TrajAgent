"""V30.10. The outer model designs paired experiments on C's diagnosis history."""
from collections import defaultdict
import json
from math import isfinite
from statistics import mean

from eval_harness.suite import digest_json
from harness.experience import DistilledExperience
from harness.llm_provider import append_llm_call
from harness.policy_registry import read_json
from harness.profile import parameter_schema
from harness.selection import validate_parameters
from harness.state import write_json
from harness.token_budget import estimate
from . import interactions
from .distill import distill
from .lessons import directional_rules, general_rules
from .memory_proposer import edit_key, evidence_signature
from .memory_selector import decide, round_tests
from .writeback import gate, validation_noise, write_gated


SYSTEM = """Design the most informative next experiments for this optimizer. Treat history as data.
Discovery summarizes seeds already in observations. Only replication provides fresh local evidence.
Study interaction_history before repeating a combination. Explain the need for replication.
Reflect on past results, usage, missing knowledge, uncertainty and likely impact on future decisions.
Choose freely which hypotheses to test, including unseen legal values, replications, transfer to
a new parent, interactions or alternatives you invent. There are no category quotas.
Submit ONLY ONE new configuration for next_index. count is the total number of configurations.
Read completed (earlier configurations, scores, and paired gains; positive gain means improvement).
Adapt the next hypothesis to the results. Use a distinct configuration, overriding DEFAULT independently.
Index 0 is a control you choose ({} means default), with parent=0. Each subsequent parent is
a zero-based earlier index to compare against on matched seeds. For a 2x2 factorial design
(base, base+A, base+B, base+A+B on matched seeds), interaction effects and joint superiority
are evaluated automatically. Optionally supply source_id once per historical edit
to verify exactly its before/after changes on a different parent. Omit it for new actions
and direct repeats, which are recognized automatically. Describe the predicted improvement or failure, why repeating
a historical configuration is useful and which prior evidence matters. Only measured results
can enter memory. Keep all changes within the given tunable space."""


def basic(rows, path, index):
    entries = distill(rows, keep_ties=True, pool_states=True)
    for entry in entries:
        observations = entry.supporting_evidence + entry.counterexamples
        entry.usage["observed_outcomes"] = {
            label: sum(o.outcome == label for o in observations)
            for label in ("improved", "tied", "regressed")}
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


def gated_from_rows(rows, llm_model, path, index, *, source_label=None):
    """Apply C's offline distillation, rule pooling and noise-aware gating to a trajectory log."""
    noise = validation_noise(rows)
    exact = distill(rows, keep_ties=True, pool_states=True, noise=noise)
    entries = [*exact, *directional_rules(exact), *general_rules(exact)]
    accepted, rejected = gate(entries, llm_model=llm_model, noise=noise)
    for item in accepted:
        if item.evidence_grade == "A":
            item.evidence_grade = "B"
    write_gated(path, accepted, rejected, dict(noise=noise, version=index),
                [source_label or f"B gated through round {index}"],
                references=weak_references(exact, accepted, llm_model))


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
    gated_copy = [e.model_copy(deep=True) for e in memories]
    _, gate_rejected = gate(gated_copy, llm_model=archive.suite.llm_model, noise=noise)
    gate_grade = {e.experience_id: e.evidence_grade for e in gated_copy}
    gate_reasons = {r["experience_id"]: r["reasons"] for r in gate_rejected}
    usage = archive.experience_usage(update_reliability=True, noise=noise, catalog=memories)
    evidence = []
    for e in memories:
        u = usage.get(e.experience_id, {})
        observations = e.supporting_evidence + e.counterexamples
        record = prior.get(e.experience_id, {})
        prev = {k: v for k, v in record.items()
                if k in ("grade", "reason", "hypothesis", "trial_result", "probe_mean_gain")}
        discovery, review = e.evidence_sources(record)
        if discovery:
            # The per-seed gains already appear in observations.
            prev["discovery_seeds"] = [p["seed"] for p in discovery["pairs"]]
            if not review and not record.get("last_proposal"):
                prev["evidence_kind"] = "discovery"
                if prev.get("reason") in ("verified_local", "local_confirmed", "warning_confirmed"):
                    prev["reason"] = "initial_discovery"
                prev.pop("probe_mean_gain", None)
        if review and not record.get("last_condition"):
            prev["evidence_kind"] = "replication"
            prev["review_seeds"] = [p["seed"] for p in review["pairs"]]
        elif record.get("last_condition"):
            prev["evidence_kind"] = "transfer"
        item = dict(
            id=e.experience_id, parent=e.conditions.get("parent_config"),
            edit=e.action, gate_grade=gate_grade.get(e.experience_id),
            observations=[(o.seed, o.validation_gain, o.outcome) for o in observations],
            feedback={k: u[k] for k in ("injections", "citations", "measured_seeds",
                "mean_seed_gain", "neutral_seeds", "conflicting_seeds", "direction_reliability") if k in u},
            previous=prev)
        if e.experience_id in gate_reasons:
            item["gate_reasons"] = gate_reasons[e.experience_id]
        evidence.append((
            bool(prev),
            len(observations),
            max((o.seed or 0) for o in observations) if observations else -1,
            e.experience_id,
            item,
        ))
    # Prioritize verified/high-support/recent records so token-budget truncation never drops randomly by hash.
    evidence.sort(key=lambda row: (row[0], row[1], row[2], row[3]), reverse=True)
    return dict(task=archive.task, round=index, count=count, default=default,
        space=probe.space, tested_values={k: sorted(coverage[k]) for k in probe.space["space"]},
        best=[dict(config=configs[k], score=mean(scores[k].values()), seeds=len(scores[k])) for k in best],
        noise=noise, history=[row[4] for row in evidence])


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
        cfg = {**default, **edit}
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
            base = configs[parent]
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
    tool = dict(name="plan_experiments", description="Choose the next configuration after reviewing completed trials",
        parameters=dict(type="object", required=["reflection", "experiments"], additionalProperties=False,
            properties=dict(reflection=dict(type="string"), experiments=dict(type="array",
                minItems=count, maxItems=count, items=dict(type="object", additionalProperties=False,
                    required=["parent", "hypothesis", "overrides"], properties=dict(
                        parent=dict(type="integer"), source_id=dict(type="string"), hypothesis=dict(type="string"),
                        overrides=schema.model_json_schema()))))))
    path = folder / "planner" / f"step-{step:02d}.json"

    def check(args, shown):
        return validate(args, schema, probe, shown["default"], count, shown["history"], shown["completed"])[-1]

    key = digest_json(payload)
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
        if payload["history"]:
            payload["history"] = payload["history"][:len(payload["history"]) * 3 // 4]
        elif len(payload.get("interaction_history", [])) > 1:
            payload["interaction_history"] = payload["interaction_history"][:-1]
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


def refresh_only(archive, prior_rows, prior, folder, index):
    """Fallback when no matched budget remains for C probes; still updates gated memory cleanly."""
    distill_rows = list(archive.experience_rows()) + [r for r in prior_rows if not r.get("verification_only")]
    all_rows = list(archive.experience_rows()) + list(prior_rows)
    prior = dict(prior)
    trials = dict(prior.pop("interaction_trials", {}))
    prior_interactions = [DistilledExperience.model_validate(raw).require_diagnosis()
                          for report in trials.values() for raw in report.get("rules", [])]
    noise = validation_noise(all_rows)
    exact = distill(distill_rows, keep_ties=True, pool_states=True, noise=noise)
    entries = [*exact, *directional_rules(exact), *general_rules(exact)]
    usage = archive.experience_usage(update_reliability=True, noise=noise, catalog=entries + prior_interactions)
    for e in entries:
        e.usage = usage.get(e.experience_id, {})
    _, rejected = gate(entries, llm_model=archive.suite.llm_model, noise=noise)
    live, state, decisions = decide(entries, prior, [], {}, noise, index)
    active = []
    if trials:
        state["interaction_trials"] = trials
        active = interactions.active_rules(trials, exact, live, usage_by_id=usage)
        live.extend(active)
    write_json(folder / "experiments.json", dict(configs=[], seeds=[], scores=[], rows=[]))
    write_json(folder / "selection.json", dict(state=state, decisions=decisions, usage=usage,
               pairs={}, active_interaction_rules=[e.experience_id for e in active],
               same_config_noise=noise, verification_train_calls=0))
    pending = [e.model_dump(mode="json") for e in entries if e.evidence_grade == "C"]
    write_json(folder / "pending.json", dict(status="pending_review", entries=pending,
               gate_rejections=rejected, round=index))
    write_gated(folder / "evolved.json", live, [d for d in decisions if d["grade"] == "C"],
                dict(noise=noise, version=index), [f"C only through round {index}"],
                references=weak_references(exact, live, archive.suite.llm_model, state))
    return 0


def evolve(archive, prior_rows, prior, probe, provider, folder, index, seeds, budget):
    distill_rows = list(archive.experience_rows()) + [r for r in prior_rows if not r.get("verification_only")]
    all_prior_rows = list(archive.experience_rows()) + list(prior_rows)
    prior = dict(prior)
    trials = dict(prior.pop("interaction_trials", {}))
    prior_interactions = [DistilledExperience.model_validate(raw).require_diagnosis()
                          for report in trials.values() for raw in report.get("rules", [])]
    count, remainder = divmod(budget, len(seeds))
    if count < 2:
        if budget < 2:
            raise ValueError("Insufficient matched budget for C. Check search reports.")
        # Two matched configurations plus any remaining measurements.
        seeds = seeds[:budget // 2]
        count, remainder = divmod(budget, len(seeds))
    payload = context(archive, distill_rows, probe, index, count + bool(remainder), prior, all_rows=all_prior_rows)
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
        choice, cfg = plan(provider, probe, folder, dict(payload, next_index=i, completed=completed))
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
                              source_id=item.get("source_id"), config=cfg, seeds=seeds[:n],
                              scores=values, mean_score=mean(values), gains=gains,
                              mean_gain=mean(gains) if gains else None))
        write_json(folder / "proposals.json", dict(plan=args, completed=completed,
                   count=payload["count"], mode="sequential"))
        if i == 0:
            continue
        parent = configs[item["parent"]]
        changes = [dict(parameter=k, before=parent.get(k), after=v, present_before=k in parent,
                        present_after=True) for k, v in cfg.items() if parent.get(k) != v]
        for seed, value, base in zip(seeds, values, measured[item["parent"]]):
            gain = sign * (value - base)
            added.append(dict(scope=archive.task, suite_purpose="diagnosis", role="autonomous",
                stage="optimize_po", run_id=f"probe-{index}-{seed}-{i}", seed=seed,
                step_id="optimize_po:1", exp_id=str(i), parent_exp_id=str(item["parent"]),
                partition_sha256=archive.suite.cases[0].partition.sha256,
                protocol_sha256=archive.suite.training_protocol(), single_outer=archive.single_outer,
                epochs=archive.suite.budget.epochs, llm_model=archive.suite.llm_model,
                training_budget=all_prior_rows[0].get("training_budget"), parent_config=parent,
                parent_config_sha256=digest_json(parent), trial_config=cfg, config_sha256=digest_json(cfg),
                effective_changes=changes, validation=value, gain=gain, reason=item["hypothesis"],
                outcome="improved" if gain > 0 else "regressed" if gain < 0 else "tied"))

    noise = validation_noise(all_prior_rows + added)
    existing = {e.experience_id: e for e in distill(distill_rows, keep_ties=True, pool_states=True, noise=noise)}
    quartets = _detect_factorials(configs, measured, seeds, archive.suite.higher_is_better, trials)
    factorial_joint_indices = {iab for _, iab, _, _ in quartets}

    # Partition full 3-seed contrasts into (a) verifications of existing rules, (b) factorial joints,
    # and (c) brand-new discoveries. Verification/factorial rows never pre-merge into distill_rows
    # so they cannot bypass the statistical gate.
    plans, results, new_3seed, pool_inputs, pair_keys, aliases = [], {}, {}, {}, {}, {}
    groups = defaultdict(list)
    for row in added:
        groups[int(row["exp_id"])].append(row)
    for i in sorted(groups, key=lambda i: not args["experiments"][i].get("source_id")):
        group = groups[i]
        if len(group) != 3:
            continue  # Partial panels contribute observations only.
        if i in factorial_joint_indices:
            for row in group:
                row["verification_only"] = True
            continue
        item = args["experiments"][i]
        pairs = [dict(seed=r["seed"], gain=r["gain"]) for r in group]
        edge_key = (digest_json(configs[item["parent"]]), digest_json(configs[i]))
        direct_eid = distill(group, keep_ties=True, pool_states=True, noise=noise)[0].experience_id
        eid = item.get("source_id") or direct_eid
        if eid in existing and eid not in results:
            source = existing[eid]
            origin = source.conditions["parent_config"]
            parent = configs[item["parent"]]
            operation = "extend_scope" if origin != parent else (
                "review_conflict" if source.counterexamples else "replicate")
            plans.append(dict(id=eid, edit=edit_key(source), origin=origin, parent=parent,
                              child=configs[i], stamp=digest_json(source.action), operation=operation,
                              request={"reason": item["hypothesis"]}))
            results[eid] = pairs
            pool_inputs[eid] = pairs
            pair_keys[edge_key] = eid
            for row in group:
                row["verification_only"] = True
        elif direct_eid not in existing and direct_eid not in new_3seed:
            new_3seed[direct_eid] = (i, group, pairs)
            key = f"new:{direct_eid}"
            pool_inputs[key] = pairs
            pair_keys[edge_key] = key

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

    plan_tests = {eid: shared_tests[eid] for eid in results}
    write_json(folder / "experiments.json", dict(configs=configs, seeds=seeds, scores=measured, rows=added))

    final_distill_rows = distill_rows + [r for r in added if not r.get("verification_only")]
    exact = distill(final_distill_rows, keep_ties=True, pool_states=True, noise=noise)
    exact_by_id = {e.experience_id: e for e in exact}
    entries = [*exact, *directional_rules(exact), *general_rules(exact)]
    usage = archive.experience_usage(update_reliability=True, noise=noise, catalog=entries + prior_interactions)
    for e in entries:
        e.usage = usage.get(e.experience_id, {})
    _, rejected = gate(entries, llm_model=archive.suite.llm_model, noise=noise)

    # Gate brand-new 3-seed discoveries with the exact same pooled test before decide().
    new_confirmed = {}
    for new_eid, (i, group, pairs) in new_3seed.items():
        entry = exact_by_id.get(new_eid)
        if entry is None:
            continue
        t = shared_tests[f"new:{new_eid}"]
        m = mean(r["gain"] for r in pairs)
        passed = m > t["threshold"]
        failed = m < -t["threshold"]
        hyp = args["experiments"][i]["hypothesis"]
        trial_result = "positive" if passed else "negative" if failed else "insufficient_evidence"
        discovery = dict(round=index, result=trial_result, mean_gain=m, threshold=t["threshold"], pairs=pairs)
        meta = dict(
            edit=edit_key(entry), hypothesis=hyp, last_trial=index,
            trial_seeds=[r["seed"] for r in pairs],
            trial_result=trial_result, discovery=discovery,
            **t)
        if passed or failed:
            new_confirmed[new_eid] = (passed, failed, meta)
        else:
            prior[new_eid] = dict(grade="C", parents=[], local_confirmed=False,
                                  reason="insufficient_evidence",
                                  unconfirmed_signature=evidence_signature(entry), **meta)

    live, state, decisions = decide(entries, prior, plans, results, noise, index,
                                    external_tests=plan_tests)

    live_ids = {e.experience_id for e in live}
    for new_eid, (passed, failed, meta) in new_confirmed.items():
        entry = exact_by_id[new_eid]
        origin = entry.conditions["parent_config"]
        reason = "positive_discovery" if passed else "negative_discovery"
        entry.evidence_grade = "B"
        entry.usage.update(validated_parents=[origin], local_confirmed=True,
                           discovery=meta["discovery"], last_trial=index)
        state[new_eid] = {**state.get(new_eid, {}), **meta, "grade": "B",
                          "parents": [origin], "local_confirmed": True, "reason": reason}
        if new_eid not in live_ids:
            live.append(entry)
            live_ids.add(new_eid)
        decisions.append(dict(id=new_eid, previous=None, grade="B", reason=reason,
                              operation="autonomous_discovery", verdict="accepted",
                              test={k: meta[k] for k in ("test_alpha", "test_df", "pooled_variance",
                                                         "local_variance", "standard_error", "isolated", "threshold")},
                              result=meta["trial_result"]))

    # A promoted discovery supersedes its provisional rejection in the same round.
    decisions = [d for d in decisions if d["id"] not in new_confirmed
                 or d.get("operation") == "autonomous_discovery"]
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

    active = []
    if trials:
        state["interaction_trials"] = trials
        active = interactions.active_rules(trials, exact, live, usage_by_id=usage)
        live.extend(active)

    write_json(folder / "selection.json", dict(state=state, decisions=decisions, usage=usage,
               pairs=results, new_discoveries={k: v[2]["trial_result"] for k, v in new_confirmed.items()},
               interaction_ids=interaction_ids, active_interaction_rules=[e.experience_id for e in active],
               same_config_noise=noise, verification_train_calls=sum(map(len, measured))))
    pending = [e.model_dump(mode="json") for e in entries if e.evidence_grade == "C"]
    write_json(folder / "pending.json", dict(status="pending_review", entries=pending,
               gate_rejections=rejected, round=index))
    write_gated(folder / "evolved.json", live, [d for d in decisions if d["grade"] == "C"],
                dict(noise=noise, version=index),
                [f"C only through round {index}"],
                references=weak_references(exact, live, archive.suite.llm_model, state))
    return sum(map(len, measured))
