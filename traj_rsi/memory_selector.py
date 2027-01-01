"""Paired action trials on fresh diagnosis seeds, separate from search and test data."""
from math import isfinite, sqrt
from statistics import mean, stdev
from eval_harness.suite import digest_json
from harness.experience import direction_vote, independent_gains
from .memory_proposer import FIELDS, PRIORITIES, edit_key, review_lane, evidence_signature

MAX_PROBES = 3


# Student t 97.5th percentiles for even degrees of freedom (3-seed groups).
CRITICAL = {
    2: 4.302652729749464,
    4: 2.7764451051977987,
    6: 2.4469118511449692,
    8: 2.3060041350333704,
    10: 2.2281388519649385,
    12: 2.1788128296634177,
    14: 2.1447866879169273,
    16: 2.1199052992210112,
    18: 2.10092204024096,
    20: 2.0859634472658364,
}


def critical_value(df):
    return CRITICAL[min(df, max(CRITICAL))]


def round_tests(results, *, max_groups=MAX_PROBES):
    """Pool residuals within each edit, preserving different mean effects."""
    if not results:
        return {}
    seed_sets = {frozenset(r["seed"] for r in pairs) for pairs in results.values()}
    if len(seed_sets) != 1 or len(next(iter(seed_sets))) != 3:
        raise ValueError("Paired trials require the same seeds within a round")
    if max_groups is not None and len(results) > max_groups:
        raise ValueError("Too many paired trials")
    variances = {}
    for eid, pairs in results.items():
        gains = [pair["gain"] for pair in pairs]
        if len(gains) != 3 or not all(isfinite(g) for g in gains):
            raise ValueError("Incomplete or reused verification")
        variances[eid] = stdev(gains) ** 2
    isolated = {}
    excluded = {}
    for eid, variance in variances.items():
        peers = [v for other, v in variances.items() if other != eid]
        peer_mean = mean(peers) if peers else 0.0
        # Isolate this edit when its SD exceeds 2x peer RMS; exclude extreme outliers (>4x) from peers' pool.
        isolated[eid] = bool(peers and variance > 4 * peer_mean)
        excluded[eid] = bool(peers and variance > 16 * peer_mean)
    pooled_terms = [v for eid, v in variances.items() if not excluded[eid]]
    pooled = mean(pooled_terms) if pooled_terms else mean(variances.values())
    pooled_df = 2 * len(pooled_terms) if pooled_terms else 2
    tests = {}
    for eid, variance in variances.items():
        isolate = isolated[eid]
        df = 2 if isolate else pooled_df
        se = sqrt((variance if isolate else pooled) / 3)
        tests[eid] = dict(test_alpha=0.05, test_df=df, pooled_variance=pooled,
                          local_variance=variance, standard_error=se, isolated=isolate,
                          threshold=critical_value(df) * se)
    return tests


def prescreen(requests, cards, entries, legal, *, limit=MAX_PROBES, excluded_pairs=()):
    """Resolve model references against the frozen evidence, never execute model-supplied configs."""
    excluded_set = set(excluded_pairs)
    by_id = {e.experience_id: e.require_diagnosis() for e in entries}
    adverse = {(edit_key(e), digest_json(e.conditions["parent_config"])) for e in entries
               if e.conditions.get("parent_config") and e.action.get("changes") and
               (e.counterexamples or any(direction_vote(x) < 0 for x in e.supporting_evidence))}
    shown = {c["id"]: c for c in cards}
    audit, pool = [], []
    for rank, req in enumerate(requests):
        check = dict(rank=rank, status="rejected", reason="invalid_schema")
        audit.append(check)
        if not isinstance(req, dict) or set(req) != set(FIELDS):
            continue
        if not all(isinstance(req[k], str) and req[k].strip() for k in FIELDS if k != "evidence"):
            continue
        # Explanations are free text. Only the card references have a hard length limit.
        if any(len(req[k].strip()) > 500 for k in ("id", "operation", "target")):
            continue
        eid, op, label = req["id"], req["operation"], req["target"]
        check.update(id=eid, operation=op)
        card, entry = shown.get(eid), by_id.get(eid)
        if not card or not entry or label not in card["options"].get(op, []):
            check["reason"] = "unknown_or_ineligible_revision"
            continue
        refs = req["evidence"]
        if (not isinstance(refs, list) or not refs or
                not all(isinstance(ref, str) and ref in card["evidence"] for ref in refs)):
            check["reason"] = "unlinked_evidence"
            continue
        negative = {k for k, e in card["evidence"].items() if e.get("vote", e["gain"]) < 0}
        positive = {k for k, e in card["evidence"].items() if e.get("vote", e["gain"]) > 0}
        if (negative and not negative.intersection(refs)) or (positive and not positive.intersection(refs)):
            check["reason"] = "missing_support_or_counterexample"
            continue
        if entry.counterexamples and op != "review_conflict":
            check["reason"] = "unresolved_same_context_conflict"
            continue
        changes = entry.action["changes"]
        origin, parent = entry.conditions["parent_config"], card["targets"][label]
        child = {**parent, **{c["parameter"]: c["after"] for c in changes}}
        external = op in ("extend_scope", "split_scope")
        if external and (edit_key(entry), digest_json(parent)) in adverse:
            check["reason"] = "related_counterexample"
            continue
        check["condition"] = {k: v for k, v in parent.items() if origin.get(k) != v}
        if (external != (origin != parent) or origin.keys() != parent.keys()
                or any(parent.get(c["parameter"]) != c["before"] for c in changes)
                or child == parent or not legal(parent) or not legal(child)):
            check["reason"] = "invalid_comparison"
            continue
        if (digest_json(parent), digest_json(child)) in excluded_set:
            check["reason"] = "covered_by_interaction"
            continue
        check.update(status="deferred", reason="budget")
        plan = dict(id=eid, edit=edit_key(entry), operation=op, origin=origin,
                    parent=parent, child=child, stamp=card["stamp"], request=req,
                    lane=review_lane(op))
        pool.append((check, plan))
    # A shortened budget cannot cover every priority, so follow the LLM rank alone.
    ranked = limit < len(PRIORITIES)
    if not ranked:
        pool.sort(key=lambda pair: (pair[1]["lane"] == "replicate",
                                    shown[pair[1]["id"]].get("clear_source", False)))
    selected = []
    # One per priority first. Fill vacancies by LLM rank, including local replication.
    for lane in ((None,) if ranked else (*PRIORITIES, None)):
        for check, plan in pool:
            if check["status"] != "deferred" or (lane and plan["lane"] != lane):
                continue
            if any(p["id"] == plan["id"] or p["edit"] == plan["edit"] for p in selected):
                check.update(status="rejected", reason="duplicate_memory_or_edit")
            elif len(selected) < limit:
                selected.append(plan)
                check.update(status="selected", reason=plan["lane"])
                if lane:
                    break
    return selected, audit


def verify(plans, seeds, score, higher, reserved):
    if (len(plans) > MAX_PROBES or len({p["id"] for p in plans}) != len(plans)
            or len(seeds) != 3 or len(set(seeds)) != 3 or set(seeds) & set(reserved)):
        raise ValueError(f"Expected at most {MAX_PROBES} edits and three unused diagnosis seeds")
    cache, results = {}, {}
    for plan in plans:
        pairs = []
        for seed in seeds:
            values = []
            for config in (plan["parent"], plan["child"]):
                key = (seed, digest_json(config))
                if key not in cache:
                    cache[key] = score(config, seed)
                value = cache[key]
                if not isfinite(value):
                    raise ValueError("Non-finite verification score")
                values.append(value)
            pairs.append(dict(seed=seed, parent=values[0], child=values[1],
                              gain=(values[1] - values[0]) * (1 if higher else -1)))
        results[plan["id"]] = pairs
    return results, len(cache)


def decide(entries, previous, plans, results, noise, index, *, external_tests=None, current_runs=()):
    """No trial is treated as evidence of a causal benefit from retrieval."""
    if len(plans) != len({p["id"] for p in plans}) or {p["id"] for p in plans} != set(results):
        raise ValueError("Verification results must match the selected plans")
    tests = external_tests if external_tests is not None else round_tests(results)
    if set(results) - set(tests):
        raise ValueError("Missing statistical test for verification plan")
    history = dict(previous)
    proposals = {p["id"]: p for p in plans}
    live, audit = [], []
    # Conflicting evidence may appear under another training-state bucket.
    opposite = set()
    for item in entries:
        if item.action.get("changes") and item.conditions.get("parent_config") and (item.counterexamples or any(
                direction_vote(e) < 0 for e in item.supporting_evidence)):
            opposite.add((edit_key(item), digest_json(item.conditions["parent_config"])))
    for entry in entries:
        eid = entry.experience_id
        old = previous.get(eid, {})
        original = entry.conditions.get("parent_config")
        exact = bool(original and entry.action.get("changes"))
        positive = any(direction_vote(e) > 0 for e in entry.supporting_evidence + entry.counterexamples)
        grade = "C" if entry.evidence_grade == "C" else "B"
        parents = [original] if exact else []
        reason = "history_only"
        signature = evidence_signature(entry)
        recovered = old.get("resolved_signature") == signature
        if exact:
            key = edit_key(entry)
            # Local certificates survive fresh distillation, never new contrary evidence.
            local = old.get("local_confirmed", False)
            blocked = (not positive or bool(entry.counterexamples) or
                       (key, digest_json(original)) in opposite)
            suspended_resolved = (recovered and bool(old.get("resolved_suspended"))
                                  and entry.usage.get("conflicting_seeds", 0) <= old.get("conflicts", 0))
            if suspended_resolved:
                entry.usage.pop("positive_suspended", None)
            suspended = bool(entry.usage.get("positive_suspended", False)) and not suspended_resolved
            risk = (entry.usage.get("generalization", {}).get("local_only") or
                    entry.usage.get("conflicting_seeds", 0) > old.get("conflicts", 0))
            reversed_source = old.get("source_reversed", False)
            if old.get("warning_disputed") == signature:
                grade, parents, local, reason = "C", [], False, "unresolved_source"
            elif old.get("unconfirmed_signature") == signature:
                grade, parents, local, reason = "C", [], False, "insufficient_evidence"
            elif recovered and not suspended and entry.usage.get("conflicting_seeds", 0) <= old.get("conflicts", 0):
                grade, parents, local, reason = "B", [original], True, "verified_local"
            elif not positive and not entry.counterexamples and not suspended and not reversed_source:
                local = False
                if grade == "C":
                    parents, reason = [], "pending_warning"
                else:
                    reason = "historical_warning"
            elif blocked or suspended or reversed_source:
                grade, parents, local, reason = "C", [], False, "source_conflict"
            elif grade == "C" and not local:
                parents, reason = [], "pending_evidence"
            elif old.get("grade") == "A":
                grade, parents, reason = "A", old["parents"], "retain"
                if risk or any((key, digest_json(p)) in opposite for p in parents):
                    grade, parents, reason = "B", [original], "scope_restricted"
            else:
                grade, reason = "B", "verified_local" if local else "history_only"
            if grade == "A" and original in parents:
                parents = [p for p in parents if digest_json(p) not in old.get("excluded_targets", [])]
            state = dict(old)
            if eid in proposals:
                plan = proposals[eid]
                changes = entry.action["changes"]
                target = plan["parent"]
                expected = {**target, **{c["parameter"]: c["after"] for c in changes}}
                if (plan["edit"] != key or plan["origin"] != original or plan["child"] != expected
                        or target.keys() != original.keys()
                        or any(target.get(c["parameter"]) != c["before"] for c in changes)):
                    raise ValueError("Probe does not match the proposed action")
                pairs = results[eid]
                gains = [r["gain"] for r in pairs]
                historical = {e.seed for e in entry.supporting_evidence + entry.counterexamples
                              if e.run_id not in current_runs}
                historical.update(old.get("trial_seeds", []))
                if (len(gains) != 3 or len({r["seed"] for r in pairs}) != 3 or
                        historical.intersection(r["seed"] for r in pairs) or
                        not all(isfinite(g) for g in gains)):
                    raise ValueError("Incomplete or reused verification")
                test = tests[eid]
                threshold = test["threshold"]
                passed = mean(gains) > threshold
                failed = mean(gains) < -threshold
                state.update(test)
                state["trial_result"] = "positive" if passed else "negative" if failed else "insufficient_evidence"
                if target == original:
                    state["local_review"] = dict(round=index, result=state["trial_result"],
                        mean_gain=mean(gains), threshold=threshold, pairs=pairs)
                    for field in ("resolved_signature", "resolved_sign", "resolved_suspended",
                                  "warning_disputed", "unconfirmed_signature", "local_pairs"):
                        state.pop(field, None)
                if not passed and not failed:
                    reason = "insufficient_evidence"
                    if target == original:
                        grade, parents, local = "C", [], False
                        state["unconfirmed_signature"] = signature
                elif target == original:
                    if failed or (entry.counterexamples and positive):
                        grade, parents, local, reversed_source = "B", [original], True, False
                        reason = "warning_confirmed" if failed else "local_confirmed"
                        state.pop("warning_disputed", None)
                        state.pop("unconfirmed_signature", None)
                        state.update(resolved_signature=signature, resolved_sign=-1 if failed else 1,
                                     resolved_suspended=bool(old.get("resolved_suspended") or suspended),
                                     local_pairs=pairs)
                        entry.usage.pop("positive_suspended", None)
                    elif passed and not positive:
                        grade, parents, local, reason = "C", [], False, "unresolved_source"
                        state["warning_disputed"] = signature
                    elif passed and not blocked:
                        # Only independent evidence on the original parent can rescue C.
                        grade, parents, local, reversed_source, reason = "B", [original], True, False, "local_confirmed"
                        state.pop("unconfirmed_signature", None)
                        if suspended:
                            state.update(resolved_signature=signature, resolved_sign=1, resolved_suspended=True)
                        entry.usage.pop("positive_suspended", None)
                        state["local_pairs"] = pairs
                    elif not positive and not entry.counterexamples and grade == "B":
                        reason = "historical_warning"
                    elif blocked or grade == "C":
                        grade, parents, reason = "C", [], "unresolved_source"
                    else:
                        grade, parents, reason = "B", [original], "local_only"
                elif grade != "C":
                    transferable = (local or len(independent_gains(entry)) >= 2)
                    if passed and transferable and not risk and (key, digest_json(target)) not in opposite:
                        if target not in parents:
                            parents = [*parents, target]
                        grade, reason = "A", "cross_config_confirmed"
                        state["excluded_targets"] = [h for h in old.get("excluded_targets", [])
                                                     if h != digest_json(target)]
                    elif failed:
                        parents = [p for p in parents if p != target]
                        grade = "A" if len(parents) >= 2 else "B"
                        state["excluded_targets"] = sorted(set(old.get("excluded_targets", [])) | {digest_json(target)})
                        reason = "scope_restricted"
                    else:
                        reason = "transfer_pending"
                tried = dict(old.get("tried", {})) if old.get("stamp") == plan["stamp"] else {}
                tried[digest_json(target)] = index
                if (passed and target == original and reason == "local_confirmed"
                        and old.get("grade") == "A" and not risk and not blocked):
                    grade, parents = "A", old["parents"]
                if reason == "cross_config_confirmed":
                    state["scope_reason"] = plan.get("request", {}).get("reason", "")
                state["last_condition"] = {k: v for k, v in target.items() if original[k] != v}
                state["hypothesis"] = plan.get("request", {}).get("reason", "")
                state.update(stamp=plan["stamp"], tried=tried, last_trial=index,
                    last_proposal=plan["operation"], probe_mean_gain=mean(gains),
                    probe_wins=sum(g > 0 for g in gains),
                    trial_seeds=old.get("trial_seeds", []) + [p["seed"] for p in pairs])
            state.update(grade=grade, parents=parents, edit=key, reason=reason,
                         source_reversed=reversed_source, local_confirmed=local,
                         conflicts=entry.usage.get("conflicting_seeds", 0))
            history[eid] = state
            for transient in ("reference_exclusions", "scope_restricted", "verified_direction", "historical_conflicts"):
                entry.usage.pop(transient, None)
            if grade == "A" and len(parents) >= 2 and state.get("scope_reason"):
                entry.usage["scope_hint"] = dict(hypothesis=state["scope_reason"],
                    excluded=sorted({h for edit, h in opposite if edit == key} | set(state.get("excluded_targets", []))))
            else:
                entry.usage.pop("scope_hint", None)
            if state.get("discovery"):
                entry.usage["discovery"] = state["discovery"]
            if state.get("local_review"):
                entry.usage["local_review"] = state["local_review"]
            if state.get("resolved_signature") == signature and grade == "B":
                sign = state["resolved_sign"]
                if sign < 0:
                    state["local_only"] = True
                entry.usage["verified_direction"] = "positive" if sign > 0 else "negative"
                entry.usage["historical_conflicts"] = len(entry.counterexamples)
                entry.rule = ("Fresh local probes support this edit." if sign > 0 else
                              "Warning: fresh local probes show this edit reduces performance.")
            if (reason in ("scope_restricted", "local_only") and grade != "A") or risk:
                state["local_only"] = True
            elif reason == "cross_config_confirmed":
                state["local_only"] = False
            if state.get("local_only"):
                entry.usage["scope_restricted"] = True
            entry.usage.update(validated_parents=parents, local_confirmed=local)
            for field in ("probe_mean_gain", "probe_wins", "last_trial"):
                if field in state:
                    entry.usage[field] = state[field]
        entry.evidence_grade = grade
        if grade != "C":
            live.append(entry)
        if eid in proposals or old.get("grade", grade) != grade or grade == "C":
            operation = proposals[eid]["operation"] if eid in proposals else None
            verdict = "history_only"
            if operation:
                accepted = {"promote_local": "local_confirmed", "replicate": "local_confirmed",
                            "extend_scope": "cross_config_confirmed", "split_scope": "scope_restricted"}
                if operation == "review_conflict":
                    agreed = reason in ("local_confirmed", "source_reversed", "warning_confirmed")
                else:
                    agreed = accepted[operation] == reason or reason == "warning_confirmed"
                verdict = "accepted" if agreed else "rejected"
                if reason in ("unresolved_source", "insufficient_evidence", "transfer_pending"):
                    verdict = "deferred"
                history[eid]["verdict"] = verdict
            audit.append(dict(id=eid, previous=old.get("grade"), grade=grade, reason=reason,
                              operation=operation, verdict=verdict, test=tests.get(eid),
                              result=history[eid]["trial_result"] if operation else None))
    # A pooled rule must not silently restore a rejected exact action.
    constraints = {}
    for item in history.values():
        allowed = item["parents"] if item["grade"] != "C" else []
        constraints.setdefault(item["edit"], []).extend(allowed)
    for item in live:
        variants = item.action.get("tested_changes", [])
        if not variants:
            continue
        keys = {digest_json(sorted((c["parameter"], c["before"], c["after"]) for c in variant))
                for variant in variants}
        scopes = [constraints[k] for k in keys if k in constraints]
        if scopes and any(h.get("source_reversed") or h.get("reason") in ("source_conflict", "insufficient_evidence") or h.get("local_only") or h.get("resolved_signature")
                          for h in history.values() if h["edit"] in keys):
            item.usage["validated_parents"] = [p for p in scopes[0] if all(p in s for s in scopes)]
    for item in live:
        if item.evidence_grade != "B" or "validated_parents" not in item.usage:
            continue
        changes = item.action.get("changes")
        if (changes and not item.usage.get("verified_direction") and not item.usage.get("scope_restricted")
                and not item.usage.get("generalization", {}).get("local_only")):
            key = edit_key(item)
            beneficial = any(direction_vote(e) > 0 for e in item.supporting_evidence)
            excluded = {h for action, h in opposite if action == key} if beneficial else set()
            excluded.update(history[item.experience_id].get("excluded_targets", []))
            for peer in entries:
                if not peer.action.get("changes") or not peer.conditions.get("parent_config") or edit_key(peer) != key:
                    continue
                contrary = not beneficial and any(direction_vote(e) > 0 for e in
                                                  peer.supporting_evidence + peer.counterexamples)
                if contrary or history.get(peer.experience_id, {}).get("source_reversed"):
                    excluded.add(digest_json(peer.conditions["parent_config"]))
            item.usage["reference_exclusions"] = sorted(excluded)
    return live, history, audit
