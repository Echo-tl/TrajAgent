"""Paired action trials on fresh diagnosis seeds, separate from search and test data."""
from math import isfinite, sqrt
from statistics import mean, stdev
from eval_harness.suite import digest_json
from harness.experience import independent_gains
from .memory_proposer import FIELDS, PRIORITIES, edit_key, review_lane

MAX_PROBES = 3


def prescreen(requests, cards, entries, legal):
    """Resolve model references against the frozen evidence, never execute model-supplied configs."""
    by_id = {e.experience_id: e.require_diagnosis() for e in entries}
    adverse = {(edit_key(e), digest_json(e.conditions["parent_config"])) for e in entries
               if e.conditions.get("parent_config") and e.action.get("changes") and
               (e.counterexamples or any(x.validation_gain < 0 for x in e.supporting_evidence))}
    shown = {c["id"]: c for c in cards}
    audit, pool = [], []
    for rank, req in enumerate(requests):
        check = dict(rank=rank, status="rejected", reason="invalid_schema")
        audit.append(check)
        if not isinstance(req, dict) or set(req) != set(FIELDS) or not all(
                isinstance(req[k], str) and 0 < len(req[k].strip()) <= 500
                for k in FIELDS if k != "evidence"):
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
        negative = {k for k, e in card["evidence"].items() if e["gain"] < 0}
        if (negative and not negative.intersection(refs)) or not any(
                card["evidence"][k]["gain"] > 0 for k in refs):
            check["reason"] = "missing_support_or_counterexample"
            continue
        # A mixed source cannot be fixed by retesting an identical, unconditioned
        # action. Keep it pending until a distinct context can separate the cases.
        if entry.counterexamples:
            check["reason"] = "unresolved_same_context_conflict"
            continue
        changes = entry.action["changes"]
        origin, parent = entry.conditions["parent_config"], card["targets"][label]
        child = {**parent, **{c["parameter"]: c["after"] for c in changes}}
        external = op in ("extend_scope", "split_scope")
        if (edit_key(entry), digest_json(parent)) in adverse:
            check["reason"] = "related_counterexample"
            continue
        check["condition"] = {k: v for k, v in parent.items() if origin.get(k) != v}
        if (external != (origin != parent) or origin.keys() != parent.keys()
                or any(parent.get(c["parameter"]) != c["before"] for c in changes)
                or child == parent or not legal(parent) or not legal(child)):
            check["reason"] = "invalid_comparison"
            continue
        check.update(status="deferred", reason="budget")
        plan = dict(id=eid, edit=edit_key(entry), operation=op, origin=origin,
                    parent=parent, child=child, stamp=card["stamp"], request=req,
                    lane=review_lane(op))
        pool.append((check, plan))
    selected = []
    # One per priority first. Fill vacancies by LLM rank, including local replication.
    for lane in (*PRIORITIES, None):
        for check, plan in pool:
            if check["status"] != "deferred" or (lane and plan["lane"] != lane):
                continue
            if any(p["id"] == plan["id"] or p["edit"] == plan["edit"] for p in selected):
                check.update(status="rejected", reason="duplicate_memory_or_edit")
            elif len(selected) < MAX_PROBES:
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


def decide(entries, previous, plans, results, noise, index):
    """No trial is treated as evidence of a causal benefit from retrieval."""
    history = dict(previous)
    proposals = {p["id"]: p for p in plans}
    live, audit = [], []
    # Conflicting evidence may appear under another training-state bucket.
    opposite = set()
    for item in entries:
        if item.action.get("changes") and item.conditions.get("parent_config") and (item.counterexamples or any(
                e.validation_gain < 0 for e in item.supporting_evidence)):
            opposite.add((edit_key(item), digest_json(item.conditions["parent_config"])))
    for entry in entries:
        eid = entry.experience_id
        old = previous.get(eid, {})
        original = entry.conditions.get("parent_config")
        exact = bool(original and entry.action.get("changes"))
        positive = any(e.validation_gain > 0 for e in entry.supporting_evidence)
        grade = "C" if entry.evidence_grade == "C" else "B"
        parents = [original] if exact else []
        reason = "history_only"
        if exact and (positive or old or eid in proposals):
            key = edit_key(entry)
            # Local certificates survive fresh distillation, never new contrary evidence.
            local = old.get("local_confirmed", False)
            blocked = (not positive or bool(entry.counterexamples) or
                       (key, digest_json(original)) in opposite)
            suspended = entry.usage.get("positive_suspended", False)
            risk = (entry.usage.get("generalization", {}).get("local_only") or
                    entry.usage.get("conflicting_seeds", 0) > old.get("conflicts", 0))
            reversed_source = old.get("source_reversed", False)
            if blocked or suspended or reversed_source:
                grade, parents, local, reason = "C", [], False, "source_conflict"
            elif grade == "C" and not local:
                parents, reason = [], "pending_evidence"
            elif old.get("grade") == "A":
                grade, parents, reason = "A", old["parents"], "retain"
                if risk or any((key, digest_json(p)) in opposite for p in parents):
                    grade, parents, reason = "B", [original], "scope_restricted"
            else:
                grade, reason = "B", "verified_local" if local else "history_only"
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
                historical = {e.seed for e in entry.supporting_evidence + entry.counterexamples}
                historical.update(old.get("trial_seeds", []))
                if (len(gains) != 3 or len({r["seed"] for r in pairs}) != 3 or
                        historical.intersection(r["seed"] for r in pairs) or
                        not all(isfinite(g) for g in gains)):
                    raise ValueError("Incomplete or reused verification")
                threshold = max(noise or 0, stdev(gains)) / sqrt(3)
                passed = min(gains) > 0 and mean(gains) > threshold
                if target == original:
                    if max(gains) < 0 and mean(gains) < -threshold:
                        grade, parents, local, reversed_source, reason = "C", [], False, True, "source_reversed"
                    elif passed and not blocked:
                        # Only independent evidence on the original parent can rescue C.
                        grade, parents, local, reversed_source, reason = "B", [original], True, False, "local_confirmed"
                        entry.usage.pop("positive_suspended", None)
                        state["local_pairs"] = pairs
                    elif blocked or grade == "C":
                        grade, parents, reason = "C", [], "unresolved_source"
                    else:
                        grade, parents, reason = "B", [original], "local_only"
                elif grade != "C":
                    transferable = (local or len(independent_gains(entry)) >= 2)
                    if passed and transferable and not risk and (key, digest_json(target)) not in opposite:
                        grade, parents, reason = "A", [original, target], "cross_config_confirmed"
                    else:
                        grade, parents, reason = "B", [original], "scope_restricted"
                tried = dict(old.get("tried", {})) if old.get("stamp") == plan["stamp"] else {}
                tried[digest_json(target)] = index
                if reason == "cross_config_confirmed":
                    state["scope_reason"] = plan.get("request", {}).get("reason", "")
                state["last_condition"] = {k: v for k, v in target.items() if original[k] != v}
                state["hypothesis"] = plan.get("request", {}).get("reason", "")
                state.update(stamp=plan["stamp"], tried=tried, last_trial=index,
                    last_proposal=plan["operation"], probe_mean_gain=mean(gains),
                    probe_wins=sum(g > 0 for g in gains), threshold=threshold,
                    trial_seeds=old.get("trial_seeds", []) + [p["seed"] for p in pairs])
            state.update(grade=grade, parents=parents, edit=key, reason=reason,
                         source_reversed=reversed_source, local_confirmed=local,
                         conflicts=entry.usage.get("conflicting_seeds", 0))
            history[eid] = state
            if grade == "A" and len(parents) >= 2 and state.get("scope_reason"):
                entry.usage["scope_hint"] = dict(hypothesis=state["scope_reason"],
                    excluded=sorted(h for edit, h in opposite if edit == key))
            else:
                entry.usage.pop("scope_hint", None)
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
                    agreed = reason in ("local_confirmed", "source_reversed")
                else:
                    agreed = accepted[operation] == reason
                verdict = "accepted" if agreed else "rejected"
                if reason == "unresolved_source":
                    verdict = "deferred"
                history[eid]["verdict"] = verdict
            audit.append(dict(id=eid, previous=old.get("grade"), grade=grade, reason=reason,
                              operation=operation, verdict=verdict))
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
        if scopes:
            item.usage["validated_parents"] = [p for p in scopes[0] if all(p in s for s in scopes)]
    return live, history, audit
