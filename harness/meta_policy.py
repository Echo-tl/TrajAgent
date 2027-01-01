"""V29: route each PO turn using only evidence visible to this search."""
from collections import defaultdict
import json
import re


def prioritize_evidence(entries):
    """Reserve the front of the prompt for one applicable example from each grade."""
    first = {}
    for entry in entries:
        grade = getattr(entry, "evidence_grade", None)
        if grade in ("A", "B") and grade not in first and entry.prompt_item()["direction"] == "positive":
            first[grade] = entry
    ids = {entry.experience_id for entry in first.values()}
    return [*first.values(), *(entry for entry in entries if entry.experience_id not in ids)]


def memory_options(items):
    """Group conflicting recommendations by parameter and direction on this parent."""
    signs = defaultdict(set)
    targets = {}
    options = []
    for item in items:
        if item.get("source") != "distilled" or item.get("evidence_grade") not in ("A", "B"):
            continue
        action = item["action"]
        changes = action.get("changes") or action.get("directions") or []
        # A joint edit cannot identify the effect of any single component.
        # Compare joint observations only for the same complete intervention.
        intervention = tuple(sorted((c["parameter"], json.dumps(c.get("before")),
                                     json.dumps(c.get("after", c.get("direction")))) for c in changes))
        if item["direction"] != "mixed":
            signs[intervention].add(item["direction"])
        keys = [intervention]
        for change in changes:
            direction = change.get("direction")
            if not direction:
                before, after = change.get("before"), change.get("after")
                if isinstance(before, (int, float)) and isinstance(after, (int, float)):
                    direction = "increase" if after > before else "decrease"
            if len(changes) == 1 and direction in ("increase", "decrease") and item["direction"] != "mixed":
                sign = 1 if direction == "increase" else -1
                key = (change["parameter"], json.dumps(change.get("before")))
                keys.append(key)
                signs[key].add(sign if item["direction"] == "positive" else -sign)
        if item["direction"] != "positive" or not changes or item.get("usage", {}).get("positive_suspended"):
            continue
        match = item.get("retrieval_match", {})
        confidence = match.get("confidence_multiplier", 0.5)
        gain = item.get("mean_all_gain", item.get("mean_support_gain")) or 0
        targets[item["experience_id"]] = keys
        options.append(dict(id=item["experience_id"], grade=item["evidence_grade"],
                            match_class=match.get("class", "similar"), utility=gain * confidence,
                            uncertainty=item.get("standard_error") or 0))
    for option in options:
        option["conflict"] = any(len(signs[key]) > 1 for key in targets[option["id"]])
    return options


def _route(policy, state):
    available = state["options"]
    reliable, uncertain, conflicts = [], [], []
    for option in available:
        exact = option.get("match_class") == "exact"
        if option["conflict"]:
            conflicts.append(option)
            uncertain.append(option)
        elif option["grade"] == "A":
            if exact or policy.similar_A_action == "exploit":
                reliable.append(option)
            else:
                uncertain.append(option)
        elif exact or policy.similar_B_action == "verify":
            uncertain.append(option)
    verify = state["remaining"] > 1 and state["verified"] < policy.max_verify_steps

    def choose(mode, reason, pool=()):
        target = None
        if pool:
            def value(option):
                bonus = option["uncertainty"] if mode == "verify" else 0
                return option["utility"] + bonus
            target = max(pool, key=value)["id"]
        return dict(search_mode=mode, mode_reason=reason, target_memory_id=target)

    if state["remaining"] == 1:
        if policy.finish == "refine":
            return choose("exploit", "last_turn_refine", reliable)
        if policy.finish == "explore":
            return choose("explore", "last_turn_explore")
    elif state["turn"] == 1:
        if policy.opening == "explore":
            return choose("explore", "opening")
        if policy.opening == "verify" and verify and uncertain:
            return choose("verify", "opening", uncertain)
    for rule in policy.order:
        if rule == "stalled" and state["stagnation"] >= policy.stall_after:
            return choose("explore", rule)
        if rule == "reliable" and reliable:
            return choose("exploit", rule, reliable)
        if rule in ("conflict", "uncertain") and verify:
            pool = conflicts if rule == "conflict" else uncertain
            if pool:
                return choose("verify", rule, pool)
    return choose("explore", "no_applicable_rule")


def action_state(data, parent_id, best_id, fixed_id, items, warnings, memory, limit):
    """Compute feasible edits once. Replay uses only facts visible before this turn."""
    from .search_space import feasible_domain, legal_config

    parent = data["configs"].get(parent_id, {})
    domains = {k: {"choices": [v for v in spec["choices"] if v != parent[k]]} if "choices" in spec else {}
               for k, spec in data["space"].items() if k in parent and spec["type"] in ("int", "float", "number")}
    possible = feasible_domain(data, parent, domains, 1, {})
    groups = {k: data["categories"].get(k) for k in sorted(possible)}
    transfers = {}
    for item in items:
        if not item["experience_id"].startswith("transfer-") or item.get("direction") != "positive":
            continue
        edits = item["action"]["tested_changes"][0]
        update = {e["parameter"]: e["after"] for e in edits}
        cfg = {**parent, **update}
        if (update.keys() <= data["space"].keys() and (not limit or len(update) <= limit)
                and cfg not in data["configs"].values() and legal_config(data, cfg)):
            transfers[item["experience_id"]] = update
    cautions = []
    for row in warnings:
        c = row["conditions"]
        if (any(getattr(memory, k, None) != v for k, v in row["scope"].items())
                or any(c.get(k) != getattr(memory, k, None) for k in ("protocol_sha256", "epochs", "parent_augmentation"))
                or any(parent.get(e["parameter"]) != e["before"] for e in row["changes"])):
            continue
        cautions.append({k: row[k] for k in ("kind", "changes", "seeds", "zero_rate", "mean_abs_gain")})
    return dict(groups=groups, touched=data["touched"], transfers=transfers, warnings=cautions[:8],
                improved=parent_id == data["previous"] and (data["facts"].get("gain_from_best") or 0) > 0,
                last=sorted(data["last"]), same_parent=best_id == fixed_id)


def route(policy, state):
    result = _route(policy, state)
    action = state.get("action_state")
    if not action or not hasattr(policy, "continuation"):
        return result
    groups = action["groups"]
    available = set(groups)
    low = [w for w in action["warnings"] if w["kind"] == "low_gain"]
    conflicts = [w for w in action["warnings"] if w["kind"] == "conflict"]
    if policy.low_gain_action != "allow":
        conflicts += low
    if conflicts:
        result["action_warnings"] = conflicts
    if policy.low_gain_action == "avoid" and low:
        # Never ban individual members of an unproductive joint intervention.
        avoided = {w["changes"][0]["parameter"] for w in low if len(w["changes"]) == 1}
        if available - avoided and avoided & available:
            result["avoid_parameters"] = sorted(available & avoided)
            available -= avoided
    novel = available.difference(action["touched"])
    reserve = state["remaining"] <= policy.exploration_quota and bool(novel)
    diversify = action["improved"] and policy.continuation == "diversify" and novel
    if reserve or diversify:
        result.update(search_mode="explore", target_memory_id=None,
                      mode_reason="reserved_exploration" if reserve else "diversify",
                      require_any=sorted(novel))
        return result
    if action["improved"] and policy.continuation == "deepen" and state["verified"] < policy.max_verify_steps:
        for key, update in action["transfers"].items():
            if set(update).intersection(action["last"]) and not set(update).intersection(result.get("avoid_parameters", [])):
                result.update(search_mode="verify", mode_reason="continue_joint_edit", target_memory_id=key)
                break
    target = result["target_memory_id"]
    if target in action["transfers"] and set(action["transfers"][target]).intersection(result.get("avoid_parameters", [])):
        result.update(search_mode="explore", target_memory_id=None, mode_reason="avoid_low_gain")
    if result["target_memory_id"] in action["transfers"]:
        result["verify_edit"] = action["transfers"][target]
    elif result["search_mode"] == "explore":
        preferred = sorted(k for k in available if groups[k] == policy.parameter_priority)
        if preferred:
            result["require_any"] = preferred
    return result


def action_error(decision, edits):
    actual = {e["parameter"]: e["after"] for e in edits}
    if decision.get("verify_edit") and actual != decision["verify_edit"]:
        return f"Verify exactly this joint edit: {decision['verify_edit']}"
    if decision.get("require_any") and not set(actual).intersection(decision["require_any"]):
        return f"Change at least one of {decision['require_any']}"
    if set(actual).intersection(decision.get("avoid_parameters", [])):
        return f"Avoid low-return parameters {decision['avoid_parameters']}"
    return None


def direction_error(reason, overrides, parent):
    """Only reject explicit direction claims immediately naming a numeric parameter."""
    if not isinstance(reason, str) or not isinstance(overrides, dict):
        return None
    for name, value in overrides.items():
        old = parent.get(name)
        if type(old) not in (int, float) or type(value) not in (int, float) or old == value:
            continue
        wrong = "raise|increase|提高|增大" if value < old else "lower|decrease|reduce|降低|减小"
        if re.search(rf"(?:^|[.,;:，。；]\s*|^\s*)(?:{wrong})\s*{re.escape(name)}\b", reason, re.I):
            direction = "decreases" if value < old else "increases"
            return f"{name} {direction} from {old} to {value}. Correct the reason or edit."
    return None
