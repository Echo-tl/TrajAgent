"""V29: route each PO turn using only evidence visible to this search."""
from collections import defaultdict
import json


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
        gain = item.get("mean_support_gain") or 0
        targets[item["experience_id"]] = keys
        options.append(dict(id=item["experience_id"], grade=item["evidence_grade"],
                            match_class=match.get("class", "similar"), utility=gain * confidence,
                            uncertainty=item.get("standard_error") or 0))
    for option in options:
        option["conflict"] = any(len(signs[key]) > 1 for key in targets[option["id"]])
    return options


def route(policy, state):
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
