"""V29.4: stage-specific views and matched contrasts from existing competition runs."""
from itertools import combinations
from statistics import mean

from .frozen_evidence import memory_view


def select(record, keys):
    return {k: record[k] for k in keys if k in record}


def stage_view(payload, stage):
    """Keep original evidence on disk. Only pass the context needed for this stage."""
    view = select(payload, ("task_context", "current_policy", "strategy_diagnosis"))
    if "memory_profile" in payload:
        profile = payload["memory_profile"]
        view["memory_profile"] = memory_view(profile, stage) if stage == "plan" else profile
    lessons = payload.get("strategy_memory", [])
    keys = ["lesson_id", "outcome", "competition_gain", "recheck_gain", "next_hypothesis"]
    if stage == "diagnosis":
        keys += ["observation", "hypothesis_status", "memory_interaction"]
        view.update(select(payload, ("failure_diagnosis", "search_trajectories")))
    elif stage != "plan":
        keys += ["proposed_memory_ids", "rules", "inherit", "revise", "optional_adjustments", "expected_behavior_change"]
        ids = {i for d in payload["strategy_diagnosis"]["diagnosis"] for i in d["evidence_ids"]}
        steps = payload["search_trajectories"]
        ids.update(s["id"] for s in steps[:4])
        fields = ("id", "mode", "gain", "target", "conflict", "stagnation", "changed_vs_reference", "paired_search_gain")
        if "continuation" in payload.get("current_policy", {}):
            fields += ("edits",)
        view["search_trajectories"] = [select(s, fields) for s in steps if s["id"] in ids]
        if stage == "critic":
            keys = ["lesson_id", "outcome", "observation", "competition_gain"]
    view["strategy_memory"] = [select(x, keys) for x in lessons]
    view["evolution_history"] = [select(r, ("round_index", "accepted", "promotion_outcome"))
                                 for r in payload.get("evolution_history", [])]
    if stage in ("diagnosis", "evidence"):
        for summary, lesson in zip(view["strategy_memory"], lessons):
            summary["analysis"] = [select(a, ("contrast_id", "scope", "fields", "mean_gain", "evidence_strength"))
                                   for a in lesson.get("analysis", [])[:2]]
    return view


def contrasts(parent, records):
    """Right minus left using only the same frozen-reference competition seeds."""
    arms = {0: (parent, {})}
    for r in records:
        pairs = r["competition"]["pairs"]
        if r["outcome"] != "incomplete" and pairs and all(p.get("gain") is not None for p in pairs.values()):
            arms[r["slot"]] = (r["rules"], {p["seed"]: (k, p) for k, p in pairs.items()})
    results = {}
    for (left, (base, a)), (right, (rules, b)) in combinations(arms.items(), 2):
        if left and a.keys() != b.keys():
            continue
        fields = [k for k in base if base[k] != rules[k]]
        if not fields:
            continue
        deltas, ids, efficiency = [], [], []
        for seed, (key, pair) in sorted(b.items()):
            other = a[seed][1] if left else dict(gain=0, efficiency_gain=0)
            ids.append([a[seed][0], key] if left else [key])
            deltas.append(pair["gain"] - other["gain"])
            if pair.get("efficiency_gain") is not None and other.get("efficiency_gain") is not None:
                efficiency.append(pair["efficiency_gain"] - other["efficiency_gain"])
        results[f"C{right}-C{left}"] = dict(
            slots=[left, right], fields=fields, scope="component" if len(fields) == 1 else "combination",
            seed_pairs=ids, gains=deltas, mean_gain=mean(deltas),
            efficiency_gain=mean(efficiency) if len(efficiency) == len(deltas) else None,
            consistency="positive" if min(deltas) > 0 else "negative" if max(deltas) < 0 else
                        "tie" if not any(deltas) else "mixed")
    return results


def interactions(contrasts):
    """Only a complete two-field factorial permits a difference of differences."""
    result = {}
    for i, j in combinations((1, 2, 3), 2):
        k = 6 - i - j
        keys = [f"C{slot}-C0" for slot in (i, j, k)]
        if any(key not in contrasts for key in keys):
            continue
        a, b, joint = [contrasts[key] for key in keys]
        if len(a["fields"]) != 1 or len(b["fields"]) != 1 or len(joint["fields"]) != 2:
            continue
        if set(a["fields"] + b["fields"]) != set(joint["fields"]):
            continue
        edges = [contrasts.get(f"C{max(slot, k)}-C{min(slot, k)}") for slot in (i, j)]
        if any(not c or c["scope"] != "component" for c in edges):
            continue
        gains = [z - x - y for x, y, z in zip(a["gains"], b["gains"], joint["gains"])]
        result["joint"] = dict(fields=joint["fields"], single_arms=keys[:2], joint_arm=keys[2],
                               gains=gains, mean_gain=mean(gains))
    return result


def compact_reflection(payload):
    records = []
    for r in payload["candidates"]:
        record = select(r, ("slot", "rules", "hypothesis", "outcome", "screening", "proposed_memory_ids"))
        for stage in ("competition", "recheck"):
            detail = r[stage]
            pairs = {}
            for key, pair in detail["pairs"].items():
                a, b = pair.get("reference", []), pair.get("candidate", [])
                changes = [y["turn"] for x, y in zip(a, b)
                           if any(x.get(f) != y.get(f) for f in ("mode", "target", "parent", "edits"))]
                pairs[key] = dict(select(pair, ("gain", "same_search", "efficiency_gain")),
                                  changed_turns=changes,
                                  targets=sorted({s["target"] for s in b if s["target"]}),
                                  changed_targets=[y["turn"] for x, y in zip(a, b) if x["target"] != y["target"]],
                                  changed_actions=[y["turn"] for x, y in zip(a, b)
                                                   if (x["parent"], x["edits"]) != (y["parent"], y["edits"])],
                                  reference=[s["mode"] for s in a],
                                  candidate=[s["mode"] for s in b])
            record[stage] = dict(select(detail, ("mean_gain", "efficiency_gain", "errors")), pairs=pairs,
                                 memory_gain=(detail.get("memory_delta") or {}).get("gain"))
        records.append(record)
    return dict(payload, candidates=records)
