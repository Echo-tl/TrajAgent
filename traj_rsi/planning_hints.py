"""Read-only suggestions for the outer planner, computed from diagnosis evidence."""
from collections import defaultdict
from itertools import combinations
from math import isclose, sqrt
from statistics import mean, stdev

from eval_harness.suite import digest_json


LIMIT = 5
DEFAULT_PAUSE_ROUNDS = 2


def _overrides(parent, default):
    return {k: v for k, v in parent.items() if default.get(k) != v}


def by_seed(entry, rounds):
    values = defaultdict(set)
    first = {}
    for obs in entry.supporting_evidence + entry.counterexamples:
        if not obs.partition_sha256 or obs.seed is None:
            continue
        key = obs.partition_sha256, obs.seed
        values[key].add(obs.validation_gain)
        r = rounds.get(obs.run_id)
        if r is not None:
            first[key] = min(r, first.get(key, r))
    return {k: mean(v) for k, v in values.items()}, first


def _panel(gains, noise):
    """Report the shared gate's detectability threshold without changing any grade."""
    n = len(gains)
    avg = mean(gains) if n else None
    threshold = max(noise or 0., stdev(gains)) / sqrt(n) if n >= 2 else None
    return dict(n=n, mean_gain=avg, threshold=threshold,
                clear=threshold is not None and abs(avg) > threshold)


def review_advice(entries, rows, noise, panel_size, pause_rounds=DEFAULT_PAUSE_ROUNDS):
    """Recompute optional advice for exact edits only. No selector state or final-test data."""
    rounds = {r["run_id"]: r.get("round_index") for r in rows}
    advice = {}
    for entry in entries:
        gate = entry.usage["paired_gate"]
        if not gate["n"] or not entry.action.get("changes"):
            continue
        values, first = by_seed(entry, rounds)
        # Inner search precedes planning within a round. A post-hoc contrast
        # contributes evidence, but cannot count as a planned replication.
        origin = {}
        for obs in entry.supporting_evidence + entry.counterexamples:
            key = (obs.partition_sha256, obs.seed)
            rnd = rounds.get(obs.run_id)
            if rnd is None or first.get(key) != rnd:
                continue
            phase = 1 if obs.role in ("autonomous", "automatic_contrast") else 0
            origin[key] = min(origin.get(key, (rnd, phase)), (rnd, phase))
        direct = defaultdict(set)
        discovery = []
        if origin:
            start = min(origin.values())
            discovery = [values[k] for k, when in origin.items() if when == start]
            discovery_splits = {k[0] for k, when in origin.items() if when == start}
            for obs in entry.supporting_evidence + entry.counterexamples:
                key = (obs.partition_sha256, obs.seed)
                rnd = rounds.get(obs.run_id)
                if (obs.role == "autonomous" and rnd is not None and origin.get(key) == (rnd, 1)
                        and (rnd, 1) > start and key[0] in discovery_splits):
                    direct[rnd].add(key)
        panels = [dict(round=r, **_panel([values[k] for k in sorted(keys)], noise))
                  for r, keys in sorted(direct.items()) if len(keys) >= 2]
        pooled = _panel([values[k] for p in panels for k in sorted(direct[p["round"]])], noise)
        initial = _panel(discovery, noise)
        gain = gate["mean_gain"]
        # A sign flip inside the uncertainty band alone is not a conflict.
        clear = [p for p in panels if p["clear"]]
        opposed = any(p["mean_gain"] * gain < 0 for p in clear)
        reversal = bool(_conflict(values, first, max(first.values(), default=0), noise))
        conflict = opposed or reversal or bool(entry.usage.get("inner_outer_conflict"))
        cutoff = max(noise or 0., gate["stdev"] or 0.) / sqrt(panel_size) if panel_size >= 2 else None
        if (entry.evidence_grade == "A" and clear and not conflict
                and initial["mean_gain"] * gain > 0):
            status, reason = "reuse", "grade_A_confirmed_on_fresh_seeds"
        elif (entry.evidence_grade != "A" and len(panels) >= pause_rounds
              and (not pooled["clear"] or opposed or pooled["mean_gain"] * initial["mean_gain"] < 0)):
            status, reason = "pause", "inconclusive_or_conflicting_replications"
        elif conflict:
            status, reason = "review", "conflicting_evidence"
        elif entry.evidence_grade == "A":
            status, reason = "review", "needs_direct_confirmation"
        elif (cutoff is not None and abs(gain) > cutoff
              and (gate["n"] > 1 or (noise is not None and abs(gain) > noise))):
            status, reason = "review", "potentially_resolvable_effect"
        else:
            status, reason = "low_priority", "limited_signal_for_current_budget"
        advice[entry.experience_id] = dict(status=status, reason=reason, discovery=initial,
            review_rounds=len(panels), panels=panels, pooled_reviews=pooled, estimated_cutoff=cutoff)
    return advice


def _conflict(values, first, index, noise):
    # Reusing a seed in a later round is not independent confirmation.
    if not first:
        return
    latest = max(first.values())
    if latest < index - 1:
        return
    old = [values[k] for k, r in first.items() if r < latest]
    new = [values[k] for k, r in first.items() if r == latest]
    if not old or mean(old) * mean(new) >= 0:
        return
    spread = stdev(new) if len(new) > 1 else 0.
    threshold = max(noise or 0., spread) / sqrt(len(new))
    if abs(mean(new)) > threshold and not isclose(abs(mean(new)), threshold) and (noise is not None or len(new) > 1):
        return dict(latest_round=latest, prior_mean=mean(old), prior_n=len(old),
                    recent_mean=mean(new), recent_n=len(new), threshold=threshold)


def _interactions(groups, noise, default, space):
    candidates = []
    if noise is None:
        return candidates
    for edits in groups.values():
        for (left, x), (right, y) in combinations(edits, 2):
            a, b = (e.conditions["parent_config"] for e in (left, right))
            if a.keys() != b.keys():
                continue
            diff = [k for k in a if a[k] != b[k]]
            if len(diff) != 1 or diff[0] not in space:
                continue
            shared = sorted(x.keys() & y.keys())
            if not shared:
                continue
            delta = mean(y[k] - x[k] for k in shared)
            if abs(delta) <= noise or isclose(abs(delta), noise):
                continue
            moderator = diff[0]
            candidates.append(dict(parent_overrides=_overrides(a, default),
                                   edit={c["parameter"]: c["after"] for c in left.action["changes"]},
                                   moderator=moderator, levels=[a[moderator], b[moderator]],
                                   paired_means=[mean(x[k] for k in shared), mean(y[k] for k in shared)],
                                   difference=delta, matched_n=len(shared),
                                   example_seeds=[k[1] for k in shared[:3]]))
    candidates.sort(key=lambda item: (item["matched_n"], abs(item["difference"])), reverse=True)
    return candidates[:LIMIT]


def _coverage(probe, default, configs, scores, sign):
    """Hold every other parameter fixed. Only show legal, unobserved examples."""
    options = []
    ranked = sorted(configs, key=lambda h: sign * mean(scores[h].values()), reverse=True)
    for key, spec in probe.space["space"].items():
        if spec.get("derived_from") or not spec.get("tunable", True):
            continue
        contexts = defaultdict(dict)
        observed = set()
        for h, cfg in configs.items():
            if key in cfg:
                context = digest_json({k: v for k, v in cfg.items() if k != key})
                contexts[context][cfg[key]] = h
                observed.add(cfg[key])
        # One example per parameter, preferring strong, sparsely explored parents.
        for h in ranked:
            parent = configs[h]
            if key not in parent:
                continue
            tested = contexts[digest_json({k: v for k, v in parent.items() if k != key})]
            pool = set(spec.get("choices", observed))
            v = parent[key]
            if "choices" not in spec and type(v) in (float, int):
                if spec.get("type") == "int":
                    pool.update((v - 1, v + 1, v // 2, v * 2))
                else:
                    pool.update((v / 2, v * 2))
                    if "ge" in spec and "le" in spec:
                        pool.add((spec["ge"] + spec["le"]) / 2)
            choices = [w for w in sorted(pool - tested.keys()) if probe.legal({**parent, key: w})]
            if not choices:
                continue
            choices.sort(key=lambda w: (w not in observed, abs(w-v) if type(v) in (int, float) else 0))
            # Include an example outside the globally observed set where possible.
            novel = next((w for w in choices if w not in observed), None)
            if novel is not None and novel not in choices[:3]:
                choices[2] = novel
            options.append(dict(parameter=key, parent_overrides=_overrides(parent, default),
                                tested_seed_counts=[[w, len(scores[ref])] for w, ref in sorted(tested.items())],
                                untried_examples=choices[:3], parent_score=mean(scores[h].values())))
            break
    options.sort(key=lambda x: (len(x["tested_seed_counts"]), -sign * x["parent_score"],
                                -len(x["untried_examples"]), x["parameter"]))
    return options[:LIMIT]


def build_hints(memories, rows, usage, *, index, noise, default, probe, configs, scores, sign, reviews):
    rounds = {row["run_id"]: row.get("round_index") for row in rows}
    promising, conflicts, groups = [], [], defaultdict(list)
    priorities = {"review": [], "reuse": [], "pause": []}
    for entry in memories:
        parent = entry.conditions.get("parent_config")
        changes = entry.action.get("changes")
        if not parent or not changes:
            continue
        stats = entry.usage["paired_gate"]
        n, gain = stats["n"], stats["mean_gain"]
        if not n:
            continue
        item = dict(id=entry.experience_id, parent_overrides=_overrides(parent, default),
                    edit={c["parameter"]: c["after"] for c in changes}, grade=entry.evidence_grade)
        review = reviews[entry.experience_id]
        status = review["status"]
        if status in priorities:
            priorities[status].append(dict(item, reason=review["reason"], n=n, mean_gain=gain,
                                           review_rounds=review["review_rounds"]))
        if status == "review" and ((entry.evidence_grade == "B" and gain > 0) or
                (entry.evidence_grade == "C" and n == 1 and noise is not None and gain > noise)):
            promising.append(dict(item, mean_gain=gain, n=n,
                                  citations=usage.get(entry.experience_id, {}).get("citations", 0)))
        values, first = by_seed(entry, rounds)
        conflict = _conflict(values, first, index, noise)
        if conflict:
            conflicts.append(dict(item, review_status=status, **conflict))
        if len(changes) == 1:
            key = digest_json([entry.conditions.get(k) for k in
                               ("protocol_sha256", "training_budget", "llm_model", "parent_augmentation")] + [changes])
            groups[key].append((entry, values))

    promising.sort(key=lambda x: (-x["mean_gain"], -x["citations"], x["n"], x["id"]))
    # Surface simple replications alongside high-gain bundles and single-seed leads.
    leaders = {}
    for x in promising:
        leaders.setdefault((x["grade"], len(x["edit"]) == 1), x)
    shortlist = sorted(leaders.values(), key=lambda x: (len(x["edit"]) != 1, x["grade"]))
    shortlist += [x for x in promising if x not in shortlist]
    conflicts.sort(key=lambda x: abs(x["recent_mean"] - x["prior_mean"]), reverse=True)
    # Show both directions in history, but allocate one shortlist slot per pair.
    for status, items in priorities.items():
        items.sort(key=lambda x: (x["reason"] == "conflicting_evidence", len(x["edit"]) == 1,
                                 x["mean_gain"] > 0, x["review_rounds"] == 1, x["n"] > 1,
                                 abs(x["mean_gain"]), x["n"]), reverse=True)
        unique = {}
        for item in items:
            parent = {**default, **item["parent_overrides"]}
            pair = tuple(sorted((digest_json(parent), digest_json({**parent, **item["edit"]}))))
            unique.setdefault(pair, item)
        priorities[status] = list(unique.values())[:LIMIT]
    return dict(**priorities, promising=shortlist[:LIMIT], recent_conflicts=conflicts[:LIMIT],
                possible_interactions=_interactions(groups, noise, default, probe.space["space"]),
                coverage_gaps=_coverage(probe, default, configs, scores, sign))
