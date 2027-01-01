"""Read-only suggestions for the outer planner, computed from diagnosis evidence."""
from collections import defaultdict
from itertools import combinations
from math import isclose, sqrt
from statistics import mean, stdev

from eval_harness.suite import digest_json


LIMIT = 5


def _overrides(parent, default):
    return {k: v for k, v in parent.items() if default.get(k) != v}


def _by_seed(entry, rounds):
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


def build_hints(memories, rows, usage, *, index, noise, default, probe, configs, scores, sign):
    rounds = {row["run_id"]: row.get("round_index") for row in rows}
    promising, conflicts, groups = [], [], defaultdict(list)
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
        if ((entry.evidence_grade == "B" and gain > 0) or
                (entry.evidence_grade == "C" and n == 1 and noise is not None and gain > noise)):
            promising.append(dict(item, mean_gain=gain, n=n,
                                  citations=usage.get(entry.experience_id, {}).get("citations", 0)))
        values, first = _by_seed(entry, rounds)
        conflict = _conflict(values, first, index, noise)
        if conflict:
            conflicts.append(dict(item, **conflict))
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
    return dict(promising=shortlist[:LIMIT], recent_conflicts=conflicts[:LIMIT],
                possible_interactions=_interactions(groups, noise, default, probe.space["space"]),
                coverage_gaps=_coverage(probe, default, configs, scores, sign))
