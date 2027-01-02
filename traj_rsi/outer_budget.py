"""Seed assignment and reuse for one C diagnosis round. No B or test results."""

from math import isclose, isfinite

from eval_harness.suite import digest_json


def search_scores(archive, rows, index, seeds, *, recorded=None):
    """Only exact PO scores from the current C search on its outer validation split."""
    suite = archive.suite
    protocol = suite.training_protocol()
    partition = suite.cases[0].partition.sha256
    sign = 1 if suite.higher_is_better else -1
    scores = {}
    for row in rows:
        if (row.get("round_index") != index or row.get("role") != "normal"
                or row.get("stage") != "optimize_po" or row.get("suite_purpose") != "diagnosis"
                or row.get("protocol_sha256") != protocol or row.get("partition_sha256") != partition
                or row.get("scope") != archive.task or row.get("seed") not in seeds
                or row.get("parent_augmentation") or row.get("augmentation")
                or row.get("validation") is None or row.get("gain") is None):
            continue
        seed, value = row["seed"], row["validation"]
        if recorded is not None and row.get("parent_config") and row.get("trial_config"):
            recorded.add((seed, digest_json(row["parent_config"]), digest_json(row["trial_config"])))
        for config, score in ((row.get("trial_config"), value),
                              (row.get("parent_config"), value - sign * row["gain"])):
            if not config or not isfinite(score):
                continue
            key = digest_json(config)
            item = scores.setdefault(key, dict(config=config, scores={}))
            training = row.get("trial_training" if config == row.get("trial_config") else "parent_training") or {}
            if training.get("lr_usage"):
                item.setdefault("lr_usage", {})[seed] = training["lr_usage"]
            old = item["scores"].setdefault(seed, score)
            if not isclose(old, score, abs_tol=1e-12):
                raise ValueError(f"Inconsistent C validation scores for seed {seed}, configuration {key}")
    return scores


def available_scores(scores, default):
    return [dict(overrides={k: v for k, v in item["config"].items() if default.get(k) != v},
                 scores={str(s): v for s, v in sorted(item["scores"].items())})
            for _, item in sorted(scores.items())]


def options(pools, completed, remaining):
    """A new control must leave enough budget for a same-pool comparison."""
    choices = {}
    for purpose, seeds in pools.items():
        parents = [t["index"] for t in completed if t["purpose"] == purpose]
        if not seeds or (purpose == "review" and remaining < (2 if parents else 4)):
            continue
        if completed and completed[-1]["index"] == completed[-1]["parent"] and completed[-1]["purpose"] != purpose:
            continue
        if not parents and purpose == "review":
            seeds = seeds[:remaining // 2]
        elif parents:
            seeds = completed[parents[0]]["seeds"]
        choices[purpose] = dict(seeds=seeds, control=not parents, parents=parents or [len(completed)])
    return choices


def allocation(item, config, completed, choices, remaining, scores):
    purpose = item.get("purpose")
    if not isinstance(purpose, str) or purpose not in choices:
        raise ValueError(f"Choose purpose from {list(choices)}. See seed_options for legal parents.")
    option = choices[purpose]
    parent = item["parent"]
    if parent not in option["parents"]:
        raise ValueError(f"Choose parent from {option['parents']} for {purpose}.")
    candidates = option["seeds"] if option["control"] else completed[parent]["seeds"]
    cached = scores.get(digest_json(config), {}).get("scores", {}) if purpose == "explore" else {}
    left = remaining - (1 if option["control"] else 0)
    selected = []
    for seed in candidates:
        if seed in cached:
            selected.append(seed)
        elif left > 0:
            selected.append(seed)
            left -= 1
    if not selected or (purpose == "review" and len(selected) < 2):
        raise ValueError("Insufficient budget. Use an already measured exploration control or a different parent.")
    return selected, {s: cached[s] for s in selected if s in cached}


def discovery_agenda(rows, space, previous, trials=None):
    """Track joint edits, complete designs, independent replications and actual interaction tests."""
    counts = dict.fromkeys(space, 0)
    pairs = set()
    panels = {}
    for row in rows:
        if row.get("suite_purpose") != "diagnosis" or row.get("gain") is None:
            continue
        axes = sorted({c["parameter"] for c in row.get("effective_changes", [])} & counts.keys())
        for axis in axes:
            counts[axis] += 1
        if len(axes) == 2:
            pairs.add(tuple(axes))
        if (row.get("seed") is None or row.get("validation") is None
                or row.get("augmentation") or row.get("parent_augmentation")):
            continue
        scope = digest_json([row.get(k) for k in ("scope", "partition_sha256", "protocol_sha256")])
        key = (scope, row["seed"])
        panel = panels.setdefault(key, {})
        for config in (row.get("parent_config"), row.get("trial_config")):
            if config:
                panel[digest_json(config)] = config
    # A diagonal edit alone is not a factorial comparison.
    # Require identical four configurations, not just the same axis names, across seeds.
    designs = {}
    for (scope, seed), panel in panels.items():
        for base in panel.values():
            neighbors = {}
            for other in panel.values():
                if base.keys() != other.keys():
                    continue
                diff = [k for k in base if base[k] != other[k]]
                if len(diff) == 1 and diff[0] in counts:
                    neighbors.setdefault(diff[0], []).append(other[diff[0]])
            for x in neighbors:
                for y in neighbors:
                    if x >= y:
                        continue
                    for a in neighbors[x]:
                        for b in neighbors[y]:
                            fourth = digest_json({**base, x: a, y: b})
                            if fourth not in panel:
                                continue
                            hashes = sorted([digest_json(base), digest_json({**base, x: a}),
                                             digest_json({**base, y: b}), fourth])
                            cid = "interaction-" + digest_json(hashes)[:24]
                            designs.setdefault((scope, cid, x, y), set()).add(seed)
    complete, replicated, tested, significant = set(), set(), set(), set()
    details = []
    for (scope, cid, x, y), seeds in sorted(designs.items()):
        pair = (x, y)
        complete.add(pair)
        status = "explored"
        if len(seeds) >= 3:
            replicated.add(pair)
            status = "replicated"
        report = (trials or {}).get(cid, {})
        check_seeds = {d["seed"] for d in report.get("delta", [])}
        if len(check_seeds) >= 3 and check_seeds <= seeds and "test" in report:
            tested.add(pair)
            status = "tested_no_significant_interaction"
            if abs(report["effect"]) > max(report["test"]["threshold"], 1e-12):
                significant.add(pair)
                status = "significant_interaction"
        details.append(dict(id=cid, axes=[x, y], scope=scope, seeds=sorted(seeds), status=status))
    ranked = sorted(counts, key=lambda a: (counts[a], a))
    return dict(previous_cognition=previous, observations=counts,
                uncovered=[a for a in ranked if not counts[a]],
                explored_only=sorted(complete - replicated), replicated_pairs=sorted(replicated),
                tested_pairs=sorted(tested), significant_pairs=sorted(significant),
                needs_verification=sorted(complete - tested), factorial_designs=details,
                joint_only=sorted(pairs - complete), complete_four_cells=sorted(complete),
                untested_pairs=[[x, y] for i, x in enumerate(ranked) for y in ranked[i+1:]
                                if tuple(sorted((x, y))) not in complete][:8])


def pair_key(parent, child):
    return digest_json(sorted([digest_json(parent), digest_json(child)]))


def novelty_policy(rows, budget):
    seen, reviews = set(), {}
    for row in rows:
        if (row.get("suite_purpose") != "diagnosis" or row.get("gain") is None
                or not row.get("parent_config") or not row.get("trial_config")
                or row.get("augmentation") or row.get("parent_augmentation")):
            continue
        key = pair_key(row["parent_config"], row["trial_config"])
        seen.add(key)
        if row.get("role") == "autonomous" and row.get("seed") is not None:
            reviews.setdefault(key, set()).add(row["seed"])
    return dict(seen=sorted(seen), reviewed=sorted(k for k, v in reviews.items() if len(v) >= 3),
                explore_min=(3 * budget + 9) // 10, repeat_max=budget // 5)


def check_novelty(policy, completed, item, cfg, seeds):
    parent = completed[item["parent"]]
    key = pair_key(parent["config"], cfg)
    if item["purpose"] == "explore" and key in policy["seen"]:
        raise ValueError("Already screened in either direction. Try a new edit or use review.")
    if item["purpose"] == "review" and key in policy["reviewed"]:
        spent = sum(t["train_calls"] for t in completed if t.get("repeat_review"))
        if spent + len(seeds) > policy["repeat_max"]:
            raise ValueError("Repeat cap reached. Choose an unresolved comparison, not a prior review.")
        return True
    return False


def active_options(choices, completed, remaining, policy=None):
    """Reserve the first comparison for screening. Reviews need a complete fresh panel."""
    choices = dict(choices)
    if "explore" in choices and not any(t["index"] != t["parent"] for t in completed):
        choices.pop("review", None)
    review = choices.get("review")
    if review and policy:
        spent = sum(t["train_calls"] for t in completed
                    if t["purpose"] == "explore" and t["index"] != t["parent"])
        available = remaining - max(0, policy["explore_min"] - spent)
        limit = available // (2 if review["control"] else 1)
        if limit < 3 or (not review["control"] and limit < len(review["seeds"])):
            choices.pop("review")
            return choices
        if review["control"]:
            choices["review"] = review = dict(review, seeds=review["seeds"][:limit])
    if review and (len(review["seeds"]) < 3 or remaining < (6 if review["control"] else 3)):
        choices.pop("review")
    return choices
