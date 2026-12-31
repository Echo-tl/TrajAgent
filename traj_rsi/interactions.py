"""V30.8: propose and test two-factor contrasts using observed diagnosis edits."""
from itertools import combinations
from math import sqrt
from statistics import mean, stdev

from eval_harness.suite import digest_json
from harness.experience import DistilledExperience, RuleEvidence, direction_vote
from .memory_selector import CRITICAL, critical_value, round_tests

# Reserve a stricter 2.5% nominal level for the additional local recovery path.
# Two-sided t cutoffs at 1 - LOCAL_ALPHA / (2 * number of edges).
# Keyed by family size and the existing round test's residual degrees of freedom.
LOCAL_ALPHA = 0.025
LOCAL_CRITICAL = {
    2: {2: 8.8602000346543, 4: 4.314656048886739, 6: 3.521222710509265,
        8: 3.205955453323, 10: 3.038243334128, 12: 2.934458920948},
    4: {2: 12.589740561191844, 4: 5.261057575065824, 6: 4.1151701175957145,
        8: 3.676567780902, 10: 3.447721188955, 12: 3.307782652675},
}


def _obs_id(obs):
    return f"{obs.run_id}/{obs.step_id}"


def _changes_key(changes):
    return digest_json(sorted((c["parameter"], c["before"], c["after"]) for c in changes))


def _action_key(parent, changes):
    return digest_json([parent, sorted((c["parameter"], c["before"], c["after"]) for c in changes)])


def _contrast_test(gains, pooled_var, pooled_df, *, var_scale=1.0, force_isolate=False):
    local_var = stdev(gains) ** 2
    expected_var = var_scale * pooled_var
    isolate = force_isolate or pooled_df <= 2 or local_var > 4 * expected_var
    df = 2 if isolate else pooled_df
    se = sqrt((local_var if isolate else expected_var) / 3)
    return dict(test_alpha=0.05, test_df=df, pooled_variance=expected_var,
                local_variance=local_var, standard_error=se, isolated=isolate,
                threshold=critical_value(df) * se)


def candidates(entries, tried, legal, tunable, default_config=None, noise=None, rows=None):
    """Compare the same edit in different contexts or two edits from a shared parent."""
    singles = []
    for entry in entries:
        changes = entry.action.get("changes", [])
        parent = entry.conditions.get("parent_config")
        if len(changes) != 1 or not parent or entry.stage != "optimize_po":
            continue
        change = changes[0]
        name = change["parameter"]
        if name not in parent or parent[name] != change["before"] or change["after"] == parent[name]:
            continue
        if name not in tunable:
            continue
        evidence = entry.require_diagnosis().supporting_evidence + entry.counterexamples
        singles.append((entry, parent, name, change["after"], evidence))

    tested_pairs = ({frozenset(r["pair"]) for r in tried.values() if isinstance(r, dict) and r.get("pair")}
                    if isinstance(tried, dict) else set())
    config_scores = {}
    best_score = None
    higher = singles[0][0].scope.higher_is_better if singles else True
    sign = 1 if higher else -1
    if rows:
        grouped = {}
        for row in rows:
            val = row.get("validation")
            if val is None:
                continue
            if row.get("trial_config"):
                grouped.setdefault(digest_json(row["trial_config"]), []).append(val)
            if row.get("parent_config") and row.get("gain") is not None:
                grouped.setdefault(digest_json(row["parent_config"]), []).append(val - sign * row["gain"])
        config_scores = {k: mean(v) for k, v in grouped.items()}
        if config_scores:
            best_score = max(config_scores.values()) if higher else min(config_scores.values())

    def anchor_rank(item):
        entry, parent, _, _, evidence = item
        return (bool(default_config is not None and parent == default_config),
                len({e.run_id for e in evidence}), len(evidence), entry.experience_id)

    found = {}
    for left, right in combinations(singles, 2):
        source, base, a, after, first = left
        peer, other, b, value, second = right
        if source.scope != peer.scope or base.keys() != other.keys():
            continue
        if any(source.conditions.get(k) != peer.conditions.get(k)
               for k in ("protocol_sha256", "epochs", "parent_augmentation", "training_budget")):
            continue
        if len({e.run_id for e in first + second}) < 2:
            continue
        partitions = {e.partition_sha256 for e in first + second}
        if len(partitions) != 1 or None in partitions:
            continue
        if a == b and after == value:
            # Prefer the default or better-supported parent as the base anchor.
            if anchor_rank(right) > anchor_rank(left):
                source, base, a, after, first, peer, other, b, value, second = (
                    peer, other, b, value, second, source, base, a, after, first)
            gains = [mean(e.validation_gain for e in group) for group in (first, second)]
            moderators = [k for k in sorted(tunable) if k in base and k != a and base[k] != other[k]]
            contrast = abs(gains[0] - gains[1])
            if not contrast or not moderators:
                continue
            kind = "same_edit"
            diff_count = sum(1 for k in base if base[k] != other[k])
            opposite_sign = (gains[0] > 0) != (gains[1] > 0) and gains[0] != 0 and gains[1] != 0
        elif a != b and base == other:
            gains = [mean(e.validation_gain for e in group) for group in (first, second)]
            moderators = [b]
            contrast = min(map(abs, gains))
            if not contrast:
                continue
            kind = "shared_parent"
            diff_count = 1
            opposite_sign = False
        else:
            continue
        for moderator in moderators:
            target = other[moderator] if kind == "same_edit" else value
            arms = [base, {**base, a: after}, {**base, moderator: target},
                    {**base, a: after, moderator: target}]
            if not all(legal(config) for config in arms):
                continue
            key = "interaction-" + digest_json(sorted(map(digest_json, arms)))[:24]
            if key in tried or key in found:
                continue
            found[key] = dict(id=key, kind=kind, A=a, B=moderator, arms=arms,
                              sources=[source.experience_id, peer.experience_id],
                              historical_gains=gains, other_parent=other, contrast=contrast,
                              moderator_diff_count=diff_count, opposite_sign=opposite_sign,
                              **({"base_score": config_scores.get(digest_json(base)),
                                  "other_score": config_scores.get(digest_json(other)),
                                  "best_score": best_score} if best_score is not None else {}))
    # Contrasts within two standard deviations of training noise, already-tested parameter pairs,
    # and low-baseline starts far below the best observed score are deprioritized.
    distinct, variants = {}, []
    low_gap = max(0.05, 4 * (noise or 0))

    def noisy(card):
        # A same_edit contrast combines four scores and a shared_parent gain combines two.
        scores = 4 if card["kind"] == "same_edit" else 2
        return card["contrast"] <= 2 * sqrt(scores) * (noise or 0)

    def pair_tested(card):
        return frozenset((card["A"], card["B"])) in tested_pairs

    def low_baseline(card):
        if best_score is None or card.get("base_score") is None:
            return False
        return sign * (best_score - card["base_score"]) > low_gap

    ordered = sorted(found.values(), key=lambda c: (
        noisy(c),
        pair_tested(c),
        low_baseline(c),
        not (c["kind"] == "same_edit" and c["opposite_sign"]),
        c["moderator_diff_count"] != 1,
        -c["contrast"],
        c["id"],
    ))
    for card in ordered:
        pair = frozenset((card["A"], card["B"]))
        if pair in distinct:
            variants.append(card)
        else:
            distinct[pair] = card
    return sorted([*distinct.values(), *variants],
                  key=lambda c: (noisy(c), pair_tested(c), low_baseline(c)))[:8]


def select_interaction(reflection, options):
    choice = reflection.get("interaction")
    if choice is None:
        return None
    if (not isinstance(choice, dict) or set(choice) != {"id", "reason", "direction"}
            or choice["direction"] not in ("increase", "decrease")
            or not isinstance(choice["reason"], str) or not choice["reason"].strip()):
        return None
    for card in options:
        if card["id"] == choice["id"] and card in reflection.get("interactions", []):
            return dict(card, prediction=choice["direction"], reason=choice["reason"])
    return None


def paired_plans(card):
    if not card:
        return []
    return [dict(id=f"{card['id']}-{i}", parent=card["arms"][offset], child=card["arms"][offset + 1])
            for i, offset in enumerate((0, 2))]


def _make_rule(exp_id, parent, child, changes, pairs, source, index, rule_text, usage_extra):
    evidence = []
    for row in pairs:
        seed = row["seed"]
        gain = row["gain"]
        outcome = "improved" if gain > 0 else "regressed" if gain < 0 else "tied"
        evidence.append(RuleEvidence(
            run_id=f"round-{index:02d}/probes/{seed}", step_id=exp_id,
            exp_id=digest_json(child), parent_exp_id=digest_json(parent),
            config_sha256=digest_json(child), seed=seed, suite_purpose="diagnosis",
            partition_sha256=source.supporting_evidence[0].partition_sha256,
            outcome=outcome, validation_gain=gain))
    conditions = {k: source.conditions[k] for k in (
        "epochs", "protocol_sha256", "training_budget", "llm_model", "parent_augmentation"
    ) if k in source.conditions}
    conditions.update(parent_config=parent, parent_config_sha256=digest_json(parent), single_outer=True)
    mean_gain = mean(row["gain"] for row in pairs)
    usage = dict(validated_parents=[parent], interaction_round=index,
                 verified_direction="positive" if mean_gain > 0 else "negative",
                 **usage_extra)
    item = DistilledExperience(
        experience_id=exp_id, scope=source.scope, stage=source.stage, conditions=conditions,
        rule=rule_text, action=dict(changes=sorted(changes, key=digest_json)),
        supporting_evidence=evidence, supporting_partitions=1,
        counterexamples=[], contrasts=[], validation_status="corroborated", confidence="moderate",
        evidence_grade="B", applicability_type="exact", usage=usage)
    return item.model_dump(mode="json")


def evaluate(card, results, source, index, *, shared_tests=None, existing_obs=()):
    """Test 2x2 interaction, symmetric relay edges and joint combination on shared round variance."""
    plans = paired_plans(card)
    left, right = [results[p["id"]] for p in plans]
    if [x["seed"] for x in left] != [x["seed"] for x in right]:
        raise ValueError("Unpaired interaction seeds")

    if shared_tests is not None:
        test_left = shared_tests[plans[0]["id"]]
        test_right = shared_tests[plans[1]["id"]]
        pooled_var = test_left["pooled_variance"]
        pooled_df = next((t["test_df"] for t in shared_tests.values() if not t["isolated"]), 2)
    else:
        pair_tests = round_tests({plans[0]["id"]: left, plans[1]["id"]: right})
        test_left = pair_tests[plans[0]["id"]]
        test_right = pair_tests[plans[1]["id"]]
        pooled_var = test_left["pooled_variance"]
        pooled_df = next((t["test_df"] for t in pair_tests.values() if not t["isolated"]), 2)

    edge_isolated = test_left["isolated"] or test_right["isolated"]
    delta = [dict(seed=x["seed"], gain=y["gain"] - x["gain"]) for x, y in zip(left, right)]
    delta_test = _contrast_test([r["gain"] for r in delta], pooled_var, pooled_df,
                                var_scale=2.0, force_isolate=edge_isolated)
    effect = mean(row["gain"] for row in delta)
    interaction_sig = abs(effect) > max(delta_test["threshold"], 1e-12)
    prediction_matched = bool((effect > 0) == (card["prediction"] == "increase")) if interaction_sig else None

    a, b = card["A"], card["B"]
    base, arm_a, arm_b, arm_ab = card["arms"]
    has_raw = all("parent" in x and "child" in x for x in (*left, *right))
    sign = 1 if source.scope.higher_is_better else -1

    report = dict(round=index, kind=card["kind"], pair=sorted([a, b]), delta=delta, effect=effect,
                  test=delta_test, prediction_matched=prediction_matched, rules=[], local_tests={},
                  known_obs=sorted(set(existing_obs)), status="insufficient_evidence")

    change_a = dict(parameter=a, before=base[a], after=arm_a[a], present_before=True, present_after=True)
    change_b = dict(parameter=b, before=base[b], after=arm_b[b], present_before=True, present_after=True)

    # Extract all remaining edges from the 4 already-trained arms when raw scores are present.
    sym_pairs = joint_pairs = b_base_pairs = None
    test_sym = test_joint = None
    if has_raw:
        b_base_pairs = [dict(seed=x["seed"], parent=x["parent"], child=y["parent"],
                             gain=sign * (y["parent"] - x["parent"])) for x, y in zip(left, right)]
        sym_pairs = [dict(seed=x["seed"], parent=x["child"], child=y["child"],
                          gain=sign * (y["child"] - x["child"])) for x, y in zip(left, right)]
        joint_pairs = [dict(seed=x["seed"], parent=x["parent"], child=y["child"],
                            gain=sign * (y["child"] - x["parent"])) for x, y in zip(left, right)]
        test_sym = _contrast_test([r["gain"] for r in sym_pairs], pooled_var, pooled_df,
                                  var_scale=1.0, force_isolate=edge_isolated)
        test_joint = _contrast_test([r["gain"] for r in joint_pairs], pooled_var, pooled_df,
                                    var_scale=1.0, force_isolate=edge_isolated)

    def emit_local(rule_id, parent, child, change, moderator, pairs, test):
        gain = mean(row["gain"] for row in pairs)
        report["local_tests"][rule_id] = dict(test, mean_gain=gain)
        if abs(gain) <= max(test["threshold"], 1e-12):
            return
        name = change["parameter"]
        rule_text = (f"With {moderator}={parent[moderator]}, changing {name} from {parent[name]} "
                     f"to {child[name]} gave signed gain {gain:+.5g}.")
        extra = dict(interaction_id=card["id"], prediction_matched=prediction_matched)
        if interaction_sig:
            rule_text += f" The measured interaction was {effect:+.5g}."
            extra["interaction_condition"] = {moderator: parent[moderator]}
        else:
            extra["interaction_local_only"] = True
        report["rules"].append(_make_rule(rule_id, parent, child, [change], pairs, source, index,
                                          rule_text, extra))

    def emit_joint():
        if not joint_pairs:
            return False
        gain_ab = mean(row["gain"] for row in joint_pairs)
        gain_a = mean(row["gain"] for row in left)
        gain_b = mean(row["gain"] for row in b_base_pairs)
        joint_id = f"{card['id']}-joint"
        report["local_tests"][joint_id] = dict(test_joint, mean_gain=gain_ab)
        # Reuse paired edge tests without counting derived contrasts as new samples.
        increments = {}
        for label, pairs, test in (("AB-A", sym_pairs, test_sym), ("AB-B", right, test_right)):
            gain = mean(r["gain"] for r in pairs)
            increments[label] = dict(test, mean_gain=gain, passed=gain > max(test["threshold"], 1e-12))
        report["joint_increments"] = increments
        if gain_ab <= max(test_joint["threshold"], 1e-12) or not all(t["passed"] for t in increments.values()):
            return False
        rule_text = (f"Jointly changing {a} ({base[a]}->{arm_a[a]}) and {b} ({base[b]}->{arm_b[b]}) "
                     f"gave signed gain {gain_ab:+.5g}, beating {a} alone ({gain_a:+.5g}) and {b} alone ({gain_b:+.5g}).")
        extra = dict(interaction_id=card["id"], interaction_joint=True,
                     interaction_condition={a: base[a], b: base[b]},
                     prediction_matched=prediction_matched)
        report["rules"].append(_make_rule(joint_id, base, arm_ab, [change_a, change_b],
                                          joint_pairs, source, index, rule_text, extra))
        return True

    # Both planned contrasts replace ordinary reviews even when their difference is zero.
    joint = (interaction_sig or card["kind"] == "shared_parent") and emit_joint()
    edges = [(plans[0]["id"], base, arm_a, change_a, b, left, test_left),
             (plans[1]["id"], arm_b, arm_ab, change_a, b, right, test_right)]
    if has_raw and (interaction_sig or card["kind"] == "shared_parent"):
        edges.append((f"{card['id']}-sym", arm_a, arm_ab, change_b, a, sym_pairs, test_sym))
        if not interaction_sig:
            test_b = _contrast_test([r["gain"] for r in b_base_pairs], pooled_var, pooled_df,
                                    force_isolate=edge_isolated)
            edges.append((f"{card['id']}-base-b", base, arm_b, change_b, a, b_base_pairs, test_b))
    for rule_id, parent, child, change, moderator, pairs, test in edges:
        if not interaction_sig:
            # Local recovery tests multiple edges. Use paired differences and
            # Bonferroni across the whole family, including correlated edges.
            alpha = LOCAL_ALPHA / len(edges)
            table = LOCAL_CRITICAL[len(edges)]
            critical = table[min(test["test_df"], max(table))]
            test = dict(test, test_alpha=alpha, threshold=critical * test["standard_error"])
        emit_local(rule_id, parent, child, change, moderator, pairs, test)
    if interaction_sig:
        report["status"] = "confirmed" if report["rules"] else "no_reliable_local_edit"
    elif joint:
        report["status"] = "confirmed_additive"
    elif report["rules"]:
        report["status"] = "local_only"
    return report


def active_rules(trials, exact, live, usage_by_id=None):
    """Withhold an interaction rule only on post-verification contrary evidence or live conflicts."""
    usage_by_id = usage_by_id or {}
    obs_by_action = {}
    parents_by_edit_sign = {}
    for item in exact:
        changes = item.action.get("changes", [])
        parent = item.conditions.get("parent_config")
        if not changes or not parent:
            continue
        akey = _action_key(parent, changes)
        ekey = _changes_key(changes)
        phash = digest_json(parent)
        for obs in item.supporting_evidence + item.counterexamples:
            vote = direction_vote(obs)
            if vote:
                positive = vote > 0
                obs_by_action.setdefault(akey, []).append((_obs_id(obs), positive))
                parents_by_edit_sign.setdefault((ekey, positive), set()).add(phash)

    live_signs = {}
    for item in live:
        direction = item.usage.get("verified_direction")
        changes = item.action.get("changes", [])
        parent = item.conditions.get("parent_config")
        if direction and changes and parent:
            live_signs.setdefault(_action_key(parent, changes), set()).add(direction == "positive")

    active = []
    seen_rules = {}
    for report in trials.values():
        known = set(report.get("known_obs") or ())
        for raw in report["rules"]:
            item = DistilledExperience.model_validate(raw).require_diagnosis()
            direction = item.usage.get("verified_direction")
            expected_pos = direction == "positive"
            parent = item.conditions["parent_config"]
            changes = item.action["changes"]
            akey = _action_key(parent, changes)
            ekey = _changes_key(changes)

            # Attach tracked online usage stats so interaction rules stay in the feedback loop.
            tracked = usage_by_id.get(item.experience_id)
            if tracked:
                for field in ("injections", "citations", "cited_matches", "adoption_rate",
                              "warning_repeats", "cited_avoidances", "measured_matches",
                              "mean_cited_match_gain", "confirmed_seeds", "conflicting_seeds",
                              "measured_seeds", "mean_seed_gain", "direction_reliability",
                              "positive_suspended"):
                    if field in tracked:
                        item.usage[field] = tracked[field]
            if item.usage.get("positive_suspended"):
                continue

            # Check live rules with opposite verified direction.
            if (not expected_pos) in live_signs.get(akey, ()):
                continue
            # Check post-verification contrary search observations (skip pre-existing known_obs).
            if any(pos != expected_pos and oid not in known for oid, pos in obs_by_action.get(akey, ())):
                continue

            # Record contrary parent hashes so conditional transfer avoids known opposite contexts.
            own_hash = digest_json(parent)
            exclusions = parents_by_edit_sign.get((ekey, not expected_pos), set()) - {own_hash}
            item.usage["interaction_exclusions"] = sorted(exclusions)

            # If multiple trials produced conflicting rules for the same exact action, drop both.
            if akey in seen_rules and seen_rules[akey] != expected_pos:
                seen_rules[akey] = None
                continue
            seen_rules[akey] = expected_pos
            active.append((akey, item))

    return [item for akey, item in active if seen_rules.get(akey) is not None]
