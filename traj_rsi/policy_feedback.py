"""Observed hypothesis outcomes and pre-competition comparisons on common PO states."""

from harness.conditional_policy import resolve
from harness.search_rules import apply_rules, matches
from .policy_evidence import _fork, _steps


def _decision(policy, ctx):
    decision = apply_rules(policy, resolve(policy, **ctx["signals"]), ctx["rule_state"],
                           ctx["fixed_parent_id"], ctx["best_parent_id"])
    parent = decision.get("rule_parent_id") or (
        ctx["best_parent_id"] if decision["parent_mode"] == "best_overall" else ctx["fixed_parent_id"])
    return dict(parent=parent, allowed=decision.get("allowed"), requirements=decision.get("requirements"), limit=decision["limit"],
                priority=decision["parameter_priority"], action=decision["action"])


def replay_overlap(parent, candidates, states):
    """Compare deterministic restrictions. Free-form guidance still needs a real search."""
    if not candidates:
        return []
    policies = {"parent": parent, **{p.patch_id: p.changes for p in candidates}}
    replay = {key: [_decision(policy, ctx) for ctx in states if "rule_state" in ctx]
              for key, policy in policies.items()}
    positions = [[ctx.get("seed"), ctx.get("step_id")] for ctx in states if "rule_state" in ctx]
    results = []
    for i, key in enumerate(policies):
        for other in list(policies)[:i]:
            same, shared_changes = [], []
            for pos, (left, right, base) in enumerate(zip(replay[key], replay[other], replay["parent"])):
                if left == right:
                    same.append(positions[pos])
                    if left != base:
                        shared_changes.append(positions[pos])
            results.append(dict(candidate=key, compared_to=other, states=len(positions),
                                identical=same, identical_changes=shared_changes))
    return results


def _observations(row, reference, rules):
    steps = list({s["turn"]: s for s in _steps(row)}.values())
    ref_steps = {s["turn"]: s for s in _steps(reference)}
    observations = []
    for step in steps:
        facts = step.get("decision_facts")
        opportunities = [rule.id for rule in rules if matches(rule, facts)] if facts else None
        fired = step.get("rule_id")
        skipped = step.get("skipped_rules") or []
        turn = step["turn"]
        prior = ref_steps.get(turn)
        edits = step.get("effective_changes") or []
        changed = None
        if prior and step.get("validation") is not None and prior.get("validation") is not None:
            changed = (step.get("parent_config_sha256") != prior.get("parent_config_sha256")
                       or edits != prior["effective_changes"])
        observations.append(dict(id=f"T{row['id']}.{turn}", turn=turn, opportunity=opportunities,
                                 fallback_index=step.get("fallback_index"),
                                 masked=[key for key in opportunities or [] if key != fired and key not in skipped],
                                 fired=fired, skipped_no_legal_edit=skipped, changed=changed,
                                 parent=step.get("parent_exp_id"), edits=edits, result=step.get("outcome", "measured")))
    return dict(seed=row["seed"], trajectory=row["id"], reference=reference["id"],
                gain=row["paired_gain"], first_difference=_fork(reference, row), observations=observations)


def execution_outcome(pairs, rules, scores):
    """Keep opportunity, observed action and score separate. Association is not attribution."""
    steps = [step for pair in pairs for step in pair["observations"]]
    by_rule = {}
    for rule in rules:
        matched = [s for s in steps if rule.id in (s["opportunity"] or ())]
        fired = [s for s in steps if s["fired"] == rule.id]
        empty = sum(rule.id in s["skipped_no_legal_edit"] for s in matched)
        masked = sum(rule.id in s["masked"] for s in matched)
        primary = sum(not s["fallback_index"] for s in fired)
        if fired:
            status = "FIRED" if primary else "FALLBACK_ONLY"
        elif not matched:
            status = "NO_OPPORTUNITY" if steps and all(s["opportunity"] is not None for s in steps) else "UNKNOWN"
        else:
            status = "EMPTY_DOMAIN" if empty == len(matched) else "PRIORITY_MASKED" if masked == len(matched) else "ALL_SKIPPED"
        by_rule[rule.id] = dict(status=status, matched=len(matched), empty=empty, masked=masked,
                                fired=len(fired), primary_fired=primary, fallback=len(fired) - primary,
                                primary_execution_rate=primary / len(matched) if matched else None,
                                changed_at_firing=sum(s["changed"] is True for s in fired))
    gains = [pair["gain"] for pair in scores.get("pairs", ()) if pair.get("gain") is not None]
    if not scores.get("complete") or scores.get("mean_gain") is None:
        outcome = "INCOMPLETE"
    elif not scores.get("behavior_changed"):
        outcome = "NO_BEHAVIOR_CHANGE"
    else:
        outcome = "POSITIVE_GAIN" if scores["mean_gain"] > 0 else "NONPOSITIVE_GAIN"
    return dict(rules=by_rule, outcome=outcome, losses=sum(g < 0 for g in gains), ties=sum(g == 0 for g in gains),
                **{k: scores.get(k) for k in ("complete", "behavior_changed", "changed_seeds",
                                               "mean_gain", "wins", "standard_error")})


def hypothesis_feedback(groups, index, parent, candidates, result):
    rows = {r["id"]: r for g in groups for r in g["current"] + g["history"] if r["round_index"] == index}
    old = {rule.id: rule for rule in parent.rules}
    reports = []
    for patch in candidates:
        policy = patch.changes
        rules = [rule for rule in policy.rules if old.get(rule.id) != rule]
        winner = result["winner"] == patch.patch_id
        hypothesis = patch.feedback["target_behavior"]
        report = dict(round=index, patch_id=patch.patch_id, policy=policy.policy_version,
                      evidence_ids=patch.feedback.get("evidence_ids", []),
                      counterexample_ids=patch.feedback.get("counterexample_ids", []),
                      execution_expectations=patch.feedback.get("execution_expectations", []),
                      execution_review=patch.feedback.get("execution_review", {}),
                      hypothesis={k: hypothesis[k] for k in ("causal_hypothesis", "trigger_condition",
                                  "expected_behavior_change", "falsification")},
                      changed_rules=[r.id for r in rules], attribution="unknown",
                      removed_rules=sorted(old.keys() - {r.id for r in policy.rules}),
                      accepted=winner and result["accepted"], competition=[], recheck=[])
        stages = [("competition", "candidate", result["competition"].get(patch.patch_id))]
        if winner:
            stages.append(("recheck", "recheck_candidate", result.get("recheck")))
        for stage, role, scores in stages:
            if not scores:
                continue
            report[stage + "_complete"] = scores["complete"]
            valid = {pair["seed"] for pair in scores["pairs"]}
            report[stage] = [_observations(row, rows[row["reference_id"]], rules)
                             for row in rows.values() if row["role"] == role and row["policy"] == policy.policy_version
                             and row["seed"] in valid and row["reference_id"] in rows]
            report[stage + "_execution"] = execution_outcome(report[stage], rules, scores)
        screening = result.get("promotion_screen", {}).get(patch.patch_id, {})
        if screening.get("reasons"):
            report["reasons"] = screening["reasons"]
        elif winner:
            report["reasons"] = result["reasons"]
        elif report["competition"]:
            report["reasons"] = ["Did not win competition."]
        else:
            report["reasons"] = result["reasons"]
        reports.append(report)
    return reports


def compact_feedback(reports):
    """Keep paired evidence even when the full trajectory falls outside the context budget."""
    compact = []
    for report in reports:
        item = dict(report)
        if item.get("execution_review"):
            review = item["execution_review"]
            final = review["final"]
            item["execution_review"] = dict(selected=review["selected"], issues=review["issues"],
                reason=review["reason"][:300], unresolved=final["issues"], expectations=final["expectations"],
                summary=final["summary"], normal_compatibility=final.get("normal_compatibility", {}),
                reference=final.get("reference"), partial=review.get("partial", False),
                resolved=review.get("resolved", []))
        for stage in ("competition", "recheck"):
            item[stage] = []
            for pair in report[stage]:
                summary = dict(pair)
                observations = summary.pop("observations")
                summary["events"] = [
                    dict(id=o["id"], opportunity=o["opportunity"], fired=o["fired"],
                         fallback=o.get("fallback_index"), masked=o.get("masked", []),
                         skipped=o["skipped_no_legal_edit"], changed=o["changed"],
                         parameters=[e["parameter"] for e in o["edits"]], result=o["result"])
                    for o in observations if o["opportunity"] or o["skipped_no_legal_edit"]
                    or o["fired"] in report["changed_rules"] or o["turn"] == pair["first_difference"]]
                item[stage].append(summary)
        compact.append(item)
    return compact
