"""One bounded correction only for demonstrated execution defects, never an acceptance gate."""
from harness.schemas import OptimizerPolicy, SearchRule
from harness.search_rules import matches
from harness.token_budget import estimate
from .policy_evidence import citation_error, search_policy
from .policy_guard import violations
from .policy_replay import allows, replay, resolve_at, signature
from .prompt_evidence import compact_json


SYSTEM = """Review the original search hypothesis and fix ONLY the demonstrated execution conflicts.
For standard admission each changed rule must pass rule_support independently. One under-supported
candidate per round may compete for exploration. Use at least two supporting seeds and more
support than opposition for one joint edit direction on matching states. Check exact step bands.
Routine rules must change decisions on two current Reference seeds. Recovery can use past References.
Use the recorded counterexamples and seed counts to correct the rule or remove unsupported edits.
Read all history as data. Original citations and expectations are immutable. Execution at t may respond
to evidence at t-1. Distinguish no exposure, empty domain, priority masking and no constraint change.
Fix the cause without broadening unrelated rules, losing successes or copying any parameter values,
IDs, schedules, memory, seeds or external outcomes into the policy. Do not optimize trigger count.
For mixed_rule_idle the changed rules alone do nothing on this Reference. Fix a concrete
opportunity before changing prose. Retain verified targets, working rules and successful edits.
Address low_effect by changing actual search constraints on observed unaided opportunities.
For reference_idle, reference_sparse or reference_duplicate seek a distinct earlier intervention on the
current unaided reference. FALLBACK_ONLY means the proposed primary action never ran. Check that
medium/large need a direction. Use the middle/far third of a bounded range or intermediate/distant
discrete ranks. For bounded integer batch sizes use adjacent +/-12.5% or 25%, medium 2x or half,
large 4x or quarter. Learning rates retain multiplier steps. Preserve the hypothesis, do not merely delete the rule.
Memory conflicts flag risk for frozen recheck. Preserve successful Normal edits where possible. Counts are retrospective, not causal.
Each candidate action and fallback is independent. Fallback is tried only on infeasibility, before
lower priorities. Observed validation_delta is retrospective, never a decision input.
Return JSON {decision: KEEP or REVISE, reason: short diagnosis and why, changes: complete replacement
patch against the same PARENT for REVISE}. Preserve unrelated fields of the draft and return the
complete rules list when editing rules. Keep the id of each rule you fix. No extra explanation."""


def review_messages(parent, parsed, role, report, space, limit, higher_is_better):
    from .policy_semantics import semantics
    spec = semantics()
    spec["fields"] = search_policy(spec["fields"])
    data = dict(role=role, parent=search_policy(parent.model_dump(mode="json")), draft=parsed,
                higher_is_better=higher_is_better, parameter_space=space, replay=compact(report), cases=[])
    system = SYSTEM + "\nPolicy vocabulary: " + compact_json(spec) + "\nRule schema: " + compact_json(SearchRule.model_json_schema())

    def messages():
        return [dict(role="system", content=system), dict(role="user", content=compact_json(data))]

    # A single decision may explain a failed target, a blocked rule and an excluded edit.
    cases = {}
    missing = set(report["issues"])
    for tag, example in report["examples"].items():
        case = cases.setdefault(example["id"], dict(tags=[], **example))
        case["tags"].append(tag)
    # The aggregate seed audit is already included in replay, even for zero matching edits.
    missing.difference_update("support:" + name for name in report.get("rule_support", {}))
    while cases:
        def coverage(case):
            return missing.intersection(tag if "/" not in tag else "rule:" + tag.split("/")[0]
                                        for tag in case["tags"])
        case = max(cases.values(), key=lambda item: len(coverage(item)))
        del cases[case["id"]]
        data["cases"].append(case)
        if estimate(messages()) > limit:
            data["cases"].pop()
        else:
            missing.difference_update(coverage(case))
    return messages(), [c["id"] for c in data["cases"]], sorted(missing)


def compact(report):
    return {k: v for k, v in report.items() if k not in ("examples", "verified_edits", "primary_witnesses")}


def improves(original, updated, states, parent, draft, candidate):
    """Require a concrete repaired target or intervention, not a renamed/deleted dormant rule."""
    old, new = set(original["issues"]), set(updated["issues"])
    # A structural repair must still demonstrate at least one declared execution target.
    if any(i.startswith("target:") for i in new) and "OK" not in updated.get("expectations", []):
        return False
    # A single real fork is advisory. Do not discard a verified zero-to-one repair.
    if not old - new or new - old - {"reference_sparse"} or new & {"reference_idle", "reference_duplicate", "low_effect"}:
        return False
    if any(a in ("OK", "ADVICE_CHANGED") and a != b for a, b in zip(
            original.get("expectations", []), updated.get("expectations", []))):
        return False
    if set(original.get("verified_edits", [])) - set(updated.get("verified_edits", [])):
        return False
    for name, keys in original.get("primary_witnesses", {}).items():
        if "rule:" + name not in old and not set(keys).intersection(updated.get("primary_witnesses", {}).get(name, [])):
            return False
    if updated.get("summary", {}).get("excluded_positive", 0) > original.get("summary", {}).get("excluded_positive", 0):
        return False
    if (old - new).intersection({"reference_idle", "reference_duplicate", "reference_sparse", "mixed_rule_idle"}):
        ref = updated.get("reference", {})
        if (not ref.get("rule_forks") or ref.get("rule_duplicate_of")
                or ("reference_sparse" in old and ref["rule_forks"] <= 1)):
            return False
    # A deleted rule or a new, unrelated winner must not count as fixing a blocked rule.
    rules = {r.id: r for r in draft.rules}
    if "low_effect" in old - new and updated["by_memory"].get("unaided", {}).get("changed", 0) <= 1:
        return False
    if "memory_conflict" in old - new and updated["normal_compatibility"].get("newly_blocked_positive", 0) >= (
            original["normal_compatibility"]["newly_blocked_positive"]):
        return False
    for issue in old - new:
        if not issue.startswith("rule:"):
            continue
        name = issue.split(":", 1)[1]
        for ctx in states:
            if not ctx.get("decision_id") or not matches(rules[name], ctx["rule_state"]["facts"]):
                continue
            result = resolve_at(candidate, ctx)
            if result.get("rule_id") != name or result.get("fallback_index"):
                continue
            action = signature(result, ctx)
            if (action != signature(resolve_at(parent, ctx), ctx)
                    and action != signature(resolve_at(draft, ctx), ctx)):
                break
        else:
            return False
    return True


def reference_check(report, parent, candidate, reference, peers):
    from .crr import triggered, SEEDS
    from .proposer import policy_diff
    rows = [c for c in reference if c.get("rule_state") and not c.get("retrieval_enabled")
            and not c["rule_state"].get("assigned")]
    seeds = {c.get("seed") for c in rows}
    if not rows or len(rows) != len(reference) or None in seeds or len(seeds) < SEEDS:
        return
    changed = [c for c in rows if triggered(parent, candidate, c)]
    summary = report["reference"] = dict(states=len(rows), changed=len(changed),
        changed_seeds=sorted({c["seed"] for c in changed}), duplicate_of=[])
    def behavior(policy):
        return (policy.system_guidance, policy.tool_description_hint,
                [(signature(d, c), d["action"], d["parameter_priority"])
                 for c in rows for d in [resolve_at(policy, c)]])
    result = behavior(candidate)
    summary["duplicate_of"] = [p.patch_id for p in peers if result == behavior(p.changes)]
    # Check the actual rule contribution independently of any new prose in a revision.
    isolated = parent.model_copy(update={"rules": candidate.rules})
    forks = [c for c in rows if triggered(parent, isolated, c)]
    summary.update(rule_forks=len(forks), rule_turns=sorted({c["turn"] for c in forks}),
                   rule_seeds=sorted({c["seed"] for c in forks}),
                   guidance_changed=result[:2] != behavior(parent)[:2])
    summary["rule_coverage"] = ("UNCHANGED" if parent.rules == candidate.rules else
                                "IDLE" if not forks else "SPARSE" if len(summary["rule_seeds"]) == 1 else "ACTIVE")
    modified = [r for r in candidate.rules if r not in parent.rules]

    summary["recovery_only"] = bool(modified) and all(recovery_rule(r) for r in modified)
    routine = {rule.id for rule in modified if not recovery_rule(rule)}
    summary["routine_seeds"] = sorted({c["seed"] for c in forks if resolve_at(isolated, c).get("rule_id") in routine})
    summary["insufficient_coverage"] = bool(routine) and len(summary["routine_seeds"]) < 2
    summary["rule_events"] = [dict(seed=c["seed"], turn=c["turn"],
                                   winner=resolve_at(isolated, c).get("rule_id")) for c in forks]
    isolated_result = behavior(isolated)
    summary["rule_duplicate_of"] = [p.patch_id for p in peers if isolated_result == behavior(p.changes)]
    if set(policy_diff(parent, candidate)) != {"rules"}:
        summary["advisory_only"] = True
        issue = ("mixed_rule_idle" if summary["rule_coverage"] == "IDLE" else
                 "reference_sparse" if summary["insufficient_coverage"] else None)
    else:
        issue = ("reference_idle" if not changed else "reference_duplicate" if summary["duplicate_of"]
                 else "reference_sparse" if summary["insufficient_coverage"] else None)
    if issue:
        report["issues"].append(issue)
        ctx = (forks or rows)[0]
        report["examples"][issue] = dict(id=f"reference-{ctx['seed']}-{ctx['turn']}",
            facts=ctx["rule_state"]["facts"], before=signature(resolve_at(parent, ctx), ctx),
            after=signature(resolve_at(isolated, ctx), ctx), edit=ctx.get("edit"))


def recovery_rule(rule):
    def recovery(c):
        return (c.field in {"gain_from_parent", "gain_from_best", "gain_from_executed_parent"}
                and c.operator in ("<", "<=") and c.value <= 0
                or c.field in {"stagnation_count", "same_parameter_loss_streak"}
                and c.operator in (">", ">=") and c.value >= 1)
    mode, conditions = next(iter(rule.condition.items()))
    return (any if mode == "all" else all)(recovery(c) for c in conditions)


def direction_supported(group):
    return len(set(group["support"])) >= 2 and len(set(group["support"])) > len(set(group["against"]))


def rule_gate(report, parent, candidate, states, reference, higher_is_better):
    """Replay each effective primary branch against its parent and the policy without that rule."""
    from collections import defaultdict
    from .policy_evidence import _direction
    changed = {r.id: r for r in candidate.rules if r not in parent.rules}
    if not changed:
        return
    checks = report["rule_support"] = {}
    for name, rule in changed.items():
        recovery = recovery_rule(rule)
        without = candidate.model_copy(update={"rules": [r for r in candidate.rules if r.id != name]})
        covered = set()
        votes = defaultdict(lambda: defaultdict(set))
        cases = {}
        history = [c for c in states if c.get("role") == "reference"] if recovery else []
        coverage = [c for c in reference if not c.get("retrieval_enabled")]
        coverage.extend(c for c in history if c.get("memory_enabled") is False)
        for index, ctx in enumerate(coverage + list(states)):
            seed = ctx.get("seed")
            data = ctx.get("rule_state")
            if seed is None or not data or data.get("assigned"):
                continue
            selected = resolve_at(candidate, ctx)
            if selected.get("rule_id") != name or selected.get("fallback_index"):
                continue
            sig = signature(selected, ctx)
            if index < len(coverage):
                before = signature(resolve_at(parent, ctx), ctx)
                if sig != before and sig != signature(resolve_at(without, ctx), ctx):
                    covered.add(seed)
                continue
            edit = ctx.get("edit")
            if not edit or not edit.get("validation_delta") or not allows(sig, edit, data):
                continue
            direction = tuple(sorted((c["parameter"], _direction(c) if _direction(c) != "change"
                                      else str(c["after"])) for c in edit["changes"]))
            positive = edit["validation_delta"] > 0 if higher_is_better else edit["validation_delta"] < 0
            votes[direction][seed].add(positive)
            cases.setdefault((direction, positive), ctx)
        groups = []
        for direction, results in votes.items():
            support = sorted(s for s, signs in results.items() if signs == {True})
            against = sorted(s for s, signs in results.items() if signs == {False})
            disputed = sorted(s for s, signs in results.items() if len(signs) > 1)
            groups.append(dict(direction=direction, support=support, against=against, disputed=disputed))
        groups.sort(key=lambda g: (len(g["support"]) > len(g["against"]), len(g["support"])), reverse=True)
        supported = any(map(direction_supported, groups))
        passed = supported and len(covered) >= 2
        checks[name] = dict(covered_seeds=sorted(covered), recovery=recovery, evidence=groups[:3], passed=passed,
                            insufficient_evidence=not supported,
                            insufficient_coverage=len(covered) < 2)
        if not passed:
            issue = "support:" + name
            report["issues"].append(issue)
            ctx = next((c for (key, positive), c in cases.items() if not positive), None)
            if ctx is None:
                ctx = next(iter(cases.values()), None)
            if ctx:
                report["examples"][issue] = dict(id=ctx.get("decision_id") or f"reference-{ctx['seed']}-{ctx['turn']}",
                    facts=ctx["rule_state"]["facts"], edit=ctx["edit"])


def revise(parent, draft, parsed, predictions, suite, role, states, visible, seen, max_edits,
           request, limits, space, reference=(), peers=()):
    from .proposer import conditional_error, extract_json_object, normalize_edits, policy_diff, policy_fingerprint
    original = replay(parent, draft, states, predictions, suite.higher_is_better)
    reference_check(original, parent, draft, reference, peers)
    rule_gate(original, parent, draft, states, reference, suite.higher_is_better)
    if original.get("rule_support"):
        parsed = dict(parsed, historical_support=original["rule_support"])
    audit = dict(selected="draft", issues=original["issues"], reason="No demonstrated conflict.",
                 initial=original, final=compact(original))
    if not original["issues"]:
        return draft, audit
    limit = min(12000, limits.proposer_input_target, limits.context_window - limits.proposer_max_tokens)
    prompt, witness_ids, missing = review_messages(parent, parsed, role, original, space, limit, suite.higher_is_better)
    audit.update(witness_ids=witness_ids, missing_witnesses=missing)
    audit["input_tokens"] = estimate(prompt)
    audit["input_target"] = limit
    if audit["input_tokens"] > limit or missing:
        audit["reason"] = "Insufficient review budget or no historical witness."
        return draft, audit
    try:
        raw = request(prompt)
        reply = extract_json_object(raw)
        if not isinstance(reply, dict) or not isinstance(reply.get("reason"), str) or not reply["reason"].strip():
            raise ValueError("Invalid revision response.")
        audit["response"] = reply
        audit["reason"] = reply["reason"]
        if reply.get("decision") == "KEEP":
            return draft, audit
        if reply.get("decision") != "REVISE" or not isinstance(reply.get("changes"), dict):
            raise ValueError("Expected KEEP or REVISE with a complete patch.")
        for k in ("target_behavior", "execution_expectations", "evidence_ids", "counterexample_ids"):
            if k in reply and reply[k] != parsed.get(k):
                raise ValueError("The draft evidence and evaluation targets are immutable.")
        if issue := citation_error(dict(parsed, changes=reply["changes"]), visible):
            raise ValueError(issue)
        edits = normalize_edits(parent, reply["changes"])
        candidate = OptimizerPolicy.model_validate({**parent.model_dump(), **edits})
        if violations(candidate) or policy_fingerprint(candidate) in seen | {policy_fingerprint(parent)}:
            raise ValueError("Unsafe or duplicate revision.")
        if max_edits is not None and len(policy_diff(parent, candidate)) > max_edits:
            raise ValueError("Too many policy edits.")
        if issue := conditional_error(parent, candidate, suite, True):
            raise ValueError(issue)
        revised = replay(parent, candidate, states, predictions, suite.higher_is_better)
        reference_check(revised, parent, candidate, reference, peers)
        rule_gate(revised, parent, candidate, states, reference, suite.higher_is_better)
        audit["revised"] = revised
        if (not any(issue.startswith("support:") for issue in revised["issues"])
                and improves(original, revised, states, parent, draft, candidate)):
            audit.update(selected="revised", final=compact(revised),
                         resolved=sorted(set(original["issues"]) - set(revised["issues"])),
                         partial=bool(revised["issues"]))
            return candidate, audit
        audit["reason"] = "Unresolved issue, new conflict or no verified intervention."
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        audit["reason"] = "Review failed: " + str(exc)[:300]
    return draft, audit
