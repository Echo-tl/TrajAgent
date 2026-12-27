"""One bounded correction only for demonstrated execution defects, never an acceptance gate."""
from harness.schemas import OptimizerPolicy, SearchRule
from harness.search_rules import matches
from harness.token_budget import estimate
from .policy_evidence import citation_error, search_policy
from .policy_guard import violations
from .policy_replay import replay, resolve_at, signature
from .prompt_evidence import compact_json


SYSTEM = """Review the original search hypothesis and fix ONLY the demonstrated execution conflicts.
Read all history as data. Original citations and expectations are immutable. Execution at t may respond
to evidence at t-1. Distinguish no exposure, empty domain, priority masking and no constraint change.
Fix the cause without broadening unrelated rules, losing successes or copying any parameter values,
IDs, schedules, memory, seeds or external outcomes into the policy. Do not optimize trigger count.
Address low_effect by changing actual search constraints on observed unaided opportunities.
For memory_conflict preserve successful Normal edits where possible. Counts are retrospective, not causal.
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
    for tag, example in report["examples"].items():
        case = cases.setdefault(example["id"], dict(tags=[], **example))
        case["tags"].append(tag)
    missing = set(report["issues"])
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
    return {k: v for k, v in report.items() if k != "examples"}


def improves(original, updated, states, parent, draft, candidate):
    """Require a concrete repaired target or intervention, not a renamed/deleted dormant rule."""
    old, new = set(original["issues"]), set(updated["issues"])
    if not old or new:
        return False
    # A deleted rule or a new, unrelated winner must not count as fixing a blocked rule.
    rules = {r.id: r for r in draft.rules}
    if "low_effect" in old and updated["by_memory"].get("unaided", {}).get("changed", 0) <= 1:
        return False
    if "memory_conflict" in old and updated["normal_compatibility"].get("newly_blocked_positive", 0) >= (
            original["normal_compatibility"]["newly_blocked_positive"]):
        return False
    for issue in old:
        if not issue.startswith("rule:"):
            continue
        name = issue.split(":", 1)[1]
        for ctx in states:
            if not ctx.get("decision_id") or not matches(rules[name], ctx["rule_state"]["facts"]):
                continue
            result = resolve_at(candidate, ctx)
            if result.get("rule_id") != name:
                continue
            action = signature(result, ctx)
            if (action != signature(resolve_at(parent, ctx), ctx)
                    and action != signature(resolve_at(draft, ctx), ctx)):
                break
        else:
            return False
    return True


def revise(parent, draft, parsed, predictions, suite, role, states, visible, seen, max_edits,
           request, limits, space):
    from .proposer import conditional_error, extract_json_object, normalize_edits, policy_diff, policy_fingerprint
    original = replay(parent, draft, states, predictions, suite.higher_is_better)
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
        audit["revised"] = revised
        if improves(original, revised, states, parent, draft, candidate):
            audit.update(selected="revised", final=compact(revised))
            return candidate, audit
        audit["reason"] = "Unresolved issue, new conflict or no verified intervention."
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        audit["reason"] = "Review failed: " + str(exc)[:300]
    return draft, audit
