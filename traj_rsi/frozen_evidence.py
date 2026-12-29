"""Read-only views of the gated catalog for V29.4 outer decisions."""
from collections import Counter, defaultdict
from typing import Annotated

from pydantic import BeforeValidator, Field

from harness.meta_policy import memory_options
from harness.token_budget import TokenBudget, estimate
from .prompt_evidence import compact_json

DEFAULT_MEMORY_TOKENS = 8192
_FRAME = estimate([dict(content="")])


def ratio(n, total):
    return n / total if total else None


def grade_map(catalog):
    return {e.experience_id: e.evidence_grade for e in catalog if e.evidence_grade in ("A", "B")}


def paired_stats(items):
    usage = [item.get("usage", {}) for item in items]
    wins = sum(u.get("paired_wins", 0) for u in usage)
    losses = sum(u.get("paired_losses", 0) for u in usage)
    n = wins + losses + sum(u.get("paired_ties", 0) for u in usage)
    return dict(paired_count=n, paired_win_rate=ratio(wins, n))


def build_profile(catalog, grades, previous, usage, rates, modes):
    """C is a gate count only. Never surface rejected actions as usable knowledge."""
    current = grade_map(catalog)
    groups = defaultdict(list)
    examples = []
    for entry in catalog:
        if entry.evidence_grade not in ("A", "B"):
            continue
        item = entry.prompt_item()
        item["conditions"] = {k: v for k, v in entry.conditions.items()
                              if k not in ("policy_versions", "protocol_sha256", "llm_model")}
        examples.append(item)
        parent = entry.conditions.get("parent_config_sha256")
        if parent:
            groups[parent].append(item)
    conflicts = {o["id"] for group in groups.values() for o in memory_options(group) if o["conflict"]}
    changes = None
    if previous is not None:
        changes = dict(new_A=0, new_B=0, B_to_A=0, A_to_B=0, removed=len(previous.keys() - current.keys()))
    for item in examples:
        eid, grade = item["experience_id"], item["evidence_grade"]
        u = item.get("usage", {})
        tags = []
        if previous is not None and previous.get(eid) != grade:
            change = f"{previous[eid]}_to_{grade}" if eid in previous else f"new_{grade}"
            changes[change] += 1
            tags.append(change)
        if eid in conflicts:
            tags.append("conflict")
        if u.get("positive_suspended") or item["direction"] != "positive":
            tags.append("warning")
        elif grade == "A":
            if eid not in conflicts:
                tags.append("reliable")
            if u.get("applicable_count", 0) and not u.get("cited_matches"):
                tags.append("unused")
        else:
            tags.append("uncertain")
        gain = u.get("mean_cited_match_gain")
        if "warning" not in tags and u.get("injections", 0) >= 2 and gain is not None and gain <= 0:
            tags.append("low_return")
        item["strata"] = tags
        item["usage"] = {k: u[k] for k in ("injections", "applicable_count", "cited_matches", "mean_cited_match_gain",
                                         "positive_suspended", "paired_wins", "paired_losses", "paired_ties") if k in u}
        item.pop("lesson", None)
        for key in ("source", "supporting_partitions", "epochs", "independent_unit", "independent_count"):
            item.pop(key, None)
    summary = dict(gate_counts=grades, admitted=len(current), grade_changes=changes,
                   directions={g: dict(Counter(e["direction"] for e in examples if e["evidence_grade"] == g))
                               for g in ("A", "B")},
                   reliability={g: paired_stats([e for e in examples if e["evidence_grade"] == g]) for g in ("A", "B")},
                   strata=dict(Counter(t for e in examples for t in e["strata"])),
                   conflict_fraction=ratio(len(conflicts), len(current)),
                   historical_usage=dict(rates, injections=usage.get("injected", 0),
                                         matched_fraction=ratio(usage.get("matched", 0), usage.get("injected", 0)),
                                         paired_steps=usage.get("paired_steps", 0),
                                         verify_turns=usage.get("verify_turns", 0),
                                         turns_with_options=usage.get("turns_with_options", 0)),
                   historical_modes=modes)
    return dict(grades=grades, usage=usage, summary=summary, examples=examples)


def token_cost(value):
    """Same offline estimator as request_budget, without chat framing."""
    return estimate([dict(content=compact_json(value))]) - _FRAME


def priorities(stage, diagnosis):
    tags = {
        "mutation": ["reliable", "uncertain", "low_return", "conflict"],
        "evidence": ["B_to_A", "A_to_B", "low_return", "conflict", "unused", "new_A", "new_B"],
        "innovation": ["conflict", "unused", "warning", "uncertain"],
        "critic": ["conflict", "warning", "low_return", "uncertain"],
    }
    topic = compact_json(diagnosis).lower()
    relevant = [tag for tag, terms in (
        ("conflict", ("conflict", "冲突")), ("low_return", ("low return", "stagn", "停滞", "低收益")),
        ("uncertain", ("verif", "验证")), ("unused", ("unused", "未利用")),
        ("warning", ("regress", "退化"))) if any(term in topic for term in terms)]
    return list(dict.fromkeys(relevant + tags.get(stage, []) + [
        "reliable", "uncertain", "conflict", "low_return", "unused", "B_to_A", "A_to_B",
        "warning", "new_A", "new_B"]))


def sample(items, stage, budget, required=(), diagnosis=None, related=()):
    """All entries when they fit. Otherwise cover grades and strata before similar actions."""
    required, related = set(required), set(related)
    by_id = {e["experience_id"]: e for e in items}
    if required - by_id.keys():
        raise RuntimeError("Required experience missing from frozen catalog.")
    if not items or token_cost(items) <= budget:
        return items
    selected, costs = {}, {}
    remaining = budget - token_cost([])

    def add(item):
        nonlocal remaining
        eid = item["experience_id"]
        if eid in selected:
            return False
        if eid not in costs:
            costs[eid] = token_cost(item)
        cost = costs[eid] + int(bool(selected))
        if cost > remaining:
            return False
        selected[eid] = item
        remaining -= cost
        return True

    for eid in sorted(required):
        if not add(by_id[eid]):
            raise RuntimeError("Required citations exceed memory token budget. Keep validated drafts.")
    if remaining <= 0:
        return list(selected.values())

    ranked = sorted(items, key=lambda e: (e["experience_id"] not in related, -e["supporting_seeds"],
                                         -abs(e.get("mean_support_gain") or 0), e["experience_id"]))
    # Prioritize the task first, then cover any missing grade without reserving slots.
    def matches(e, tag):
        return tag in e["strata"] or tag == "grade_" + e["evidence_grade"]

    present = {tag for item in ranked for tag in item["strata"]}
    tags = [tag for tag in priorities(stage, diagnosis) if tag in present]
    for tag in tags[:1] + ["grade_A", "grade_B"] + tags[1:]:
        if any(matches(e, tag) for e in selected.values()):
            continue
        for item in ranked:
            if matches(item, tag) and add(item):
                break
    # Fill with distinct interventions first, then alternate contexts of the same intervention.
    def action_key(e):
        return e["direction"], compact_json(e["action"])

    seen = {action_key(e) for e in selected.values()}
    for item in ranked:
        key = action_key(item)
        if key not in seen and add(item):
            seen.add(key)
    for item in ranked:
        add(item)
    return list(selected.values())


def memory_view(profile, stage, required=(), *, budget=None, diagnosis=None, related=()):
    view = dict(summary=profile["summary"], sha256=profile["sha256"])
    if stage != "plan":
        cap = profile.get("token_budget", DEFAULT_MEMORY_TOKENS)
        view["examples"] = sample(profile["examples"], stage, cap if budget is None else min(cap, budget),
                                  required, diagnosis, related)
    return view


def prepare_messages(system, body, options, context):
    """Size the fully assembled request on every attempt, including repair feedback."""
    def render(user):
        return [dict(role="system", content=system), dict(role="user", content=compact_json(user))]

    profile = body.get("memory_profile")
    if not profile or "examples" not in profile:
        return render(body), profile or {}
    kind = context["kind"]
    role = "diagnosis" if kind == "trajectory_diagnosis" else "proposer"
    stage = "diagnosis" if role == "diagnosis" else body.get("operator", "critic")
    limits = TokenBudget.from_options(options)
    target = getattr(limits, role + "_input_target")
    if kind == "policy_revision":
        target = min(target, 12000)
    margin = min(2048, limits.context_window // 20)
    reserve = min(512, getattr(limits, role + "_max_tokens"))
    target = min(target, limits.context_window - margin - reserve)
    base = dict(summary=profile["summary"], sha256=profile["sha256"], examples=[])
    fixed = estimate(render(dict(body, memory_profile=base)))
    cap = profile.get("token_budget", DEFAULT_MEMORY_TOKENS)
    budget = min(cap, max(0, target - fixed))
    required = {eid for draft in body.get("candidates", []) for eid in draft["proposal"]["memory_ids"]}
    for name in ("draft", "critic"):
        required.update(body.get(name, {}).get("memory_ids", []))
    diagnosis = body.get("strategy_diagnosis", {})
    cited = {tid for finding in diagnosis.get("diagnosis", []) for tid in finding["evidence_ids"]}
    related = {s.get("target") for s in body.get("search_trajectories", []) if s["id"] in cited}
    if stage == "evidence":
        related.update(eid for note in body.get("strategy_memory", []) for eid in note.get("proposed_memory_ids", []))
    view = memory_view(profile, stage, required, budget=budget, diagnosis=diagnosis, related=related)
    messages = render(dict(body, memory_profile=view))
    size = estimate(messages)
    if size > target and view["examples"]:
        raise RuntimeError("Memory selection exceeded the estimated input target.")
    context["memory_selection"] = dict(stage=stage, available=len(profile["examples"]),
        selected=len(view["examples"]), token_budget=budget, estimated_tokens=token_cost(view["examples"])
        if view["examples"] else 0, estimated_input=size, input_target=target, fixed_input=fixed)
    return messages, view


def clipped(limit):
    """Text with a length limit. An overlong explanation is cut, since it should not void a whole LLM reply."""
    def cut(value):
        return value[:limit - 3] + "..." if isinstance(value, str) and len(value) > limit else value
    return Annotated[str, BeforeValidator(cut), Field(max_length=limit)]


def validate_memory(ids, profile):
    available = {item["experience_id"] for item in profile.get("examples", [])}
    if (available and not ids) or not set(ids) <= available:
        raise ValueError("Cite a visible memory_profile.examples experience_id in memory_ids, or [] if empty.")
