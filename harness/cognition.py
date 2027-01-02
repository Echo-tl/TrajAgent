"""Bounded advisory memory. Only live diagnosis evidence may support a rule."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError
from .schemas import Stage

Diagnosis = Literal["capacity", "saturation", "optimization", "overfit", "data", "unknown"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)


class Reflection(Strict):
    bottleneck: Diagnosis
    observation: str = Field(min_length=1, max_length=240)
    pruned_axes: list[str] = Field(max_length=12)
    next_hypothesis: str = Field(min_length=1, max_length=240)
    expected_gain: FiniteFloat
    rule_ids: list[str] = Field(max_length=8)


class Rule(Strict):
    kind: Literal["strategy", "boundary", "avoid", "interaction"]
    bottleneck: Diagnosis
    when: str = Field(min_length=1, max_length=140)
    advice: str = Field(min_length=1, max_length=180)
    reconsider_if: str = Field(min_length=1, max_length=140)
    evidence_ids: list[str] = Field(min_length=1, max_length=5)


class Summary(Strict):
    rules: list[Rule] = Field(max_length=8)
    open_questions: list[str] = Field(max_length=5)


def relevant(store, memory, observations, parent=None):
    previous = next((o["reflection"] for o in reversed(observations) if o.get("reflection")), {})
    diagnosis = previous.get("bottleneck", "unknown")
    valid = {e.experience_id for e in store.distilled
             if e.stage == Stage.OPTIMIZE_PO and not e.usage.get("positive_suspended")
             and all(getattr(memory, k) == v for k, v in e.scope.model_dump().items())
             and e.conditions.get("parent_augmentation") == memory.parent_augmentation
             and (not e.usage.get("local_observation") or e.conditions.get("parent_config") == parent)
             and all(e.conditions.get(k) in (None, getattr(memory, k)) for k in ("epochs", "protocol_sha256"))}
    rules = [r for r in store.cognition if r["evidence_ids"] and set(r["evidence_ids"]) <= valid]
    return sorted(rules, key=lambda r: r["bottleneck"] != diagnosis)


def parse_reflection(raw, rules, axes):
    try:
        value = Reflection.model_validate(raw)
    except ValidationError as error:
        return None, str(error)[:380]
    if set(value.rule_ids) - {r["id"] for r in rules} or set(value.pruned_axes) - set(axes):
        return None, "Use only shown cognition IDs and parameter names, or empty arrays."
    return value.model_dump(), None


def transfer_advice(store, memory, parent, tested=()):
    import json

    info = getattr(store, "transfer", None)
    if not info:
        return [], []
    if (info["target"] != memory.dataset or info["city"] != memory.city
            or info["protocol"] != memory.protocol_sha256 or info["source"] == memory.dataset):
        raise ValueError("Transfer catalog does not match the target suite")
    base = [e for e in store.distilled if e.stage == memory.stage and e.scope.dataset == info["source"]
            and e.scope.model == memory.model and e.scope.task == memory.task
            and e.scope.metric == memory.metric and e.scope.higher_is_better == memory.higher_is_better
            and not e.usage.get("positive_suspended")]
    entries = [e for e in base if not e.usage.get("local_observation")]
    ids = {e.experience_id for e in entries}
    avoid_ids = {e.experience_id for e in base}
    rules = [r for r in store.cognition if r["evidence_ids"]
             and set(r["evidence_ids"]) <= (avoid_ids if r.get("kind") == "avoid" else ids)]

    def distance(e):
        source = e.conditions.get("parent_config") or {}
        return sum(source.get(k) != v for k, v in (parent or {}).items())

    examples, seen_actions = [], set()
    for e in sorted(entries, key=distance):
        changes = e.action.get("changes")
        if parent and changes and all(c.get("parameter") in parent and "after" in c for c in changes):
            candidate = {**parent, **{c["parameter"]: c["after"] for c in changes}}
            if candidate == parent or candidate in tested:
                continue
        action_key = json.dumps(e.action, sort_keys=True, ensure_ascii=False)
        if action_key in seen_actions:
            continue
        seen_actions.add(action_key)
        examples.append(dict(source_dataset=info["source"], action=e.action, rule=e.rule,
                             source_stats=e.support_statistics()))
    return rules, examples
