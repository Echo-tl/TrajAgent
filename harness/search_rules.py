"""Resolve PO rules against the inner-validation prefix only."""
import operator

from .backend import read_model_config
from .schemas import Stage


OPS = {"==": operator.eq, "!=": operator.ne, ">": operator.gt, ">=": operator.ge,
       "<": operator.lt, "<=": operator.le}


def matches(rule, facts):
    mode, conditions = next(iter(rule.condition.items()))
    def test(condition):
        actual = facts.get(condition.field)
        return actual is not None and OPS[condition.operator](actual, condition.value)
    return (all if mode == "all" else any)(test(c) for c in conditions)


def closest(config, trained, sign):
    """The earlier configuration a trial edits: fewest differing parameters, then the better score.

    With a fixed baseline parent every trial repeats the edits that already worked. Compared with the baseline
    a harmful new edit looks like a large joint improvement, so rules about the last move would never see it.
    """
    return min(trained, key=lambda t: (sum(config.get(k) != v for k, v in t[1].items()), -sign * t[2]))


def snapshot(state, memory):
    space = getattr(state, "po_space", {})
    categories = {key: group for group, keys in getattr(state, "parameter_groups", {}).items()
                  for key in keys}
    configs, touched, successful = {}, set(), set()
    last, previous, category, streak = {}, None, None, 0
    sign = 1 if memory.higher_is_better else -1
    baseline = gain = None
    trained = []
    for record in state.records:
        if record.status != "success":
            continue
        config = read_model_config(state.root, record) or {}
        configs[record.exp_id] = {k: config[k] for k in space if k in config}
        score = record.validation.get(memory.metric)
        if record.stage == Stage.BASELINE:
            baseline = score
        row = (record.artifacts.get("sessions"), configs[record.exp_id], score)
        earlier = [t for t in trained if t[0] == row[0]]
        if score is not None:
            trained.append(row)
        if record.stage != Stage.OPTIMIZE_PO:
            continue
        previous = record.exp_id
        gain = None
        if score is None or not earlier:
            last, category, streak = {}, None, 0
            continue
        _, parent, parent_score = closest(configs[record.exp_id], earlier, sign)
        gain = sign * (score - parent_score)
        last = {k: (parent[k], config[k]) for k in parent if k in config and parent[k] != config[k]}
        touched.update(last)
        groups = {categories.get(k) for k in last}
        current = next(iter(groups)) if len(groups) == 1 else None
        streak = (streak + 1 if category == current else 1) if current else 0
        category = current
        if len(last) == 1 and gain > 0:
            successful.update(last)
    boundary = None
    if len(last) == 1:
        key, (_, value) = next(iter(last.items()))
        choices = space[key].get("choices")
        if choices and isinstance(value, (int, float)):
            boundary = value in (min(choices), max(choices))
    facts = dict(turn=memory.turn, remaining_budget=memory.turns_remaining,
                 gain_from_parent=gain, gain_from_best=memory.gain_from_best,
                 stagnation_count=memory.consecutive_non_improvements, last_category=category,
                 last_parameter_at_boundary=boundary, same_category_streak=streak,
                 last_change_count=len(last), untried_count=len(set(space) - touched),
                 best_gain_over_baseline=sign * (memory.best_validation - baseline)
                 if baseline is not None and memory.best_validation is not None else None)
    return dict(facts=facts, configs=configs, previous=previous, last=last, space=space,
                categories=categories, touched=sorted(touched), successful=sorted(successful))


def domain(action, data, parent, cap):
    groups, last, space = data["categories"], data["last"], data["space"]
    seen_groups = {groups.get(k) for k in data["touched"]}
    names = set(parent)
    selected = {
        "any": names, "untried_parameters": names.difference(data["touched"]),
        "last_changed": set(last), "exclude_last_changed": names.difference(last),
        "successful_parameters": set(data["successful"]),
        "untried_categories": {k for k in names if groups.get(k) not in seen_groups},
    }[action.parameter_selection]
    allowed = {}
    selected = {k for k in selected & names if not action.category or groups.get(k) == action.category}
    for key in sorted(selected):
        direction = action.direction
        if direction in ("continue", "reverse"):
            if key not in last or not all(isinstance(v, (int, float)) for v in last[key]):
                continue
            before, after = last[key]
            direction = "increase" if (after > before) == (direction == "continue") else "decrease"
        value = parent[key]
        spec = space[key]
        choices = spec.get("choices")
        numeric = spec["type"] in ("int", "float")
        if action.step_size == "adjacent":
            if not choices or not numeric:
                continue
            choices = sorted(v for v in choices if v < value)[-1:] + sorted(v for v in choices if v > value)[:1]
        if direction != "llm_decide" and not numeric:
            continue
        if choices is not None:
            options = [v for v in choices if permitted(value, v, direction)]
            if cap == 1 or len(selected) == 1:
                options = [v for v in options if {**parent, key: v} not in data["configs"].values()]
            if not options:
                continue
            allowed[key] = dict(choices=options)
        elif direction == "increase" and value >= spec.get("le", float("inf")):
            continue
        elif direction == "decrease" and value <= spec.get("ge", -float("inf")):
            continue
        else:
            allowed[key] = dict(direction=direction)
    return allowed


def permitted(before, after, direction):
    if direction == "increase":
        return after > before
    if direction == "decrease":
        return after < before
    return after != before


def valid_edit(allowed, changes):
    for edit in changes:
        spec = allowed.get(edit["parameter"])
        if not spec:
            return False
        if "choices" in spec:
            if edit["after"] not in spec["choices"]:
                return False
        elif not permitted(edit["before"], edit["after"], spec["direction"]):
            return False
    return True


def apply_rules(policy, decision, data, fixed_id, best_id):
    skipped = []
    for rule in sorted(policy.rules, key=lambda r: -r.priority):
        if not matches(rule, data["facts"]):
            continue
        action = rule.action
        parent_id = {"fixed_baseline": fixed_id, "best_config": best_id,
                     "previous_config": data["previous"]}[action.parent]
        limits = [v for v in (decision["limit"], action.max_changes) if v is not None]
        limit = min(limits, default=None)
        allowed = domain(action, data, data["configs"].get(parent_id, {}), limit)
        if not allowed:
            skipped.append(rule.id)
            continue
        return dict(decision, rule_id=rule.id, skipped_rules=skipped, allowed=allowed,
                    parent_mode="fixed_baseline" if action.parent == "fixed_baseline" else "best_overall",
                    rule_parent_id=parent_id, limit=limit, action="llm_decide", source="rules")
    return dict(decision, skipped_rules=skipped) if skipped else decision
