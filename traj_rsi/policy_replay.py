"""Pre-competition checks against logged prefixes. Never extrapolate a new trajectory score."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from harness.conditional_policy import resolve
from harness.profile import load_catalog
from harness.search_rules import apply_rules, enrich, matches, valid_edit
from harness.search_space import attach_constraints, cited_bundle, legal_config, memory_bundles
from harness.schemas import RuleAction


def legacy_contexts(path, evaluation, run):
    """Old indexes point to .../cases/<case>/<run>/trace.jsonl."""
    if not path:
        return []
    path = Path(path)
    if path.is_file():
        with path.open(encoding="utf-8-sig") as stream:
            events = [json.loads(line) for line in stream if line.strip()]
        contexts = [e for e in events if e.get("event") == "policy_context"
                    and e.get("run_id") == run and e.get("evaluation_id") == evaluation]
        if contexts:
            return contexts
    if len(path.parents) >= 4:
        file = path.parents[3] / "report.json"
        if file.is_file():
            report = json.loads(file.read_bytes())
            if report.get("evaluation_id") == evaluation:
                return next((c.get("policy_contexts", []) for c in report["cases"] if c["run_id"] == run), [])
    return []


def collect_states(groups, contexts, index, model, higher_is_better):
    """Join contexts once per PO decision. Failed retries don't count as additional turns."""
    profile = load_catalog()["models"][model]
    result = []
    for group in groups:
        for row in group["current"] + group["history"]:
            if row["round_index"] > index or (row["round_index"] == index and
                    row["role"] not in ("normal", "reference", "initial", "explore_a", "explore_b")):
                continue
            by_turn = defaultdict(list)
            for step in row["steps"]:
                if step["stage"] == "optimize_po":
                    by_turn[step["turn"]].append(step)
            prior, moves, complete = None, [], True
            by_id = {}
            for c in contexts.get(row["id"], ()):
                if c.get("stage_name") == "optimize_po" and c.get("rule_state") and c.get("signals"):
                    by_id[c.get("step_id") or f"optimize_po:{c['turn']}"] = c
            for sid, c in sorted(by_id.items(), key=lambda pair: pair[1]["turn"]):
                turn = c["turn"]
                data = c["rule_state"]
                if not {"facts", "space", "configs", "touched", "successful", "last", "categories", "previous"} <= data.keys():
                    complete = False
                    continue
                facts = data["facts"]
                if (not facts or turn != facts.get("turn") or c.get("best_parent_id") not in data["configs"]
                        or c.get("fixed_parent_id") not in data["configs"]):
                    complete = False
                    continue
                if "last_edit_type" not in facts:
                    attach_constraints(data, model, profile)
                    if turn != (prior["turn"] + 1 if prior else 1):
                        complete = False
                    if data["previous"] and (not prior or prior["rule_state"]["previous"] != data["previous"]):
                        inner = next((s.get("inner_feedback") or {} for s in by_turn.get(turn-1, ())
                                      if s.get("exp_id") == data["previous"]), {})
                        if facts.get("gain_from_parent") is None or facts.get("gain_from_best") is None:
                            complete = False
                        moves.append((data["last"], facts.get("gain_from_parent"), facts.get("gain_from_best"),
                                      inner.get("gain")))
                    enrich(data, moves, c["best_parent_id"], complete)
                prior = c
                assigned = turn == 1 and row["role"] in ("explore_a", "explore_b")
                data["assigned"] = assigned or data.get("assigned", False)
                steps = [s for s in by_turn[turn] if (s.get("step_id") or sid) == sid]
                if not steps:
                    continue
                chosen = next((s for s in reversed(steps) if s.get("exp_id")), steps[-1])
                base = f"T{row['id']}.{turn}"
                for attempt, step in enumerate(steps, 1):
                    if step.get("experience_feedback") or c.get("selected_ids"):
                        step["retrieval_enabled"] = True
                    elif c.get("retrieval_enabled") is not None:
                        step.setdefault("retrieval_enabled", c["retrieval_enabled"])
                    step.update(decision_id=base if step is chosen else f"{base}~{attempt}",
                                step_id=sid, decision_facts=facts, replayable=step is chosen and not data["assigned"])
                    for name in ("rule_id", "skipped_rules", "fallback_index"):
                        if name in c.get("resolved", {}):
                            step[name] = c["resolved"][name]
                edit = None
                if chosen.get("effective_changes") and chosen.get("gain") is not None:
                    edit = dict(parent=chosen.get("parent_exp_id"), changes=chosen["effective_changes"],
                                validation_delta=chosen["gain"] * (1 if higher_is_better else -1))
                if not data["assigned"]:
                    result.append(dict(c, decision_id=base, step_id=sid, seed=row["seed"], role=row["role"],
                                       cited=[link["experience_id"] for link in chosen.get("experience_feedback") or []
                                              if link.get("agent_cited")],
                                       memory_enabled=chosen.get("retrieval_enabled"),
                                       round_index=row["round_index"], edit=edit))
    return result


def normalize_predictions(parsed):
    import re
    rows = parsed.get("execution_expectations")
    if not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("expected"), str):
            continue
        raw = row["expected"].strip()
        match = re.fullmatch(r"(change|preserve|untested)(?:\s*[:：]\s*(.+)|\s+(the\s+.+))?", raw, re.I)
        if match and not re.search(r"\b(or|and)\s+(change|preserve|untested)\b", raw, re.I):
            row["expected"] = match[1].lower()
            if row["expected"] == "untested":
                # No application is asserted. Keep the original only in the raw proposal audit.
                row.pop("application_id", None)
            if match[2] or match[3]:
                row.setdefault("description", raw)


def expectations(parsed, visible, space, replayable=None):
    """Validate new proposals before replay. Legacy policies and stored feedback need no predictions."""
    rows = parsed.get("execution_expectations")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply a nonempty execution_expectations list. Use untested for unseen opportunities.")
    cited = set(parsed["evidence_ids"] + parsed["counterexample_ids"])
    for row in rows:
        if not isinstance(row, dict) or row.get("expected") not in ("preserve", "change", "untested"):
            raise ValueError("Expect change, preserve or untested.")
        if not isinstance(row.get("evidence_id"), str) or row["evidence_id"] not in cited:
            raise ValueError("Reference a cited evidence_id in each expectation.")
        if row["expected"] == "untested":
            if row.get("application_id") is not None:
                raise ValueError("Omit application_id for untested predictions.")
            continue
        key = row.get("application_id")
        if not isinstance(key, str) or key not in visible or (replayable is not None and key not in replayable):
            raise ValueError("Use a visible replayable application_id for each tested expectation.")
        if row.get("kind", "hard") not in ("hard", "soft"):
            raise ValueError("Use kind hard or soft.")
        constraints = row.get("expected_constraints", {})
        if not isinstance(constraints, dict):
            raise ValueError("Expected constraints must be an object.")
        if row["expected"] == "change" and row.get("kind", "hard") == "hard" and not constraints:
            raise ValueError("Specify expected_constraints for a hard change.")
        if constraints:
            action = RuleAction.model_validate(constraints)
            if set(action.required_parameters + action.excluded_parameters) - space.keys():
                raise ValueError("Expected constraints must refer to tunable parameters.")
    return rows


def signature(decision, ctx):
    pid = decision.get("rule_parent_id") or (
        ctx["best_parent_id"] if decision["parent_mode"] == "best_overall" else ctx["fixed_parent_id"])
    sig = dict(parent=pid, limit=decision["limit"], allowed=decision.get("allowed"),
               requirements=decision.get("requirements", {}))
    if ctx.get("memory_enabled") and ctx.get("bundle_evidence") and pid == ctx.get("parent_id"):
        bundles = memory_bundles(ctx["bundle_evidence"], ctx["rule_state"], pid, sig["limit"], decision)
        if bundles:
            sig["bundles"] = bundles
    return sig


def allows(sig, edit, data):
    changes = edit["changes"]
    if not changes or sig["parent"] != edit["parent"]:
        return False
    if cited_bundle(sig.get("bundles", {}), edit.get("cited", ()), changes):
        return True
    if sig["limit"] and len(changes) > sig["limit"]:
        return False
    if sig["allowed"] is not None and not valid_edit(sig["allowed"], changes, sig["requirements"]):
        return False
    parent = data["configs"].get(sig["parent"])
    if not parent:
        return False
    updated = {**parent, **{c["parameter"]: c["after"] for c in changes if c["parameter"] in data["space"]}}
    return updated not in data["configs"].values() and legal_config(data, updated)


def resolve_at(policy, ctx, trace=None):
    return apply_rules(policy, resolve(policy, **ctx["signals"]), ctx["rule_state"],
                       ctx["fixed_parent_id"], ctx["best_parent_id"], trace)


def satisfies(constraints, sig, ctx):
    if not constraints:
        return True
    from harness.search_rules import domain
    act = RuleAction.model_validate(constraints)
    data = ctx["rule_state"]
    if "parent" in constraints and sig["parent"] != {"best_config": ctx["best_parent_id"],
            "fixed_baseline": ctx["fixed_parent_id"], "previous_config": data["previous"]}[act.parent]:
        return False
    if act.max_changes and (sig["limit"] is None or sig["limit"] > act.max_changes):
        return False
    req = sig["requirements"]
    if req.get("min_changes", 1) < act.min_changes:
        return False
    for name in ("required_parameters", "required_categories"):
        if not set(getattr(act, name)) <= set(req.get(name, ())):
            return False
    if set(constraints) - {"parent", "max_changes", "min_changes", "required_parameters", "required_categories"}:
        expected = domain(act, data, data["configs"].get(sig["parent"], {}), sig["limit"])
        if not sig["allowed"] or not set(sig["allowed"]) <= expected.keys():
            return False
        for key, desc in sig["allowed"].items():
            want = expected[key]
            if "choices" in want and not set(desc.get("choices", ())) <= set(want["choices"]):
                return False
            if want.get("direction", "llm_decide") != "llm_decide" and want["direction"] != desc.get("direction"):
                return False
            if "ge" in want and ("ge" not in desc or desc["ge"] < want["ge"] or desc["le"] > want["le"]):
                return False
    return True


def replay(parent, candidate, states, predictions, higher_is_better):
    """Only deterministic execution conflicts trigger review. Non-exposure and risk are advisory."""
    rules = [u for u in candidate.rules if u not in parent.rules]
    counts = {u.id: Counter() for u in rules}
    totals, by_source, examples, results, issues = Counter(), defaultdict(Counter), {}, {}, []
    targets = defaultdict(list)
    exposed, blocked_positive = set(), set()
    matched_states = 0
    compatibility = Counter()
    preserved = {}
    positive_edits = []
    for j, exp in enumerate(predictions):
        if exp["expected"] != "untested":
            targets[exp["application_id"]].append((j, exp))
    for ctx in states:
        data = ctx.get("rule_state")
        if not data or data.get("assigned"):
            continue
        key = ctx.get("decision_id")
        if not key:
            continue
        trace = []
        before, after = resolve_at(parent, ctx), resolve_at(candidate, ctx, trace)
        old, new = signature(before, ctx), signature(after, ctx)
        change = old != new
        advice = (before["action"], before["parameter_priority"], parent.system_guidance, parent.tool_description_hint) != (
            after["action"], after["parameter_priority"], candidate.system_guidance, candidate.tool_description_hint)
        edit = ctx.get("edit")
        if edit and ctx.get("cited"):
            edit = dict(edit, cited=ctx["cited"])
        lost = bool(edit and allows(old, edit, data) and not allows(new, edit, data))
        memory = ctx.get("memory_enabled")
        source = "unknown" if memory is None else "memory" if memory else "unaided"
        for bucket in (totals, by_source[source]):
            bucket.update(states=1, changed=int(change), advice_changed=int(advice))
            if lost and edit.get("validation_delta") is not None:
                gain = edit["validation_delta"] * (1 if higher_is_better else -1)
                bucket["excluded_positive" if gain > 0 else "excluded_negative" if gain < 0 else "excluded_tie"] += 1
        winner = after.get("rule_id")
        tags = []
        if ctx.get("role") == "normal" and memory and edit and edit.get("validation_delta") is not None:
            gain = edit["validation_delta"] * (1 if higher_is_better else -1)
            label = "positive" if gain > 0 else "negative" if gain < 0 else "tie"
            compatibility[label] += 1
            if not allows(new, edit, data):
                compatibility["blocked_" + label] += 1
                if lost:
                    compatibility["newly_blocked_" + label] += 1
                    if gain > 0:
                        blocked_positive.add(ctx.get("seed"))
                        tags.append("memory_conflict")
        if source == "unaided" and any(matches(r, data["facts"]) for r in rules):
            matched_states += 1
            exposed.add(ctx.get("seed"))
            tags.append("low_effect")
        for rule in rules:
            if not matches(rule, data["facts"]):
                continue
            stats = counts[rule.id]
            stats["matched"] += 1
            if winner == rule.id:
                stats["fired"] += 1
                stats["fallback"] += int(bool(after.get("fallback_index")))
                stats["primary_fired"] += int(not after.get("fallback_index"))
                if after.get("fallback_index"):
                    tags.append(rule.id + "/fallback")
                stats["hard_change"] += int(change)
            else:
                status = "empty" if rule.id in after.get("skipped_rules", ()) else "masked"
                stats[status] += 1
                tags.append(rule.id + "/" + status)
        for index, exp in targets.get(key, ()):
            if exp.get("kind") == "soft":
                results[index] = "ADVICE_CHANGED" if advice else "ADVICE_UNCHANGED"
                continue
            if exp["expected"] == "preserve":
                good = allows(new, edit, data) if edit else not change
            else:
                good = change
            good = good and satisfies(exp.get("expected_constraints"), new, ctx)
            results[index] = "OK" if good else "INTENT_MISMATCH"
            if not good:
                issues.append("target:" + str(index))
            tags.append("target:" + str(index))
        if edit and edit.get("validation_delta") is not None and allows(old, edit, data):
            if edit["validation_delta"] * (1 if higher_is_better else -1) > 0 and not lost:
                positive_edits.append(key)
        if winner in counts and not after.get("fallback_index") and change:
            preserved.setdefault(winner, []).append(key)
        if lost:
            tags.append("excluded")
        for tag in tags:
            if tag == "low_effect" and (change or advice):
                continue
            if tag not in examples:
                examples[tag] = dict(id=key, facts=data["facts"], last=data["last"], memory=source,
                    cited=ctx.get("cited", []), skipped=after.get("skipped_rules", []),
                    winner=winner, trace=trace, before=old, after=new, edit=edit,
                    parent_config=data["configs"].get(new["parent"]))
    for name, stats in counts.items():
        stats["primary_execution_rate"] = stats["primary_fired"] / stats["matched"] if stats["matched"] else None
        stats["fallback_rate"] = stats["fallback"] / stats["matched"] if stats["matched"] else None
        if not stats["matched"]:
            stats["status"] = "NO_OPPORTUNITY"
        elif not stats["fired"]:
            stats["status"] = ("EMPTY_DOMAIN" if not stats["masked"] else
                               "PRIORITY_MASKED" if not stats["empty"] else "ALL_SKIPPED")
            issues.append("rule:" + name)
        elif not stats["primary_fired"]:
            stats["status"] = "FALLBACK_ONLY"
            issues.append("rule:" + name)
        else:
            stats["status"] = "EFFECTIVE_CHANGE" if stats["hard_change"] else "FIRED_NO_HARD_CHANGE"
    # Screen only repeatedly exposed rules. Unseen triggers and soft interventions remain eligible.
    unaided = by_source.get("unaided", Counter())
    if (len(exposed) >= 2 and matched_states >= 6 and unaided["states"] >= 12
            and unaided["changed"] <= 1 and not totals["advice_changed"] and "low_effect" in examples):
        issues.append("low_effect")
    else:
        examples.pop("low_effect", None)
    if len(blocked_positive) >= 2 and compatibility["newly_blocked_positive"] > compatibility["newly_blocked_negative"]:
        issues.append("memory_conflict")
    return dict(summary=dict(totals), by_memory=dict(by_source), rules=counts, issues=issues,
                normal_compatibility=dict(compatibility), matched_unaided=matched_states,
                verified_edits=positive_edits, primary_witnesses=preserved,
                expectations=[results.get(i, "UNTESTED" if e["expected"] == "untested" else "UNAVAILABLE")
                              for i, e in enumerate(predictions)], examples=examples)
