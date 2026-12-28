"""Regression coverage for the default trajectory learner. No network or model training."""
import json
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

from harness.schemas import OptimizerPolicy, RuleAction, RuleCondition
from harness.search_rules import domain, enrich, matches, valid_edit
from harness.search_space import legal_config
from harness.token_budget import TokenBudget
from traj_rsi.policy_replay import collect_states, expectations, replay, resolve_at
from traj_rsi.policy_revision import revise
from traj_rsi.proposer import conditional_error

PARENT = OptimizerPolicy(policy_version="p")
SUITE = NS(model="S2TUL", mode="po", higher_is_better=True, budget=NS(stage_turns=4))


def context():
    data = dict(facts=dict(turn=2, gain_from_parent=.2, gain_from_best=.2),
                space=dict(lr=dict(type="float", choices=[.1, .2, .3]),
                           hidden_size=dict(type="int", choices=[16, 32, 64])),
                configs=dict(base=dict(lr=.1, hidden_size=16), best=dict(lr=.2, hidden_size=32)),
                categories=dict(lr="optimization", hidden_size="capacity"), successful=[],
                touched=["lr", "hidden_size"], previous="best", last=dict(lr=[.1, .2], hidden_size=[16, 32]))
    enrich(data, [(data["last"], .2, .2, .2)], "best")
    return dict(decision_id="T1.2", step_id="optimize_po:2", turn=2, stage_name="optimize_po",
                signals=dict(progress="improving", final=False, streak=0), memory_enabled=False,
                rule_state=data, best_parent_id="best", fixed_parent_id="base",
                edit=dict(parent="best", changes=[dict(parameter="lr", before=.2, after=.3)], validation_delta=.1))


def rule(action, priority=5, name="after", **fields):
    return dict(condition={"all": [dict(field="turn", operator="==", value=2)]},
                id=name, priority=priority, action=action, **fields)


def policy(*rules):
    return OptimizerPolicy(policy_version="test", rules=list(rules))


def test_joint_and_single_credit_never_mixed():
    data = context()["rule_state"]
    joint = data["last"]
    assert set(data["facts"]["untested_joint_members"]) == set(joint)
    assert not data["facts"]["untried_parameters"]
    assert data["facts"]["available_parameters"] == ["hidden_size", "lr"]
    moves = [(joint, .2, .2, .2), (dict(lr=[.2, .25]), -.1, -.1, .1),
             (dict(lr=[.25, .3]), -.2, -.3, -.3)]
    data["last"] = moves[-1][0]
    enrich(data, moves, "best")
    facts = data["facts"]
    assert facts["same_parameter_loss_streak"] == facts["same_direction_streak"] == 2
    assert facts["gain_from_executed_parent"] == -.3
    assert facts["failed_parameters"] == ["lr"]
    assert facts["untested_joint_members"] == ["hidden_size"]
    assert facts["best_update_change_count"] == 2
    test = dict(field="best_update_categories", operator="contains_all", value=["optimization", "capacity"])
    check = policy(dict(rule({}), condition={"all": [test]}))
    assert matches(check.rules[0], facts) and not matches(check.rules[0], {})
    action = RuleAction(parameter_selection="exclude_repeated_failures", loss_threshold=2)
    assert list(domain(action, data, data["configs"]["best"], 1)) == ["hidden_size"]
    moves.append((dict(hidden_size=[32, 16]), -.1, -.2, -.1))
    data["last"] = moves[-1][0]
    enrich(data, moves, "best")
    assert facts["same_parameter_loss_streak"] == 1 and facts["same_direction_streak"] == 1


def test_required_members_and_runtime_cap_fallback():
    action = dict(required_categories=["capacity", "optimization"], min_changes=2, max_changes=2)
    draft = policy(rule(action, fallback=[dict(max_changes=1, required_parameters=["lr"])]))
    ctx = context()
    d = resolve_at(draft, ctx)
    changes = ctx["edit"]["changes"]
    assert not valid_edit(d["allowed"], changes, d["requirements"])
    assert valid_edit(d["allowed"], changes + [dict(parameter="hidden_size", before=32, after=64)], d["requirements"])
    fallback = resolve_at(draft.model_copy(update=dict(max_effective_changes=1)), ctx)
    assert fallback["fallback_index"] == 1 and list(fallback["allowed"]) == ["lr"]
    ctx["rule_state"]["assigned"] = True
    assert "rule_id" not in resolve_at(draft, ctx)


def test_cross_constraints_prevent_unexecutable_action():
    ctx = context()
    data = ctx["rule_state"]
    data.update(space=dict(width=dict(type="int", choices=[16, 17]), heads=dict(type="int", choices=[2, 4])),
                categories=dict(width="capacity", heads="architecture"), configs=dict(best=dict(width=16, heads=2)),
                divisibility=[dict(dividend="width", divisor="heads")])
    d = resolve_at(policy(rule(dict(min_changes=2), fallback=[dict(category="architecture")])), ctx)
    assert d["fallback_index"] == 1
    assert not legal_config(data, dict(width=17, heads=4))
    assert d["allowed"] == {"heads": {"choices": [4]}}
    data["configs"]["prior"] = dict(width=16, heads=4)
    assert resolve_at(policy(rule(dict(min_changes=2), fallback=[dict(category="architecture")])), ctx)["skipped_rules"]


def test_invalid_names_and_conditions():
    with pytest.raises(ValidationError):
        RuleCondition(field="turn", operator="contains", value="lr")
    with pytest.raises(ValidationError):
        RuleAction(required_parameters=["lr"], excluded_parameters=["lr"])
    bad = policy(rule({}, fallback=[dict(required_parameters=["epochs"])]))
    assert conditional_error(PARENT, bad, SUITE, True)
    assert conditional_error(PARENT, policy(dict(rule({}), condition={"all": [
        dict(field="last_parameter", operator="==", value="unknown")]})), SUITE, True)


def test_old_context_recovery_and_exclusions():
    c = context()
    c["rule_state"]["facts"] = dict(turn=2, gain_from_parent=.2, gain_from_best=.2)
    first = deepcopy(c)
    first.update(turn=1, step_id="optimize_po:1", best_parent_id="base")
    first["rule_state"]["configs"].pop("best")
    first["rule_state"].update(previous=None, last={}, touched=[], facts=dict(turn=1))
    steps = [dict(stage="optimize_po", turn=1, exp_id="best", inner_feedback={"gain": .2}),
             dict(stage="optimize_po", turn=2, outcome="po_change_limit"),
             dict(stage="optimize_po", turn=2, exp_id="third", effective_changes=c["edit"]["changes"], gain=.1)]
    row = dict(id=1, role="explore_a", round_index=0, seed=2, steps=steps)
    future = dict(row, id=2, role="candidate", round_index=3)
    result = collect_states([dict(current=[row], history=[future])], {1: [first,c], 2: [c]}, 3, "S2TUL", False)
    assert len(result) == 1 and result[0]["edit"]["validation_delta"] == -.1
    assert steps[0]["replayable"] is False
    assert steps[1]["decision_id"] == "T1.2~1" and steps[2]["decision_id"] == "T1.2"
    assert steps[2]["decision_facts"]["last_edit_type"] == "joint"
    assert steps[2]["decision_facts"]["gain_from_executed_parent"] == .2


def parsed(draft):
    return dict(evidence_ids=["T1.1"], counterexample_ids=[], changes={"rules":draft.model_dump(mode="json")["rules"]},
                target_behavior=dict(falsification="loss"), execution_expectations=[
                    dict(evidence_id="T1.1", application_id="T1.2", expected="change",
                         expected_constraints=dict(parent="best_config", max_changes=1))])


def review(draft, response, predictions=True):
    calls = []
    def request(messages):
        calls.append(messages)
        assert "replay" in json.loads(messages[-1]["content"])
        return json.dumps(response)
    data = parsed(draft)
    visible = {"T1.1", "T1.2"}
    space = context()["rule_state"]["space"]
    targets = expectations(data, visible, space) if predictions else []
    cohort = [dict(context(), seed=i, decision_id=f"T{i}.2") for i in (1, 2, 3)]
    selected, audit = revise(PARENT, draft, data, targets, SUITE, "repair", cohort, visible, set(), None,
                             request, TokenBudget(), dict(tunable=space), cohort)
    assert len(calls) <= 1
    return selected, audit, len(calls)


def test_one_review_then_verify_original_intent():
    broken = policy(rule(dict(parameter_selection="untried_parameters", max_changes=1)))
    answer = dict(decision="REVISE", reason="no untried parameters", changes=dict(rules=[rule(dict(max_changes=1))]))
    fixed, audit, calls = review(broken, answer)
    assert calls == 1 and audit["selected"] == "revised"
    assert audit["initial"]["expectations"] == ["INTENT_MISMATCH"]
    assert audit["final"]["expectations"] == ["OK"]
    assert resolve_at(fixed, context())["rule_id"] == "after"
    assert review(fixed, answer)[2] == 0
    for reply in [dict(answer, execution_expectations=[]), dict(answer, changes=dict(rules=[rule(dict(max_changes=3))])),
                  dict(answer, changes=dict(rules=[rule(dict(required_parameters=["epochs"]))])),
                  dict(decision="KEEP", reason="tentative"), {}, dict(answer, changes=parsed(broken)["changes"])]:
        selected, audit, calls = review(broken, reply)
        assert calls == 1 and audit["selected"] == "draft" and selected == broken


def test_non_exposure_and_fallback_do_not_force_revision():
    no_match = policy(dict(rule({}), condition={"all":[dict(field="turn", operator="==", value=4)]}))
    assert "support:after" in review(no_match, {}, False)[1]["final"]["issues"]
    good = policy(rule(dict(parameter_selection="untried_parameters"), fallback=[dict(max_changes=1)]))
    assert review(good, {})[1]["initial"]["rules"]["after"]["status"] == "FALLBACK_ONLY"
    masked = policy(rule(dict(max_changes=1)), rule(dict(max_changes=1), 1, "lower"))
    result = replay(PARENT, masked, [context()], [], True)
    assert result["issues"] == ["rule:lower"]
    assert result["rules"]["lower"]["status"] == "PRIORITY_MASKED"
    assert result["by_memory"]["unaided"]["states"] == 1


def test_preservation_and_soft_guidance():
    draft = policy(rule(dict(category="capacity")))
    targets = [dict(application_id="T1.2", expected="preserve"), dict(application_id="T1.2", expected="change", kind="soft")]
    result = replay(PARENT, draft, [context()], targets, True)
    assert result["summary"]["excluded_positive"] == 1
    assert result["expectations"] == ["INTENT_MISMATCH", "ADVICE_UNCHANGED"]
    assert result["issues"] == ["target:0"]


@pytest.mark.parametrize("broken_reply", [None, "Truncated response", "not JSON"])
def test_proposer_applies_verified_revision_before_signing_patch(broken_reply):
    from harness.diagnostic_context import DiagnosticReport
    from harness.token_budget import estimate
    from traj_rsi.proposer import policy_diff, propose_with_llm
    from traj_rsi.strategy import AcceptanceCriteria

    suite = NS(**vars(SUITE), task="classification", dataset="nyc", city="nyc", metric_name="accuracy",
               llm_model="offline", llm_extra_body={}, model_dump=lambda **kw: {})
    ctx = context()
    cohort = [dict(context(), seed=i, role="reference", decision_id=f"T{i}.2") for i in (1, 2, 3)]
    evidence = dict(contrasts=[], parameter_space=dict(tunable=ctx["rule_state"]["space"]),
                    trajectories=[dict(id=1, round=1, active=True, role="reference",
                                        decisions=[dict(id="T1.1"), dict(id="T1.2", replayable=True)])])
    draft = policy(rule(dict(parameter_selection="untried_parameters", max_changes=1)))
    proposal = dict(parsed(draft), decision="PROPOSE", rationale="isolate changes", expected_effect="smaller edits")
    proposal["target_behavior"].update({k: "evidence" for k in (
        "problem", "supporting_evidence", "counterexamples", "preserve_behavior", "causal_hypothesis",
        "trigger_condition", "expected_behavior_change", "potential_risk")})
    calls, audit = [], []

    def request(messages, attempt):
        calls.append(estimate(messages))
        if len(calls) == 1:
            return json.dumps(dict(proposal, evidence_ids=["T99.1"]) if broken_reply else proposal)
        review = json.loads(messages[1]["content"])
        if broken_reply and len(calls) in (2, 3):
            assert review["proposal"]["changes"] == proposal["changes"]
            return broken_reply if len(calls) == 2 else json.dumps(dict(evidence_ids=["T1.1"], changes={}))
        assert review["cases"] and review["cases"][0]["id"] == "T1.2"
        assert review["replay"]["rules"]["after"]["status"] == "EMPTY_DOMAIN"
        return json.dumps(dict(decision="REVISE", reason="no untried choices",
                               changes=dict(rules=[rule(dict(max_changes=1))])))

    patch = propose_with_llm(DiagnosticReport(schema_version=1, findings=[]), suite, PARENT,
        AcceptanceCriteria(min_mean_net_validation_gain=.01), targeted=True, full_turns=True,
        policy_evidence=evidence, replay_states=cohort, search_states=cohort, audit=audit, llm_callable=request)
    assert len(calls) == (4 if broken_reply else 2) and calls[0] < 48000 and calls[-1] <= 12000
    assert patch.changes.rules[0].action.parameter_selection == "any"
    assert patch.patch_id == patch.changes.patch_id == audit[-1]["patch_id"]
    assert patch.feedback["policy_diff"] == policy_diff(PARENT, patch.changes)
    assert patch.feedback["execution_review"]["selected"] == "revised"
    assert audit[-1]["execution_review"]["final"]["expectations"] == ["OK"]
    assert audit[-1]["draft_rule_replay"] != audit[-1]["rule_replay"]


def test_expectations_require_visible_replayable_targets_and_preserve_rule_identity():
    broken = policy(rule(dict(parameter_selection="untried_parameters", max_changes=1)))
    proposal = parsed(broken)
    visible = {"T1.1", "T1.2"}
    with pytest.raises(ValueError, match="replayable"):
        expectations(proposal, visible, {}, {"T1.1"})
    with pytest.raises(ValueError, match="nonempty"):
        expectations(dict(proposal, execution_expectations=[]), visible, {})
    answer = dict(decision="REVISE", reason="replace rule",
                  changes=dict(rules=[rule(dict(max_changes=1), name="unrelated")]))
    assert review(broken, answer)[1]["selected"] == "draft"


def test_joint_domain_checks_different_divisors_and_independent_availability():
    data = dict(space=dict(width=dict(type="int", ge=32, le=1024), heads=dict(type="int", choices=[4, 13])),
                categories={}, configs={"best":dict(width=512, heads=4)}, facts={}, last={}, touched=[], successful=[],
                divisibility=[dict(dividend="width", divisor="heads")])
    parent = data["configs"]["best"]
    assert domain(RuleAction(min_changes=2, direction="increase"), data, parent, 2)
    assert not domain(RuleAction(min_changes=2, parameter_selection="available_parameters"), data, parent, 2)


def test_learned_capacity_steps_and_history():
    from traj_rsi.policy_evidence import configuration_history
    data = context()["rule_state"]
    data["space"]["hidden_size"] = dict(type="int", ge=16, le=256)
    parent = data["configs"]["best"]
    action = RuleAction(category="capacity", direction="increase", step_size="large")
    allowed = domain(action, data, parent, 1)
    assert valid_edit(allowed, [dict(parameter="hidden_size", before=32, after=256)])
    assert not valid_edit(allowed, [dict(parameter="hidden_size", before=32, after=64)])
    data["space"]["hidden_size"] = dict(type="int", choices=[32, 64, 96, 128, 192, 256])
    assert domain(action, data, parent, 1)["hidden_size"]["choices"] == [192, 256]
    rows = [dict(seed=seed, baseline=10, steps=[dict(stage="optimize_po", initial_parameters=parent,
            exp_id="exp-002", parent_exp_id="exp-001", validation=score,
            effective_changes=[dict(parameter="hidden_size", after=256)])])
            for seed, score in [(1, 8), (1, 8), (2, 9)]]
    history = configuration_history([dict(current=rows, history=[])], False)
    assert history["repeatable"][0]["seeds"] == 2
    assert history["repeatable"][0]["mean_gain"] == 1.5


@pytest.mark.parametrize("direction,boundary", [("increase", 48), ("decrease", 16)])
def test_step_bands_are_disjoint(direction, boundary):
    data = context()["rule_state"]
    parent = data["configs"]["best"]
    data["space"]["hidden_size"] = dict(type="int", ge=8, le=56)
    changes = [dict(parameter="hidden_size", before=32, after=boundary)]
    for size in ("medium", "large"):
        action = RuleAction(category="capacity", direction=direction, step_size=size)
        allowed = domain(action, data, parent, 1)
        assert allowed
        assert valid_edit(allowed, changes) == (size == "large")


def test_relative_steps_and_clipping():
    ctx = context()
    data = ctx["rule_state"]
    data["space"]["lr"] = dict(type="float", gt=0, le=1.1)
    parent = data["configs"]["best"]
    for size, direction, good, bad in [("medium", "increase", .6, .9), ("large", "decrease", .03, .1)]:
        allowed = domain(RuleAction(step_size=size, direction=direction), data, parent, 1)
        assert set(allowed) == {"lr"}
        assert valid_edit(allowed, [dict(parameter="lr", before=.2, after=good)])
        assert not valid_edit(allowed, [dict(parameter="lr", before=.2, after=bad)])
    data["space"]["lr"]["le"] = .9
    decision = resolve_at(policy(rule(dict(step_size="large", direction="increase"), fallback=[{}])), ctx)
    assert decision["fallback_index"] == 1
    with pytest.raises(ValidationError):
        RuleAction(step_size="large")


def test_memory_exception_is_exact_cited_first_turn_only():
    from harness.search_space import memory_bundles, cited_bundle
    data = context()["rule_state"]
    data["facts"]["turn"] = 1
    changes = [dict(parameter="lr", before=.2, after=.3), dict(parameter="hidden_size", before=32, after=64)]
    item = dict(source="distilled", evidence_grade="A", direction="positive", experience_id="x",
                retrieval_match={"class": "exact", "confidence_multiplier": .8},
                action=dict(changes=changes))
    bundles = memory_bundles([item], data, "best", 1)
    assert cited_bundle(bundles, ["x"], changes) == "x"
    assert not cited_bundle(bundles, [], changes)
    assert not cited_bundle(bundles, ["x"], changes[:1])
    assert not cited_bundle(bundles, ["x"], [changes[0], dict(changes[1], after=16)])
    for other in [dict(item, direction="negative"), dict(item, evidence_grade="B")]:
        assert not memory_bundles([other], data, "best", 1)
    assert not memory_bundles([item], data, "base", 1)
    data["facts"]["turn"] = 2
    assert not memory_bundles([item], data, "best", 1)


def test_memory_replay_and_unaided_screen_are_separate():
    blocked = policy(rule(dict(parameter_selection="untried_parameters")))
    cohort = [dict(context(), decision_id=f"T{i}.2", seed=i % 3) for i in range(12)]
    assert "low_effect" in replay(PARENT, blocked, cohort, [], True)["issues"]
    assert "low_effect" not in replay(PARENT, blocked, cohort[:3], [], True)["issues"]
    for state in cohort:
        state.update(role="normal", memory_enabled=True)
    report = replay(PARENT, policy(rule(dict(category="capacity"))), cohort, [], True)
    assert report["normal_compatibility"]["newly_blocked_positive"] == 12
    assert report["issues"] == ["memory_conflict"]
    assert "memory_conflict" not in replay(PARENT, policy(rule(dict(category="capacity"))), cohort, [], False)["issues"]


def test_seed_support_counts_independent_consistent_citations():
    from traj_rsi.policy_evidence import seed_support
    cards = [dict(seed=seed, decisions=[dict(id=str(i), outer_parent=gain,
             changes=[dict(parameter="width", before=1, after=2)])])
             for i, (seed, gain) in enumerate([(1, .1), (1, .1), (2, .1), (3, .2), (3, -.2)])]
    parsed = dict(evidence_ids=["0", "1", "2", "3"], counterexample_ids=[])
    assert seed_support(parsed, dict(trajectories=cards))["consistent_seeds"] == 3
    parsed["evidence_ids"].append("4")
    assert seed_support(parsed, dict(trajectories=cards))["consistent_seeds"] == 2


def test_independent_rule_gate_checks_opposition_recovery_and_shadowing():
    from traj_rsi.policy_revision import rule_gate
    states = [dict(context(), seed=i, role="reference") for i in range(6)]
    for c in states[3:]:
        c["edit"]["validation_delta"] = -.1
    routine = rule(dict(max_changes=1))

    def check(candidate, history, reference):
        report = dict(issues=[], examples={})
        rule_gate(report, PARENT, candidate, history, reference, True)
        return report["rule_support"]

    assert check(policy(routine), states[:3], states[:2])["after"]["passed"]
    assert check(policy(routine), states[:2], states[:2])["after"]["passed"]
    assert not check(policy(routine), [], states)["after"]["passed"]
    assert not check(policy(routine), states[:3], [dict(c, retrieval_enabled=True) for c in states])["after"]["passed"]
    assert not check(policy(routine), states[3:], states)["after"]["passed"]
    audit = dict(issues=[], examples={})
    rule_gate(audit, PARENT, policy(routine), states[3:], states, False)
    assert audit["rule_support"]["after"]["passed"]
    assert not check(policy(routine), states[:3] * 3, states[:1])["after"]["passed"]
    assert not check(policy(routine), states, states)["after"]["passed"]
    assert not check(policy(routine), states[:1] * 4, states)["after"]["passed"]
    shadow = rule(dict(max_changes=1), priority=1, name="shadow")
    assert not check(policy(routine, shadow), states[:3], states)["shadow"]["passed"]
    recover = dict(routine, condition={"all": [dict(field="gain_from_parent", operator="<", value=0)]})
    for c in states:
        c["rule_state"]["facts"]["gain_from_parent"] = -.1
    assert check(policy(recover), states[:3], states[:1])["after"]["passed"]


def test_reference_idle_sparse_duplicate_and_repair_inputs():
    from traj_rsi.policy_revision import reference_check
    from traj_rsi.policy_replay import normalize_predictions
    from traj_rsi.policy_evidence import citation_error
    c = [dict(context(), seed=i) for i in range(3)]
    candidate = policy(rule(dict(category="capacity")))
    def check(peers=()):
        report = dict(issues=[], examples={})
        reference_check(report, PARENT, candidate, c, peers)
        return report["issues"]
    assert check() == []
    assert check([NS(changes=candidate, patch_id="first")]) == ["reference_duplicate"]
    for ctx in c[:2]:
        ctx["rule_state"]["facts"]["turn"] = 1
    assert check() == ["reference_sparse"]
    report = dict(issues=[], examples={})
    reference_check(report, PARENT, candidate, c + [c[2]], [])
    assert report["reference"]["insufficient_coverage"]
    c[2]["rule_state"]["facts"]["turn"] = 1
    assert check() == ["reference_idle"]
    data = parsed(candidate)
    data["counterexample_ids"] = ["T1.1"]
    assert not citation_error(data, {"T1.1"})
    row = data["execution_expectations"][0]
    row["expected"] = "Change: isolate one move"
    normalize_predictions(data)
    assert row["expected"] == "change" and "isolate" in row["description"]
    assert citation_error(data, {"T2.1"})


def test_untested_ids_cannot_leak_into_feedback():
    from traj_rsi.policy_replay import normalize_predictions
    p = parsed(policy(rule({})))
    p["execution_expectations"] = [dict(evidence_id="T1.1", expected="untested", application_id=["T9.1"])]
    normalize_predictions(p)
    assert "application_id" not in expectations(p, {"T1.1"}, {})[0]


def test_reference_repair_requires_real_rule_fork():
    from traj_rsi.policy_revision import reference_check, improves
    states = [dict(context(), seed=i) for i in range(3)]
    for ctx in states[:2]:
        ctx["rule_state"]["facts"]["turn"] = 1
    draft = policy(dict(rule({}), condition={"all":[dict(field="turn", operator="==", value=4)]}))
    def check(candidate):
        report = dict(issues=[], examples={})
        reference_check(report, PARENT, candidate, states, [])
        return report
    text_only = draft.model_copy(update=dict(system_guidance="Explore carefully."))
    assert not improves(check(draft), check(text_only), states, PARENT, draft, text_only)
    one = policy(rule(dict(max_changes=1)))
    assert improves(check(draft), check(one), states, PARENT, draft, one)


def test_mixed_prose_does_not_hide_idle_rule_and_reports_turns():
    from traj_rsi.policy_revision import reference_check
    states = [dict(context(), seed=i) for i in range(3)]
    for slot in (1, 2):
        states[slot]["rule_state"]["facts"]["turn"] = 3
    def check(trigger):
        rule_data = dict(rule(dict(max_changes=1)), condition={"all":[dict(field="turn", operator="==", value=trigger)]})
        candidate = policy(rule_data).model_copy(update=dict(system_guidance="Try another axis."))
        report = dict(issues=[], examples={})
        reference_check(report, PARENT, candidate, states, [])
        return report
    report = check(4)
    assert report["issues"] == ["mixed_rule_idle"]
    assert report["reference"]["guidance_changed"] and report["reference"]["rule_forks"] == 0
    assert report["reference"]["changed"] == 3
    active = check(2)["reference"]
    assert active["rule_turns"] == [2] and active["rule_seeds"] == [0]


def test_verified_partial_repair_protects_previous_successes():
    from traj_rsi.policy_revision import improves
    original = dict(issues=["target:0", "target:1"], expectations=["INTENT_MISMATCH", "INTENT_MISMATCH", "OK"],
                    verified_edits=["T2.2"], primary_witnesses={"first":["T2.1"]})
    updated = dict(original, issues=["target:1"], expectations=["OK", "INTENT_MISMATCH", "OK"])
    def valid(**edits):
        return improves(original, dict(updated, **edits), [], PARENT, PARENT, PARENT)
    assert valid()
    assert not valid(expectations=["INTENT_MISMATCH"] * 3)
    assert not valid(issues=["target:1", "target:3"])
    assert not valid(expectations=["OK","INTENT_MISMATCH","INTENT_MISMATCH"])
    assert not valid(verified_edits=["T2.3"])
    assert not valid(primary_witnesses={})


def test_shared_edit_attribution_keeps_citations_and_prefers_actual_parent():
    from harness.experience import credit_matches, edit_key
    edits = [dict(parameter="lr", before=.1, after=.2), dict(parameter="width", before=4, after=8)]
    assert edit_key(NS(action=dict(changes=edits))) == edit_key(NS(action=dict(changes=edits[::-1])))
    links = [dict(experience_id=str(i), expected_parent=p, agent_cited=True, action_matches=True)
             for i,p in enumerate(("other", "actual", "actual"))]
    credit_matches(links, "actual")
    assert [x["parent_match"] for x in links] == [False, True, True]
    assert [x["credited"] for x in links] == [False, True, False]
    assert all(x["agent_cited"] for x in links)
    credit_matches(links, "unseen")
    assert not any(x["credited"] for x in links)
    assert sum(x["transfer_only"] for x in links) == 1


def test_feedback_citations_cannot_be_used_as_hidden_application_targets():
    from traj_rsi.policy_evidence import learner_messages
    evidence = dict(trajectories=[dict(id=1, round=1, active=True, role="reference", decisions=[dict(id="T1.1")])],
        contrasts=[], recorded_ids=["T1.1", "T2.1"],
        hypothesis_feedback=[dict(competition=[dict(events=[dict(id="T2.1"),dict(id="T99.1")])])])
    audit = {}
    _, ids = learner_messages(evidence, PARENT, [], {}, "repair", TokenBudget(), [], audit)
    assert ids == {"T1.1", "T2.1"} and audit["decision_ids"] == ["T1.1"]
    data = parsed(policy(rule({})))
    data["execution_expectations"][0]["application_id"] = "T2.1"
    with pytest.raises(ValueError, match="replayable"):
        expectations(data, ids, {}, set(audit["decision_ids"]))


def test_memory_suspension_and_recovery_from_new_unaided_seeds(tmp_path):
    import sqlite3
    from traj_rsi.trajectory_memory import TrajectoryMemory
    memory = object.__new__(TrajectoryMemory)
    memory.path, memory.scope = tmp_path / "memory.db", "study"
    item = NS(experience_id="m", supporting_evidence=[NS(validation_gain=.1, run_id="old", seed=9,
              partition_sha256="p")], counterexamples=[], usage={})
    def check():
        return memory.experience_usage(update_reliability=True, catalog=[item])["m"]
    with sqlite3.connect(memory.path) as db:
        db.execute("CREATE TABLE trajectories(scope,run,steps,partition,seed,role,paired_gain)")
        for seed in (1, 1, 2, 3):
            links = [dict(experience_id="m", agent_cited=True, action_matches=True,
                          experience_type="positive", feedback="adopted_regressed")]
            steps = [dict(stage="optimize_po", turn=1, gain=-.1, experience_feedback=links)]
            db.execute("INSERT INTO trajectories VALUES (?,?,?,?,?,?,?)",
                       ("study", str(seed), json.dumps(steps), "p", seed, "normal", .1))
        db.commit()
        assert check()["positive_suspended"] and check()["measured_seeds"] == 3
        for seed in (4, 5):
            db.execute("INSERT INTO trajectories VALUES (?,?,?,?,?,?,?)",
                       ("study", str(seed), "[]", "p", seed, "reference", None))
            item.supporting_evidence.append(NS(run_id=str(seed), validation_gain=.2, seed=seed, partition_sha256="p"))
        db.commit()
        assert not check()["positive_suspended"]
    db.close()


@pytest.mark.parametrize("direction,expected", [
    ("decrease", [[24, 28], [16], [8]]),
    ("increase", [[36, 40], [64], [128]]),
])
def test_batch_size_relative_steps(direction, expected):
    data = dict(space={"batch_size": dict(type="int", ge=8, le=512)}, categories={"batch_size": "training"},
                touched=[], successful=[], last={}, facts={}, configs={"base": {"batch_size": 32}})
    parent = data["configs"]["base"]
    for size, values in zip(("adjacent", "medium", "large"), expected):
        allowed = domain(RuleAction(step_size=size, direction=direction), data, parent, 1)
        assert allowed["batch_size"]["choices"] == values
    data["configs"]["tried"] = {"batch_size": expected[1][0]}
    assert not domain(RuleAction(step_size="medium", direction=direction), data, parent, 1)
    assert not domain(RuleAction(step_size="large", direction="decrease"), data, {"batch_size": 16}, 1)
