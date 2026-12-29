"""Offline V29.2 checks without training or external inference."""
import json
from types import SimpleNamespace

import pytest

from harness.schemas import MetaPolicy
from traj_rsi import strategy_learning as learning
from traj_rsi.co_evolution import FailureIndex, signature
from traj_rsi.strategy_evidence import contrasts, interactions


def test_rejected_archive_checks_rules_replay_and_conditional_retest():
    states = [dict(turn=1, remaining=4, stagnation=0, verified=0, options=[])]
    base = MetaPolicy()
    lesson = dict(lesson_id="old", outcome="Rejected", rules=base.model_dump())
    archive = [lesson] + [dict(lesson, lesson_id=str(i), outcome="runner_up") for i in range(12)]
    history = FailureIndex(archive, states, 1)
    proposal = SimpleNamespace(policy_rules=base, retest_id=None)
    with pytest.raises(ValueError, match="same rules"):
        history.check(proposal, signature(base, states))
    proposal.policy_rules = MetaPolicy(stall_after=3)
    with pytest.raises(ValueError, match="same replay"):
        history.check(proposal, signature(proposal.policy_rules, states))
    proposal.policy_rules = MetaPolicy(parent="baseline")
    assert history.check(proposal, signature(proposal.policy_rules, states))[0]["changed_fields"] == ["parent"]
    proposal.policy_rules = base
    proposal.retest_id = "old"
    proposal.retest_reason = "fresh target"
    proposal.expected_behavior_change = "opening will explore"
    with pytest.raises(ValueError, match="same rules"):
        history.check(proposal, signature(base, states))
    for extra in (dict(probe_modes=["exploit"]), dict(mixed_seeds=True)):
        history = FailureIndex([dict(lesson, **extra)], states, 1)
        assert history.check(proposal, signature(base, states))[0]["retest"]
        proposal.retest_reason = ""
        with pytest.raises(ValueError):
            history.check(proposal, signature(base, states))
        proposal.retest_reason = "new evidence"


def test_matched_attribution_and_factorial_interaction():
    def arm(slot, gain, **rules):
        pairs = {f"S{slot}.competition.{s}": dict(seed=s, gain=gain + s) for s in (1, 2, 3)}
        return dict(slot=slot, rules=MetaPolicy(**rules).model_dump(), competition=dict(pairs=pairs),
                    recheck=dict(mean_gain=999), outcome="runner_up")
    a = arm(1, 2, finish="explore")
    b = arm(2, -1, parent="baseline")
    c = arm(3, 7, finish="explore", parent="baseline")
    parent = MetaPolicy().model_dump()
    matches = contrasts(parent, [a, b, c])
    assert matches["C3-C1"]["fields"] == ["parent"]
    assert matches["C3-C1"]["gains"] == [5, 5, 5]
    assert matches["C3-C0"]["scope"] == "combination"
    assert interactions(matches)["joint"]["gains"] == [5, 4, 3]
    c["rules"]["finish"] = "adaptive"
    assert not interactions(contrasts(parent, [a, b, c]))
    c["competition"]["pairs"].pop("S3.competition.2")
    assert "C3-C1" not in contrasts(parent, [a, b, c])
    c["outcome"] = "incomplete"
    assert len(contrasts(parent, [a, b, c])) == 3


def test_mislabeled_component_and_wrong_slot_contrast_rejected(monkeypatch):
    def reply(messages, **kwargs):
        return json.dumps(dict(lessons=[
            dict(slot=i, evidence_ids=[str(i)], hypothesis_status="inconclusive", observation="x",
                 analysis=[dict(contrast_id="C3-C0" if kwargs["context"]["attempt"] == 1 else "C2-C0",
                                scope="component", interpretation="x")],
                 alternative_explanation="noise", memory_interaction="same", expected_behavior_change="x",
                 inherit=[], revise=["finish"], next_hypothesis="x") for i in (3, 1, 2)]))
    monkeypatch.setattr(learning.proposer, "call_proposer_llm", reply)
    data = dict(contrasts={"C3-C0": dict(scope="combination", slots=[0, 3]),
                           "C2-C0": dict(scope="component", slots=[0, 2])})
    result = learning._advice("strategy_reflector", "", learning.Reflection, data,
                              {i: {str(i)} for i in range(1, 4)}, "offline", None, {}, None, 1)
    assert result["status"] == "unavailable"
    assert all("scope" in err for err in result["errors"])
