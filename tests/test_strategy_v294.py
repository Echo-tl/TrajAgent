"""V29.4 uses the estimated cost of complete, visible examples, never grade quotas."""
import json
import pytest

from harness.token_budget import estimate
from traj_rsi.frozen_evidence import memory_view, prepare_messages, token_cost, validate_memory
from traj_rsi.strategy_learning import critique


def test_diagnosis_disables_thinking_only_after_length_limit(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from harness.llm_provider import inference_request
    from traj_rsi import co_evolution, proposer

    modes = []

    def send(request, endpoint, timeout, *, waits, thinking):
        sent = inference_request(request, endpoint, thinking=thinking)
        modes.append(sent["extra_body"]["thinking"]["type"])
        # A validation failure after the truncation must clear the retry flag.
        choice = NS(finish_reason="length" if len(modes) == 1 else "stop", message=NS(content="{}"))
        return NS(choices=[choice]), 0, None

    monkeypatch.setitem(sys.modules, "openai", NS(OpenAIError=RuntimeError))
    monkeypatch.setattr(proposer, "create_with_fallback", send)
    data = dict(search_trajectories=[], failure_diagnosis={})
    co_evolution.diagnose(data, "offline", "https://api.deepseek.com", {}, None, 1)
    assert modes == ["enabled", "disabled", "enabled"]


def catalog(n=25):
    items = [dict(experience_id=f"E{i:02}", evidence_grade="A", strata=["reliable"],
                  direction="positive", action={"x": i}, supporting_seeds=3, mean_support_gain=.1)
             for i in range(n)]
    return dict(summary=dict(admitted=n), sha256="frozen", examples=items)


def test_whole_catalog_when_it_fits_and_skewed_grades():
    p = catalog()
    cap = token_cost(p["examples"])
    for role in ("diagnosis", "mutation", "evidence", "innovation", "critic"):
        assert memory_view(p, role, budget=cap)["examples"] == p["examples"]
        reduced = memory_view(p, role, budget=cap - 1)["examples"]
        assert 6 < len(reduced) < 25
        assert token_cost(reduced) <= cap - 1
    p["examples"][-1].update(evidence_grade="B", strata=["uncertain"])
    view = memory_view(p, "mutation", budget=cap // 2)
    assert len(view["examples"]) > 7
    assert any(e["evidence_grade"] == "B" for e in view["examples"])
    assert view["summary"]["admitted"] == 25


def test_large_example_does_not_block_shorter_items_or_leak_into_citations():
    p = catalog()
    p["examples"][0]["rule"] = "长期经验" * 1000
    view = memory_view(p, "mutation", budget=350)
    assert view["examples"] and token_cost(view["examples"]) <= 350
    with pytest.raises(ValueError):
        validate_memory(["E00"], view)
    assert memory_view(p, "mutation", budget=1)["examples"] == []
    assert len(p["examples"]) == 25


def test_stage_priorities_and_diagnosis_under_pressure():
    p = catalog()
    p["examples"][-1]["strata"] = ["conflict"]
    p["examples"][-2]["strata"] = ["low_return"]
    budget = token_cost([p["examples"][0]]) + 8
    for stage, diagnosis, expected in (("mutation", {}, "E00"), ("innovation", {}, "E24"),
                                       ("innovation", {"primary_problem": "搜索停滞"}, "E23")):
        chosen = memory_view(p, stage, budget=budget, diagnosis=diagnosis)["examples"]
        assert [e["experience_id"] for e in chosen] == [expected]


def test_retry_feedback_and_output_reserve_shrink_visible_context():
    p = catalog(80)
    body = dict(memory_profile=p, operator="evidence", strategy_memory=[dict(proposed_memory_ids=["E79"])])
    limits = dict(token_budget=dict(context_window=2400, proposer_input_target=1800))
    ctx = dict(kind="outer_proposer")
    messages, visible = prepare_messages("system", body, limits, ctx)
    assert estimate(messages) <= 1800
    assert visible["examples"][0]["experience_id"] == "E79"
    body["repair_feedback"] = "重新检查" * 85
    messages, retry = prepare_messages("system", body, limits, ctx)
    assert 0 < len(retry["examples"]) < len(visible["examples"])
    assert estimate(messages) == ctx["memory_selection"]["estimated_input"] <= 1800
    assert json.loads(messages[-1]["content"])["memory_profile"] == retry
    assert len(p["examples"]) == 80


def test_review_and_revision_pin_citations_and_fail_closed_when_too_large():
    p = dict(catalog(), token_budget=400)
    drafts = [dict(proposal=dict(memory_ids=["E24"]))]
    body = dict(memory_profile=p, candidates=drafts, search_trajectories=[])
    _, review = prepare_messages("system", body, {}, dict(kind="strategy_critic"))
    validate_memory(["E24"], review)
    revision = dict(memory_profile=p, draft=drafts[0]["proposal"], critic=dict(memory_ids=["E23"]))
    _, visible = prepare_messages("system", revision, {}, dict(kind="policy_revision"))
    validate_memory(["E23", "E24"], visible)
    p["token_budget"] = 1
    outcome = critique(dict(memory_profile=p, search_trajectories=[]), drafts, "offline", None, {}, None, 1)
    assert outcome["status"] == "unavailable"
    assert "budget" in outcome["errors"][0]


def test_memory_citation_is_required_in_llm_schemas():
    from traj_rsi.co_evolution import Proposal
    from traj_rsi.strategy_learning import Critique

    # validate_memory rejects a missing citation, so the schema must not present it as optional.
    assert "memory_ids" in Proposal.model_json_schema()["required"]
    assert "memory_ids" in Critique.model_json_schema()["$defs"]["Review"]["required"]


def test_overlong_explanations_are_cut_instead_of_rejected():
    from traj_rsi.strategy_learning import Lesson, Review

    review = Review(memory_ids=[], slot=1, assessment="keep", evidence_ids=["T1"], issue="x" * 900, suggestion="")
    assert len(review.issue) == 600 and review.issue.endswith("...")
    assert Lesson.model_json_schema()["properties"]["observation"]["maxLength"] == 600
    with pytest.raises(ValueError):
        Review(memory_ids=[], slot=1, assessment="keep", evidence_ids=["T1"], issue="", suggestion="")


def _route_state(turn, **extra):
    options = [dict(id="E1", grade="A", match_class="similar", utility=.2, uncertainty=.1, conflict=False),
               dict(id="E2", grade="B", match_class="similar", utility=.1, uncertainty=.3, conflict=False)]
    return dict(dict(turn=turn, remaining=5 - turn, verified=0, stagnation=0, options=options), **extra)


def test_distinct_edits_change_replayed_behavior():
    from harness.schemas import MetaPolicy
    from traj_rsi.co_evolution import distinct_edits, signature

    states = [_route_state(turn) for turn in range(1, 5)]
    base = MetaPolicy()
    blocked = signature(MetaPolicy(parent="baseline"), states)
    edits = distinct_edits(base, states, {signature(base, states), blocked})
    results = [signature(base.model_copy(update=edit), states) for edit in edits]
    assert edits and len(set(results)) == len(results)
    assert not {signature(base, states), blocked} & set(results)
    assert set().union(*distinct_edits(base, states, set(), {"finish"})) == {"finish"}


@pytest.mark.parametrize("recovers", [True, False])
def test_failed_slot_gets_a_second_idea_and_keeps_valid_drafts(monkeypatch, recovers):
    from types import SimpleNamespace as NS
    from harness.schemas import MetaPolicy, OptimizerPolicy
    from traj_rsi import co_evolution, proposer, strategy_learning

    # The reflection was lost, so this lesson has nothing to inherit.
    lesson = dict(lesson_id="s.1.2", outcome="runner_up", rules=MetaPolicy().model_dump(mode="json"), inherit=[], revise=[])
    payload = dict(current_policy={}, routing_probes=0, evolution_history=[], strategy_memory=[lesson],
                   strategy_diagnosis=dict(diagnosis=[dict(evidence_ids=["T1"])]), search_trajectories=[dict(id="T1")],
                   memory_profile=dict(summary={}, sha256="x"))
    monkeypatch.setattr(co_evolution, "stage_view", lambda data, stage: {
        k: data[k] for k in ("strategy_memory", "search_trajectories")})
    monkeypatch.setattr(strategy_learning, "critique", lambda *args: dict(reviews=[]))
    rules = {1: MetaPolicy(parent="baseline"), 3: MetaPolicy(finish="explore")}
    calls = []

    def reply(messages, *, context, **kwargs):
        body = json.loads(messages[1]["content"])
        slot, attempt = context["slot"], context["attempt"]
        if slot == 0:
            return json.dumps(dict(hypotheses=["a", "b", "c"]))
        calls.append((slot, attempt))
        assert body["output_schema"]["properties"]["lesson_id"] == {"type": "null"}
        settings, lesson_id = rules.get(slot, MetaPolicy()), None
        if slot == 2:
            lesson_id = "s.1.2" if attempt == 1 else None
            if attempt == 2:
                assert "null" in body["repair_feedback"]
            if attempt >= 4:
                assert body["failed_hypothesis"] == "b" and len(body["other_candidates"]) == 2
                if recovers:
                    settings = MetaPolicy(**body["distinct_edits"][0])
        return json.dumps(dict(hypothesis="new idea", target_problem="p", evidence_ids=["T1"], counterexample_ids=[],
                               policy_rules=settings.model_dump(), expected_effect="e", memory_interaction="m",
                               risk="r", memory_ids=[], lesson_id=lesson_id))

    monkeypatch.setattr(proposer, "call_proposer_llm", reply)
    parent = OptimizerPolicy(policy_version="base", meta_policy=MetaPolicy())
    suite = NS(model_dump=lambda mode: {})
    audit = dict(candidates=[])
    states = [_route_state(turn) for turn in range(1, 5)]
    result = co_evolution.propose(payload, states, parent, suite, None, "m", None, {}, None, 2, audit, [lesson])
    assert [c["slot"] for c in audit["candidates"]] == [1, 2, 3]
    assert calls[:5] == [(1, 1), (2, 1), (2, 2), (2, 3), (3, 1)]
    if recovers:
        assert calls[5:] == [(2, 4)]
        assert [p.changes.meta_policy.parent for p in result][0] == "baseline" and len(result) == 3
        assert audit["candidates"][1]["hypothesis"] == "new idea" and audit["candidates"][1]["second_idea"]
    else:
        assert calls[5:] == [(2, 4), (2, 5), (2, 6)] and result == []
