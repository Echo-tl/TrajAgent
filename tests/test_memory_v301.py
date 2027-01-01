"""V30.1 evidence/LLM/selector boundaries, independent of network access."""
import json
from types import SimpleNamespace

import pytest
from harness.experience import ExperienceMemory
from harness.llm_provider import ToolCall
from harness.token_budget import TokenBudget
from traj_rsi.memory_proposer import diagnose, propose
from traj_rsi.memory_selector import prescreen, verify, decide
from traj_rsi.memory_workflow import update
from traj_rsi.distill import distill
from traj_rsi.writeback import gate, read_gated
from test_memory_v30 import observations, proposal


def legal(config):
    return config["width"] <= 128


class Scripted:
    limits = TokenBudget()

    def __init__(self, invalid=False):
        self.invalid, self.calls = invalid, []

    def complete(self, messages, tools, turn, timeout):
        self.calls.append(json.loads(messages[-1]["content"]))
        if self.invalid:
            return ToolCall("try_parameters", {"overrides":{"width":128}})
        card = self.calls[-1]["cards"][0]
        return ToolCall(tools[0]["name"], {"proposals": [proposal(card)]})


class Trial:
    legal = staticmethod(legal)
    def __call__(self, config, seed):
        return config["width"] * .001


def test_pending_recovery_and_repeated_distillation(tmp_path):
    rows = observations()[:1]
    archive = SimpleNamespace(experience_rows=lambda:rows, experience_usage=lambda **kw:{},
        suite=SimpleNamespace(llm_model="test", higher_is_better=True), task=rows[0]["scope"])
    reserved = {10, 100, 101, 102}
    provider = Scripted()
    def step(index, old):
        return update(archive, old, tmp_path / str(index), index, Trial(), reserved, provider, {10})
    initial, n, _ = step(0, {})
    assert not n and not provider.calls
    assert json.loads((tmp_path / "0/pending.json").read_text())["entries"][0]["evidence_grade"] == "C"
    with pytest.raises(ValueError):
        ExperienceMemory().import_distilled(tmp_path / "0/pending.json")
    assert not read_gated(tmp_path / "0/evolved.json")
    promoted, n, _ = step(1, initial)
    assert n == 6 and len(provider.calls) == 1
    assert provider.calls[0]["cards"][0]["grade"] == "C"
    assert read_gated(tmp_path / "1/evolved.json")[0].evidence_grade == "B"
    assert not read_gated(tmp_path / "1/distilled.json")
    stable, n, _ = step(2, promoted)
    assert n == 0 and read_gated(tmp_path / "2/evolved.json")[0].evidence_grade == "B"
    rows[0]["trial_config"] = {"width":32, "lr":.003}
    cross, n, _ = step(3, stable)
    assert n == 6 and provider.calls[-1]["cards"][0]["previous"]["probe_wins"] == 3
    item, = read_gated(tmp_path / "3/evolved.json")
    assert item.evidence_grade == "A" and len(item.usage["validated_parents"]) == 2
    assert not read_gated(tmp_path / "3/distilled.json")
    assert cross[item.experience_id]["trial_seeds"] == [3000,3001,3002,3006,3007,3008]
    rows.append(dict(observations()[1], gain=-.05, outcome="regressed"))
    step(4, cross)
    repaired, = read_gated(tmp_path / "4/evolved.json")
    assert repaired.evidence_grade == "B" and repaired.usage["verified_direction"] == "positive"
    assert len(repaired.usage["validated_parents"]) == 1


def test_prescreen_accepts_long_explanations():
    rows = observations()[:1]
    items = distill(rows)
    gate(items, llm_model="test")
    cards = diagnose(items, rows, {}, legal)
    request = dict(proposal(cards[0]), reason="r" * 878, expected_effect="e" * 501)
    plans, audit = prescreen([dict(request, reason=" "), dict(request, expected_effect=None),
                              request], cards, items, legal)
    assert [a["reason"] for a in audit[:2]] == ["invalid_schema", "invalid_schema"]
    assert len(plans) == 1
    assert len(plans[0]["request"]["reason"]) == 878


def test_malformed_abstention_and_paired_guard(tmp_path):
    rows = observations()[:1]
    items = distill(rows)
    gate(items, llm_model="test")
    cards = diagnose(items, rows, {}, legal)
    model = Scripted(invalid=True)
    requests, log = propose(model, cards, tmp_path, 1, {})
    assert not requests and len(model.calls) == 2 and log["status"] == "provider_or_schema_error"
    request = proposal(cards[0])
    plans, audit = prescreen([dict(request, evidence=["invented"]), dict(request, target="new"),
        dict(request, operation="extend_scope"), dict(request, overrides={"width":128}),
        dict(request, id="other"), request, request], cards, items, legal)
    assert len(plans) == 1 and sum(a["status"] == "rejected" for a in audit) == 6
    # Two wins and a tie are not sufficient to certify a singleton.
    pairs, _ = verify(plans, [3000,3001,3002],
        lambda c,s: 0 if s==3000 else c["width"]*.001, True, {10})
    assert not decide(items, {}, plans, pairs, 0, 1)[0]


def test_slot_balance_and_noisy_result():
    rows = observations()
    items = []
    for width in (64,96,128):
        e, = distill([dict(r, effective_changes=[dict(parameter="width", before=32, after=width)]) for r in rows])
        items.append(e)
    gate(items, llm_model="test")
    items[-1].usage["conflicting_seeds"] = 1
    cards = diagnose(items, rows, {}, legal)
    requests = [proposal(c) for c in sorted(cards, key=lambda c:c["conflict"])]
    plans, _ = prescreen(requests, cards, items, legal)
    assert [p["lane"] for p in plans] == ["repair", "replicate", "replicate"]
    pairs, calls = verify(plans, [3000,3001,3002], Trial(), True, set())
    assert calls == 12
    live, _, _ = decide(items, {}, plans, pairs, 1., 1)
    assert all(e.evidence_grade == "B" for e in live)


def test_dynamic_budget_diversity_and_backfill(tmp_path):
    rows = observations()
    rows[0]["trial_config"] = {"width":32, "lr":.004}
    items = []
    for width in range(64, 80):
        trials = rows if width >= 78 else rows[:1]
        e, = distill([dict(r, effective_changes=[dict(parameter="width", before=32, after=width)])
                      for r in trials])
        items.append(e)
    gate(items, llm_model="test")
    items[-1].usage["conflicting_seeds"] = 1
    cards = diagnose(items, rows, {}, legal)
    _, log = propose(Scripted(), cards, tmp_path, 1, {})
    shown = log["cards"]
    assert len(shown) == 16 and log["omitted"] == 0
    small = Scripted()
    small.limits = TokenBudget(proposer_input_target=log["estimated_input"] // 2)
    _, limited = propose(small, cards, tmp_path, 2, {})
    assert 0 < limited["shown"] < 16
    assert limited["estimated_input"] <= limited["input_budget"]
    requests = [proposal(c) for c in sorted(shown, key=lambda c:c["grade"] != "C")]
    for n in range(5):
        plans, _ = prescreen(requests[:n], shown, items, legal)
        assert len(plans) == min(n, 3)
    plans, audit = prescreen(requests[:4] + requests[-2:], shown, items, legal)
    assert {p["lane"] for p in plans} == {"repair", "promote_local", "extend_scope"}
    assert sum(r["status"] == "deferred" for r in audit) == 3


@pytest.mark.parametrize("mode", ["text", "native"])
def test_proposer_provider_contract(monkeypatch, tmp_path, mode):
    from harness import llm_provider
    rows = observations()[:1]
    items = distill(rows)
    gate(items, llm_model="test")
    cards = diagnose(items, rows, {}, legal)
    args = {"proposals":[proposal(cards[0])]}
    def send(request, *a, **kw):
        assert request["max_tokens"] == 1200 and request["model"] == "fixture"
        if mode == "native":
            name = request["tools"][0]["function"]["name"]
            func = SimpleNamespace(name=name, arguments=json.dumps(args))
            message = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(function=func)])
        else:
            assert "submit_memory_edits" in request["messages"][0]["content"]
            message = SimpleNamespace(content=json.dumps(dict(tool="submit_memory_edits", arguments=args)),
                                      tool_calls=[])
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None), 0., None
    monkeypatch.setattr(llm_provider, "create_with_fallback", send)
    provider = llm_provider.OpenAICompatibleProvider("fixture", mode, "http://localhost:9999/v1",
        {"token_budget":{"inner_max_tokens":512, "proposer_max_tokens":1200}})
    requests, audit = propose(provider, cards, tmp_path, 1, {})
    assert requests == args["proposals"] and audit["status"] == "proposed"


@pytest.mark.parametrize("tool,limit", [("try_parameters",4096), ("submit_memory_edits",8192)])
def test_v302_reasoning_controls(tool, limit, monkeypatch):
    from harness import llm_provider as module
    def send(request, *args, **kwargs):
        assert kwargs["thinking"] and request["max_tokens"] == limit
        sent = module.inference_request(request,"https://api.deepseek.com/v1",thinking=True)
        assert sent["extra_body"] == {"thinking":{"type":"enabled"}} and "temperature" not in sent
        other = module.inference_request(request,"http://local/v1",thinking=True)
        assert other["extra_body"] == {"chat_template_kwargs":{"enable_thinking":True}}
        return SimpleNamespace(choices=[],usage=None), 0., None
    monkeypatch.setattr(module,"create_with_fallback",send)
    provider = module.OpenAICompatibleProvider("test","native","http://local",{
        "_rsi_thinking":True,"token_budget":{"inner_max_tokens":4096,"proposer_max_tokens":8192}})
    provider.complete([{"role":"system","content":"test"}],[{"name":tool}],1,10)


def test_new_search_evidence_not_attributed_to_failed_proposal():
    first = distill(observations()[:1])
    gate(first, llm_model="test")
    _, previous, _ = decide(first, {}, [], {}, 0., 0)
    rows = observations()
    entries = distill(rows)
    gate(entries, llm_model="test")
    cards = diagnose(entries, rows, previous, legal)
    assert cards[0]["grade"] == "B" and "promote_local" not in cards[0]["options"]
    plans, _ = prescreen([proposal(cards[0])], cards, entries, legal)
    results, _ = verify(plans, [3000,3001,3002], lambda c,s:0., True, set())
    live, _, audit = decide(entries, previous, plans, results, 0., 1)
    assert audit[0]["verdict"] == "deferred" and not live
    assert audit[0]["reason"] == "insufficient_evidence"
    assert entries[0].usage["local_review"]["mean_gain"] == 0

def test_negative_warning_and_state_pooling():
    rows = [dict(r, gain=-.02, outcome="regressed", parent_training={"training_steps": n})
            for n, r in enumerate(observations())]
    assert len(distill(rows, pool_states=True)) == 1
    items = distill(rows[:1], pool_states=True)
    gate(items, llm_model="test")
    cards = diagnose(items, rows, {}, legal)
    assert cards[0]["warning_only"]
    plans, _ = prescreen([proposal(cards[0])], cards, items, legal)
    results, _ = verify(plans,[3000,3001,3002],lambda c,s: -c["width"],True,set())
    live, history, audit = decide(items, {}, plans, results, 0, 1)
    assert audit[0]["reason"] == "warning_confirmed"
    assert live[0].prompt_item()["direction"] == "negative"
    assert decide(items, history, [], {}, 0, 2)[0][0].evidence_grade == "B"


def test_fixed_alpha_and_priority():
    from traj_rsi.memory_selector import round_tests
    pairs = [dict(seed=i, gain=g) for i,g in enumerate((.01,.02,.03))]
    with pytest.raises(ValueError):
        round_tests(dict.fromkeys("abcd",pairs))
    with pytest.raises(ValueError):
        round_tests({"a":pairs, "b":[dict(seed=i+3,gain=0) for i in range(3)]})
    assert round_tests({"a":pairs})["a"]["threshold"] == pytest.approx(.0248413771)
    assert round_tests(dict.fromkeys("abc",pairs))["a"]["threshold"] == pytest.approx(.014127257)
    assert round_tests({"a":pairs, "b":[dict(seed=i,gain=0) for i in range(3)]})["a"]["isolated"]
    rows = observations()
    items = distill(rows)
    gate(items, llm_model="test")
    assert not diagnose(items, rows, {}, legal, prioritize=True, noise=.001)
