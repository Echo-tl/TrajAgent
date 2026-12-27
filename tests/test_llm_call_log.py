"""Every real model call keeps its full input and raw reply in llm_calls.jsonl."""
import json
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eval_harness.mock_env import MockBackend
from eval_harness.runner import DEFAULT_SUITE
from eval_harness.suite import Suite
from harness.llm_provider import OpenAICompatibleProvider, ToolCall
from harness.orchestrator import BACKENDS, HarnessOrchestrator
from harness.profile import load_profile
from harness.schemas import RunConfig, TaskSpec


def fake_openai(content, tool_calls=(), reasoning_field="reasoning_content"):
    """An openai stand-in whose client returns one fixed reply."""
    message = SimpleNamespace(content=content, tool_calls=list(tool_calls), **{reasoning_field: "thinking"})
    reply = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
                            model="fixture-model", system_fingerprint="fp")
    sent = []

    class Client:
        def __init__(self, **_):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **request: sent.append(request) or reply))

    module = types.ModuleType("openai")
    module.OpenAI, module.OpenAIError = Client, type("OpenAIError", (Exception,), {})
    return module, sent


def test_provider_attaches_request_and_raw_reply():
    module, sent = fake_openai('{"name": "try_parameters", "arguments": {"overrides": {"lr": 0.1}}}')
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", {"OPENAI_API_KEY": "secret-key"}):
        provider = OpenAICompatibleProvider("fixture-model", tool_mode="text", base_url="http://local")
        tools = [{"name": "try_parameters", "description": "Train.", "parameters": {"type": "object"}}]
        call = provider.complete([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], tools, 1, 30)
    assert call.name == "try_parameters" and sent
    exchange = call.exchange
    assert exchange["request"]["messages"][1]["content"] == "U"
    assert exchange["request"]["temperature"] == 0 and "timeout" not in exchange["request"]
    assert exchange["response"]["content"].startswith('{"name"')
    assert exchange["response"]["reasoning_content"] == "thinking"
    assert exchange["response"]["usage"] == {"prompt_tokens": 11, "completion_tokens": 7}
    assert "secret-key" not in json.dumps(exchange)


class LoggedDecisions:
    def complete(self, messages, tools, turn, timeout):
        exchange = {"request": {"messages": messages, "tools": tools}, "response": {"content": f"turn {turn}"}}
        return ToolCall("try_parameters", {"overrides": {"learning_rate": 0.001 * turn}}, exchange=exchange)


def test_inner_decisions_are_written_next_to_the_trace():
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf-8"))
    profile, model = load_profile(suite.task, suite.dataset, suite.model)
    task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                    mode="po", metric_name=suite.metric_name, higher_is_better=True)
    with tempfile.TemporaryDirectory() as folder, patch.dict(
            BACKENDS, fixture=lambda state, *_: MockBackend(state, None, model)):
        root = Path(folder)
        config = RunConfig(python=Path(sys.executable), formatted_input=root / "mock.csv", runs_dir=root,
                           stage_turns=2, fixed_partition=suite.cases[0].partition)
        runs = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, LoggedDecisions()).run()
        rows = [json.loads(line) for line in (runs / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["turn"] for row in rows] == [1, 1, 2]
    assert all(row["kind"] == "inner_decision" and row["stage"] == "optimize_po" for row in rows)
    assert rows[-1]["response"]["content"] == "turn 2"
    assert rows[0]["request"]["messages"] and rows[0]["decision_snapshot_id"].endswith("optimize_po:1/before")


def test_proposer_call_is_logged_with_round_and_slot():
    from traj_rsi.proposer import call_proposer_llm
    module, _ = fake_openai('{"rationale": "r", "expected_effect": "e", "changes": {"experience_top_k": 3}}')
    with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"openai": module}):
        log = Path(folder) / "llm_calls.jsonl"
        text = call_proposer_llm([{"role": "user", "content": "P"}], model="fixture-model", base_url="http://local",
                                 log=log, context={"round": 1, "slot": 3, "attempt": 1})
        row = json.loads(log.read_text(encoding="utf-8"))
    assert text.startswith('{"rationale"')
    assert (row["kind"], row["round"], row["slot"], row["attempt"]) == ("outer_proposer", 1, 3, 1)
    assert row["request"]["messages"][0]["content"] == "P" and row["response"]["content"] == text


def test_reasoning_is_kept_when_the_server_names_it_reasoning():
    module, _ = fake_openai('{"name": "try_parameters", "arguments": {}}', reasoning_field="reasoning")
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", {"OPENAI_API_KEY": "k"}):
        provider = OpenAICompatibleProvider("fixture-model", tool_mode="text", base_url="http://local")
        call = provider.complete([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                                 [{"name": "try_parameters", "description": "Train.", "parameters": {"type": "object"}}], 1, 30)
    assert call.exchange["response"]["reasoning_content"] == "thinking"


def routed_openai(failures):
    """An openai stand-in whose endpoints raise the error class named in failures[base_url], if any."""
    module = types.ModuleType("openai")
    module.OpenAIError = type("OpenAIError", (Exception,), {})
    module.APIConnectionError = type("APIConnectionError", (module.OpenAIError,), {})
    module.APITimeoutError = type("APITimeoutError", (module.APIConnectionError,), {})
    module.BadRequestError = type("BadRequestError", (module.OpenAIError,), {})
    sent = []

    class Client:
        def __init__(self, base_url=None, api_key=None, **_):
            def create(**request):
                sent.append((base_url, {**request, "api_key": api_key}))
                if failures.get(base_url):
                    raise getattr(module, failures[base_url])("unavailable")
                message = SimpleNamespace(content='{"name": "finish_stage", "arguments": {}}', tool_calls=[])
                return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                                       usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
                                       model=request["model"], system_fingerprint=None)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    module.OpenAI = Client
    return module, sent


# The second fallback is blanked so a local .env cannot add it to these tests.
FALLBACK_ENV = {"TRAJAGENT_LLM_API_KEY": "secret-key", "TRAJAGENT_LLM_FALLBACK_MODEL": "hosted-model",
                "TRAJAGENT_LLM_FALLBACK_BASE_URL": "http://hosted", "TRAJAGENT_LLM_FALLBACK2_MODEL": ""}
THREE_ROUTES = {**FALLBACK_ENV, "TRAJAGENT_LLM_FALLBACK2_MODEL": "official-model",
                "TRAJAGENT_LLM_FALLBACK2_BASE_URL": "http://official", "TRAJAGENT_LLM_FALLBACK2_API_KEY": "other-key"}
TOOLS = [{"name": "finish_stage", "description": "Stop.", "parameters": {"type": "object"}}]
MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]


def test_timeout_on_primary_switches_to_fallback_model():
    module, sent = routed_openai({"http://primary": "APITimeoutError"})
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", FALLBACK_ENV):
        provider = OpenAICompatibleProvider("self-hosted/model", tool_mode="text", base_url="http://primary")
        call = provider.complete(MESSAGES, TOOLS, 1, 30)
    assert [(url, request["model"]) for url, request in sent] == [
        ("http://primary", "self-hosted/model"), ("http://hosted", "hosted-model")]
    assert call.name == "finish_stage" and call.fallback_model == "hosted-model"
    assert call.exchange["request"]["model"] == "hosted-model"
    assert call.exchange["fallback_from"] == "self-hosted/model"
    assert call.exchange["primary_error"] == "APITimeoutError"
    assert "secret-key" not in json.dumps(call.exchange)


def test_answering_primary_and_invalid_requests_do_not_switch():
    module, sent = routed_openai({})
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", FALLBACK_ENV):
        provider = OpenAICompatibleProvider("self-hosted/model", tool_mode="text", base_url="http://primary")
        call = provider.complete(MESSAGES, TOOLS, 1, 30)
    assert [url for url, _ in sent] == ["http://primary"] and call.fallback_model is None
    assert "fallback_from" not in call.exchange

    module, sent = routed_openai({"http://primary": "BadRequestError"})
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", FALLBACK_ENV):
        provider = OpenAICompatibleProvider("self-hosted/model", tool_mode="text", base_url="http://primary")
        with pytest.raises(RuntimeError, match="BadRequestError"):
            provider.complete(MESSAGES, TOOLS, 1, 30)
    assert [url for url, _ in sent] == ["http://primary"]


def test_failed_fallback_and_missing_fallback_raise_provider_error():
    module, sent = routed_openai({"http://primary": "APIConnectionError", "http://hosted": "APITimeoutError"})
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", FALLBACK_ENV):
        provider = OpenAICompatibleProvider("self-hosted/model", tool_mode="text", base_url="http://primary")
        with pytest.raises(RuntimeError, match="APITimeoutError"):
            provider.complete(MESSAGES, TOOLS, 1, 30)
    assert len(sent) == 2

    module, sent = routed_openai({"http://primary": "APITimeoutError"})
    env = {key: value for key, value in FALLBACK_ENV.items() if "FALLBACK" not in key}
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", env), \
            patch.dict("os.environ", {"TRAJAGENT_LLM_FALLBACK_MODEL": "", "TRAJAGENT_LLM_FALLBACK2_MODEL": ""}):
        provider = OpenAICompatibleProvider("self-hosted/model", tool_mode="text", base_url="http://primary")
        with pytest.raises(RuntimeError, match="APITimeoutError"):
            provider.complete(MESSAGES, TOOLS, 1, 30)
    assert len(sent) == 1


def test_proposer_call_switches_to_fallback_and_logs_it():
    from traj_rsi.proposer import call_proposer_llm

    module, sent = routed_openai({"http://primary": "APIConnectionError"})
    with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"openai": module}), \
            patch.dict("os.environ", FALLBACK_ENV):
        log = Path(directory) / "llm_calls.jsonl"
        text = call_proposer_llm(MESSAGES, "self-hosted/model", base_url="http://primary", log=log)
        record = json.loads(log.read_text(encoding="utf-8"))
    assert "finish_stage" in text
    assert [url for url, _ in sent] == ["http://primary", "http://hosted"]
    assert record["request"]["model"] == "hosted-model" and record["fallback_from"] == "self-hosted/model"
    assert record["primary_error"] == "APIConnectionError"


def test_three_endpoints_are_tried_in_order_with_inner_waits():
    module, sent = routed_openai({"http://primary": "APITimeoutError", "http://hosted": "InternalServerError"})
    module.InternalServerError = type("InternalServerError", (module.OpenAIError,), {})
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", THREE_ROUTES):
        provider = OpenAICompatibleProvider("self-hosted/model", tool_mode="text", base_url="http://primary")
        call = provider.complete(MESSAGES, TOOLS, 1, float("inf"))
    assert [(url, request["model"], request["timeout"], request["api_key"]) for url, request in sent] == [
        ("http://primary", "self-hosted/model", 30, "secret-key"), ("http://hosted", "hosted-model", 30, "secret-key"),
        ("http://official", "official-model", 100, "other-key")]
    assert call.fallback_model == "official-model" and call.exchange["primary_error"] == "APITimeoutError"
    assert "other-key" not in json.dumps(call.exchange)


def test_endpoint_waits_follow_route_count_and_budget():
    module, sent = routed_openai({})
    env = {**FALLBACK_ENV, "TRAJAGENT_LLM_FALLBACK_MODEL": ""}
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", env):
        OpenAICompatibleProvider("self-hosted/model", tool_mode="text", base_url="http://primary").complete(
            MESSAGES, TOOLS, 1, float("inf"))
    # With no fallback, the only endpoint gets the final, longest wait.
    assert sent[0][1]["timeout"] == 100

    # With one fallback, it is the last endpoint and gets the longest wait.
    module, sent = routed_openai({"http://primary": "APITimeoutError"})
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", FALLBACK_ENV):
        OpenAICompatibleProvider("self-hosted/model", tool_mode="text", base_url="http://primary").complete(
            MESSAGES, TOOLS, 1, float("inf"))
    assert [request["timeout"] for _, request in sent] == [30, 100]

    # The remaining budget caps every wait.
    module, sent = routed_openai({"http://primary": "APITimeoutError"})
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", THREE_ROUTES):
        OpenAICompatibleProvider("self-hosted/model", tool_mode="text", base_url="http://primary").complete(
            MESSAGES, TOOLS, 1, 20)
    assert len(sent) == 2 and all(19 < request["timeout"] <= 20 for _, request in sent)


def test_proposer_uses_outer_waits_across_three_endpoints():
    from traj_rsi.proposer import call_proposer_llm

    module, sent = routed_openai({"http://primary": "APITimeoutError", "http://hosted": "APIConnectionError"})
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", THREE_ROUTES):
        call_proposer_llm(MESSAGES, "self-hosted/model", base_url="http://primary")
    assert [(url, request["timeout"]) for url, request in sent] == [
        ("http://primary", 100), ("http://hosted", 100), ("http://official", 150)]


def test_exhausted_balance_waits_for_a_top_up():
    from harness import llm_provider
    module, sent = fake_openai("{}")
    states, sleeps = [402, 402, None], []

    class Balance(module.OpenAIError):
        status_code = 402

    def create(**request):
        if states.pop(0):
            raise Balance()
        sent.append(request)
        return "reply"

    class Client:
        def __init__(self, **_):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    module.OpenAI = Client
    request = {"model": "m", "messages": []}
    with patch.dict(sys.modules, {"openai": module}), patch.object(llm_provider.time, "sleep", sleeps.append):
        reply, _, route = llm_provider.create_with_fallback(request, "http://local", 30)
        assert reply == "reply" and route is None and sleeps == [llm_provider.BALANCE_RETRY] * 2
        states[:] = [402] * 3
        with patch.object(llm_provider, "BALANCE_LIMIT", llm_provider.BALANCE_RETRY), pytest.raises(Balance):
            llm_provider.create_with_fallback(request, "http://local", 30)


@pytest.mark.parametrize("status,switches", [(401, True), (402, True), (403, True), (429, True), (400, False)])
def test_rejected_key_switches_to_a_spare_key_on_the_same_endpoint(status, switches):
    from harness import llm_provider
    module, _ = fake_openai("{}")
    sent, bad = [], {"first-key"}

    class Rejected(module.OpenAIError):
        status_code = status

    class Client:
        def __init__(self, api_key=None, **_):
            def create(**request):
                sent.append((api_key, request["timeout"]))
                if api_key in bad:
                    raise Rejected()
                return "reply"
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    module.OpenAI = Client
    env = {"TRAJAGENT_LLM_API_KEY": "first-key", "TRAJAGENT_LLM_FALLBACK_MODEL": "m",
           "TRAJAGENT_LLM_FALLBACK_BASE_URL": "http://same", "TRAJAGENT_LLM_FALLBACK_API_KEY": "spare-key",
           "TRAJAGENT_LLM_FALLBACK2_MODEL": "", "TRAJAGENT_BALANCE_WAIT_SECONDS": "0"}
    with patch.dict(sys.modules, {"openai": module}), patch.dict("os.environ", env):
        send = lambda: llm_provider.create_with_fallback({"model": "m", "messages": []}, "http://same")
        if switches:
            reply, _, route = send()
            assert reply == "reply" and route == {"fallback_model": "m", "primary_error": "Rejected"}
            # The first key keeps the full wait because the spare one reaches the same endpoint.
            assert sent == [("first-key", 100), ("spare-key", 100)]
            bad.add("spare-key")
        with pytest.raises(Rejected):
            send()
        assert len(sent) == (4 if switches else 1)
        # An identical fallback is not a second route.
        sent.clear()
        with patch.dict("os.environ", {"TRAJAGENT_LLM_FALLBACK_API_KEY": "first-key"}), pytest.raises(Rejected):
            send()
        assert len(sent) == 1
