"""Every real model call keeps its full input and raw reply in llm_calls.jsonl."""
import json
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
    assert [row["turn"] for row in rows] == [1, 2]
    assert all(row["kind"] == "inner_decision" and row["stage"] == "optimize_po" for row in rows)
    assert rows[1]["response"]["content"] == "turn 2"
    assert rows[0]["request"]["messages"] and rows[0]["decision_snapshot_id"].endswith("optimize_po:1/before")


def test_proposer_call_is_logged_with_round_and_slot():
    from traj_rsi.proposer import call_proposer_llm
    module, _ = fake_openai('{"rationale": "r", "expected_effect": "e", "changes": {"avoid_noop_po": true}}')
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
