"""A rejected inner call is corrected within its turn, because nothing was trained."""
import json
import sys
from pathlib import Path

import pytest

from eval_harness.mock_env import MockBackend
from eval_harness.replay import replay_run
from eval_harness.runner import DEFAULT_SUITE
from eval_harness.suite import Suite
from harness.llm_provider import ToolCall
from harness.orchestrator import BACKENDS, HarnessOrchestrator
from harness.profile import load_profile
from harness.schemas import RunConfig, TaskSpec


class Repeats:
    """Submits the best configuration again on turn 2 and fixes it when told."""

    def __init__(self):
        self.asked = []

    def complete(self, messages, tools, turn, timeout):
        self.asked.append((turn, messages[-1]["content"]))
        overrides = {"learning_rate": .0005}
        if len(messages) > 2:
            overrides["batch_size"] = 64
        return ToolCall("try_parameters", {"overrides": overrides, "reason": "test"})


def test_duplicate_is_corrected_in_the_same_turn(tmp_path, monkeypatch):
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    profile, model = load_profile(suite.task, suite.dataset, suite.model)
    task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                    mode="po", metric_name=suite.metric_name, higher_is_better=True)
    monkeypatch.setitem(BACKENDS, "fixture", lambda state, *_: MockBackend(state, None, model))
    config = RunConfig(python=Path(sys.executable), formatted_input=tmp_path / "mock.csv", runs_dir=tmp_path,
                       stage_turns=2, fixed_partition=suite.cases[0].partition)
    provider = Repeats()
    root = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, provider).run()
    assert [turn for turn, _ in provider.asked] == [1, 2, 2]
    assert "Overrides replace values of exp-002" in provider.asked[-1][1]
    ledger = [json.loads(s) for s in (root / "ledger.jsonl").read_text().splitlines()]
    assert [r["overrides"] for r in ledger[1:]] == [{"learning_rate": .0005}, {"learning_rate": .0005, "batch_size": 64}]
    steps = list(replay_run(root, "case", None))
    assert [(s["tool_result"] or {}).get("error_type") for s in steps] == [None, "po_no_change", None]
    assert steps[-1]["experiment"]["exp_id"] == "exp-003"


def test_bare_edit_recovery_requires_unambiguous_allowed_tool():
    from harness.llm_provider import parse_text_call
    args = dict(overrides={"lr": .001}, reason="test", experience_ids=["e"])
    assert parse_text_call(json.dumps(args), allow_bare_edit=True) == ("try_parameters", args)
    assert parse_text_call(json.dumps(args)) is None
    for value in [dict(args, extra=1), dict(overrides=[]), dict(overrides={}), dict(arguments=args),
                  {"reason": "x"}, dict(args, tool=None)]:
        assert parse_text_call(json.dumps(value), allow_bare_edit=True) is None
    assert parse_text_call(json.dumps(args) + " {}", allow_bare_edit=True) is None


@pytest.mark.parametrize("exhaust", [True, False])
def test_two_format_retries_before_any_training(tmp_path, monkeypatch, exhaust):
    from harness.env_runner import ExecutionError
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    profile, model = load_profile(suite.task, suite.dataset, suite.model)
    task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                    mode="po", metric_name=suite.metric_name, higher_is_better=True)
    monkeypatch.setitem(BACKENDS, "fixture", lambda state, *_: MockBackend(state, None, model))
    config = RunConfig(python=Path(sys.executable), formatted_input=tmp_path / "mock.csv", runs_dir=tmp_path,
                       stage_turns=1, fixed_partition=suite.cases[0].partition, evaluation_purpose="diagnosis")
    class Missing:
        turns = []
        def complete(self, messages, tools, turn, timeout):
            self.turns.append(turn)
            if len(self.turns) == 1 or exhaust:
                return ToolCall("", None)
            return ToolCall("try_parameters", {"overrides": {"learning_rate": .0005}},
                            finish_reason="length" if len(self.turns) == 2 else "stop")
    provider = Missing()
    harness = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, provider)
    if exhaust:
        with pytest.raises(ExecutionError, match="3 attempts"):
            harness.run()
    else:
        harness.run()
    assert provider.turns == [1, 1, 1]
    assert len(harness.state.records) == (1 if exhaust else 2)
