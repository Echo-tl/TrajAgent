"""A rejected inner call is corrected within its turn, because nothing was trained."""
import json
import sys
from pathlib import Path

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


def test_rule_facts_describe_the_newest_edit(tmp_path):
    from types import SimpleNamespace as N
    from harness.schemas import ExperimentRecord, Stage
    from harness.search_rules import snapshot
    space = {"dim": dict(type="int", choices=[64, 128, 256]), "layers": dict(type="int", choices=[1, 2])}
    records = []
    for i, (dim, layers, score) in enumerate([(128, 2, .74), (128, 1, .95), (256, 1, .80)], 1):
        (tmp_path / f"{i}.json").write_text(json.dumps(dict(dim=dim, layers=layers)))
        records.append(N(exp_id=f"exp-00{i}", status="success", validation={"m": score}, artifacts=dict(
            sessions="s", model_config=f"{i}.json"), stage=Stage.OPTIMIZE_PO if i > 1 else Stage.BASELINE,
            parent_exp_id="exp-001"))
    state = N(root=tmp_path, records=records, po_space=space,
              parameter_groups={"capacity": ["dim"], "architecture": ["layers"]})
    memory = N(higher_is_better=True, metric="m", turn=4, turns_remaining=1, gain_from_best=-.15,
               consecutive_non_improvements=1, best_validation=.95)
    data = snapshot(state, memory)
    assert data["last"] == {"dim": (128, 256)}
    assert data["facts"]["last_category"] == "capacity" and data["facts"]["last_change_count"] == 1
    assert round(data["facts"]["gain_from_parent"], 6) == -.15
    assert data["successful"] == ["layers"]


def test_omitted_parameters_keep_the_best_configuration(tmp_path, monkeypatch):
    class OneByOne:
        def complete(self, messages, tools, turn, timeout):
            return ToolCall("try_parameters", {"overrides": [{"learning_rate": .0005}, {"batch_size": 64}][turn - 1],
                                               "reason": "test"})

    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    profile, model = load_profile(suite.task, suite.dataset, suite.model)
    task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                    mode="po", metric_name=suite.metric_name, higher_is_better=True)
    monkeypatch.setitem(BACKENDS, "fixture", lambda state, *_: MockBackend(state, None, model))
    config = RunConfig(python=Path(sys.executable), formatted_input=tmp_path / "mock.csv", runs_dir=tmp_path,
                       stage_turns=2, fixed_partition=suite.cases[0].partition)
    root = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, OneByOne()).run()
    ledger = [json.loads(s) for s in (root / "ledger.jsonl").read_text().splitlines()]
    assert ledger[-1]["overrides"] == {"learning_rate": .0005, "batch_size": 64}
    assert ledger[-1]["parent_exp_id"] == "exp-002"
