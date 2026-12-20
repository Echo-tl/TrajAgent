import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval_harness.mock_env import MockBackend
from eval_harness.runner import DEFAULT_SUITE
from eval_harness.suite import Suite
from harness.conditional_policy import resolve
from harness.llm_provider import ToolCall
from harness.orchestrator import BACKENDS, HarnessOrchestrator
from harness.profile import load_profile
from harness.schemas import OptimizerPolicy, RunConfig, TaskSpec
from traj_rsi.evolution import policy_activation, audit_activation
from traj_rsi.proposer import propose_with_llm, policy_diff, policy_fingerprint
from harness.diagnostic_context import DiagnosticReport
from traj_rsi.strategy import AcceptanceCriteria


def policy(**kwargs):
    return OptimizerPolicy(policy_version="v2", **kwargs)


def test_neutral_and_priority():
    assert resolve(policy(), "initial", False, 0)["limit"] is None
    assert policy_fingerprint(policy(max_effective_changes=2)) == policy_fingerprint(
        policy(max_effective_changes={"default": 2}))
    p = policy(search_strategy={"final": "exploit_best"},
               failure_recovery={"trigger_after": 2, "action": "revert_best"},
               max_effective_changes={"default": 3, "regressing": 2, "final": 1})
    assert resolve(p, "regressing", True, 2)["limit"] == 2
    assert resolve(p, "regressing", True, 2)["action"] == "revert_best"
    assert resolve(p, "regressing", True, 1)["limit"] == 1
    assert resolve(p, "tool_error", True, 2)["action"] == "llm_decide"
    for bad in [{"max_effective_changes": {"initial": True}}, {"failure_recovery": {"trigger_after": 1}},
                {"search_strategy": {"final": "invalid"}}, {"retrieval_triggers": ["repeat", "repeat"]}]:
        with pytest.raises(ValidationError):
            policy(**bad)


def test_outer_partial_edit_and_leaf_limit():
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    parent = policy(max_effective_changes=3, search_strategy={"initial": "conservative"})
    replies = [{"search_strategy": {"initial": "explore", "improving": "local_refine", "final": "exploit_best"}},
               {"max_effective_changes.final": 1, "search_strategy": {"improving": "local_refine"}}]
    def propose(messages, attempt):
        assert "retrieval_triggers" in messages[0]["content"]
        if attempt:
            assert "at most 2" in messages[-1]["content"]
        return json.dumps(dict(changes=replies[attempt], rationale="test", expected_effect="gain"))
    patch = propose_with_llm(DiagnosticReport(schema_version=1, findings=[]), suite, parent,
                             AcceptanceCriteria(min_mean_net_validation_gain=0.01), llm_callable=propose)
    assert patch.changes.search_strategy.initial == "conservative"
    assert patch.changes.max_effective_changes.default == 3
    assert set(policy_diff(parent, patch.changes)) == {"max_effective_changes.final", "search_strategy.improving"}


class Scores(MockBackend):
    def train(self, exp_id, sessions, overrides):
        val, test, paths = super().train(exp_id, sessions, overrides)
        scores = {"exp-001": .4, "exp-002": .7, "exp-003": .5, "exp-004": .8}
        return {k: scores[exp_id] for k in val}, test, paths


class Provider:
    def __init__(self):
        self.prompts = []

    def complete(self, messages, tools, turn, timeout):
        self.prompts.append(json.loads(messages[1]["content"]))
        changes = [{"learning_rate": .0005}, {"batch_size": 64}, {"batch_size": 64, "dropout_p": .25},
                   {"dropout_p": .25}]
        return ToolCall("try_parameters", {"overrides": changes[turn-1]})


def test_four_turn_run(tmp_path, monkeypatch):
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    profile, model = load_profile(suite.task, suite.dataset, suite.model)
    scope = dict(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                 metric=suite.metric_name, higher_is_better=True)
    task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                    mode="po", metric_name=suite.metric_name, higher_is_better=True)
    monkeypatch.setitem(BACKENDS, "fixture", lambda state, *_: Scores(state, None, model))
    entries = []
    for i in range(5):
        evidence = [dict(run_id="r", step_id="optimize_po:1", exp_id="exp-002", parent_exp_id="exp-001",
                         suite_purpose="diagnosis", seed=n, partition_sha256=str(n),
                         outcome="improved", validation_gain=.1) for n in range(i+1)]
        entries.append(dict(experience_id=f"rule-{i}", scope=scope, stage="optimize_po", rule="use evidence",
                            conditions={}, action={"changes": [{"parameter":"batch_size","before":32 if i==0 else 99}]},
                            supporting_evidence=evidence, counterexamples=[], contrasts=[], supporting_partitions=i+1,
                            validation_status="corroborated", confidence="moderate", quality="helpful"))
    path = tmp_path / "memory.json"
    path.write_text(json.dumps(dict(schema_version=1, status="gated_online", entries=entries)))
    p = policy(parameter_priority={"initial":["optimization"], "improving":["training"]},
               search_strategy={"improving":"local_refine"}, max_effective_changes={"regressing":1},
               failure_recovery={"trigger_after":1,"action":"revert_best"},
               experience_top_k=5, retrieval_triggers=["initial"], experience_selection_mode="reliability_first")
    config = RunConfig(python=Path(sys.executable), formatted_input=tmp_path / "mock.csv", runs_dir=tmp_path,
                       stage_turns=4, policy=p, fixed_partition=suite.cases[0].partition,
                       distilled_experiences=path, experience_retrieval=True)
    provider = Provider()
    root = HarnessOrchestrator(task, config, {**profile, "backend":"fixture"}, model, provider).run()
    first, second, third, last = provider.prompts
    assert first["parameter_priority"] == ["optimization"]
    assert second["parameter_priority"] == ["training"]
    items = first["retrieved_experience"]["items"]
    assert len(items) == 5 and items[0]["experience_id"] == "rule-4"
    assert second["po_parent_exp_id"] == third["po_parent_exp_id"] == "exp-002"
    assert third["po_decision"]["action"] == "revert_best"
    assert last["observations"][-1]["error_type"] == "po_change_limit"
    ledger = [json.loads(s) for s in (root / "ledger.jsonl").read_text().splitlines()]
    assert ledger[2]["overrides"] == {"learning_rate":.0005, "batch_size":64}
    assert len(ledger) == 4
    events = [json.loads(s) for s in (root / "trace.jsonl").read_text(encoding="utf8").splitlines()]
    feedback = [e for e in events if e["event"] == "parameter_priority_feedback"]
    assert feedback[0]["top_category_used"]
    assert feedback[0]["changed_categories"] == ["optimization"]
    contexts = [e for e in events if e["event"] == "policy_context"]
    assert contexts[0]["ranking_ids"]["similarity_first"][0] == "rule-0"
    stats = policy_activation(policy(), p, [{"case_id":"a", "policy_contexts":contexts}])
    # Entry gained retrieved evidence and regression lost it.
    assert stats["retrieval_triggers"]["events"] == 2
    for field in ("experience_selection_mode", "failure_recovery.action",
                  "search_strategy.improving", "max_effective_changes.regressing"):
        assert stats[field]["events"] == 1, field



def test_inactive_rule_cannot_publish_even_with_positive_scores():
    decision = dict(acceptance_status="accepted", reasons=["All predeclared checks passed."])
    audit_activation(decision, policy(), policy(search_strategy={"improving": "local_refine"}),
                     [{"case_id": "empty", "policy_contexts": []}])
    assert decision["acceptance_status"] == "rejected"
    assert "search_strategy.improving" in decision["reasons"][0]


def test_no_memory_candidate_is_retried():
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    def propose(messages, attempt):
        assert json.loads(messages[1]["content"])["task_context"]["gated_po_count"] == 0
        if attempt:
            assert "No matching gated" in messages[-1]["content"]
        edit = {"retrieval_triggers": ["initial"]} if not attempt else {"search_strategy.initial": "explore"}
        return json.dumps(dict(changes=edit, rationale="r", expected_effect="e"))
    patch = propose_with_llm(DiagnosticReport(schema_version=1, findings=[]), suite, policy(),
                             AcceptanceCriteria(min_mean_net_validation_gain=.01),
                             gated_po_count=0, llm_callable=propose)
    assert patch.changes.search_strategy.initial == "explore"


def test_parameter_priority_state_and_outer_validation():
    from traj_rsi.proposer import conditional_error, normalize_edits, model_parameter_groups
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    p = policy(parameter_priority={"default": ["training"], "improving": ["optimization"],
                                   "final": ["regularization"], "regressing": ["capacity"]},
               failure_recovery={"trigger_after": 2, "action": "revert_best"})
    assert resolve(p, "initial", False, 0)["parameter_priority"] == ["training"]
    assert resolve(p, "improving", False, 0)["parameter_priority"] == ["optimization"]
    assert resolve(p, "improving", True, 0)["parameter_priority"] == ["regularization"]
    assert resolve(p, "regressing", True, 2)["parameter_priority"] == ["capacity"]
    assert resolve(p, "tool_error", True, 0)["parameter_priority"] == ["training"]
    merged = normalize_edits(p, {"parameter_priority.initial": ["architecture"]})
    candidate = policy(**merged)
    assert candidate.parameter_priority.default == ("training",)
    assert candidate.parameter_priority.initial == ("architecture",)
    assert model_parameter_groups("TrajBERT")["optimization"] == ["learning_rate", "weight_decay"]
    assert "train_batch_size" in model_parameter_groups("TrajGPT")["training"]
    assert "unavailable" in conditional_error(policy(), policy(parameter_priority={"initial": ["model_specific"]}), suite)
    with pytest.raises(ValidationError):
        policy(parameter_priority={"initial": ["training", "training"]})


def test_priority_exposure_requires_available_category_and_changed_order():
    from traj_rsi.evolution import policy_activation
    parent = policy()
    candidate = policy(parameter_priority={"initial": ["optimization", "training"]})
    ctx = dict(stage_name="optimize_po", signals=dict(progress="initial", final=False, streak=0),
               resolved=resolve(candidate, "initial", False, 0),
               parameter_groups={"optimization": ["learning_rate"], "training": ["batch_size"]},
               prioritized_categories=["optimization", "training"])
    result = policy_activation(parent, candidate, [{"case_id": "a", "policy_contexts": [ctx]}])
    assert result["parameter_priority.initial"]["events"] == 1
    ctx["parameter_groups"] = {}
    ctx["prioritized_categories"] = []
    result = policy_activation(parent, candidate, [{"case_id": "a", "policy_contexts": [ctx]}])
    assert result["parameter_priority.initial"]["events"] == 0
