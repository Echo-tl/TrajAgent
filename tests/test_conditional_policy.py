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


def test_s2tul_rule_priority_boundary_and_fallback():
    from harness.search_rules import apply_rules, valid_edit
    from harness.profile import load_catalog, parameter_groups
    entry = load_catalog()["models"]["S2TUL"]
    space = {k: v for k, v in entry["parameters"].items() if v.get("tunable", True)}
    groups = {k: group for group, keys in parameter_groups(entry).items() for k in keys}
    start = {k: v["default"] for k, v in space.items()}
    data = dict(facts={"turn": 3, "last_parameter_at_boundary": True},
                configs={"base": start, "best": dict(start, hidden_size=128)},
                previous="best", last={"hidden_size": (64, 128)}, touched=["hidden_size"],
                successful=["hidden_size"], categories=groups, space=space)
    turn = dict(field="turn", operator=">=", value=3)
    boundary = dict(field="last_parameter_at_boundary", operator="==", value=True)
    switch = dict(id="switch", priority=2, condition={"all": [turn, boundary]},
                  action=dict(parameter_selection="untried_categories", category="optimization",
                              direction="increase", step_size="adjacent", max_changes=1))
    extend = dict(id="extend", priority=3, condition={"any": [turn, boundary]},
                  action=dict(parameter_selection="last_changed", direction="continue"))
    candidate = policy(rules=[switch, extend])
    outcome = apply_rules(candidate, resolve(candidate, "improving", False, 0), data, "base", "best")
    assert outcome["skipped_rules"] == ["extend"]
    assert outcome["rule_id"] == "switch" and outcome["rule_parent_id"] == "best"
    assert outcome["allowed"] == {"lr": {"choices": [.01]}}
    assert not valid_edit(outcome["allowed"], [dict(parameter="lr", before=.001, after=.0001)])
    assert not valid_edit(outcome["allowed"], [dict(parameter="dropout", before=.1, after=.15)])
    with pytest.raises(ValidationError):
        policy(rules=[switch, switch])
    with pytest.raises(ValidationError):
        policy(rules=[dict(switch, condition={"all": [dict(turn, value=True)]})])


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


def test_rule_blocks_out_of_scope_training_and_inherits_previous(tmp_path, monkeypatch):
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    profile, model = load_profile(suite.task, suite.dataset, suite.model)
    task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                    mode="po", metric_name=suite.metric_name, higher_is_better=True)
    monkeypatch.setitem(BACKENDS, "fixture", lambda state, *_: Scores(state, None, model))
    rule = dict(id="recover", priority=1, condition={"all": [
        dict(field="gain_from_best", operator="<", value=0)]},
        action=dict(parent="previous_config", category="optimization", max_changes=1))
    config = RunConfig(python=Path(sys.executable), formatted_input=tmp_path / "mock.csv", runs_dir=tmp_path,
                       stage_turns=4, policy=policy(rules=[rule]), fixed_partition=suite.cases[0].partition)
    provider = Provider()
    root = HarnessOrchestrator(task, config, {**profile, "backend":"fixture"}, model, provider).run()
    third = provider.prompts[2]
    assert third["po_parent_exp_id"] == "exp-003"
    assert third["po_decision"]["rule_id"] == "recover"
    assert provider.prompts[3] == third
    assert provider.prompts[4]["observations"][-1]["error_type"] == "po_rule_violation"
    assert len((root / "ledger.jsonl").read_text(encoding="utf8").splitlines()) == 3


def test_outer_partial_edit_and_leaf_limit():
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    parent = policy(max_effective_changes=3, search_strategy={"initial": "conservative"})
    replies = [{"search_strategy": {"initial": "explore", "improving": "local_refine", "final": "exploit_best"}},
               {"max_effective_changes.final": 1, "search_strategy": {"improving": "local_refine"}}]
    def propose(messages, attempt):
        assert "retrieval_triggers" not in messages[0]["content"]
        if attempt:
            assert "at most 2" in messages[-1]["content"]
        return json.dumps(dict(changes=replies[attempt], rationale="test", expected_effect="gain"))
    patch = propose_with_llm(DiagnosticReport(schema_version=1, findings=[]), suite, parent,
                             AcceptanceCriteria(min_mean_net_validation_gain=0.01), llm_callable=propose, max_policy_edits=2)
    assert patch.changes.search_strategy.initial == "conservative"
    assert patch.changes.max_effective_changes.default == 3
    assert set(policy_diff(parent, patch.changes)) == {"max_effective_changes.final", "search_strategy.improving"}


def test_mhsa_large_step_rejected_then_corrected_before_training(tmp_path, monkeypatch):
    profile, model = load_profile("Next_Location_Prediction", "geolife", "MHSA")
    task = TaskSpec(task="Next_Location_Prediction", dataset="geolife", city="Beijing", model="MHSA",
                    mode="po", metric_name="Acc@5", higher_is_better=True)
    class Backend(MockBackend):
        def __init__(self, state, *_):
            super().__init__(state, None, dict(datasets=["geolife"], learning_rate=.001, batch_size=32))
            self.defaults = {k: v["default"] for k, v in model["parameters"].items()}

    monkeypatch.setitem(BACKENDS, "fixture", Backend)
    rule = dict(id="expand", priority=1, condition={"all": [dict(field="turn", operator="==", value=1)]},
                action=dict(category="capacity", direction="increase", step_size="large", min_changes=2))
    config = RunConfig(python=Path(sys.executable), formatted_input=tmp_path / "mock.csv", runs_dir=tmp_path,
                       stage_turns=1, policy=policy(rules=[rule]),
                       fixed_partition=Suite.model_validate_json(DEFAULT_SUITE.read_bytes()).cases[0].partition)
    class Agent:
        calls = 0

        def complete(self, messages, tools, turn, timeout):
            self.calls += 1
            decision = json.loads(messages[1]["content"])["po_decision"]
            assert decision["step_size"] == "large"
            if self.calls == 2:
                assert "step_size=large" in messages[-1]["content"]
            width = 64 if self.calls == 1 else 192
            return ToolCall("try_parameters", {"overrides": {"base_emb_size": width, "dim_feedforward": width * 4}})

    agent = Agent()
    root = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, agent).run()
    ledger = [json.loads(line) for line in (root / "ledger.jsonl").read_bytes().splitlines()]
    assert agent.calls == 2
    assert len(ledger) == 2
    assert ledger[-1]["overrides"] == {"base_emb_size": 192, "dim_feedforward": 768}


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
    for i in range(6):
        evidence = [dict(run_id="r", step_id="optimize_po:1", exp_id="exp-002", parent_exp_id="exp-001",
                         suite_purpose="diagnosis", seed=n, partition_sha256=str(n),
                         outcome="improved", validation_gain=.1) for n in range(i+1)]
        entries.append(dict(experience_id=f"rule-{i}", scope=scope, stage="optimize_po", rule="use evidence",
                            conditions={}, action={"changes": [{"parameter":"batch_size","before":32 if i==0 else 99, "after":128}]},
                            supporting_evidence=evidence, counterexamples=[], contrasts=[], supporting_partitions=i+1,
                            validation_status="corroborated", confidence="moderate", quality="helpful"))
    path = tmp_path / "memory.json"
    path.write_text(json.dumps(dict(schema_version=1, status="gated_online", entries=entries)))
    from traj_rsi.proposer import proposer_memory
    from traj_rsi.writeback import read_gated
    rules = read_gated(path)
    wrong = rules[0].model_copy(update={"scope": rules[0].scope.model_copy(update={"city": "elsewhere"})})
    augmented = rules[0].model_copy(update={"conditions": {"parent_augmentation": {"op": "crop"}}})
    items = proposer_memory([wrong, augmented, *rules], suite.model_copy(update={"mode": "po"}))
    assert [item["experience_id"] for item in items] == [r.experience_id for r in rules]
    from types import SimpleNamespace
    from harness.experience import ExperienceMemory
    from harness.schemas import Stage
    current = SimpleNamespace(**scope, metric_name=task.metric_name, stage=Stage.OPTIMIZE_PO, problem_type="stage_entry",
                              parent_augmentation=None, attempts=[], last_action=None, run_id="current",
                              turn=1, consecutive_non_improvements=0,
                              last_error_type=None, repeated_action=False)
    catalog = ExperienceMemory()
    catalog.distilled = [
        r.model_copy(update={"action": {"changes": [dict(parameter="batch_size", before=start, after=end)]}})
        for r, start, end in zip(rules, [32, 64, 64], [128, 32, 128])
    ]
    ranked = catalog.retrieve(current, triggers=("initial",), best_config={"batch_size": 64},
                              tested=[{"batch_size": 32}])
    assert ranked[0].experience_id == "rule-2"
    assert len(ranked) == 1
    current.turn = 2
    current.turns_remaining = 3
    current.gain_from_best = current.gain_from_parent = 0
    current.problem_type = "continue"
    ranked = catalog.retrieve(current, triggers=(), parent_config={"batch_size": 32},
                              best_config={"batch_size": 64})
    assert ranked == [catalog.distilled[0]]
    assert not catalog.retrieve(current, triggers=(), parent_config={"batch_size": 32},
                                tested=[{"batch_size": 128}])
    general = catalog.distilled[0].model_copy(update={"action": {
        "directions": [dict(parameter="batch_size", before=32, direction="increase")],
        "tested_changes": [catalog.distilled[0].action["changes"]]}})
    strong = general.model_copy(update=dict(experience_id="better", usage={"paired_reliability": .75}))
    weak = general.model_copy(update=dict(experience_id="weaker", usage={"paired_reliability": .25}))
    catalog.distilled = [weak, strong]
    assert catalog.retrieve(current, triggers=(), parent_config={"batch_size": 32}) == [strong]
    from harness.experience import digest
    local = weak.model_copy(update=dict(conditions=dict(weak.conditions,
                            parent_config_sha256=digest({"batch_size": 32}))))
    catalog.distilled = [strong, local]
    assert catalog.retrieve(current, triggers=(), parent_config={"batch_size": 32}) == [local]
    catalog.distilled = [general]
    assert general.action_type() == "general"
    assert catalog.retrieve(current, triggers=(), parent_config={"batch_size": 32}) == [general]
    assert not catalog.retrieve(current, triggers=(), parent_config={"batch_size": 32},
                                tested=[{"batch_size": 128}])
    assert items[0]["action"]["changes"][0]["before"] == 32
    assert items[-1]["support_count"] == 6 and items[-1]["direction"] == "positive"
    assert items[-1]["quality"] == "helpful" and items[-1]["mean_support_gain"] == .1

    p = policy(parameter_priority={"initial":["optimization"], "improving":["training"]},
               search_strategy={"improving":"local_refine"}, max_effective_changes={"regressing":1},
               failure_recovery={"trigger_after":1,"action":"revert_best"},
               retrieval_triggers=[], experience_selection_mode="reliability_first")
    config = RunConfig(python=Path(sys.executable), formatted_input=tmp_path / "mock.csv", runs_dir=tmp_path,
                       stage_turns=4, policy=p, fixed_partition=suite.cases[0].partition,
                       distilled_experiences=path, experience_retrieval=True)
    provider = Provider()
    root = HarnessOrchestrator(task, config, {**profile, "backend":"fixture"}, model, provider).run()
    first, second, third, retry, last = provider.prompts
    assert retry == third
    assert first["parameter_priority"] == ["optimization"]
    assert first["po_search"]["trials"] == []
    assert first["po_search"]["turns_after_current"] == 3
    assert last["po_search"]["turns_after_current"] == 0
    assert "learning_rate" in first["po_search"]["untried_parameters"]
    assert "learning_rate" not in second["po_search"]["untried_parameters"]
    assert second["po_search"]["parent_validation"] == .7
    trial = third["po_search"]["trials"][-1]
    assert trial["parent"] == "exp-002" and set(trial["changes"]) == {"batch_size"}
    assert trial["gain_vs_parent"] == pytest.approx(-.2)
    assert trial["gain_vs_previous_best"] == pytest.approx(-.2)
    assert second["parameter_priority"] == ["training"]
    items = first["retrieved_experience"]["items"]
    assert second["retrieved_experience"]["trigger"] == "improving"
    assert len(items) == 1 and items[0]["experience_id"] == "rule-0"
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
    assert contexts[0]["ranking_ids"]["fixed"][0] == "rule-0"
    stats = policy_activation(policy(), p, [{"case_id":"a", "policy_contexts":contexts}])
    assert not {"experience_top_k", "retrieval_triggers", "experience_selection_mode"} & stats.keys()
    assert third["retrieved_experience"]["trigger"] == "regression"
    for field in ("failure_recovery.action",
                  "search_strategy.improving", "max_effective_changes.regressing"):
        assert stats[field]["events"] == 1, field



def test_inactive_rule_cannot_publish_even_with_positive_scores():
    decision = dict(acceptance_status="accepted", reasons=["All predeclared checks passed."])
    audit_activation(decision, policy(), policy(search_strategy={"improving": "local_refine"}),
                     [{"case_id": "empty", "policy_contexts": []}])
    assert decision["acceptance_status"] == "rejected"
    assert "search_strategy.improving" in decision["reasons"][0]


def test_proposer_receives_memory_and_counts_only_po():
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    items = [{"stage": "optimize_po", "experience_id": "a", "direction": "negative"},
             {"stage": "optimize_da", "experience_id": "b", "direction": "positive"}]

    def propose(messages, attempt):
        payload = json.loads(messages[1]["content"])
        assert payload["gated_long_term_memory"] == items
        assert payload["task_context"]["gated_po_count"] == 1
        return json.dumps(dict(decision="KEEP_POLICY", rationale="one eligible PO rule"))

    assert propose_with_llm(DiagnosticReport(schema_version=1, findings=[]), suite, policy(),
                            AcceptanceCriteria(min_mean_net_validation_gain=.01),
                            gated_memory=items, targeted=True, llm_callable=propose) == "KEEP_POLICY"


def test_no_memory_candidate_is_retried():
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    def propose(messages, attempt):
        assert json.loads(messages[1]["content"])["task_context"]["gated_po_count"] == 0
        if attempt:
            assert "Unsupported policy field" in messages[-1]["content"]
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


def test_regression_error_and_parent_overrides():
    from traj_rsi.evolution import conditional_hit, audit_activation
    parent = policy(search_strategy={"non_improving": "adjust_direction"}, po_parent_mode="fixed_baseline")
    assert resolve(parent, "regressing", False, 1)["action"] == "adjust_direction"
    candidate = policy(search_strategy={"regressing": "switch_parameter", "tool_error": "conservative"},
                       parent_overrides={"regressing": "best_overall", "final": "fixed_baseline"},
                       max_effective_changes={"tool_error": 1}, parameter_priority={"tool_error": ["training"]})
    signals = dict(progress="regressing", final=False, streak=1)
    decision = resolve(candidate, **signals)
    assert (decision["action"], decision["parent_mode"]) == ("switch_parameter", "best_overall")
    assert resolve(candidate, "regressing", True, 1)["parent_mode"] == "fixed_baseline"
    error = resolve(candidate, "tool_error", True, 1)
    assert error["action"] == "conservative" and error["limit"] == 1
    assert error["parameter_priority"] == ["training"]
    ctx = dict(signals=signals, resolved=decision, fixed_parent_id="a", best_parent_id="b")
    assert conditional_hit("parent_overrides.regressing", parent, candidate, ctx)
    ctx["best_parent_id"] = "a"
    assert not conditional_hit("parent_overrides.regressing", parent, candidate, ctx)
    result = dict(acceptance_status="accepted", reasons=[])
    audit_activation(result, policy(), policy(parent_overrides={"regressing":"fixed_baseline"}), [])
    assert result["acceptance_status"] == "rejected"


def test_inner_search_lower_is_better(tmp_path):
    from types import SimpleNamespace
    from harness.context import search_evidence
    from harness.schemas import Stage
    def record(eid, value, parent=None):
        (tmp_path / eid).write_text(json.dumps({"width": int(eid)}))
        return SimpleNamespace(exp_id=eid, parent_exp_id=parent, status="success",
                               stage=Stage.OPTIMIZE_PO if parent else Stage.BASELINE,
                               validation={"MAE":value}, test={"MAE":999}, artifacts={"model_config":eid})
    records = [record("1", 10), record("2", 6, "1"), record("3", 8, "1")]
    state = SimpleNamespace(task=SimpleNamespace(metric_name="MAE", higher_is_better=False, model="TrajCL"),
                            root=tmp_path, records=records, po_space={"width":{}}, config=SimpleNamespace(epochs=10))
    records[1].artifacts["split_info"] = "info.json"
    (tmp_path / "info.json").write_text(json.dumps(dict(train=42, test=999, seed=999, best_epoch=3,
        history=[{"MAE":v, "test":999} for v in (12, 9, 6, 7)])))
    summary = search_evidence(state, SimpleNamespace(turns_remaining=2), records[1])
    assert summary["training_by_id"]["2"] == dict(train=42, best_epoch=3, last_validation_scores=[9, 6, 7])
    assert summary["trials"][-1]["gain_vs_parent"] == 2
    assert summary["trials"][-1]["gain_vs_previous_best"] == -2
    assert "999" not in json.dumps(summary)
    assert "trans_attention_head" in summary["constraint"]


def test_soft_role_retention_and_pairing(monkeypatch):
    from types import SimpleNamespace
    from traj_rsi import policy_evidence as pe

    def card(i, gain, edit):
        d = dict(id=f"T{i}.1", edits=[[edit, "increase"]], outer_parent=gain,
                 state={}, memory=dict(enabled=False))
        return dict(id=i, round=int(i >= 5), role="reference" if i == 5 else "normal" if i == 6 else "candidate",
                    active=i == 5, decisions=[d], final_gain=gain)

    cards = [card(1, -1, "a"), card(2, 1, "a"), card(3, 0, "b"), card(4, 0, "a"),
             card(5, 0, "a"), card(6, 0, "a")]
    evidence = dict(trajectories=cards, contrasts=[dict(reference=4, branch=5)])
    monkeypatch.setattr(pe, "estimate", lambda msgs: len(json.loads(msgs[1]["content"])["trajectories"]))

    def selected(role, budget):
        limits = SimpleNamespace(proposer_input_target=budget, context_window=100, proposer_max_tokens=1)
        _, ids = pe.learner_messages(evidence, policy(), [], {}, role, limits, [])
        return ids

    for i, role in enumerate(["repair", "success", "explore"], 1):
        assert len(selected(role, 6)) == 6
        assert selected(role, 4) == {f"T{j}.1" for j in [i, 4, 5, 6]}
    assert len(selected("repair", 5)) == 5
