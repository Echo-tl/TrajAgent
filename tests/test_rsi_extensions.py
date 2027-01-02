import json
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from eval_harness.mock_env import MockBackend
from eval_harness.runner import DEFAULT_SUITE
from eval_harness.suite import Suite
from harness.llm_provider import ToolCall
from harness.orchestrator import BACKENDS, HarnessOrchestrator
from harness.profile import load_profile
from harness.schemas import RunConfig, TaskSpec
from traj_rsi.cognition import synthesize, validate


def test_summary_rejects_unmeasured_and_weak_avoid(tmp_path):
    rule = dict(kind="avoid", bottleneck="saturation", when="after widening", advice="deprioritize",
                reconsider_if="new parent", evidence_ids=["e"])
    raw = dict(rules=[rule], open_questions=[])
    with pytest.raises(ValueError):
        validate(raw, {})
    evidence = dict(e=dict(grade="B", gain=-.002, n=2))
    with pytest.raises(ValueError):
        validate(raw, evidence)
    evidence["e"]["n"] = 3
    provider = SimpleNamespace(limits=SimpleNamespace(proposer_input_target=5000),
                               complete=lambda *a, **kw: ToolCall("publish_cognition", raw))
    assert synthesize(provider, tmp_path, evidence, {})["summary"]["rules"][0]["grades"] == ["B"]


def test_reflection_retry_and_gain(tmp_path, monkeypatch):
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    profile, model = load_profile(suite.task, suite.dataset, suite.model)
    task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                    mode="po", metric_name=suite.metric_name, higher_is_better=True)
    monkeypatch.setitem(BACKENDS, "fixture", lambda state, *_: MockBackend(state, None, model))
    memory = tmp_path / "evolved.json"
    memory.write_text(json.dumps(dict(schema_version=1, status="gated_online", entries=[], reflection=True)))
    config = RunConfig(python=Path(sys.executable), formatted_input=tmp_path / "mock.csv", runs_dir=tmp_path,
                       stage_turns=1, fixed_partition=suite.cases[0].partition,
                       experience_retrieval=True, distilled_experiences=memory)
    def answer(messages, tools, turn, timeout):
        tool = next(t for t in tools if t["name"] == "try_parameters")
        assert "reflection" in tool["parameters"]["required"]
        args = dict(overrides={"learning_rate": .0005}, reason="test")
        if len(messages) > 2:
            args["reflection"] = dict(observation="baseline", bottleneck="unknown", pruned_axes=[],
                                      next_hypothesis="improve", expected_gain=.01, rule_ids=[])
        return ToolCall("try_parameters", args)
    root = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model,
                               SimpleNamespace(complete=answer)).run()
    events = [json.loads(s) for s in (root / "trace.jsonl").read_text().splitlines()]
    outcome, = [e for e in events if e["event"] == "reflection_outcome"]
    assert outcome["forecast_error"] == pytest.approx(outcome["actual_gain"] - .01)
    assert len((root / "ledger.jsonl").read_text().splitlines()) == 2


def test_action_profiles_and_training_protocol():
    from harness.training_actions import IDEAS, extend
    from harness.profile import load_catalog, parameter_schema
    from harness.selection import validate_parameters
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    for name in IDEAS:
        original = load_catalog()["models"][name]
        variant = suite.model_copy(update=dict(model=name, training_algorithms=True, cacsr_da=name=="CACSR"))
        profile = extend(original, variant)
        assert variant.training_protocol() != variant.model_copy(update=dict(training_algorithms=False)).training_protocol()
        assert ("da_operator" in profile["parameters"]) == (name == "CACSR")
        assert "ao_loss" not in original["parameters"]
        for k, spec in profile["parameters"].items():
            if k.startswith(("ao_", "da_")):
                for v in spec["choices"]:
                    parameter_schema(profile).model_validate({k:v})
                    validate_parameters(profile, {k:v})
    with pytest.raises(ValueError):
        extend({}, SimpleNamespace(model="MHSA", cacsr_da=True))


def test_trajbert_algorithm_training(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import numpy as np
    from harness.sequence_train import recovery
    data = np.random.default_rng(5).normal(size=(10, 2, 6)).astype("float32")
    mask = np.zeros((10, 6), dtype=bool)
    mask[:, 2] = True
    f = tmp_path / "train.npz"
    np.savez(f, traj=data, attn_mask=~mask, miss_mask=mask, miss_label=data)
    cfg = dict(epochs=1, hidden_size=32, num_attention_heads=4, num_hidden_layers=1,
               learning_rate=.0003, batch_size=8, dropout=.1, weight_decay=.001,
               ao_loss="huber", ao_optimizer="adamw", ao_schedule="cosine")
    _, train, val, _, run, _ = recovery(dict(train=f), cfg, None, "cpu")
    run(train, True)
    assert run.diagnostics["lr_usage"]["changes"] == 0
    assert run.diagnostics["lr_usage"]["updates"] == 2
    with torch.no_grad():
        assert np.isfinite(run(val, False)["MAE"])


def test_evolve_extensions_and_frozen_transfer(tmp_path, monkeypatch):
    import cli
    import numpy as np
    from eval_harness import sequence
    from harness.sequence_backend import SequenceBackend
    from harness.state import write_json

    for n, dataset in enumerate(("porto", "chengdu")):
        root = sequence.source_dir(tmp_path, SimpleNamespace(model="TrajBERT", dataset=dataset))
        root.mkdir(parents=True)
        np.savez(root / f"TrajBERT_{dataset}_train.npz", traj=np.full((100, 2, 4), n))

    def train(self, exp_id, sessions, overrides):
        folder = self.state.root / "artifacts/experiments" / exp_id
        config = self.model_configuration(overrides)
        metric = {"MAE": 1. if config["ao_loss"] == "huber" else 2.}
        write_json(folder / "model.json", config)
        write_json(folder / "validation.json", metric)
        write_json(folder / "split_info.json", dict(lr_usage=dict(schedule="constant", changes=0,
                   updates=3, first_rates=[.001], last_rates=[.001], history=[])))
        (folder / "weights.pt").write_bytes(b"mock")
        return metric, {}, {k: self.state.relative(folder / v) for k, v in
            dict(model_config="model.json", validation="validation.json",
                 split_info="split_info.json", weights="weights.pt").items()}

    def score(harness, suite, case, source, **kw):
        assert suite.purpose == "diagnosis"
        write_json(harness.state.root / "outer_metrics.json",
                   {r.exp_id: r.validation for r in harness.state.records})

    seen = []
    def complete(self, messages, tools, turn, timeout):
        payload = json.loads(messages[-1]["content"])
        name = tools[0]["name"]
        if name == "publish_cognition":
            assert self.model == "strong"
            assert any(c.get("lr_changes_by_seed") for c in payload["evidence"].values())
            eid = next(k for k,v in payload["evidence"].items() if (v["gain"] or 0) > 0)
            return ToolCall(name, dict(rules=[dict(kind="strategy", bottleneck="optimization",
                when="coordinate outliers", advice="try Huber", reconsider_if="errors regress",
                evidence_ids=[eid])], open_questions=["Does lr matter?"]))
        if name == "plan_experiments":
            assert self.model == "strong" and payload["agenda"]["previous_cognition"]["rules"]
            assert payload["recent_lr_usage"][-1]["lr_usage"]["changes"] == 0
            i = payload["next_index"]
            if i:
                assert payload["completed"][-1]["lr_usage"]
            return ToolCall(name, dict(reflection="screen", experiments=[
                dict(purpose="explore", parent=0, overrides=dict(learning_rate=.0001+i*.00001) if i else {},
                     hypothesis="check lr", expected_gain=.01, budget_assessment="screen")]))
        assert self.model == "fast"
        if "excluded_edits" in payload:
            return ToolCall("try_parameters", dict(overrides=dict(learning_rate=.0001*len(payload["excluded_edits"])),
                                                   reason="branch"))
        memory = payload.get("retrieved_experience") or {}
        args = dict(overrides=dict(ao_loss="huber"), reason="robust")
        if memory.get("unverified_transfer"):
            seen.append(bool(memory.get("cognition")))
        if memory.get("require_reflection"):
            rule = memory["cognition"][0]
            args["reflection"] = dict(observation="baseline", bottleneck="optimization", pruned_axes=[],
                                      next_hypothesis="reduce errors", expected_gain=.01, rule_ids=[rule["id"]])
        return ToolCall("try_parameters", args)

    monkeypatch.setattr(SequenceBackend, "train", train)
    monkeypatch.setattr(sequence, "score", score)
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)
    args = ["evolve", "--model", "TrajBERT", "--llm-model", "fast", "--llm-base-url", "http://localhost:9999/v1",
            "--data-root", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--training-algorithms",
            "--search-turns", "1", "--rounds", "1", "--no-final-test"]
    assert cli.main(args + ["--dataset", "porto", "--cognition", "--reflection", "--active-planning",
                            "--outer-llm-model", "strong"]) == 0
    study, = (tmp_path / "out/memory-v30.10").iterdir()
    saved = json.loads((study / "round-01/cognition.json").read_text())
    assert saved["lifecycle"]
    assert (study / "round-01/interaction_coverage.json").exists()
    rows = json.loads((study / "round-01/experiments.json").read_text())["rows"]
    assert rows and rows[0]["trial_training"]["lr_usage"]["updates"] == 3
    assert rows[0]["parent_training"]["lr_usage"]["changes"] == 0
    assert sum(r["citations"] for r in saved["feedback"].values()) == 3
    assert cli.main(args + ["--dataset", "chengdu", "--transfer-from", str(study)]) == 0
    assert set(seen) == {False, True}
    report, = tmp_path.rglob("transfer_report.json")
    audit = json.loads(report.read_bytes())
    assert audit["valid"] and set(audit["arms"]) == {"A", "B", "BG", "C"}
    assert audit["arms"]["C"]["efficiency"]["inner_best_at_k"]
    assert "negative_rate" in audit["paired_validation"]["C-A"]
    from traj_rsi.frozen_rounds import audit_transfer
    root = report.parent
    snapshot = root / "round-00/distilled_memory.json"
    comparison = json.loads((root / "frozen_eval/round-00/comparison.json").read_bytes())
    comparison["arms"]["B"]["report"] = comparison["arms"]["A"]["report"]
    target = Suite.model_validate_json((root / "frozen_eval/suite.json").read_bytes())
    with pytest.raises(ValueError, match="Transfer injection mismatch"):
        audit_transfer(root, target, {"B": snapshot}, comparison["arms"], comparison["paired_gains"])
    assert not json.loads(report.read_bytes())["valid"]
    transfer_dirs = [p for p in (tmp_path / "out/memory-v30.10").iterdir() if p != study]
    assert len(transfer_dirs) == 1
    transfer_cmp = json.loads((transfer_dirs[0] / "frozen_eval/round-00/comparison.json").read_text())
    assert set(transfer_cmp["arms"]) == {"A", "B", "BG", "C"}
    assert set(transfer_cmp["paired_gains"]) == {"B-A", "C-A", "C-B", "BG-A", "BG-B", "C-BG"}


@pytest.mark.parametrize("model,source,target,task,metric,higher", [
    ("TrajBERT", "porto", "chengdu", "Trajectory_Recovery", "MAE", False),
    ("STHR", "porto", "chengdu", "Travel_Time_Estimation", "MAE", False),
    ("S2TUL", "foursquare", "brightkite", "Trajectory_User_Linkage", "Acc@5", True),
    ("CACSR", "foursquare", "gowalla", "Trajectory_Representation", "Acc@5", True),
    ("MHSA", "geolife", "foursquare", "Next_Location_Prediction", "Acc@5", True),
])
def test_transfer_advice_preserves_avoid_and_filters_tested(model, source, target, task, metric, higher):
    from harness.cognition import transfer_advice
    from harness.schemas import Stage

    def entry(eid, changes, *, local=False, parent_lr=0.0003):
        return SimpleNamespace(
            experience_id=eid, stage=Stage.OPTIMIZE_PO,
            scope=SimpleNamespace(dataset="porto", model="TrajBERT", task="Trajectory_Recovery",
                                  metric="MAE", higher_is_better=False),
            conditions=dict(parent_config=dict(learning_rate=parent_lr, dropout=0.25)),
            action=dict(changes=changes), rule="tested edit",
            usage=dict(local_observation=local),
            support_statistics=lambda: dict(n=3, mean_all_gain=0.1),
        )

    e_pos1 = entry("e_pos1", [dict(parameter="learning_rate", before=0.0003, after=0.0006)], parent_lr=0.0003)
    e_pos_dup = entry("e_pos_dup", [dict(parameter="learning_rate", before=0.0003, after=0.0006)], parent_lr=0.0004)
    e_other = entry("e_other", [dict(parameter="dropout", before=0.25, after=0.1)], parent_lr=0.0003)
    e_local = entry("e_local", [dict(parameter="dropout", before=0.25, after=0.3)], local=True)
    store = SimpleNamespace(
        transfer=dict(source="porto", target="chengdu", city="Chengdu", protocol="proto-target"),
        distilled=[e_pos1, e_pos_dup, e_other, e_local],
        cognition=[
            dict(id="r1", kind="strategy", bottleneck="optimization", evidence_ids=["e_pos1"]),
            dict(id="r2", kind="avoid", bottleneck="saturation", evidence_ids=["e_local"]),
            dict(id="r3", kind="strategy", bottleneck="saturation", evidence_ids=["e_local"]),
        ],
    )
    memory = SimpleNamespace(
        stage=Stage.OPTIMIZE_PO, dataset="chengdu", city="Chengdu", model="TrajBERT",
        task="Trajectory_Recovery", metric="MAE", higher_is_better=False, protocol_sha256="proto-target",
    )
    parent = dict(learning_rate=0.0003, dropout=0.25)
    store.transfer.update(source=source, target=target, city=target)
    for item in store.distilled:
        item.scope = SimpleNamespace(dataset=source, model=model, task=task, metric=metric,
                                     higher_is_better=higher)
        item.conditions.update(protocol_sha256="source", seed=10, partition_sha256="old")
    memory = SimpleNamespace(**{**vars(memory), "dataset": target, "city": target, "model": model,
                                "task": task, "metric": metric, "higher_is_better": higher,
                                "seed": 20000, "partition_sha256": "new"})
    if model == "CACSR":
        parent["da_operator"] = "none"
        e_other.action["changes"] = [dict(parameter="da_operator", before="none", after="Ti-mask")]
    rules, examples = transfer_advice(store, memory, parent, tested=[parent])
    assert [r["id"] for r in rules] == ["r1", "r2"]
    # Duplicate action deduplicated, local_observation excluded from action examples.
    assert len(examples) == 2
    # Once learning_rate=0.0006 is already tested on target, it is filtered out.
    rules2, examples2 = transfer_advice(store, memory, parent,
                                        tested=[parent, dict(parent, learning_rate=0.0006)])
    assert [r["id"] for r in rules2] == ["r1", "r2"]
    assert len(examples2) == 1 and examples2[0]["action"] == e_other.action


def test_lifecycle_credit_and_retirement():
    from traj_rsi.cognition import lifecycle
    prior = [dict(id="x", grades=["B"], evidence_ids=["a"]), dict(id="y", grades=["B"], evidence_ids=["b"])]
    current = [dict(kind="strategy", bottleneck="capacity", when="small", grades=["A"], evidence_ids=["a"])]
    assert lifecycle(prior, current) == [dict(id="x", status="strengthened"), dict(id="y", status="retired")]
    assert current[0]["id"] == "x"


def test_inner_curve_handles_error_metrics_and_early_stop():
    from traj_rsi.frozen_rounds import efficiency
    cases = [dict(seed=10, po_trials=[dict(parent_validation=3, validation=2), dict(validation=4)])]
    result = efficiency(cases, False, 4)
    assert result["inner_best_at_k"] == [3, 2, 2, 2, 2]


def test_joint_cli_is_cacsr_only(monkeypatch, tmp_path):
    import cli
    from traj_rsi import workflow
    from harness import training_actions
    captured = []
    def prepare(args, selection):
        assert selection.mode == "po"
        suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
        suite = suite.model_copy(update=dict(model=selection.model, mode="po"))
        return suite, None, suite
    monkeypatch.setattr(workflow, "prepare_suites", prepare)
    original = Suite.model_validate
    def check(data, **kwargs):
        result = original(data, **kwargs)
        if result.cacsr_da:
            captured.append(training_actions.extend({"parameters": {}}, result))
        return result
    monkeypatch.setattr(Suite, "model_validate", check)
    args = ["evolve", "--mode", "joint", "--llm-model", "fake", "--data-root", str(tmp_path),
            "--llm-base-url", "http://localhost:9999/v1", "--training-algorithms"]
    # The dummy suite has no sealed arm and fails before any execution.
    assert cli.main(args + ["--model", "CACSR", "--dataset", "gowalla"]) != 0
    assert len(captured) >= 2 and "da_operator" in captured[0]["parameters"]
    assert cli.main(args + ["--model", "MHSA", "--dataset", "geolife"]) != 0


def test_transfer_final_test_scores_sealed_target_and_blocks_missing_memory(tmp_path, monkeypatch):
    import cli
    import numpy as np
    from eval_harness import sequence
    from harness.sequence_backend import SequenceBackend
    from harness.state import write_json
    from traj_rsi.final import evaluate as evaluate_final

    for n, dataset in enumerate(("porto", "chengdu")):
        root = sequence.source_dir(tmp_path, SimpleNamespace(model="TrajBERT", dataset=dataset))
        root.mkdir(parents=True)
        np.savez(root / f"TrajBERT_{dataset}_train.npz", traj=np.full((100, 2, 4), n))
        np.savez(root / f"TrajBERT_{dataset}_test.npz", traj=np.full((20, 2, 4), n + 10))

    def train(self, exp_id, sessions, overrides):
        folder = self.state.root / "artifacts/experiments" / exp_id
        config = self.model_configuration(overrides)
        metric = {"MAE": 1. if config["ao_loss"] == "huber" else 2.}
        write_json(folder / "model.json", config)
        write_json(folder / "validation.json", metric)
        write_json(folder / "split_info.json", dict(lr_usage=dict(schedule="constant", changes=0,
                   updates=3, first_rates=[.001], last_rates=[.001], history=[])))
        (folder / "weights.pt").write_bytes(b"mock")
        return metric, {}, {k: self.state.relative(folder / v) for k, v in
            dict(model_config="model.json", validation="validation.json",
                 split_info="split_info.json", weights="weights.pt").items()}

    scored_purposes = []

    def score(harness, suite, case, source, **kw):
        scored_purposes.append((suite.dataset, suite.purpose, case.seed))
        offset = 0.25 if suite.purpose == "final_test" else 0.0
        write_json(harness.state.root / "outer_metrics.json",
                   {r.exp_id: {"MAE": r.validation["MAE"] + offset, "RMSE": r.validation["MAE"] + offset}
                    for r in harness.state.records})

    def complete(self, messages, tools, turn, timeout):
        payload = json.loads(messages[-1]["content"])
        name = tools[0]["name"]
        if name == "publish_cognition":
            eid = next(k for k, v in payload["evidence"].items() if (v["gain"] or 0) > 0)
            return ToolCall(name, dict(rules=[dict(kind="strategy", bottleneck="optimization",
                when="coordinate outliers", advice="try Huber", reconsider_if="errors regress",
                evidence_ids=[eid])], open_questions=["Does lr matter?"]))
        if name == "plan_experiments":
            i = payload["next_index"]
            return ToolCall(name, dict(reflection="screen", experiments=[
                dict(purpose="explore", parent=0, overrides=dict(learning_rate=.0001 + i * .00001) if i else {},
                     hypothesis="check lr", expected_gain=.01, budget_assessment="screen")]))
        if "excluded_edits" in payload:
            return ToolCall("try_parameters", dict(overrides=dict(learning_rate=.0001 * len(payload["excluded_edits"])),
                                                   reason="branch"))
        memory = payload.get("retrieved_experience") or {}
        args = dict(overrides=dict(ao_loss="huber"), reason="robust")
        if memory.get("require_reflection"):
            rule = memory["cognition"][0]
            args["reflection"] = dict(observation="baseline", bottleneck="optimization", pruned_axes=[],
                                      next_hypothesis="reduce errors", expected_gain=.01, rule_ids=[rule["id"]])
        return ToolCall("try_parameters", args)

    monkeypatch.setattr(SequenceBackend, "train", train)
    monkeypatch.setattr(sequence, "score", score)
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)

    base_args = ["evolve", "--model", "TrajBERT", "--llm-model", "fast", "--llm-base-url", "http://localhost:9999/v1",
                 "--data-root", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--training-algorithms",
                 "--search-turns", "1", "--rounds", "1"]
    assert cli.main(base_args + ["--dataset", "porto", "--no-final-test", "--cognition", "--reflection",
                                 "--active-planning", "--outer-llm-model", "strong"]) == 0
    study, = (tmp_path / "out/memory-v30.10").iterdir()

    # Run transfer WITHOUT --no-final-test so it proceeds into sealed chengdu final evaluation.
    assert cli.main(base_args + ["--dataset", "chengdu", "--transfer-from", str(study),
                                 "--eval-search-turns", "1", "--final-search-turns", "1"]) == 0
    transfer_dir, = [p for p in (tmp_path / "out/memory-v30.10").iterdir() if p != study]
    wf = json.loads((transfer_dir / "workflow.json").read_text())
    assert wf["final_test_run"] is True
    final_cmp = json.loads((transfer_dir / "final/comparison.json").read_text())
    assert set(final_cmp["arms"]) == {"A", "B", "BG", "C"}
    assert final_cmp["paired_memory_seeds"] == [100, 101, 102]
    assert final_cmp["test_sha256"]
    assert all(v == 0 for v in final_cmp["arms"]["A"]["distilled_injections"].values())
    for arm in ("B", "BG", "C"):
        assert all(v > 0 for v in final_cmp["arms"][arm]["distilled_injections"].values())
        assert all(v["examples"] > 0 for v in final_cmp["arms"][arm]["transfer_injections"].values())
    assert all(v["cognition"] > 0 for v in final_cmp["arms"]["C"]["transfer_injections"].values())
    assert all(v["cognition"] == 0 for v in final_cmp["arms"]["B"]["transfer_injections"].values())
    # Confirm sealed chengdu test seeds (100, 101, 102) were actually scored for final_test.
    final_scored_seeds = {seed for ds, purpose, seed in scored_purposes if ds == "chengdu" and purpose == "final_test"}
    assert final_scored_seeds == {100, 101, 102}

    # Preflight must reject a transfer workflow whose frozen memory has no injectable source entries BEFORE opening test.
    bad = tmp_path / "bad_transfer"
    bad.mkdir()
    for p in transfer_dir.glob("*.json"):
        (bad / p.name).write_bytes(p.read_bytes())
    broken_mem = json.loads((bad / "distilled_memory.json").read_text())
    broken_mem["entries"] = []
    write_json(bad / "distilled_memory.json", broken_mem)
    bad_wf = json.loads((bad / "workflow.json").read_text())
    bad_wf["final_test_run"] = False
    bad_wf["freeze"]["distilled_memory"] = sequence.digest_json(broken_mem)
    write_json(bad / "workflow.json", bad_wf)
    with pytest.raises(ValueError, match="No injectable source transfer memory"):
        evaluate_final(SimpleNamespace(workflow=bad / "workflow.json", data_root=tmp_path,
                                       llm_base_url="http://localhost:9999/v1", resume=False))
    assert not (bad / "final").exists()
