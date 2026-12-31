"""Frozen diagnostics and offline 30.8 catalog replay."""
from types import SimpleNamespace
import pytest

from eval_harness.suite import Suite, digest_json, digest_file
from harness.experience import ExperienceMemory, Stage
from harness.policy_registry import read_json
from harness.state import write_json
from traj_rsi import frozen_rounds as fr
from traj_rsi.distill import distill
from test_memory_v30 import observations


def test_ranking_and_cross_state_prompt():
    rows = observations()
    entry, = distill(rows)
    entry.evidence_grade = "B"
    weak = entry.model_copy(deep=True)
    weak.experience_id += "-interaction"
    weak.usage.update(interaction_id="i", direction_reliability=.01)
    weak.action["changes"][0]["after"] = 96
    store = ExperienceMemory()
    store.distilled = [weak, entry]
    memory = SimpleNamespace(**entry.scope.model_dump(), metric_name="score",
        stage=Stage.OPTIMIZE_PO, problem_type="continue", parent_augmentation=None,
        turn=1, consecutive_non_improvements=0, last_error_type=None,
        repeated_action=False, attempts=[], last_action=None)
    hits = store.retrieve(memory, triggers=[], parent_config=rows[0]["parent_config"])
    assert hits[0].experience_id == entry.experience_id
    current = {"width": 32, "lr": .002}
    item = store.retrieve(memory, triggers=[], parent_config=current)[0].prompt_item()
    assert item["action_specificity"] == "concrete"
    assert item.get("applicability_type") != "exact"
    match = item["retrieval_match"]
    assert match["state_match"] == "cross_state" and match["evidence_scope"] == "reference_only"
    assert match["parent_diff"] == {"lr": {"observed": .001, "current": .002}}


def test_replay_four_rounds(tmp_path, monkeypatch):
    root = tmp_path / "1231"
    args = SimpleNamespace(reuse_rounds=root, eval_search_turns=1, check_rounds=False,
        output_dir=tmp_path / "output", data_root=tmp_path, llm_base_url="mock", gpu_id=None, parallel=1)
    for i in range(4):
        folder = root / "MHSA" / "rounds" / f"round-{i:02d}"
        suite = Suite(suite_id="MHSA-diagnosis-v2", purpose="diagnosis", mode="po",
            task="z", dataset="x", city="y", model="MHSA", metric_name="score",
            higher_is_better=True, data_sha256="a"*64, llm_model="test", llm_tool_mode="auto",
            llm_extra_body={}, screen_turns=4,
            budget=dict(epochs=20, early_stopping_patience=5, stage_turns=4, threads=4, timeout_seconds=None, total_seconds=None),
            cases=[dict(case_id="search", seed=10+i,
                        partition=dict(user_ids=[1], sha256=digest_json([1])))])
        write_json(folder / "suite.json", suite.model_dump(mode="json"))
        write_json(folder / "budget.json", dict(round=i))
        for name in ("distilled", "evolved"):
            write_json(folder / (name+".json"), dict(schema_version=1, status="gated_online", entries=[]))
    before = {p: digest_file(p) for p in root.rglob("*.json")}
    calls = []

    def fake_run(options, policy):
        frozen = Suite.model_validate(read_json(options.suite))
        assert frozen.purpose == "diagnosis" and frozen.screen_turns == frozen.budget.stage_turns == 1
        assert frozen.training_protocol() == suite.training_protocol()
        calls.append(options.distilled_experiences)
        assert options.experience_retrieval == (calls[-1] is not None)
        return dict(cases=[dict(seed=c.seed, status="done", validation_metrics={"score": .5},
            validation=.5, retrieval_hits=0, po_trials=[{}], physical_train_calls=2)
            for c in frozen.cases]), options.output_dir

    monkeypatch.setattr(fr, "evaluate_suite", fake_run)
    assert fr.replay(args) == 0
    assert len(calls) == 9 and calls.count(None) == 1
    assert {p: digest_file(p) for p in root.rglob("*.json")} == before
    curve, = args.output_dir.rglob("curve.json")
    assert len(read_json(curve)["rounds"]) == 4
    args.resume = curve.parents[1]
    assert fr.replay(args) == 0 and len(calls) == 9
    write_json(folder / "budget.json", dict(round=8))
    with pytest.raises(ValueError, match="Inconsistent"):
        fr.replay(args)
    assert len(calls) == 9
