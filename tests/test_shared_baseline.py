"""Exercise the real search lifecycle with small fake training artifacts and no API."""
from types import SimpleNamespace

import numpy as np
from eval_harness import runner, sequence
from harness.llm_provider import OfflineProvider
from harness.profile import load_catalog
from harness.schemas import TaskSpec, OptimizerPolicy
from traj_rsi.fork_audit import audit
from harness.sequence_backend import SequenceBackend
from harness.shared_baseline import BaselinePool
from harness.state import write_json
from traj_rsi.workflow import prepare_suites


def test_pool_shares_po_and_baseline_and_never_used_for_test(tmp_path, monkeypatch):
    model = "TrajBERT"
    task = TaskSpec(model=model, dataset="porto", city="Porto", mode="po", metric_name="MAE",
                    higher_is_better=False, task=load_catalog()["models"][model]["task"])
    args = SimpleNamespace(data_root=tmp_path, pilot=False, llm_model="offline", llm_tool_mode="auto",
                           llm_extra_body={}, backend="real", experience_retrieval=False,
                           llm_base_url=None, baseline_pool=BaselinePool())
    src = sequence.source_dir(tmp_path, task)
    src.mkdir(parents=True)
    np.savez(src / "TrajBERT_porto_train.npz", traj=np.zeros((100, 2, 4)))
    suite, _, final = prepare_suites(args, task)
    calls = []
    def train(self, exp_id, sessions, overrides):
        calls.append((self.config.seed, exp_id))
        directory = self.state.root / "artifacts/experiments" / exp_id
        metrics = {"MAE": {0.0003: 0.15, 0.0005: 0.1}.get(overrides.get("learning_rate"), 0.2)}
        write_json(directory / "model.json", self.model_configuration(overrides))
        write_json(directory / "validation.json", metrics)
        write_json(directory / "split_info.json", {})
        (directory / "weights.pt").write_bytes(str(len(calls)).encode())
        files = dict(model_config="model.json", validation="validation.json",
                     split_info="split_info.json", weights="weights.pt")
        return metrics, {}, {k: self.state.relative(directory / v) for k, v in files.items()}
    def score(harness, suite, case, source, *, skip_baseline=False):
        write_json(harness.state.root / "outer_metrics.json",
                   {r.exp_id: r.validation for r in harness.state.records if not skip_baseline or r.exp_id != "exp-001"})
    monkeypatch.setattr(SequenceBackend, "train", train)
    monkeypatch.setattr(sequence, "score", score)
    monkeypatch.setattr(runner, "OpenAICompatibleProvider", lambda *a: OfflineProvider(
        {}, {"default_proposals": [{"learning_rate": 0.0005}]}))
    def run(s, case):
        row = runner.run_case(args, s, case, src, tmp_path / "out", "test", "offline", None)
        assert row["status"] == "done", row["error"]
        return row
    first = run(suite, suite.cases[0])
    second = run(suite, suite.cases[0])
    assert second["baseline_reused"] and not first["baseline_reused"]
    assert first["baseline_weights_sha256"] == second["baseline_weights_sha256"]
    assert first["baseline_validation"] == second["baseline_validation"] == 0.2
    assert calls == [(10, "exp-001"), (10, "exp-002")]
    assert second["physical_train_calls"] == 0 and second["po_cache_hits"] == 1
    assert second["train_attempts"] == 1
    parent = OptimizerPolicy(policy_version="r")
    candidate = parent.model_copy(update={"policy_version": "c", "system_guidance": "Explore."})
    result = audit(args, suite, {"cases": [first]}, parent, candidate, tmp_path / "audit")
    assert result["summary"]["completed"] == 2, result
    assert result["summary"]["physical_train_calls"] == 0
    assert result["summary"]["logical_trials"] == 2
    assert all(item["rr_gap"] == item["gain_vs_r_mean"] == 0 for item in result["states"])
    assert result["states"][1]["C"]["tool"] == "finish_stage"
    # R2 explores a new value. C matches R1, so only R2 needs a physical training.
    initial = OptimizerPolicy(policy_version="initial-only", search_strategy={"initial": "conservative"})
    proposals = iter([0.0003, 0.0005])
    monkeypatch.setattr(runner, "OpenAICompatibleProvider", lambda *a: OfflineProvider(
        {}, {"default_proposals": [{"learning_rate": next(proposals)}]}))
    audit_result = audit(args, suite, {"cases": [first]}, parent, initial, tmp_path / "initial")
    assert audit_result["summary"]["states"] == 1
    assert audit_result["summary"]["physical_train_calls"] == 1
    state = audit_result["states"][0]
    assert state["same_as_R1"] and not state["same_as_R2"]
    assert state["gain_vs_R1"] == 0
    assert np.isclose(state["rr_gap"], 0.05)
    assert np.isclose(state["gain_vs_r_mean"], 0.025)
    assert not state["exceeds_rr_gap"]
    assert audit_result["summary"]["same_as_reference"] == 1
    assert audit_result["summary"]["exceeds_rr_gap"] == 0
    # C proposes the default value: an invalid action keeps the incumbent and still counts.
    default_rate = load_catalog()["models"][model]["parameters"]["learning_rate"]["default"]
    proposals = iter([0.0005, default_rate])
    monkeypatch.setattr(runner, "OpenAICompatibleProvider", lambda *a: OfflineProvider(
        {}, {"default_proposals": [{"learning_rate": next(proposals)}]}))
    invalid = audit(args, suite, {"cases": [first]}, parent, initial, tmp_path / "invalid")
    assert invalid["summary"]["completed"] == 1 and invalid["summary"]["excluded"] == 0, invalid
    assert invalid["summary"]["invalid_actions"] == {"R1": 0, "R2": 0, "C": 1}
    assert invalid["states"][0]["C"]["invalid"] == "po_no_change"
    assert np.isclose(invalid["states"][0]["gain_vs_r_mean"], -0.1)
    # A reference that builds on the best trial can be replayed at every turn.
    monkeypatch.setattr(runner, "OpenAICompatibleProvider", lambda *a: OfflineProvider(
        {}, {"default_proposals": [{"learning_rate": v} for v in (0.0003, 0.0005, 0.0007)]}))
    best = OptimizerPolicy(policy_version="best", po_parent_mode="best_overall")
    guided = best.model_copy(update={"policy_version": "guided", "system_guidance": "Explore."})
    origin = runner.run_case(args, suite, suite.cases[0], src, tmp_path / "out", "best", "offline", best)
    replay = audit(args, suite, {"cases": [origin]}, best, guided, tmp_path / "best")
    assert replay["summary"]["states"] == replay["summary"]["completed"] == 4, replay
    monkeypatch.setattr(runner, "OpenAICompatibleProvider", lambda *a: OfflineProvider(
        {}, {"default_proposals": [{"learning_rate": 0.0005}]}))
    assert not run(suite, suite.cases[1])["baseline_reused"]
    assert not run(final, final.cases[0])["baseline_reused"]
    args.baseline_pool = BaselinePool()
    assert not run(suite, suite.cases[0])["baseline_reused"]


def test_run_local_cohorts_are_compared_by_content(tmp_path):
    from harness.shared_baseline import data_digest
    (tmp_path / "val.csv").write_text("v")
    def run(name, rows, **changes):
        folder = tmp_path / name / "artifacts"
        folder.mkdir(parents=True)
        (folder / "train_subset.csv").write_text(rows)
        write_json(folder / "splits.json", {"validation_ids": [1], **changes, "files": {
            "train": str(folder / "train_subset.csv"), "val": str(tmp_path / "val.csv")}})
        return data_digest(folder / "splits.json")
    first = run("a", "x")
    assert run("b", "x") == first
    assert run("c", "y") != first
    assert run("d", "x", validation_ids=[2]) != first
