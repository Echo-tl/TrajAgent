"""Exercise the real search lifecycle with small fake training artifacts and no API."""
from types import SimpleNamespace

import numpy as np
from eval_harness import runner, sequence
from harness.llm_provider import OfflineProvider
from harness.profile import load_catalog
from harness.schemas import TaskSpec
from harness.sequence_backend import SequenceBackend
from harness.shared_baseline import BaselinePool
from harness.state import write_json
from traj_rsi.workflow import prepare_suites


def test_pool_is_limited_to_baseline_and_never_used_for_test(tmp_path, monkeypatch):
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
        metrics = {"MAE": 0.1 if overrides else 0.2}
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
    assert calls == [(10, "exp-001"), (10, "exp-002"), (10, "exp-002")]
    assert not run(suite, suite.cases[1])["baseline_reused"]
    assert not run(final, final.cases[0])["baseline_reused"]
    args.baseline_pool = BaselinePool()
    assert not run(suite, suite.cases[0])["baseline_reused"]
