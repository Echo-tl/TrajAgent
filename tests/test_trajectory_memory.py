import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from eval_harness.suite import digest_json
from traj_rsi import trajectory_memory as tm


@pytest.fixture
def workspace():
    with TemporaryDirectory() as folder:
        yield Path(folder)


def test_retrieve_rejected_and_isolate_protocols(workspace, monkeypatch):
    suite = SimpleNamespace(
        model="TrajBERT", task="Trajectory_Recovery", dataset="porto", city="Porto", metric_name="MAE",
        higher_is_better=False, cases=[SimpleNamespace(case_id=str(n), partition=SimpleNamespace(sha256="P"),
                                                       seed=n) for n in (10, 11)])
    suite.model_dump = lambda mode: {"model": suite.model, "dataset": suite.dataset}
    report = dict(protocol_sha256="runtime", suite_config_sha256=digest_json(suite.model_dump("json")),
                  suite_purpose="diagnosis", llm_model="offline", backend="mock", version="v1")
    path = workspace / "report.json"
    db = workspace / "memory.sqlite3"
    memory = tm.TrajectoryMemory(db, suite, report, 1)

    def extract(root, case, *args):
        return [dict(evaluation_id=report["evaluation_id"], scope=memory.task, suite_purpose="diagnosis", partition_sha256="P",
                     seed=int(case), stage="optimize_po", turn=1, tool="po", effective_changes=[],
                     augmentation=None, outcome="improved", gain=1)]

    monkeypatch.setattr(tm, "extract_run", extract)

    def record(index, scores, study="first"):
        report.update(evaluation_id=f"{study}-{index}", cases=[
            dict(case_id=str(seed), seed=seed, partition_sha256="P", status="done", run_id=str(seed),
                 baseline_validation=5, validation=score, training_failures=int(score is None))
            for seed, score in zip((10, 11), scores)])
        path.write_text(json.dumps(report))
        return memory.record(path, study, index, "candidate", False)

    first = record(1, [4, 3])
    assert memory.groups(first)[0]["category"] == "Positive"
    mixed = record(2, [5, 3])
    assert memory.groups(mixed)[0]["category"] == "Contrastive"
    assert not memory.groups(mixed)[0]["history"]
    current = record(3, [5, 5])
    group = memory.groups(current)[0]
    assert group["category"] == "Negative"
    assert [(h["seed"], h["round_index"], h["accepted"]) for h in group["history"]] == [(10, 1, 0), (11, 2, 0)]
    assert len(group["pairs"]) == 2
    assert not memory.groups(first)[0]["history"]  # No future evidence.
    later = record(1, [None, 5], "second")
    assert memory.groups(later)[0]["category"] == "Incomplete"
    assert memory.groups(later)[0]["history"][0]["study"] == "first"
    assert tm.TrajectoryMemory(db, suite, report, 3).groups(later)[0]["history"] == []
    report["suite_purpose"] = "final_test"
    with pytest.raises(ValueError):
        record(4, [4, 4])
    report["suite_purpose"] = "diagnosis"
    suite.model = "TERI"
    report["suite_config_sha256"] = digest_json(suite.model_dump("json"))
    assert tm.TrajectoryMemory(db, suite, report, 1).groups(current) == []
    with pytest.raises(ValueError):
        record(5, [4, 4])


def test_diagnosis_fallback(monkeypatch, workspace):
    memory = SimpleNamespace(groups=lambda _: [{"category": "Negative"}], task={}, delta=1)
    monkeypatch.setattr(tm, "call_proposer_llm", lambda *a, **kw: "invalid")
    result = tm.diagnose_rollouts(memory, "run", "offline", None, {}, workspace, 1)
    assert result["status"] == "evidence_only"
    assert result["evidence"]["groups"][0]["category"] == "Negative"
