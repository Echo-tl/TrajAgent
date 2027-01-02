import csv
import json
from types import SimpleNamespace

import pytest
import torch

from eval_harness import sequence
from harness.profile import load_catalog, load_profile, parameter_groups
from harness.s2tul_data import prepare
from harness.s2tul_train import train
from harness.schemas import TaskSpec
from harness.selection import validate_selection
from harness.sequence_train import score_saved
from traj_rsi.workflow import prepare_suites
from UniEnv.model_lib.S2TUL.model import Graph, incidence


def test_graph_matches_dense_normalized_visit_overlap():
    x = incidence([["a", "a", "b"], ["b", "c"], ["b"]], {"a": 0, "b": 1, "c": 2}, "cpu")
    graph = Graph(x)
    adj = x.to_dense() @ x.to_dense().T
    norm = adj.sum(1).rsqrt()
    expected = norm[:, None] * adj * norm
    assert torch.allclose(graph.propagate(torch.eye(3)), expected)
    q = incidence([["unknown"]], {"a": 0, "b": 1, "c": 2}, "cpu")
    assert not graph.propagate(torch.eye(3), q).any()


@pytest.mark.parametrize("dataset,city", [("foursquare", "NewYork"), ("brightkite", "Unknown")])
@pytest.mark.parametrize("actions", [False, True])
def test_s2tul_route(tmp_path, monkeypatch, actions, dataset, city):
    monkeypatch.chdir(tmp_path)
    task = TaskSpec(task="Trajectory_User_Linkage", dataset=dataset, city=city, model="S2TUL",
                    mode="po", metric_name="Acc@5", higher_is_better=True)
    payload = dict(status="runnable", selection=task.model_dump(exclude={"request"}))
    validate_selection(load_catalog(), payload, {"hidden_size": 16})
    with pytest.raises(ValueError):
        validate_selection(load_catalog(), payload, {"spatio": 400})
    profile, model = load_profile(task.task, dataset, task.model, mode="po")
    assert profile["backend"] == "s2tul"
    assert "lr" in parameter_groups(model)["optimization"]
    root = sequence.source_dir(tmp_path, task)
    root.mkdir(parents=True)
    for role in ("train", "val", "test"):
        with (root / (role + ".csv")).open("w", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(["user_id", "session_id", "poi_id"])
            for u in range(8):
                for s in range(2):
                    rows.writerows([[u, role + str(s), p] for p in (u, "shared", u)])
    args = SimpleNamespace(data_root=tmp_path, pilot=False, llm_model="offline",
                           llm_tool_mode="auto", llm_extra_body={})
    diagnosis, selection, final = prepare_suites(args, task)
    for suite in (diagnosis, selection, final):
        assert sequence.nested_validation(suite)
        sequence.verify(root, suite)
    outer = diagnosis.cases[0].partition.user_ids
    inner = sequence.partitions(root, task.model)["inner"]
    assert len(inner) == 9 and len(outer) == 7 and not set(inner).intersection(outer)
    cfg = {k: v["default"] for k, v in model["parameters"].items()}
    cfg.update(epochs=2)
    data = dict(model="S2TUL", validation_ids=inner, files={s: root / (s + ".csv") for s in ("train", "val")})
    if actions:
        cfg.update(ao_optimizer="adamw", ao_loss="focal", ao_schedule="cosine")
    train(data, cfg, "cpu", True)
    if actions:
        usage = json.loads((tmp_path / "split_info.json").read_text())["lr_usage"]
        assert usage["changes"] == 1 and usage["updates"] == 2
    assert not (tmp_path / "test.json").exists()
    checkpoint = tmp_path / "weights.pt"
    assert score_saved(data, cfg, "cpu", 42, checkpoint, False) == json.loads((tmp_path / "validation.json").read_text())
    assert 0 <= score_saved(dict(data, validation_ids=outer), cfg, "cpu", 42, checkpoint, False)["Acc@5"] <= 1
    data["files"]["test"] = root / "test.csv"
    assert 0 <= score_saved(data, cfg, "cpu", 42, checkpoint, True)["Acc@5"] <= 1
    assert len(inner) + len(outer) == 16
    with pytest.raises(ValueError, match="overlap"):
        train(dict(data, files={"train": root / "train.csv", "val": root / "train.csv"}), cfg, "cpu", False)
