import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eval_harness import sequence
from harness.mmstged_data import build_recovery_graph_state, encode_sparse_routes, read_routes
from harness.mmstged_train import train as train_mmstged
from harness.mobilitygpt_data import build_rcm_state, encode_trajectories, read_trajectories
from harness.mobilitygpt_train import train as train_mobilitygpt
from harness.profile import load_catalog, load_profile
from harness.schemas import TaskSpec
from harness.selection import validate_catalog, validate_selection
from harness.sequence_backend import MMSTGEDBackend, MobilityGPTBackend
from harness.sequence_train import score_saved
from traj_rsi.workflow import prepare_suites


def _synthetic_road_network_dir(tmp_path: Path, city: str = "porto") -> Path:
    root = tmp_path / f"dataset/input_format/{city}/MulTTTE"
    net = root / f"network-{city}"
    net.mkdir(parents=True)
    nodes = {str(i): (-8.65 + 0.002 * i, 41.15 + 0.001 * i, 3.0) for i in range(15)}
    highways = ["primary", "secondary", "residential", "trunk"]
    edges = {i: [highways[i % len(highways)], 120.0 + 25.0 * (i % 4), str(i), str(i + 1)] for i in range(14)}
    with (net / f"{city}_edges_new_simplify.pkl").open("wb") as stream:
        pickle.dump(edges, stream)
    with (net / f"{city}_nodes_new.pkl").open("wb") as stream:
        pickle.dump(nodes, stream)

    def make_rows(start_id: int, count: int):
        rows = []
        for idx in range(count):
            start_e = idx % 6
            links = list(range(start_e, start_e + 7))
            day = idx % 7
            doy = 100 + (idx % 30)
            minute = (idx * 23) % 1440
            tt = 200 + 15 * idx
            rows.append([start_id + idx, links, day, doy, minute, tt])
        return np.asarray(rows, dtype=object)

    np.save(root / "train.npy", make_rows(1000, 32))
    np.save(root / "val.npy", make_rows(2000, 10))
    np.save(root / "test.npy", make_rows(3000, 8))
    return root


def test_mmstged_catalog_selection_and_divisibility():
    catalog = load_catalog()
    validate_catalog(catalog)
    for dataset, city in (("porto", "Porto"), ("chengdu", "Chengdu")):
        profile, model_profile = load_profile("Trajectory_Recovery", dataset, "MM-STGED", catalog, mode="po")
        assert profile["backend"] == "mmstged"
        assert profile["metric_name"] == "Acc@1"
        assert profile["higher_is_better"] is True
        payload = {
            "status": "runnable",
            "selection": {
                "task": "Trajectory_Recovery",
                "dataset": dataset,
                "city": city,
                "model": "MM-STGED",
                "mode": "po",
                "metric_name": "Acc@1",
                "higher_is_better": True,
            },
        }
        assert validate_selection(catalog, payload, {"hidden_dim": 256, "num_heads": 4, "top_K": 10}).status == "runnable"

    backend = MMSTGEDBackend(
        SimpleNamespace(
            task=SimpleNamespace(model="MM-STGED", dataset="porto"),
            config=SimpleNamespace(epochs=2, early_stopping_patience=None),
            root=Path("."),
        ),
        None,
        profile,
        model_profile,
    )
    with pytest.raises(ValueError, match="divisible"):
        backend.model_configuration({"hidden_dim": 30, "num_heads": 4})


def test_mobilitygpt_catalog_selection_and_divisibility():
    catalog = load_catalog()
    validate_catalog(catalog)
    for dataset, city in (("porto", "Porto"), ("chengdu", "Chengdu")):
        profile, model_profile = load_profile("Trajectory_Generation", dataset, "MobilityGPT", catalog, mode="po")
        assert profile["backend"] == "mobilitygpt"
        assert profile["metric_name"] == "Acc@1"
        assert profile["higher_is_better"] is True
        payload = {
            "status": "runnable",
            "selection": {
                "task": "Trajectory_Generation",
                "dataset": dataset,
                "city": city,
                "model": "MobilityGPT",
                "mode": "po",
                "metric_name": "Acc@1",
                "higher_is_better": True,
            },
        }
        assert validate_selection(catalog, payload, {"n_embd": 64, "n_head": 4, "dropout": 0.2}).status == "runnable"

    backend = MobilityGPTBackend(
        SimpleNamespace(
            task=SimpleNamespace(model="MobilityGPT", dataset="porto"),
            config=SimpleNamespace(epochs=2, early_stopping_patience=None),
            root=Path("."),
        ),
        None,
        profile,
        model_profile,
    )
    with pytest.raises(ValueError, match="divisible"):
        backend.model_configuration({"n_embd": 30, "n_head": 4})


def test_mmstged_train_score_saved_and_evolve_suites(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    root = _synthetic_road_network_dir(tmp_path, "porto")
    edges = root / "network-porto/porto_edges_new_simplify.pkl"
    nodes = root / "network-porto/porto_nodes_new.pkl"

    train_routes = read_routes(root / "train.npy")
    state = build_recovery_graph_state(edges, nodes, train_routes)
    assert state["num_links"] == 14
    assert len(encode_sparse_routes(train_routes, state)) == 32

    work = tmp_path / "exp_mmstged"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "hidden_dim": 32,
        "num_layers": 1,
        "num_heads": 4,
        "top_K": 5,
        "coord_loss_weight": 0.2,
        "dropout": 0.5,
        "batch_size": 16,
        "lr": 0.005,
        "epochs": 2,
        "early_stopping_patience": 2,
    }
    files = {
        "train": str(root / "train.npy"),
        "val": str(root / "val.npy"),
        "edges": str(edges),
        "nodes": str(nodes),
    }
    data = {
        "model": "MM-STGED",
        "dataset": "porto",
        "files": files,
        "validation_ids": [2000, 2001, 2002, 2003, 2004, 2005],
        "sample_sequences": None,
    }
    train_mmstged(data, cfg, "cpu", weights=True)

    val_metrics = json.loads((work / "validation.json").read_text(encoding="utf8"))
    split_info = json.loads((work / "split_info.json").read_text(encoding="utf8"))
    assert 0.0 <= val_metrics["Acc@1"] <= 1.0
    assert 0.0 <= val_metrics["Recall"] <= 1.0
    assert 0.0 <= val_metrics["Precision"] <= 1.0
    assert 0.0 <= val_metrics["F1"] <= 1.0
    assert 0.0 <= val_metrics["Acc@5"] <= 1.0
    assert val_metrics["MAE"] >= 0.0
    assert split_info["epochs_run"] == 2
    assert (work / "weights.pt").is_file()

    outer_data = {**data, "validation_ids": [2006, 2007, 2008, 2009]}
    outer_metrics = score_saved(outer_data, cfg, "cpu", 0, work / "weights.pt", final=False)
    assert 0.0 <= outer_metrics["Acc@1"] <= 1.0

    final_data = {**data, "files": {**files, "test": str(root / "test.npy")}}
    test_metrics = score_saved(final_data, cfg, "cpu", 0, work / "weights.pt", final=True)
    assert 0.0 <= test_metrics["Acc@1"] <= 1.0

    task = TaskSpec(
        model="MM-STGED",
        dataset="porto",
        city="Porto",
        task="Trajectory_Recovery",
        mode="po",
        metric_name="Acc@1",
        higher_is_better=True,
    )
    args = SimpleNamespace(
        data_root=tmp_path,
        pilot=False,
        llm_model="offline",
        llm_tool_mode="auto",
        llm_extra_body={},
    )
    evolve, selection, _ = prepare_suites(args, task)
    assert evolve == selection and len(evolve.cases) == 3
    sequence.verify(root, evolve)
    assert sequence.held_out_file("MM-STGED", "porto") == "test.npy"


def test_mobilitygpt_train_score_saved_and_evolve_suites(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    root = _synthetic_road_network_dir(tmp_path, "porto")
    edges = root / "network-porto/porto_edges_new_simplify.pkl"
    nodes = root / "network-porto/porto_nodes_new.pkl"

    train_trajs = read_trajectories(root / "train.npy")
    state = build_rcm_state(edges, train_trajs)
    assert state["num_links"] == 14
    assert len(encode_trajectories(train_trajs, state["num_links"])) == 32

    work = tmp_path / "exp_mobilitygpt"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "n_embd": 32,
        "n_head": 4,
        "n_layer": 2,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "batch_size": 16,
        "lr": 0.005,
        "epochs": 2,
        "early_stopping_patience": 2,
    }
    files = {
        "train": str(root / "train.npy"),
        "val": str(root / "val.npy"),
        "edges": str(edges),
        "nodes": str(nodes),
    }
    data = {
        "model": "MobilityGPT",
        "dataset": "porto",
        "files": files,
        "validation_ids": [2000, 2001, 2002, 2003, 2004, 2005],
        "sample_sequences": None,
    }
    train_mobilitygpt(data, cfg, "cpu", weights=True)

    val_metrics = json.loads((work / "validation.json").read_text(encoding="utf8"))
    split_info = json.loads((work / "split_info.json").read_text(encoding="utf8"))
    assert 0.0 <= val_metrics["Acc@1"] <= 1.0
    assert 0.0 <= val_metrics["BranchAcc@1"] <= 1.0
    assert 0.0 <= val_metrics["Acc@5"] <= 1.0
    assert 0.0 <= val_metrics["ValidRate"] <= 1.0
    assert split_info["epochs_run"] == 2
    assert (work / "weights.pt").is_file()

    outer_data = {**data, "validation_ids": [2006, 2007, 2008, 2009]}
    outer_metrics = score_saved(outer_data, cfg, "cpu", 0, work / "weights.pt", final=False)
    assert 0.0 <= outer_metrics["Acc@1"] <= 1.0

    final_data = {**data, "files": {**files, "test": str(root / "test.npy")}}
    test_metrics = score_saved(final_data, cfg, "cpu", 0, work / "weights.pt", final=True)
    assert 0.0 <= test_metrics["Acc@1"] <= 1.0

    task = TaskSpec(
        model="MobilityGPT",
        dataset="porto",
        city="Porto",
        task="Trajectory_Generation",
        mode="po",
        metric_name="Acc@1",
        higher_is_better=True,
    )
    args = SimpleNamespace(
        data_root=tmp_path,
        pilot=False,
        llm_model="offline",
        llm_tool_mode="auto",
        llm_extra_body={},
    )
    evolve, selection, _ = prepare_suites(args, task)
    assert evolve == selection and len(evolve.cases) == 3
    sequence.verify(root, evolve)
    assert sequence.held_out_file("MobilityGPT", "porto") == "test.npy"
