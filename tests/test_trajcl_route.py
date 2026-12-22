import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eval_harness import sequence
from harness.profile import load_catalog, load_profile
from harness.selection import validate_catalog, validate_selection
from harness.sequence_backend import TrajCLBackend
from harness.sequence_train import score_saved
from harness.trajcl_data import (
    build_cell_vocab,
    fit_cellspace_bounds,
    read_retrieval_split,
    read_train_trajectories,
    read_validation_query_ids,
)
from harness.trajcl_train import train as train_trajcl


def _synthetic_trajcl_dir(tmp_path: Path) -> Path:
    root = tmp_path / "porto/TrajCL"
    root.mkdir(parents=True)
    rng = np.random.default_rng(7)

    def make_poly(idx: int):
        base_lon = -8.62 + (idx % 10) * 0.005
        base_lat = 41.14 + (idx // 10) * 0.004
        return [
            [round(base_lon + step * 0.0008 + float(rng.normal(0, 1e-5)), 6),
             round(base_lat + step * 0.0005 + float(rng.normal(0, 1e-5)), 6)]
            for step in range(24)
        ]

    with (root / "train.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trajectory_id", "TAXI_ID", "TIMESTAMP", "POLYLINE", "NUM_POINT"])
        for i in range(40):
            poly = make_poly(i)
            w.writerow([f"tr_{i}", str(i % 5), str(1372636800 + i * 60), json.dumps(poly), len(poly)])

    for split in ("val", "test"):
        n = 15
        perm = np.random.default_rng(42 if split == "val" else 99).permutation(n)
        pos = np.argsort(perm)
        polys = [make_poly(50 + i if split == "val" else 80 + i) for i in range(n)]
        with (root / f"{split}_queries.jsonl").open("w", encoding="utf8") as fq, \
             (root / f"{split}_gallery.jsonl").open("w", encoding="utf8") as fg, \
             (root / f"{split}_pairs.csv").open("w", encoding="utf8", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["query", "positive", "source_id"])
            for j in range(n):
                fq.write(json.dumps([j, polys[j][::2]]) + "\n")
                fg.write(json.dumps([j, polys[perm[j]][1::2]]) + "\n")
                w.writerow([j, int(pos[j]), f"{split}_{j}"])
    return root


def test_trajcl_catalog_and_selection():
    catalog = load_catalog()
    validate_catalog(catalog)
    for ds, city in (("porto", "Porto"), ("chengdu", "Chengdu")):
        profile, model_profile = load_profile("Trajectory_Retrieval", ds, "TrajCL", catalog, mode="po")
        assert profile["backend"] == "trajcl"
        assert profile["metric_name"] == "Hit@5"
        assert profile["higher_is_better"] is True
        payload = {
            "status": "runnable",
            "selection": {
                "task": "Trajectory_Retrieval",
                "dataset": ds,
                "city": city,
                "model": "TrajCL",
                "mode": "po",
                "metric_name": "Hit@5",
                "higher_is_better": True,
            },
        }
        assert validate_selection(catalog, payload, {"embedding_dim": 64, "trans_attention_head": 4}).status == "runnable"

    backend = TrajCLBackend(
        SimpleNamespace(
            task=SimpleNamespace(model="TrajCL", dataset="porto"),
            config=SimpleNamespace(epochs=2, early_stopping_patience=None),
            root=Path("."),
        ),
        None,
        profile,
        model_profile,
    )
    assert backend.model_configuration({"embedding_dim": 64})["embedding_dim"] == 64


def test_trajcl_data_and_single_outer_partition(tmp_path):
    root = _synthetic_trajcl_dir(tmp_path)
    qids = read_validation_query_ids(root / "val_queries.jsonl")
    assert qids == list(range(15))

    trajs = read_train_trajectories(root / "train.csv")
    assert len(trajs) == 40
    bounds = fit_cellspace_bounds(trajs)
    assert bounds[0] < bounds[2] and bounds[1] < bounds[3]

    part = sequence.partitions(root)
    assert len(part["evolve"]) == 1
    inner, outer = set(part["inner"]), set(part["evolve"][0])
    assert inner and outer and inner.isdisjoint(outer) and (inner | outer) == set(qids)

    q, g, pos = read_retrieval_split(
        root / "val_queries.jsonl",
        root / "val_gallery.jsonl",
        root / "val_pairs.csv",
        allowed_query_ids=part["inner"],
    )
    assert len(q) == len(inner) and len(g) == 15 and len(pos) == len(inner)


def test_trajcl_train_and_score_saved_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    root = _synthetic_trajcl_dir(tmp_path)
    work = tmp_path / "exp"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "trans_attention_head": 2,
        "trans_attention_dropout": 0.1,
        "trans_attention_layer": 1,
        "embedding_dim": 32,
        "epochs": 2,
        "early_stopping_patience": 2,
    }
    data = {
        "model": "TrajCL",
        "dataset": "porto",
        "files": {
            "train": str(root / "train.csv"),
            "val_queries": str(root / "val_queries.jsonl"),
            "val_gallery": str(root / "val_gallery.jsonl"),
            "val_pairs": str(root / "val_pairs.csv"),
        },
        "validation_ids": list(range(9)),
        "sample_sequences": None,
    }
    train_trajcl(data, cfg, "cpu", weights=True)

    val_metrics = json.loads((work / "validation.json").read_text(encoding="utf8"))
    split_info = json.loads((work / "split_info.json").read_text(encoding="utf8"))
    assert 0.0 <= val_metrics["Hit@5"] <= 1.0
    assert val_metrics["MeanRank"] >= 1.0
    assert split_info["epochs_run"] == 2
    assert (work / "weights.pt").is_file()

    outer_metrics = score_saved({**data, "validation_ids": list(range(9, 15))}, cfg, "cpu", 0, work / "weights.pt", final=False)
    assert 0.0 <= outer_metrics["Hit@5"] <= 1.0

    final_files = {
        **data["files"],
        "test_queries": str(root / "test_queries.jsonl"),
        "test_gallery": str(root / "test_gallery.jsonl"),
        "test_pairs": str(root / "test_pairs.csv"),
    }
    test_metrics = score_saved({**data, "files": final_files}, cfg, "cpu", 0, work / "weights.pt", final=True)
    assert 0.0 <= test_metrics["Hit@5"] <= 1.0


def test_batch_encoding_matches_the_reference_functions():
    """The vectorized input pipeline must give exactly the values of the per-point functions."""
    from types import SimpleNamespace
    import numpy as np
    from harness import trajcl_data as data

    rng = np.random.default_rng(0)
    trajs = [np.cumsum(rng.normal(0, 80, (n, 2)), axis=0) for n in (2, 3, 7, 60, 200)]
    x_min, y_min, x_max, y_max = data.fit_cellspace_bounds(trajs[:4])
    space = SimpleNamespace(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, x_unit=100, y_unit=100,
                            y_size=int(np.ceil((y_max - y_min) / 100)), x_size=int(np.ceil((x_max - x_min) / 100)))
    space.get_cellid_by_point = lambda x, y: (int(x - x_min) // 100) * space.y_size + int(y - y_min) // 100
    vocab = {int(c): i for i, c in enumerate(np.unique(data.clamped_cells(trajs[3], space)[1]))}
    unknown = len(vocab)
    items = [(data.PreparedTrajectory(t, space, vocab, unknown), keep)
             for t, keep in zip(trajs, (None, None, slice(2, 6), np.arange(0, 60, 2), None))]
    cells, spatial, lengths = data.encode_batch(items, space, unknown)
    for column, (traj, (_, keep)) in enumerate(zip(trajs, items)):
        ids, points = data.merc2cell_clamped((traj if keep is None else traj[keep]).tolist(), space)
        n = len(ids)
        assert lengths[column] == n
        assert cells[:n, column].tolist() == [vocab.get(i, unknown) for i in ids]
        assert (cells[n:, column] == unknown).all() and not spatial[n:, column].any()
        np.testing.assert_allclose(spatial[:n, column], data.generate_spatial_features(points, space), rtol=0, atol=1e-7)
