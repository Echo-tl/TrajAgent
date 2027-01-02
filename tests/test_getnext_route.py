import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import cli
from eval_harness import sequence
from harness import splits
from harness.getnext_data import build_training_graph, encode_sessions, read_sessions, read_validation_users
from harness.getnext_train import train as train_getnext
from harness.profile import load_catalog, load_profile
from harness.selection import validate_catalog, validate_selection
from harness.sequence_backend import GETNextBackend
from harness.sequence_train import score_saved


def _write_checkin_csv(path: Path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "session_id", "utc_time", "poi_id", "longitude", "latitude", "category"])
        writer.writerows(rows)


def _synthetic_checkin_dir(tmp_path: Path) -> Path:
    root = tmp_path / "foursquare/NYC"
    root.mkdir(parents=True)
    train_rows = []
    val_rows = []
    test_rows = []
    pois = [
        ("p0", -73.99, 40.73, "Cafe"),
        ("p1", -73.98, 40.74, "Park"),
        ("p2", -73.97, 40.75, "Office"),
        ("p3", -73.96, 40.76, "Gym"),
        ("p4", -73.95, 40.77, "Shop"),
        ("p5", -73.94, 40.78, "Food"),
    ]
    for user in range(1, 11):
        for day in range(1, 4):
            sid = f"{user}_2012-04-0{day}"
            for step in range(4):
                poi, lon, lat, cat = pois[(user + day + step) % len(pois)]
                train_rows.append([user, sid, f"2012-04-0{day}T{step + 8:02d}:00:00Z", poi, lon, lat, cat])
        val_sid = f"{user}_2012-04-04"
        for step in range(3):
            poi, lon, lat, cat = pois[(user + step) % len(pois)]
            val_rows.append([user, val_sid, f"2012-04-04T1{step}:00:00Z", poi, lon, lat, cat])
        # Unseen POI in val must be ignored without entering training graph
        val_rows.append([user, val_sid, "2012-04-04T15:00:00Z", "p_unseen_val", -73.90, 40.70, "UnseenCat"])
        test_sid = f"{user}_2012-04-05"
        for step in range(3):
            poi, lon, lat, cat = pois[(user + step + 1) % len(pois)]
            test_rows.append([user, test_sid, f"2012-04-05T1{step}:00:00Z", poi, lon, lat, cat])
    _write_checkin_csv(root / "train.csv", train_rows)
    _write_checkin_csv(root / "val.csv", val_rows)
    _write_checkin_csv(root / "test.csv", test_rows)
    return root


def test_getnext_catalog_and_selection():
    catalog = load_catalog()
    validate_catalog(catalog)
    profile, model_profile = load_profile("Next_Location_Prediction", "foursquare", "GETNext", catalog, mode="po")
    assert profile["backend"] == "getnext"
    assert profile["metric_name"] == "Acc@5"
    assert profile["higher_is_better"] is True
    assert "lr" in model_profile["parameters"]

    payload = {
        "status": "runnable",
        "selection": {
            "task": "Next_Location_Prediction",
            "dataset": "foursquare",
            "city": "NewYork",
            "model": "GETNext",
            "mode": "po",
            "metric_name": "Acc@5",
            "higher_is_better": True,
        },
    }
    assert validate_selection(catalog, payload, {"lr": 0.0005, "batch": 16}).status == "runnable"

    # Odd sum of embedding dims must be rejected by GETNextBackend
    backend = GETNextBackend(
        SimpleNamespace(
            task=SimpleNamespace(model="GETNext", dataset="foursquare"),
            config=SimpleNamespace(epochs=2, early_stopping_patience=None),
            root=Path("."),
        ),
        None,
        profile,
        model_profile,
    )
    with pytest.raises(ValueError, match="even"):
        backend.model_configuration({"poi-embed-dim": 17})


def test_getnext_graph_leakage_free_and_user_partitions(tmp_path):
    root = _synthetic_checkin_dir(tmp_path)
    val_users = read_validation_users(root / "val.csv")
    assert val_users == list(range(1, 11))

    train_sessions = read_sessions(root / "train.csv")
    graph = build_training_graph(train_sessions)
    assert "p_unseen_val" not in graph["poi2idx"]
    assert "UnseenCat" not in graph["cat2idx"]
    assert graph["num_pois"] == 6
    assert graph["num_users"] == 10

    val_sessions = read_sessions(root / "val.csv", allowed_users=[1, 2, 3])
    assert {u for u, _, _ in val_sessions} == {1, 2, 3}
    encoded_val = encode_sessions(val_sessions, graph["user2idx"], graph["poi2idx"], graph["poi2cat"])
    assert len(encoded_val) == 3

    part = sequence.partitions(root)
    inner = set(part["inner"])
    outer = set(part["evolve"][0])
    assert inner and outer
    assert inner.isdisjoint(outer)
    assert inner | outer == set(val_users)


@pytest.mark.parametrize("actions", [False, True])
def test_getnext_train_and_score_saved_roundtrip(tmp_path, monkeypatch, actions):
    pytest.importorskip("torch")
    root = _synthetic_checkin_dir(tmp_path)
    work = tmp_path / "exp"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "poi-embed-dim": 16,
        "user-embed-dim": 16,
        "time-embed-dim": 8,
        "cat-embed-dim": 8,
        "batch": 4,
        "lr": 0.005,
        "transformer-dropout": 0.1,
        "weight_decay": 0.0005,
        "epochs": 2,
        "early_stopping_patience": 2,
    }
    data = {
        "model": "GETNext",
        "dataset": "foursquare",
        "files": {"train": str(root / "train.csv"), "val": str(root / "val.csv")},
        "validation_ids": [1, 2, 3, 4, 5, 6],
        "sample_sequences": None,
    }
    if actions:
        cfg.update(ao_optimizer="adamw", ao_loss="smooth", ao_schedule="step", ao_balance="adaptive")
    train_getnext(data, cfg, "cpu", weights=True)

    val_metrics = json.loads((work / "validation.json").read_text(encoding="utf8"))
    split_info = json.loads((work / "split_info.json").read_text(encoding="utf8"))
    assert 0.0 <= val_metrics["Acc@5"] <= 1.0
    assert val_metrics["Recall@5"] == val_metrics["Acc@5"]
    assert split_info["epochs_run"] == 2
    if actions:
        usage = split_info["lr_usage"]
        assert usage["changes"] == 1 and usage["updates"] > 1
        assert len(usage["history"]) == usage["changes"] + 1
    else:
        assert "lr_usage" not in split_info
    assert (work / "weights.pt").is_file()

    outer_data = {**data, "validation_ids": [7, 8, 9, 10]}
    outer_metrics = score_saved(outer_data, cfg, "cpu", 0, work / "weights.pt", final=False)
    assert 0.0 <= outer_metrics["Acc@5"] <= 1.0

    final_data = {**data, "files": {**data["files"], "test": str(root / "test.csv")}}
    test_metrics = score_saved(final_data, cfg, "cpu", 0, work / "weights.pt", final=True)
    assert 0.0 <= test_metrics["Acc@5"] <= 1.0


def test_graph_attention_rows_match_upstream_attention_map():
    """The sparse row lookup must equal the full N x N map of the official module, including rows without edges."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from harness.getnext_train import GETNextWrapper, _load_upstream_model_module

    torch.manual_seed(0)
    n = 7
    x = torch.randn(n, 5)
    adjacency = torch.rand(n, n) * (torch.rand(n, n) > .5)
    adjacency[3] = 0
    attention = _load_upstream_model_module().NodeAttnMap(in_features=5, nhid=4)
    rows, columns = adjacency.nonzero(as_tuple=True)
    pointer = torch.cat([torch.zeros(1, dtype=torch.long), torch.bincount(rows, minlength=n).cumsum(0)])
    wh = x @ attention.W
    source = torch.tensor([3, 0, 6, 0, 3, 5])
    actual = GETNextWrapper.graph_attention_rows(
        SimpleNamespace(node_attn_model=attention, num_pois=n), source, wh @ attention.a[:4], wh @ attention.a[4:],
        pointer, columns, adjacency[rows, columns])
    torch.testing.assert_close(actual, attention(x, adjacency)[source])
