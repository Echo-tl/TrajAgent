import csv
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eval_harness import sequence
from harness.mhsa_data import build_vocabularies, encode_sessions, read_sessions, read_validation_users
from harness.mhsa_train import train as train_mhsa
from harness.profile import load_catalog, load_profile
from harness.schemas import TaskSpec
from harness.selection import validate_catalog, validate_selection
from harness.sequence_backend import MHSABackend, STHRBackend
from harness.sequence_train import score_saved
from harness.sthr_data import build_road_and_traffic_state, encode_journeys, read_journeys
from harness.sthr_train import train as train_sthr
from traj_rsi.workflow import prepare_suites


def _write_checkin_csv(path: Path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "session_id", "utc_time", "poi_id", "longitude", "latitude", "category"])
        writer.writerows(rows)


def _synthetic_checkin_dir(tmp_path: Path) -> Path:
    root = tmp_path / "foursquare/NYC"
    root.mkdir(parents=True)
    train_rows, val_rows, test_rows = [], [], []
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
        # Unseen POI in val must never enter training vocab
        val_rows.append([user, val_sid, "2012-04-04T15:00:00Z", "p_unseen_val", -73.90, 40.70, "UnseenCat"])
        test_sid = f"{user}_2012-04-05"
        for step in range(3):
            poi, lon, lat, cat = pois[(user + step + 1) % len(pois)]
            test_rows.append([user, test_sid, f"2012-04-05T1{step}:00:00Z", poi, lon, lat, cat])
    _write_checkin_csv(root / "train.csv", train_rows)
    _write_checkin_csv(root / "val.csv", val_rows)
    _write_checkin_csv(root / "test.csv", test_rows)
    return root


def _synthetic_tte_dir(tmp_path: Path, city: str = "porto") -> Path:
    root = tmp_path / f"dataset/input_format/{city}/MulTTTE"
    net = root / f"network-{city}"
    net.mkdir(parents=True)
    # 12 edges forming a chain/grid of nodes
    nodes = {str(i): (-8.65 + 0.002 * i, 41.15 + 0.001 * i, 3.0) for i in range(13)}
    highways = ["primary", "secondary", "residential", "trunk"]
    edges = {i: [highways[i % len(highways)], 120.0 + 30.0 * (i % 4), str(i), str(i + 1)] for i in range(12)}
    with (net / f"{city}_edges_new_simplify.pkl").open("wb") as stream:
        pickle.dump(edges, stream)
    with (net / f"{city}_nodes_new.pkl").open("wb") as stream:
        pickle.dump(nodes, stream)

    def make_rows(start_id: int, count: int):
        rows = []
        for idx in range(count):
            start_e = idx % 6
            links = list(range(start_e, start_e + 5))
            day = idx % 7
            doy = 100 + (idx % 30)
            minute = (idx * 17) % 1440
            total_len = sum(edges[e][1] for e in links)
            tt = int(round(total_len / (8.0 + (idx % 4))))
            rows.append([start_id + idx, links, day, doy, minute, tt])
        return np.asarray(rows, dtype=object)

    np.save(root / "train.npy", make_rows(1000, 32))
    np.save(root / "val.npy", make_rows(2000, 10))
    np.save(root / "test.npy", make_rows(3000, 8))
    return root


def test_mhsa_training_summary(tmp_path):
    from harness.mhsa_data import training_profile
    train = tmp_path / "train.csv"
    train.write_text("sequence_id,region_id,x,y,arrival_time,departure_time\n"
                     "u-1,a,0,0,10,11\nu-1,b,3,4,20,21\nu-1,a,0,0,30,31\n")
    summary = training_profile(train)
    assert summary["median_gap_seconds"] == 10 and summary["median_distance"] == 5
    assert abs(summary["repeat_visit_fraction"] - 1/3) < 1e-8


def test_mhsa_catalog_selection_and_divisibility():
    catalog = load_catalog()
    validate_catalog(catalog)
    assert catalog["models"]["MHSA"]["harness"]["datasets"][0] == "geolife"
    for dataset, city in (("geolife", "Beijing"), ("foursquare", "NewYork")):
        profile, model_profile = load_profile("Next_Location_Prediction", dataset, "MHSA", catalog, mode="po")
        assert profile["backend"] == "mhsa"
        assert profile["metric_name"] == "Acc@5"
        assert profile["higher_is_better"] is True
        payload = {
            "status": "runnable",
            "selection": {
                "task": "Next_Location_Prediction",
                "dataset": dataset,
                "city": city,
                "model": "MHSA",
                "mode": "po",
                "metric_name": "Acc@5",
                "higher_is_better": True,
            },
        }
        assert validate_selection(catalog, payload, {"base_emb_size": 32, "nhead": 4, "lr": 0.0005}).status == "runnable"
        with pytest.raises(ValueError, match="divisible"):
            validate_selection(catalog, payload, {"base_emb_size": 30, "nhead": 4})

    backend = MHSABackend(
        SimpleNamespace(
            task=SimpleNamespace(model="MHSA", dataset="geolife"),
            config=SimpleNamespace(epochs=2, early_stopping_patience=None),
            root=Path("."),
        ),
        None,
        profile,
        model_profile,
    )
    with pytest.raises(ValueError, match="divisible"):
        backend.model_configuration({"base_emb_size": 30, "nhead": 4})


def _synthetic_geolife_dir(tmp_path: Path) -> Path:
    root = tmp_path / "geolife/TrajGPT"
    root.mkdir(parents=True)
    regions = ["r0", "r1", "r2", "r3", "r4", "r5"]
    for split, seq_count in (("train", 6), ("val", 10), ("test", 6)):
        rows = [["sequence_id", "region_id", "x", "y", "arrival_time", "departure_time"]]
        for seq_idx in range(seq_count):
            user = f"{seq_idx % 4:03d}"
            sid = f"{user}-{split}-{seq_idx}"
            t = 1224755000 + seq_idx * 86400
            for step in range(5):
                reg = regions[(seq_idx + step) % len(regions)]
                arr = t + step * 7200
                dep = arr + 1800 * (1 + (step % 3))
                rows.append([sid, reg, float(step * 100), float(seq_idx * 10), arr, dep])
            if split == "val" and seq_idx == 0:
                rows.append([sid, "r_unseen_val", 999.0, 999.0, t + 5 * 7200, t + 5 * 7200 + 2400])
        with (root / f"{split}.csv").open("w", encoding="utf8", newline="") as stream:
            csv.writer(stream).writerows(rows)
    return root


def test_mhsa_geolife_staypoint_train_and_score_saved_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    root = _synthetic_geolife_dir(tmp_path)
    schema, train_sessions = read_sessions(root / "train.csv", window_long=True)
    assert schema == "staypoint"
    vocab = build_vocabularies(train_sessions, include_unknown=True)
    assert "r_unseen_val" not in vocab["poi2idx"]
    assert vocab["unk_loc_idx"] == 0

    work = tmp_path / "exp_mhsa_geolife"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "base_emb_size": 32,
        "nhead": 4,
        "num_encoder_layers": 1,
        "dim_feedforward": 64,
        "fc_dropout": 0.1,
        "weight_decay": 0.0001,
        "lr": 0.005,
        "batch_size": 4,
        "epochs": 2,
        "early_stopping_patience": 2,
    }
    data = {
        "model": "MHSA",
        "dataset": "geolife",
        "files": {"train": str(root / "train.csv"), "val": str(root / "val.csv")},
        "validation_ids": [0, 1, 2, 3, 4, 5],
        "sample_sequences": None,
    }
    train_mhsa(data, cfg, "cpu", weights=True)

    val_metrics = json.loads((work / "validation.json").read_text(encoding="utf8"))
    split_info = json.loads((work / "split_info.json").read_text(encoding="utf8"))
    assert 0.0 <= val_metrics["Acc@5"] <= 1.0
    assert split_info["schema"] == "staypoint"
    assert (work / "weights.pt").is_file()
    from harness.context import search_evidence
    from harness.schemas import Stage
    record = SimpleNamespace(exp_id="baseline", parent_exp_id=None, status="success",
                             stage=Stage.BASELINE, validation=val_metrics,
                             artifacts={"split_info": "split_info.json"})
    state = SimpleNamespace(task=SimpleNamespace(model="MHSA", metric_name="Acc@5", higher_is_better=True),
                            config=SimpleNamespace(epochs=2), root=work, records=[record])
    evidence = search_evidence(state, SimpleNamespace(turns_remaining=4), record)
    summary = evidence["training_by_id"]["baseline"]
    best = summary["best_checkpoint"]
    assert 0 <= best["train_score"] <= 1
    assert best["validation_score"] == val_metrics["Acc@5"]
    assert best["interval_train_loss"] == split_info["train_losses"][split_info["best_epoch"] - 1]
    assert len(summary["last_train_losses"]) == len(summary["last_validation_scores"]) == 2
    assert all(np.isfinite(x) and x >= 0 for x in summary["last_train_losses"])

    outer_data = {**data, "validation_ids": [6, 7, 8, 9]}
    outer_metrics = score_saved(outer_data, cfg, "cpu", 0, work / "weights.pt", final=False)
    assert 0.0 <= outer_metrics["Acc@5"] <= 1.0

    final_data = {**data, "files": {**data["files"], "test": str(root / "test.csv")}}
    test_metrics = score_saved(final_data, cfg, "cpu", 0, work / "weights.pt", final=True)
    assert 0.0 <= test_metrics["Acc@5"] <= 1.0


@pytest.mark.parametrize("actions", [False, True])
def test_mhsa_train_and_score_saved_roundtrip(tmp_path, monkeypatch, actions):
    pytest.importorskip("torch")
    root = _synthetic_checkin_dir(tmp_path)
    assert read_validation_users(root / "val.csv") == list(range(1, 11))

    schema, train_sessions = read_sessions(root / "train.csv")
    assert schema == "checkin"
    vocab = build_vocabularies(train_sessions)
    assert "p_unseen_val" not in vocab["poi2idx"]
    assert "UnseenCat" not in vocab["cat2idx"]
    assert len(encode_sessions(train_sessions, vocab["user2idx"], vocab["poi2idx"], vocab["poi2cat"])) == 30

    work = tmp_path / "exp_mhsa"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "base_emb_size": 32,
        "nhead": 4,
        "num_encoder_layers": 1,
        "dim_feedforward": 64,
        "fc_dropout": 0.1,
        "weight_decay": 0.0001,
        "lr": 0.005,
        "batch_size": 8,
        "epochs": 2,
        "early_stopping_patience": 2,
    }
    data = {
        "model": "MHSA",
        "dataset": "foursquare",
        "files": {"train": str(root / "train.csv"), "val": str(root / "val.csv")},
        "validation_ids": [1, 2, 3, 4, 5, 6],
        "sample_sequences": None,
    }
    if actions:
        cfg.update(ao_optimizer="adam", ao_loss="focal", ao_schedule="cosine")
    train_mhsa(data, cfg, "cpu", weights=True)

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


def test_sthr_catalog_selection_and_constraints():
    catalog = load_catalog()
    validate_catalog(catalog)
    for dataset, city in (("porto", "Porto"), ("chengdu", "Chengdu")):
        profile, model_profile = load_profile("Travel_Time_Estimation", dataset, "STHR", catalog, mode="po")
        assert profile["backend"] == "sthr"
        assert profile["metric_name"] == "MAE"
        assert profile["higher_is_better"] is False
        payload = {
            "status": "runnable",
            "selection": {
                "task": "Travel_Time_Estimation",
                "dataset": dataset,
                "city": city,
                "model": "STHR",
                "mode": "po",
                "metric_name": "MAE",
                "higher_is_better": False,
            },
        }
        assert validate_selection(catalog, payload, {"lr": 0.0005, "lamb": 0.3, "global_num_hidden": 32}).status == "runnable"

    backend = STHRBackend(
        SimpleNamespace(
            task=SimpleNamespace(model="STHR", dataset="porto"),
            config=SimpleNamespace(epochs=2, early_stopping_patience=None),
            root=Path("."),
        ),
        None,
        profile,
        model_profile,
    )
    with pytest.raises(ValueError, match="even"):
        backend.model_configuration({"st_total_key_depth": 11})


@pytest.mark.parametrize("actions", [
    {}, dict(ao_optimizer="adamw", ao_schedule="cosine", ao_loss="mae"),
    dict(ao_optimizer="adam", ao_schedule="step", ao_loss="mse"),
    dict(ao_optimizer="adam", ao_schedule="plateau", ao_loss="huber"),
    dict(ao_optimizer="adamw", ao_schedule="constant", ao_loss="huber"),
])
def test_sthr_train_score_saved_and_evolve_suites(tmp_path, monkeypatch, actions):
    pytest.importorskip("torch")
    root = _synthetic_tte_dir(tmp_path, "porto")
    edges = root / "network-porto/porto_edges_new_simplify.pkl"
    nodes = root / "network-porto/porto_nodes_new.pkl"

    train_journeys = read_journeys(root / "train.npy")
    state = build_road_and_traffic_state(edges, nodes, train_journeys)
    assert state["num_links"] == 12
    assert len(encode_journeys(train_journeys, state)) == 32

    work = tmp_path / "exp_sthr"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "global_num_hidden": 32,
        "node_feature_dim": 8,
        "local_num_hidden": 16,
        "st_hidden_size": 16,
        "st_total_key_depth": 8,
        "st_total_value_depth": 12,
        "day_embedding_dim": 2,
        "time_embedding_dim": 2,
        "lamb": 0.5,
        "train_batch_size": 16,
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
        "model": "STHR",
        "dataset": "porto",
        "files": files,
        "validation_ids": [2000, 2001, 2002, 2003, 2004, 2005],
        "sample_sequences": None,
    }
    cfg.update(actions)
    train_sthr(data, cfg, "cpu", weights=True)

    val_metrics = json.loads((work / "validation.json").read_text(encoding="utf8"))
    split_info = json.loads((work / "split_info.json").read_text(encoding="utf8"))
    assert val_metrics["MAE"] >= 0.0
    assert val_metrics["RMSE"] >= 0.0
    assert val_metrics["MAPE"] >= 0.0
    assert split_info["epochs_run"] == 2
    assert (work / "weights.pt").is_file()

    outer_data = {**data, "validation_ids": [2006, 2007, 2008, 2009]}
    outer_metrics = score_saved(outer_data, cfg, "cpu", 0, work / "weights.pt", final=False)
    assert outer_metrics["MAE"] >= 0.0

    final_data = {**data, "files": {**files, "test": str(root / "test.npy")}}
    test_metrics = score_saved(final_data, cfg, "cpu", 0, work / "weights.pt", final=True)
    assert test_metrics["MAE"] >= 0.0

    # Verify nested evolution suite preparation for STHR
    task = TaskSpec(
        model="STHR",
        dataset="porto",
        city="Porto",
        task="Travel_Time_Estimation",
        mode="po",
        metric_name="MAE",
        higher_is_better=False,
    )
    args = SimpleNamespace(
        data_root=tmp_path,
        pilot=False,
        llm_model="offline",
        llm_tool_mode="auto",
        llm_extra_body={},
    )
    evolve, selection, final = prepare_suites(args, task)
    assert evolve == selection and len(evolve.cases) == 3
    sequence.verify(root, evolve)
    assert sequence.held_out_file("STHR", "porto") == "test.npy"


def test_sthr_composite_highway_and_mhsa_beijing_timezone():
    from harness.mhsa_data import parse_unix_time_features
    from harness.sthr_data import parse_highway_id

    assert parse_highway_id("['residential', 'living_street']") == 10
    assert parse_highway_id("['unclassified', 'residential']") == 12
    assert parse_highway_id(["tertiary", "residential"]) == 13
    assert parse_highway_id("road") == 12
    # 2008-10-23 16:00:00 UTC == 2008-10-24 00:00:00 Beijing (Friday, slot 0)
    slot, weekday, dur = parse_unix_time_features(1224777600.0, 1224777600.0 + 3600.0)
    assert (slot, weekday, dur) == (0, 4, 2)


def test_shared_source_manifest_does_not_hash_split_spec(tmp_path, monkeypatch):
    from harness import splits
    from harness.budgets import SplitSpec

    inputs = tmp_path / "dataset/input_format"
    source = inputs / "porto/MulTTTE"
    source.mkdir(parents=True)
    (inputs / "_splits_v2").mkdir(parents=True)
    val_rows = np.asarray([[10, [0], 0, 1, 60, 100.0], [11, [0], 0, 1, 65, 110.0]], dtype=object)
    np.save(source / "train.npy", val_rows)
    np.save(source / "val.npy", val_rows)
    np.save(source / "test.npy", val_rows)
    manifest_payload = {
        "inner": [10],
        "evolve": [[11]],
        "sha256": {
            "train": splits.digest(source / "train.npy"),
            "val": splits.digest(source / "val.npy"),
            "test": splits.digest(source / "test.npy"),
        },
    }
    manifest_bytes = json.dumps(manifest_payload).encode("utf8")
    manifest_path = inputs / "_splits_v2/porto_MulTTTE.json"
    manifest_path.write_bytes(manifest_bytes)
    spec = SplitSpec(
        source="porto/MulTTTE",
        manifest="porto_MulTTTE.json",
        sha256=splits.digest(manifest_path),
        files={"train": "train.npy", "val": "val.npy", "test": "test.npy"},
        unit="journey_id",
    )
    fake_registry = {
        "MulT-TTE": {"porto": SimpleNamespace(split=spec)},
        "STHR": {"porto": SimpleNamespace(split=spec)},
    }
    monkeypatch.setattr(splits, "registry", lambda: fake_registry)
    monkeypatch.setattr(splits, "budget_for", lambda m, d: fake_registry[m][d])
    resolved = splits.manifest(source)
    assert resolved["inner"] == [10]
    assert resolved["evolve"] == [[11]]


@pytest.mark.parametrize("batch_size", [2, 6])
def test_mhsa_fixed_update_control(tmp_path, monkeypatch, batch_size):
    import torch
    from harness.context import training_state
    from harness.search_rules import matches
    from harness.schemas import RuleCondition

    root = _synthetic_geolife_dir(tmp_path / "dataset/input_format")
    task = TaskSpec(model="MHSA", dataset="geolife", city="Beijing", task="Next_Location_Prediction",
                    mode="po", metric_name="Acc@5", higher_is_better=True)
    args = SimpleNamespace(data_root=tmp_path, pilot=False, llm_model="offline", llm_tool_mode="auto",
                           llm_extra_body={}, fixed_optimizer_updates=7)
    diagnosis, selection, final = prepare_suites(args, task)
    assert all(s.budget.fixed_optimizer_updates == 7 for s in (diagnosis, selection, final))
    assert diagnosis.training_protocol() == selection.training_protocol() == final.training_protocol()
    assert diagnosis.training_protocol() != diagnosis.model_copy(update={
        "budget": diagnosis.budget.model_copy(update={"fixed_optimizer_updates": None})}).training_protocol()
    profile, model = load_profile(task.task, task.dataset, task.model, mode="po")
    state = SimpleNamespace(root=tmp_path, task=task, config=diagnosis.budget.model_copy(
        update={"epochs": 3, "early_stopping_patience": 1}))
    cfg = MHSABackend(state, None, profile, model).model_configuration(
        dict(batch_size=batch_size, num_encoder_layers=1, dim_feedforward=64))
    assert cfg["fixed_optimizer_updates"] == 7 and "early_stopping_patience" not in cfg
    monkeypatch.chdir(tmp_path)
    Path("model.json").write_text(json.dumps(cfg))
    data = dict(files={k: str(root / (k + ".csv")) for k in ("train", "val")}, validation_ids=list(range(6)))
    actual = []
    original = torch.optim.AdamW.step
    def counted(self, *a, **kw):
        actual.append(1)
        return original(self, *a, **kw)
    monkeypatch.setattr(torch.optim.AdamW, "step", counted)
    train_mhsa(data, cfg, "cpu", weights=False)
    info = json.loads(Path("split_info.json").read_text())
    assert len(actual) == info["optimizer_steps"] == info["optimizer_steps_budgeted"] == 7
    assert info["validation_steps"] == [3, 5, 7] and not info["early_stopped"]
    assert info["best_optimizer_step"] in info["validation_steps"]
    assert info["epochs_run"] == (3 if batch_size == 2 else 7)
    record = SimpleNamespace(artifacts={"model_config": "model.json", "split_info": "split_info.json"})
    from harness.context import training_summary
    summary = training_summary(tmp_path, record, task.metric_name)
    idx = info["validation_steps"].index(info["best_optimizer_step"])
    assert summary["best_checkpoint"]["validation_score"] == info["history"][idx]["Acc@5"]
    assert summary["best_checkpoint"]["interval_train_loss"] == info["train_losses"][idx]
    assert len(summary["last_train_losses"]) == 3
    facts = training_state(tmp_path, record, task.metric_name, True)
    assert facts["training_steps"] == 7 and facts["best_epoch"] == info["best_epoch"]
    assert facts["training_progress"] in ("improving", "regressing", "plateau")
    conditions = [RuleCondition(field=k, operator="==", value=v) for k, v in
                  (("capacity_level", "small"), ("training_progress", facts["training_progress"]))]
    rule = SimpleNamespace(condition={"all": conditions})
    assert matches(rule, facts) and not matches(rule, dict(facts, capacity_level="large"))
