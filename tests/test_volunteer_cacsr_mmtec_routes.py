import csv
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eval_harness import sequence
from harness.cacsr_data import (
    augment_checkin_csv,
    build_vocabularies,
    compute_training_profile,
    encode_sessions as encode_cacsr_sessions,
    read_sessions as read_cacsr_sessions,
)
from harness.cacsr_train import train as train_cacsr
from harness.mmtec_data import build_road_state, encode_trips, read_trips
from harness.mmtec_train import train as train_mmtec
from harness.profile import load_catalog, load_profile
from harness.schemas import PaperAugmentationArgs, TaskSpec
from harness.selection import select_from_query, validate_catalog, validate_selection
from harness.sequence_backend import CACSRBackend, MMTECBackend, VOLUNTEERBackend
from harness.sequence_train import score_saved
from harness.volunteer_data import (
    build_training_state,
    compute_jsd_metrics,
    encode_sessions as encode_volunteer_sessions,
    read_sessions as read_volunteer_sessions,
)
from harness.volunteer_train import train as train_volunteer
from traj_rsi.workflow import prepare_suites


def _write_checkin_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "session_id", "utc_time", "poi_id", "longitude", "latitude", "category"])
        writer.writerows(rows)


@pytest.mark.parametrize("reader", [read_cacsr_sessions, read_volunteer_sessions])
def test_session_ids_are_scoped_to_each_user(tmp_path, reader):
    path = tmp_path / "shared_id.csv"
    _write_checkin_csv(path, [
        [uid, "1", f"2012-04-01T0{hour}:00:00Z", str(uid), 0, 0, "Cafe"]
        for uid in (1, 2) for hour in (8, 9)
    ])
    assert [(uid, len(events)) for uid, _, events in reader(path)] == [(1, 2), (2, 2)]


def _synthetic_checkin_dir(tmp_path: Path, dataset: str = "foursquare", *, include_category: bool = True) -> Path:
    sub = "foursquare/NYC" if dataset == "foursquare" else "gowalla/global"
    root = tmp_path / "dataset/input_format" / sub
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
        for day in range(1, 5):
            sid = f"{user}_2012-04-0{day}"
            for step in range(5):
                poi, lon, lat, cat = pois[(user + day + step) % len(pois)]
                if user == 1 and step == 0:
                    poi = "p_only_user_1"
                train_rows.append(
                    [user, sid, f"2012-04-0{day}T{8 + step * 2:02d}:{(step * 11) % 60:02d}:00Z", poi, lon, lat, cat if include_category else ""]
                )
        val_sid = f"{user}_2012-04-05"
        for step in range(4):
            poi, lon, lat, cat = pois[(user + step) % len(pois)]
            val_rows.append(
                [user, val_sid, f"2012-04-05T{9 + step * 2:02d}:00:00Z", poi, lon, lat, cat if include_category else ""]
            )
        # Unseen POI in val must never leak into training vocabulary
        val_rows.append([user, val_sid, "2012-04-05T09:30:00Z", "p_unseen_val", -73.90, 40.70, "Unseen" if include_category else ""])
        test_sid = f"{user}_2012-04-06"
        for step in range(4):
            poi, lon, lat, cat = pois[(user + step + 1) % len(pois)]
            test_rows.append(
                [user, test_sid, f"2012-04-06T{10 + step * 2:02d}:00:00Z", poi, lon, lat, cat if include_category else ""]
            )
    _write_checkin_csv(root / "train.csv", train_rows)
    _write_checkin_csv(root / "val.csv", val_rows)
    _write_checkin_csv(root / "test.csv", test_rows)
    return root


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


def test_volunteer_cacsr_mmtec_catalog_and_selection():
    catalog = load_catalog()
    validate_catalog(catalog)

    # VOLUNTEER
    v_prof, v_model = load_profile("Trajectory_Generation", "foursquare", "VOLUNTEER", catalog, mode="po")
    assert v_prof["backend"] == "volunteer"
    assert v_prof["metric_name"] == "JSD"
    assert v_prof["higher_is_better"] is False
    assert validate_selection(
        catalog,
        {
            "status": "runnable",
            "selection": {
                "task": "Trajectory_Generation",
                "dataset": "foursquare",
                "city": "NewYork",
                "model": "VOLUNTEER",
                "mode": "po",
                "metric_name": "JSD",
                "higher_is_better": False,
            },
        },
        {"learning_rate": 0.0002, "dropout": 0.3, "batchsize": 16},
    ).status == "runnable"
    with pytest.raises(ValueError, match="Unsupported Harness mode"):
        load_profile("Trajectory_Generation", "foursquare", "VOLUNTEER", catalog, mode="da")
    assert select_from_query("使用 VOLUNTEER 在 foursquare 做轨迹生成 仅调参 JSD", None, catalog).status == "runnable"

    # CACSR (foursquare + gowalla, all 4 modes including da & joint)
    for dataset, city in (("foursquare", "NewYork"), ("gowalla", "Unknown")):
        for mode in ("baseline", "da", "po", "joint"):
            c_prof, _ = load_profile("Trajectory_Representation", dataset, "CACSR", catalog, mode=mode)
            assert c_prof["backend"] == "cacsr"
            assert c_prof["metric_name"] == "Acc@5"
            assert c_prof["higher_is_better"] is True
        assert validate_selection(
            catalog,
            {
                "status": "runnable",
                "selection": {
                    "task": "Trajectory_Representation",
                    "dataset": dataset,
                    "city": city,
                    "model": "CACSR",
                    "mode": "joint",
                    "metric_name": "Acc@5",
                    "higher_is_better": True,
                },
            },
            {"lr": 0.0005, "self_weight": 0.1, "adv_eps": 0.25},
        ).status == "runnable"
    assert select_from_query("使用 CACSR 在 foursquare 做轨迹表征 联合优化 Acc@5", None, catalog).status == "runnable"

    # MMTEC (porto + chengdu + divisibility)
    for dataset, city in (("porto", "Porto"), ("chengdu", "Chengdu")):
        m_prof, m_model = load_profile("Trajectory_Representation", dataset, "MMTEC", catalog, mode="po")
        assert m_prof["backend"] == "mmtec"
        assert m_prof["metric_name"] == "Acc@1"
        assert m_prof["higher_is_better"] is True
        assert validate_selection(
            catalog,
            {
                "status": "runnable",
                "selection": {
                    "task": "Trajectory_Representation",
                    "dataset": dataset,
                    "city": city,
                    "model": "MMTEC",
                    "mode": "po",
                    "metric_name": "Acc@1",
                    "higher_is_better": True,
                },
            },
            {"d_model": 128, "num_heads": 8, "lr": 0.05},
        ).status == "runnable"
        with pytest.raises(ValueError, match="divisible"):
            validate_selection(
                catalog,
                {
                    "status": "runnable",
                    "selection": {
                        "task": "Trajectory_Representation",
                        "dataset": dataset,
                        "city": city,
                        "model": "MMTEC",
                        "mode": "po",
                        "metric_name": "Acc@1",
                        "higher_is_better": True,
                    },
                },
                {"d_model": 64, "num_heads": 6},
            )
    backend = MMTECBackend(
        SimpleNamespace(
            task=SimpleNamespace(model="MMTEC", dataset="porto"),
            config=SimpleNamespace(epochs=2, early_stopping_patience=None),
            root=Path("."),
        ),
        None,
        m_prof,
        m_model,
    )
    with pytest.raises(ValueError, match="divisible"):
        backend.model_configuration({"d_model": 64, "num_heads": 6})


def test_volunteer_train_score_saved_and_evolve_suites(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    root = _synthetic_checkin_dir(tmp_path, "foursquare", include_category=True)
    train_sessions = read_volunteer_sessions(root / "train.csv")
    state = build_training_state(train_sessions)
    assert "p_unseen_val" not in state["poi2idx"]
    encoded = encode_volunteer_sessions(train_sessions, state, strict_train=True)
    assert len(encoded) == 40
    # Identical distributions must produce JSD == 0
    seq_view = [(item[1], item[2], item[5]) for item in encoded[:10]]
    assert compute_jsd_metrics(seq_view, seq_view, state)["JSD"] == pytest.approx(0.0, abs=1e-9)

    work = tmp_path / "exp_volunteer"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "loc_emb_size": 32,
        "tim_emb_size": 32,
        "usr_emb_size": 16,
        "d_model": 32,
        "encoder_rnn_hidden_size": 64,
        "decoder_rnn_hidden_size": 64,
        "latent_size": 32,
        "dropout": 0.1,
        "poi_weight": 0.1,
        "learning_rate": 0.005,
        "L2": 1e-5,
        "gamma": 0.5,
        "batchsize": 8,
        "epochs": 6,
        "early_stopping_patience": 6,
    }
    files = {"train": str(root / "train.csv"), "val": str(root / "val.csv")}
    data = {
        "model": "VOLUNTEER",
        "dataset": "foursquare",
        "files": files,
        "validation_ids": [1, 2, 3, 4, 5, 6],
        "sample_sequences": None,
    }
    train_volunteer(data, cfg, "cpu", weights=True)

    val_metrics = json.loads((work / "validation.json").read_text(encoding="utf8"))
    split_info = json.loads((work / "split_info.json").read_text(encoding="utf8"))
    assert 0.0 <= val_metrics["JSD"] <= np.log(2.0) + 1e-6
    assert val_metrics["NLL"] >= 0.0
    assert split_info["epochs_run"] == 6
    assert split_info["learning_rates"] == pytest.approx([0.005] * 5 + [0.0025])
    assert (work / "weights.pt").is_file()

    outer_data = {**data, "validation_ids": [7, 8, 9, 10]}
    outer_metrics = score_saved(outer_data, cfg, "cpu", 0, work / "weights.pt", final=False)
    assert 0.0 <= outer_metrics["JSD"] <= np.log(2.0) + 1e-6

    final_data = {**data, "files": {**files, "test": str(root / "test.csv")}}
    test_metrics = score_saved(final_data, cfg, "cpu", 0, work / "weights.pt", final=True)
    assert 0.0 <= test_metrics["JSD"] <= np.log(2.0) + 1e-6

    task = TaskSpec(
        model="VOLUNTEER",
        dataset="foursquare",
        city="NewYork",
        task="Trajectory_Generation",
        mode="po",
        metric_name="JSD",
        higher_is_better=False,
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
    assert sequence.held_out_file("VOLUNTEER", "foursquare") == "test.csv"
    from traj_rsi.evolution import pilot_suite
    assert evolve.budget.sample_users == 1000
    assert pilot_suite(evolve, 1).budget.sample_users == 250
    args.sample_users = 500
    diagnosis, selection, final = prepare_suites(args, task)
    assert diagnosis.budget.sample_users == selection.budget.sample_users == 500
    assert final.budget.sample_users == 500


@pytest.mark.parametrize("dataset,city,include_cat", [
    ("foursquare", "NewYork", True),
    ("gowalla", "Unknown", False),
])
@pytest.mark.parametrize("actions", [False, True])
def test_cacsr_train_da_score_saved_and_evolve_suites(tmp_path, monkeypatch, actions, dataset, city, include_cat):
    pytest.importorskip("torch")
    root = _synthetic_checkin_dir(tmp_path, dataset, include_category=include_cat)
    train_sessions = read_cacsr_sessions(root / "train.csv")
    profile_stats = compute_training_profile(train_sessions)
    assert profile_stats["users"] == 10
    assert profile_stats["sessions"] == 40

    vocab = build_vocabularies(train_sessions)
    assert "p_unseen_val" not in vocab["poi2idx"]
    assert len(encode_cacsr_sessions(train_sessions, vocab, strict_train=True)) == 40
    uid, sid, events = read_cacsr_sessions(root / "val.csv")[0]
    assert not encode_cacsr_sessions([(uid, sid, events[:2])], vocab, strict_train=False)

    # Verify all major check-in DA operators run cleanly and preserve train-only vocab compatibility
    for op_kwargs in (
        {"operator": "Ti-crop", "length": 3, "time_sort": "minimum"},
        {"operator": "Ti-mask", "ratio": 0.25, "time_sort": "minimum"},
        {"operator": "Ti-replace_random", "ratio": 0.25, "time_sort": "maximum"},
        {"operator": "Ti-replace_memorybased", "ratio": 0.25, "time_sort": "maximum"},
        {"operator": "Ti-replace_unvisited", "ratio": 0.25, "time_sort": "maximum"},
        {"operator": "Ti-insert_unvisited", "ratio": 0.25, "time_sort": "minimum"},
        {"operator": "Ti-insert_random", "ratio": 0.25, "time_sort": "minimum"},
        {"operator": "Ti-insert_memorybased", "ratio": 0.25, "time_sort": "maximum"},
        {"operator": "Ti-reorder", "ratio": 0.5, "time_sort": "minimum"},
        {"operator": "subset-split", "ratio": 0.25, "subset_split_n_times": 2},
    ):
        aug_out = tmp_path / f"aug_{dataset}_{op_kwargs['operator']}.csv"
        res = augment_checkin_csv(root / "train.csv", aug_out, PaperAugmentationArgs(**op_kwargs), seed=7)
        assert res.ok and res.data["changed_sessions"] > 0
        aug_encoded = encode_cacsr_sessions(read_cacsr_sessions(aug_out), vocab, strict_train=False)
        assert len(aug_encoded) >= 40

    # Train CACSR on a Ti-mask augmented training CSV while keeping original vocab_train
    masked_csv = tmp_path / f"aug_{dataset}_Ti-mask.csv"
    work = tmp_path / f"exp_cacsr_{dataset}"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "loc_emb_size": 32,
        "tim_emb_size": 32,
        "user_emb_size": 32,
        "num_layers": 1,
        "hidden_size": 32,
        "dropout_rate": 0.2,
        "lr": 0.005,
        "batch_size": 16,
        "self_weight": 0.05,
        "tau": 4.0,
        "adv_eps": 0.5,
        "epochs": 2,
        "early_stopping_patience": 2,
    }
    files = {
        "train": str(masked_csv),
        "vocab_train": str(root / "train.csv"),
        "val": str(root / "val.csv"),
    }
    data = {
        "model": "CACSR",
        "dataset": dataset,
        "files": files,
        "validation_ids": [1, 2, 3, 4, 5, 6],
        "sample_sequences": None,
    }
    if actions:
        cfg.update(ao_optimizer="adamw", ao_loss="smooth", ao_schedule="constant", da_operator="Ti-mask")
        data["files"] = dict(train=str(root / "train.csv"), val=str(root / "val.csv"))
    train_cacsr(data, cfg, "cpu", weights=True)

    val_metrics = json.loads((work / "validation.json").read_text(encoding="utf8"))
    split_info = json.loads((work / "split_info.json").read_text(encoding="utf8"))
    assert 0.0 <= val_metrics["Acc@5"] <= 1.0
    assert val_metrics["Recall@5"] == val_metrics["Acc@5"]
    assert split_info["epochs_run"] == 2
    if actions:
        usage = split_info["lr_usage"]
        assert usage["changes"] == 0 and usage["updates"] > 1
        assert len(usage["history"]) == usage["changes"] + 1
    else:
        assert "lr_usage" not in split_info
    assert (work / "weights.pt").is_file()

    # Outer & final scoring uses the original unaugmented baseline manifest (no vocab_train key needed)
    base_files = {"train": str(root / "train.csv"), "val": str(root / "val.csv")}
    outer_data = {**data, "files": base_files, "validation_ids": [7, 8, 9, 10]}
    outer_metrics = score_saved(outer_data, cfg, "cpu", 0, work / "weights.pt", final=False)
    assert 0.0 <= outer_metrics["Acc@5"] <= 1.0

    final_data = {**data, "files": {**base_files, "test": str(root / "test.csv")}}
    test_metrics = score_saved(final_data, cfg, "cpu", 0, work / "weights.pt", final=True)
    assert 0.0 <= test_metrics["Acc@5"] <= 1.0

    # Verify both PO and Joint evolution suites prepare cleanly
    for mode in ("po", "joint"):
        task = TaskSpec(
            model="CACSR",
            dataset=dataset,
            city=city,
            task="Trajectory_Representation",
            mode=mode,
            metric_name="Acc@5",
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
    assert sequence.held_out_file("CACSR", dataset) == "test.csv"


def test_mmtec_train_score_saved_and_evolve_suites(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    root = _synthetic_road_network_dir(tmp_path, "porto")
    edges = root / "network-porto/porto_edges_new_simplify.pkl"
    nodes = root / "network-porto/porto_nodes_new.pkl"

    train_trips = read_trips(root / "train.npy")
    state = build_road_state(edges, nodes, train_trips)
    assert state["num_links"] == 14
    long_file = tmp_path / "long.npy"
    np.save(long_file, np.array([[123, [0] * 140 + [9], 1, 0, 30, 120]], dtype=object))
    long_trip = encode_trips(read_trips(long_file), state)[0]
    assert long_trip[0] == [1] * 127 and long_trip[-1] == 10
    encoded = encode_trips(train_trips, state)
    assert len(encoded) == 32
    # Destination link must never be included in prefix
    assert all(item[4] not in item[0] or len(item[0]) == 6 for item in encoded)

    work = tmp_path / "exp_mmtec"
    work.mkdir()
    monkeypatch.chdir(work)

    cfg = {
        "d_model": 32,
        "num_heads": 4,
        "anchor_length": 4,
        "hidden_size": 32,
        "output_size": 16,
        "n": 3,
        "eps": 256.0,
        "batch_size": 16,
        "lr": 0.05,
        "teacher_momentum": 0.99,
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
        "model": "MMTEC",
        "dataset": "porto",
        "files": files,
        "validation_ids": [2000, 2001, 2002, 2003, 2004, 2005],
        "sample_sequences": None,
    }
    train_mmtec(data, cfg, "cpu", weights=True)

    val_metrics = json.loads((work / "validation.json").read_text(encoding="utf8"))
    split_info = json.loads((work / "split_info.json").read_text(encoding="utf8"))
    assert 0.0 <= val_metrics["Acc@1"] <= 1.0
    assert 0.0 <= val_metrics["Acc@5"] <= 1.0
    assert 0.0 <= val_metrics["MRR"] <= 1.0
    assert split_info["epochs_run"] == 2
    assert (work / "weights.pt").is_file()

    outer_data = {**data, "validation_ids": [2006, 2007, 2008, 2009]}
    outer_metrics = score_saved(outer_data, cfg, "cpu", 0, work / "weights.pt", final=False)
    assert 0.0 <= outer_metrics["Acc@1"] <= 1.0

    final_data = {**data, "files": {**files, "test": str(root / "test.npy")}}
    test_metrics = score_saved(final_data, cfg, "cpu", 0, work / "weights.pt", final=True)
    assert 0.0 <= test_metrics["Acc@1"] <= 1.0

    task = TaskSpec(
        model="MMTEC",
        dataset="porto",
        city="Porto",
        task="Trajectory_Representation",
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
    assert sequence.held_out_file("MMTEC", "porto") == "test.npy"


def test_volunteer_user_sample_is_stable_and_nested():
    from harness.volunteer_data import select_training_users
    rows = [(u, str(i), []) for u in range(20) for i in range(3)]
    chosen = select_training_users(rows, 5)
    assert len(chosen) == 5
    assert chosen == select_training_users(reversed(rows), 5)
    assert chosen < select_training_users(rows, 10)
