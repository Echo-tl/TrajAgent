import hashlib
import json
import pickle
from types import SimpleNamespace

import pytest

from eval_harness import sequence
from harness import splits
from harness.budgets import registry
from harness.profile import load_catalog
from harness.sequence_backend import GenerationBackend


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("model", ["STHR", "MMTEC", "MM-STGED", "MobilityGPT"])
@pytest.mark.parametrize("dataset", ["porto", "chengdu"])
def test_sequence_evolution_sample_budgets(model, dataset, monkeypatch, tmp_path):
    from harness.schemas import TaskSpec
    from traj_rsi.workflow import prepare_suites
    from traj_rsi.evolution import pilot_suite

    entry = load_catalog()["models"][model]
    route = entry["harness"]
    task = TaskSpec(model=model, dataset=dataset, city=dataset.title(), task=entry["task"],
                    mode="po", metric_name=route["metric_name"], higher_is_better=route["higher_is_better"])
    args = SimpleNamespace(data_root=tmp_path, pilot=False, llm_model="offline",
                           llm_tool_mode="auto", llm_extra_body={})
    monkeypatch.setattr(sequence, "fingerprint", lambda *_: "a" * 64)
    monkeypatch.setattr(sequence, "partitions", lambda *_: {"evolve": [[1, 2, 3, 4]]})
    diagnosis, selection, final = prepare_suites(args, task)
    formal, screen = (20000, 10000) if dataset == "porto" else (None, None)
    assert all(s.budget.sample_sequences == formal for s in (diagnosis, selection, final))
    assert pilot_suite(diagnosis, 1).budget.sample_sequences == screen
    args.pilot = True
    assert prepare_suites(args, task)[0].budget.sample_sequences == screen


def test_mhsa_geolife_user_time_split(tmp_path):
    from harness.mhsa_data import geolife_validation_groups
    from pathlib import Path
    val = tmp_path / "val.csv"
    val.write_text("sequence_id,arrival_time\n" + "".join(
        f"{user}-{t},0\n{user}-{t},{t}\n" for user in ("u", "v") for t in (5, 2, 1, 4, 3)))
    groups = geolife_validation_groups(val)
    assert groups == {"inner": [2, 1, 4, 7, 6, 9], "evolve": [[3], [0], [8], [5]]}
    plans = registry()
    mhsa = plans["MHSA"]["geolife"].split
    gpt = plans["TrajGPT"]["geolife"].split
    assert mhsa.source == gpt.source and mhsa.manifest != gpt.manifest
    folder = Path(__file__).resolve().parents[1] / "_splits_v2"
    raw = (folder / mhsa.manifest).read_bytes()
    assert sha(raw) == mhsa.sha256
    data = json.loads(raw)
    assert data["sha256"] == json.loads((folder / gpt.manifest).read_bytes())["sha256"]
    assert len(data["inner"]) == 1005 and sorted(data["inner"] + sum(data["evolve"], [])) == list(range(1668))


@pytest.fixture
def managed(tmp_path, monkeypatch):
    inputs = tmp_path / "dataset/input_format"
    spec_dir = inputs / "_splits_v2"
    spec_dir.mkdir(parents=True)
    plans = registry()
    plan = plans["DSTPP"]["earthquake"]
    root = inputs / "Earthquake"
    root.mkdir()
    rows = pickle.dumps([[[1,2,3],[4,5,6]]] * 8)
    for role in ("train", "val"):
        (root / plan.split.files[role]).write_bytes(rows)
    doc = dict(inner=[0,1,2,3], evolve=[[4],[5],[6],[7]],
               sha256={k: sha(rows) for k in ("train", "val", "test")})
    raw = json.dumps(doc).encode()
    (spec_dir / plan.split.manifest).write_bytes(raw)
    plans["DSTPP"]["earthquake"] = plan.model_copy(update={
        "split": plan.split.model_copy(update={"sha256": sha(raw)})})
    monkeypatch.setattr("harness.budgets.registry", lambda: plans)
    monkeypatch.setattr(splits, "registry", lambda: plans)
    return root, spec_dir


def test_validation_only_and_sealed_test(managed, tmp_path):
    root, spec_dir = managed
    assert splits.resolve_source(tmp_path, "DSTPP", "earthquake") == root
    cfg = SimpleNamespace(formatted_input=root, calibration=False, fixed_partition=None,
                          sample_users=None, sample_sequences=None)
    task = SimpleNamespace(model="DSTPP", dataset="earthquake")
    backend = GenerationBackend(SimpleNamespace(task=task, config=cfg, root=tmp_path),
                                None, {}, load_catalog()["models"]["DSTPP"])
    data = json.loads(backend.format_data().read_text(encoding="utf8"))
    assert data["validation_ids"] == [0,1,2,3]
    assert set(data["files"]) == {"train", "val"}
    assert data["budget"]["formal_epochs"] == 5
    assert sequence.partitions(root)["evolve"] == [[4,5,6,7]]
    with pytest.raises(FileNotFoundError):
        splits.manifest(root, final=True)
    (root / "data_test.pkl").write_bytes(b"bad")
    assert splits.manifest(root)["inner"] == [0,1,2,3]
    with pytest.raises(ValueError, match="Wrong data version"):
        splits.manifest(root, final=True)
    (root / "data_val.pkl").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Wrong data version"):
        splits.manifest(root)


def test_no_fallback_on_corrupt_or_missing_manifest(managed):
    root, spec_dir = managed
    path = spec_dir / "Earthquake_DSTPP.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="manifest changed"):
        sequence.partitions(root)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        sequence.partitions(root)


def test_clean_chengdu_source(managed):
    _, spec_dir = managed
    clean = spec_dir / "input_format/chengdu/MulTTTE"
    assert splits.resolve_source(spec_dir.parent, "MulT-TTE", "chengdu") == clean
    with pytest.raises(ValueError, match="Unregistered"):
        splits.manifest(spec_dir.parent / "chengdu/MulTTTE")
