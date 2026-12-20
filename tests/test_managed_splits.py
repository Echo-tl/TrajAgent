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
