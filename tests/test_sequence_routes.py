from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path

import pytest

from harness.profile import load_catalog, load_profile
from harness.selection import validate_selection
from harness.orchestrator import BACKENDS


@pytest.fixture
def sequence_dir():
    with TemporaryDirectory() as root:
        yield Path(root)


@pytest.mark.parametrize("model,dataset,city", [
    ("MulT-TTE", "porto", "Porto"),
    ("MulT-TTE", "chengdu", "Chengdu"),
    ("DSTPP", "earthquake", "Unknown"),
    ("TrajBERT", "porto", "Porto"),
    ("TrajBERT", "chengdu", "Chengdu"),
])
def test_sequence_routes(model, dataset, city, sequence_dir):
    catalog = load_catalog()
    task = catalog["models"][model]["task"]
    for mode in ("baseline", "po"):
        payload = dict(task=task, model=model, dataset=dataset, city=city,
                       metric_name="MAE", higher_is_better=False, mode=mode)
        assert validate_selection(catalog, {"status": "runnable", "selection": payload})
    for mode in ("da", "joint"):
        with pytest.raises(ValueError):
            load_profile(task, dataset, model, mode=mode)
    profile, model_profile = load_profile(task, dataset, model, mode="po")
    config = SimpleNamespace(sample_users=None, fixed_partition=None, formatted_input=sequence_dir,
                             epochs=1, sample_sequences=2)
    state = SimpleNamespace(config=config, root=sequence_dir, task=SimpleNamespace(**payload))
    backend = BACKENDS[profile["backend"]](state, None, profile, model_profile)
    with pytest.raises(ValueError, match="Missing sequence input"):
        backend.format_data()
    expected = {"train", "test"} if model == "TrajBERT" else {"train", "val", "test"}
    if model == "MulT-TTE":
        expected.update(("edges", "nodes"))
    assert set(backend.files(sequence_dir)) == expected
    if model == "TrajBERT":
        with pytest.raises(ValueError, match="divisible"):
            backend.model_configuration({"num_attention_heads": 3})
    config.sample_users = 1
    with pytest.raises(ValueError, match="Joint76"):
        backend.format_data()


@pytest.mark.parametrize("model,options,expected", [
    ("MulT-TTE", [], (50, None, None)),
    ("MulT-TTE", ["--epochs", "4", "--timeout", "60", "--total-time", "180"], (4, 60, 180)),
    ("TrajBERT", [], (1, 1800, 7200)),
])
def test_training_budget(monkeypatch, sequence_dir, model, options, expected):
    import cli

    def capture(task, config, *args):
        assert (config.epochs, config.timeout_seconds, config.total_seconds) == expected
        if model == "MulT-TTE":
            assert config.formatted_input == sequence_dir.resolve() / "dataset/input_format/porto/MulTTTE"
        return SimpleNamespace(state=SimpleNamespace(root=sequence_dir), run=lambda: sequence_dir)

    monkeypatch.setattr(cli, "HarnessOrchestrator", capture)
    assert cli.main(["run", "--model", model, "--dataset", "porto",
                     "--data-root", str(sequence_dir), *options]) == 0


def test_earthquake_numeric_archive(sequence_dir):
    import pickle
    pytest.importorskip("torch")
    from harness.sequence_train import events
    path = sequence_dir / "x.pkl"
    path.write_bytes(pickle.dumps([[[1., 2., 3.], [4., 5., 6.]]]))
    assert events(path, None)[0][:, 1].tolist() == [1., 3.]
    path.write_bytes(pickle.dumps([[[1., 2., 3.], [1., 5., 6.]]]))
    with pytest.raises(ValueError, match="strictly"):
        events(path, None)
    path.write_bytes(pickle.dumps(Path("unexpected")))
    with pytest.raises(pickle.UnpicklingError):
        events(path, None)
