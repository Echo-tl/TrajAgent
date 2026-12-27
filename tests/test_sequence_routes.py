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
    ("MulT-TTE", [], (20, None, None)),
    ("MulT-TTE", ["--epochs", "4", "--timeout", "60", "--total-time", "180"], (4, 60, 180)),
    ("TrajBERT", [], (80, 1800, 7200)),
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


@pytest.mark.parametrize("model,dataset,city", [
    ("TrajBERT", "porto", "Porto"), ("DSTPP", "earthquake", "Unknown"),
    ("TrajGPT", "porto", "Porto"), ("TrajGPT", "geolife", "Beijing"),
])
def test_sequence_evolve_without_test_archive(sequence_dir, model, dataset, city):
    import json
    import pickle
    import numpy as np
    from eval_harness import sequence
    from harness.schemas import TaskSpec
    from traj_rsi.evolution import pilot_suite
    from traj_rsi.workflow import prepare_suites
    from traj_rsi.strategy import Gate

    entry = load_catalog()["models"][model]
    task = TaskSpec(model=model, dataset=dataset, city=city, mode="po",
                    metric_name=entry["metric"]["name"], higher_is_better=entry["metric"]["higher_is_better"],
                    task=entry["task"])
    args = SimpleNamespace(data_root=sequence_dir, pilot=False, llm_model="offline",
                           llm_tool_mode="auto", llm_extra_body={})
    root = sequence.source_dir(sequence_dir, task)
    root.mkdir(parents=True)
    if model == "TrajBERT":
        np.savez(root / "TrajBERT_porto_train.npz", traj=np.zeros((80, 2, 4)))
    elif model == "TrajGPT":
        for split in ("train", "val"):
            rows = ["sequence_id,region_id,x,y,arrival_time,departure_time"]
            for index in range(8):
                rows.extend((f"{split}-{index},a,0,0,0,1", f"{split}-{index},b,1,1,2,3"))
            (root / f"{split}.csv").write_text("\n".join(rows), encoding="utf8")
    else:
        for split in ("train", "val"):
            (root / f"data_{split}.pkl").write_bytes(pickle.dumps([[[1, 2, 3], [4, 5, 6]]] * 8))
    evolve, selection, final = prepare_suites(args, task)
    if sequence.nested_validation(evolve):
        assert selection == evolve and len(selection.cases) == 3
        args.separate_evolve = True
        diagnostic, development, _ = prepare_suites(args, task)
        args.separate_evolve = False
    else:
        diagnostic, development = evolve, selection
        assert len(evolve.cases) == 4
    assert development.purpose == "policy_selection"
    sequence.verify(root, development)
    with pytest.raises(ValueError, match="Unauthorized"):
        sequence.verify(root, development.model_copy(update={"cases": diagnostic.cases}))
    sequence.verify(root, evolve)
    screen = pilot_suite(evolve, 2)
    sequence.verify(root, screen)
    if sequence.nested_validation(evolve):
        assert [c.seed for c in evolve.cases] == [10, 11, 12]
        assert [c.seed for c in screen.cases] == [20, 21]
        assert len({c.partition.sha256 for c in evolve.cases + screen.cases}) == 1
    if model in ("TrajBERT", "TrajGPT"):
        assert evolve.budget.stage_turns == final.budget.stage_turns == 4
        assert screen.budget.stage_turns == 4
        assert screen.budget.epochs == min(evolve.budget.epochs, 30 if model == "TrajBERT" else 20)
        assert screen.budget.early_stopping_patience == evolve.budget.early_stopping_patience
        args.search_turns = 3
        short = prepare_suites(args, task)
        assert all(s.budget.stage_turns == 3 for s in short)
        assert pilot_suite(short[0], 1).budget.stage_turns == 3
        args.screen_turns = 2
        assert pilot_suite(prepare_suites(args, task)[0], 1).budget.stage_turns == 2
        args.screen_turns = 4
        with pytest.raises(ValueError, match="screen-turns"):
            prepare_suites(args, task)
    with pytest.raises(ValueError, match="Unauthorized"):
        sequence.verify(root, evolve.model_copy(update={"cases": final.cases}))
    profile, model_profile = load_profile(task.task, dataset, model, mode="po")
    nested = sequence.nested_validation(evolve)
    config = SimpleNamespace(sample_users=None, fixed_partition=evolve.cases[0].partition,
                             formatted_input=root, evaluation_purpose="diagnosis", sample_sequences=None, epochs=1,
                             sequence_outer_validation=nested)
    state = SimpleNamespace(config=config, root=sequence_dir, task=task)
    backend = BACKENDS[profile["backend"]](state, None, profile, model_profile)
    manifest = json.loads(backend.format_data().read_text(encoding="utf8"))
    assert "test" not in manifest["files"]
    if nested:
        parts = sequence.partitions(root)
        assert manifest["validation_ids"] == parts["inner"]
        outer = {i for group in parts["evolve"] for i in group}
        assert outer == {i for case in evolve.cases + selection.cases for i in case.partition.user_ids}
        assert all(set(c.partition.user_ids) == outer for c in evolve.cases + screen.cases)
        assert set(diagnostic.cases[0].partition.user_ids).isdisjoint(development.cases[0].partition.user_ids)
        assert set(parts["inner"]).isdisjoint(outer)
        assert set(parts["inner"]) | outer == set(sequence.validation_indices(root))
        assert len(parts["inner"]) == len(sequence.validation_indices(root)) * 6 // 10
        config.evaluation_purpose = "final_test"
        config.fixed_partition = final.cases[0].partition
        sealed = json.loads(backend.format_data().read_text(encoding="utf8"))
        assert "test" not in sealed["files"] and sealed["validation_ids"] == parts["inner"]
    else:
        assert manifest["validation_ids"] == list(config.fixed_partition.user_ids)
    gate = Gate.for_model(task.model)
    if model == "TrajGPT":
        assert gate.resolve().max_case_validation_regression == 0.03
        with pytest.raises(ValueError, match="attention heads"):
            backend.model_configuration({"num_heads": 3})
        return
    resolved = gate.resolve([{"baseline_validation": 0.02}])
    assert resolved.min_mean_net_validation_gain == pytest.approx(0.0002)
    assert resolved.max_case_validation_regression == pytest.approx(0.0006)


def test_catalog_gate_units():
    from harness.profile import load_catalog
    from traj_rsi.strategy import Gate

    for model in load_catalog()["models"]:
        gate = Gate.for_model(model)
        if gate.unit == "relative":
            with pytest.raises(ValueError):
                gate.resolve([{"baseline_validation": None}])
        criteria = gate.resolve([{"baseline_validation": 2}, {"baseline_validation": 4}])
        delta = gate.min_gain * (3 if gate.unit == "relative" else 1)
        assert criteria.min_mean_net_validation_gain == pytest.approx(delta)
        assert criteria.max_case_validation_regression == pytest.approx(3 * delta)


@pytest.mark.parametrize(("epochs", "steps", "expected"), [
    (5, 8, 15),      # GeoLife: about 8 steps per epoch is raised to the 120-step floor.
    (5, 253, 5),     # Porto: the requested budget already exceeds the floor.
    (1, 253, 1),     # A one-epoch pilot on a large corpus stays one epoch.
    (50, 8, 50),     # An explicit larger budget is never reduced.
])
def test_trajgpt_step_floor(epochs, steps, expected):
    from harness.trajgpt_data import effective_epochs
    assert effective_epochs(epochs, steps) == expected


@pytest.mark.parametrize(("epochs", "steps"), [(0, 8), (5, 0)])
def test_trajgpt_step_floor_rejects_empty_budget(epochs, steps):
    from harness.trajgpt_data import effective_epochs
    with pytest.raises(ValueError):
        effective_epochs(epochs, steps)


def test_trajbert_training_parameters():
    from harness.selection import validate_parameters
    entry = load_catalog()["models"]["TrajBERT"]
    defaults = {name: spec["default"] for name, spec in entry["parameters"].items()}
    assert defaults == {"hidden_size": 128, "num_attention_heads": 4, "num_hidden_layers": 2,
                        "learning_rate": 4e-5, "batch_size": 256, "dropout": 0.25, "weight_decay": 1e-5}
    validate_parameters(entry, {"learning_rate": 5e-4, "batch_size": 64, "dropout": 0.2, "weight_decay": 0})
    for bad in ({"learning_rate": 1e-2}, {"batch_size": 32}, {"dropout": 0.5}, {"weight_decay": -1e-5},
                {"dropout": float("nan")}):
        with pytest.raises(ValueError):
            validate_parameters(entry, bad)
    import json
    from pathlib import Path
    shipped = json.loads(Path("UniEnv/etc/model_config/TrajBERT.json").read_text(encoding="utf8"))
    assert shipped == defaults


def test_dstpp_training_parameters():
    import json
    from pathlib import Path
    from harness.selection import validate_parameters
    entry = load_catalog()["models"]["DSTPP"]
    defaults = {name: spec["default"] for name, spec in entry["parameters"].items()}
    assert defaults == {"batch_size": 64, "d_inner": 64, "n_layers": 4,
                        "learning_rate": 4e-4, "dropout": 0.25, "weight_decay": 0.01}
    validate_parameters(entry, {"learning_rate": 5e-4, "dropout": 0.2, "weight_decay": 0})
    for bad in ({"learning_rate": 1e-2}, {"learning_rate": 0}, {"dropout": 0.5}, {"weight_decay": 0.5}):
        with pytest.raises(ValueError):
            validate_parameters(entry, bad)
    shipped = json.loads(Path("UniEnv/etc/model_config/DSTPP.json").read_text(encoding="utf8"))
    assert shipped == defaults
