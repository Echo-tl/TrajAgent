from types import SimpleNamespace

import pytest

import cli
from harness.budgets import registry
from harness.calibrate import recommend, replay, screening
from harness.profile import load_catalog
from harness.selection import validate_selection


def test_active_budgets():
    models = load_catalog()["models"]
    assert {k for k,v in models.items() if not v.get("skill_enabled", True)} == {
        "DeepMove", "ROTAN", "HierETA", "TERI"}
    assert sum(map(len, registry().values())) == 20
    for name in ("DeepMove", "ROTAN", "HierETA", "TERI"):
        with pytest.raises(ValueError, match="disabled"):
            validate_selection(load_catalog(), dict(status="reference_only", reason="check",
                candidate=dict(task=models[name]["task"], model=name, dataset="porto",
                               mode="baseline", evidence="candidate")))


def test_replay_budget():
    assert replay([0,1,1,1,2], 2) == (2,4)
    assert replay([0,1,1,1,2], 2, 5) == (5,5)
    record = dict(history=[{"MAE": x} for x in [3,2,1]+[2]*17])
    plan = recommend([record]*3, "MAE", False)
    assert plan["formal_epochs"] == 5 and plan["patience"] == 3
    assert not plan["review_required"]
    assert recommend([dict(history=record["history"][:3])], "MAE", False)["extend_calibration"]
    with pytest.raises(ValueError):
        recommend([dict(record, early_stopped=True)], "MAE", False)
    group = [dict(history=[{"MAE": 5}, {"MAE": x}, {"MAE": x}]) for x in (1,2,3)]
    assert screening([group], "MAE", False, 3, 3)["recommendation"]["screen_epochs"] == 2


@pytest.mark.parametrize("model,dataset,epochs", [
    ("TrajBERT", "porto", 120), ("TrajGPT", "geolife", 80),
    ("MulT-TTE", "chengdu", 60), ("DSTPP", "earthquake", 100)])
def test_calibration_config(model, dataset, epochs, tmp_path, monkeypatch):
    def capture(task, config, *args):
        assert config.calibration and config.epochs == config.early_stopping_patience == epochs
        assert config.timeout_seconds is config.total_seconds is None
        return SimpleNamespace(state=SimpleNamespace(root=tmp_path), run=lambda: tmp_path)
    monkeypatch.setattr(cli, "HarnessOrchestrator", capture)
    args = ["run", "--budget", "calibration", "--model", model, "--dataset", dataset,
            "--data-root", str(tmp_path)]
    assert cli.main(args) == 0
    assert cli.main(args + ["--mode", "po"]) == 1


def test_calibration_excludes_test_archive(tmp_path):
    import json
    from harness.sequence_backend import GenerationBackend

    cfg = SimpleNamespace(formatted_input=tmp_path, calibration=True, fixed_partition=None,
                          sample_users=None, sample_sequences=None)
    task = SimpleNamespace(model="DSTPP", dataset="earthquake")
    state = SimpleNamespace(task=task, config=cfg, root=tmp_path)
    backend = GenerationBackend(state, None, {}, {"parameters": {}})
    for name in ("train", "val"):
        (tmp_path / f"data_{name}.pkl").touch()
    data = json.loads(backend.format_data().read_text(encoding='utf8'))
    assert set(data["files"]) == {"train", "val"} and data["calibration"]


@pytest.mark.parametrize("model", ["TrajGPT", "MulT-TTE"])
def test_budget_patience_is_not_a_search_parameter(model):
    from harness.profile import load_profile, parameter_schema
    from harness.selection import validate_parameters
    entry = load_catalog()["models"][model]
    _, profile = load_profile(entry["task"], "porto", model)
    assert "patience" in profile["parameters"]
    assert "patience" not in parameter_schema(profile).model_fields
    with pytest.raises(ValueError, match="fixed"):
        validate_parameters(entry, {"patience": 15})

def test_porto_screen_ranking_uses_outer_scores():
    from harness.calibrate_porto import GRID, SEEDS, summarize
    rows = [dict(seed=seed, config=name, outer={"5":{"MAE": 4-i}, "10":{"MAE": i}, "20":{"MAE": i}})
            for seed in SEEDS for i, name in enumerate(GRID)]
    result = summarize(rows)
    assert result["recommended_epochs"] == 10
    assert result["comparison"][0]["top1"] == 0
    for row in rows:
        row["outer"]["10"] = row["outer"]["5"]
    assert summarize(rows)["recommended_epochs"] == 20
