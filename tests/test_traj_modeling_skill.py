import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

import cli
from harness.experiment_tools import install_experiment_tools
from harness.llm_provider import ToolCall
from harness.profile import load_profile, parameter_schema
from harness.selection import CATALOG, ROOT, SKILL, read_json, validate_catalog, validate_selection
from harness.tool_base import ToolRegistry


@pytest.fixture
def catalog():
    return read_json(CATALOG)


@pytest.fixture
def selection(legacy_catalog):
    return {
        "status": "runnable",
        "selection": {
            "task": "Next_Location_Prediction", "model": "DeepMove", "dataset": "foursquare",
            "city": "NewYork", "mode": "joint", "metric_name": "Recall@5", "higher_is_better": True,
        },
    }


def reference(model, task, dataset, mode, evidence="paper"):
    return {
        "status": "reference_only",
        "reason": "The current Harness lacks this route.",
        "candidate": {"model": model, "task": task, "dataset": dataset, "mode": mode, "evidence": evidence},
    }


def test_catalog_and_skill_references(catalog):
    validate_catalog(catalog)
    skill_text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    with TemporaryDirectory() as directory:
        package = shutil.copytree(SKILL, Path(directory) / "traj-modeling").resolve()
        for document in package.rglob("*.md"):
            for link in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
                target = urlsplit(link)
                if target.scheme not in ("https", "http") and target.path:
                    path = (document.parent / target.path).resolve()
                    assert package in path.parents and path.is_file(), (document, link)
    skill_links = {urlsplit(link).path for link in re.findall(r"\]\(([^)]+)\)", skill_text)}
    for name, entry in catalog["models"].items():
        if not entry.get("skill_enabled", True):
            assert entry["card"] not in skill_links
            continue
        assert entry["card"] in skill_links, f"SKILL.md is missing route link to {name}: {entry['card']}"
    for block in re.findall(r"```json\n(.*?)\n```", skill_text, re.S):
        validate_selection(catalog, json.loads(block))


def test_card_and_tool_parameter_descriptions_match(catalog):
    for model, entry in catalog["models"].items():
        lines = (SKILL / entry["card"]).read_text(encoding="utf8").splitlines()
        for name, spec in entry["parameters"].items():
            rows = [line for line in lines if line.startswith(f"| `{name}` |")]
            assert len(rows) == 1 and spec["description"] in rows[0], (model, name)


def test_try_parameters_tool_schema_includes_catalog_descriptions(catalog):
    _, model_profile = load_profile("Next_Location_Prediction", "foursquare", "DeepMove")
    state = SimpleNamespace(
        task=SimpleNamespace(model="DeepMove"),
        config=SimpleNamespace(policy=None),
    )
    registry = ToolRegistry(state)
    install_experiment_tools(registry, SimpleNamespace(augmentation=None), model_profile)
    definition = registry.definitions(("try_parameters",))[0]
    properties = definition["parameters"]["$defs"]["ModelOverrides"]["properties"]
    expected = catalog["models"]["DeepMove"]["parameters"]
    for name, spec in expected.items():
        assert properties[name].get("description") == spec["description"]


@pytest.mark.parametrize(("model", "section", "key", "value", "error"), [
    ("DeepMove", "harness", "datasets", ["foursquare", "brightkite"], "execution route"),
    ("DeepMove", "harness", "backend_task", "invalid_task", "execution route"),
    ("DeepMove", "harness", "metric_name", "Acc@5", "execution route"),
    ("GraphMM", "metric", "legacy_key", "Accm", "legacy metric key"),
    ("LIMP", "metric", "legacy_key", "Acc@5", "legacy metric key"),
])
def test_catalog_detects_registration_and_metric_drift(catalog, model, section, key, value, error):
    catalog["models"][model][section][key] = value
    with pytest.raises(ValueError, match=error):
        validate_catalog(catalog)


@pytest.mark.parametrize("gate", [
    None, {"min_gain": 0.01}, {"min_gain": 0, "unit": "abs"}, {"min_gain": float("nan"), "unit": "abs"},
    {"min_gain": 0.01, "unit": "percent"}, {"min_gain": True, "unit": "abs"},
    {"min_gain": 0.01, "unit": "abs", "extra": 1},
])
def test_catalog_rejects_invalid_gate(catalog, gate):
    catalog["models"]["TrajGPT"]["gate"] = gate
    with pytest.raises(ValueError, match="gate must set"):
        validate_catalog(catalog)


@pytest.mark.parametrize(("model", "parameter", "value"), [
    ("DeepMove", "batch_size", 64),
    ("DeepTTE", "kernel_size", 8),
    ("LIMP", "max_tokens", 256),
])
def test_catalog_detects_valid_but_incorrect_defaults(catalog, model, parameter, value):
    catalog["models"][model]["parameters"][parameter]["default"] = value
    with pytest.raises(ValueError, match="parameter defaults differ"):
        validate_catalog(catalog)


@pytest.mark.parametrize(("field", "value"), [
    ("dataset", "brightkite"), ("dataset", "gowalla"), ("city", "Porto"), ("model", "GETNext"), ("mode", "pro"),
    ("metric_name", "Acc@5"), ("higher_is_better", False), ("higher_is_better", "true"),
])
def test_executable_selection_rejects_unsupported_or_incorrect_values(legacy_catalog, selection, field, value):
    catalog = legacy_catalog
    selection["selection"][field] = value
    with pytest.raises(ValueError):
        validate_selection(catalog, selection)


def test_executable_selection_and_parameter_guard(legacy_catalog, selection):
    catalog = legacy_catalog
    result = validate_selection(catalog, selection, {"dropout_p": 0.2, "rnn_type": "GRU"})
    assert result.selection.model_dump(exclude_unset=True) == selection["selection"]
    _, profile = load_profile("Next_Location_Prediction", "foursquare", "DeepMove")
    with pytest.raises(ValueError, match="rnn_type"):
        parameter_schema(profile).model_validate({"rnn_type": "RNN"})
    for overrides in ({}, {"rnn_type": "RNN"}, {"batch_size": "16"}, {"dropout_p": 1.0},
                      {"learning_rate": float("nan")}, {"max_epoch": 2}):
        with pytest.raises(ValueError):
            validate_selection(catalog, selection, overrides)
    selection["selection"]["mode"] = "da"
    with pytest.raises(ValueError, match="require po or joint"):
        validate_selection(catalog, selection, {"dropout_p": 0.2})


def test_reference_distinguishes_paper_candidate_and_execution(legacy_catalog):
    catalog = legacy_catalog
    brightkite = reference("DeepMove", "Next_Location_Prediction", "brightkite", "joint")
    gowalla = reference("DeepMove", "Next_Location_Prediction", "gowalla", "baseline", "candidate")
    graphmm = reference("GraphMM", "Map_Matching", "tencent", "joint")
    for payload in (brightkite, gowalla, graphmm):
        assert validate_selection(catalog, payload).status == "reference_only"
    gowalla["candidate"]["evidence"] = "paper"
    with pytest.raises(ValueError, match="evidence"):
        validate_selection(catalog, gowalla)
    brightkite["candidate"]["dataset"] = "foursquare"
    with pytest.raises(ValueError, match="executable Harness route"):
        validate_selection(catalog, brightkite)


def test_reference_parameter_constraints_apply_to_effective_values(catalog):
    bert = {"status": "runnable", "selection": dict(model="TrajBERT", task="Trajectory_Recovery",
            dataset="porto", city="Porto", mode="po", metric_name="MAE", higher_is_better=False)}
    assert validate_selection(catalog, bert, {"hidden_size": 126, "num_attention_heads": 3})
    with pytest.raises(ValueError, match="hidden_size must be divisible"):
        validate_selection(catalog, bert, {"num_attention_heads": 3})
    trajcl = {"status": "runnable", "selection": dict(model="TrajCL", task="Trajectory_Retrieval",
              dataset="porto", city="Porto", mode="po", metric_name="Hit@5", higher_is_better=True)}
    assert validate_selection(catalog, trajcl, {"embedding_dim": 64, "trans_attention_head": 4})
    with pytest.raises(ValueError, match="trans_attention_head"):
        validate_selection(catalog, trajcl, {"trans_attention_head": 3})
    limp = reference("LIMP", "Intent_Prediction", "beijing", "pro")
    assert validate_selection(catalog, limp, {"max_tokens": 200, "top_p": 0.2})
    with pytest.raises(ValueError, match="Unknown parameter"):
        validate_selection(catalog, limp, {"max_new_tokens": 256})


def test_registered_metric_is_emitted_by_the_libcity_evaluator(monkeypatch, catalog):
    pytest.importorskip("torch")
    library_parent = ROOT / "UniEnv/model_lib"
    monkeypatch.syspath_prepend(str(library_parent))
    from libcity.evaluator.traj_loc_pred_evaluator import TrajLocPredEvaluator

    config = read_json(library_parent / "libcity/config/evaluator/TrajLocPredEvaluator.json")
    evaluator = TrajLocPredEvaluator(None, dict(config, evaluate_method="sample"))
    evaluator.intermediate_result.update(total=2, hit=1, hit2=0)
    assert evaluator.evaluate()[catalog["models"]["DeepMove"]["harness"]["metric_name"]] == 0.5


@pytest.mark.parametrize("from_selection", [True, False])
def test_cli_dispatches_validated_task_with_run_policy(monkeypatch, selection, from_selection):
    launched = {}

    def orchestrator(task, config, profile, model_profile, provider):
        launched.update(task=task, config=config, profile=profile)
        return SimpleNamespace(state=SimpleNamespace(root=config.runs_dir), run=lambda: config.runs_dir)

    monkeypatch.setattr(cli, "HarnessOrchestrator", orchestrator)
    selection["selection"]["request"] = "Compare joint training with the selected augmentation policy."
    with TemporaryDirectory() as directory:
        root = Path(directory)
        formatted = root / "dataset/input_format/target/target_foursquare_NewYork.csv"
        formatted.parent.mkdir(parents=True)
        formatted.touch()
        selection_file = root / "selection.json"
        selection_file.write_text(json.dumps(selection), encoding="utf-8")
        policy = ROOT / "eval_harness/policies/da-paper10-v1.json"
        args = (["--selection", str(selection_file)] if from_selection else
                ["--model", "DeepMove", "--query", selection["selection"]["request"]])
        assert cli.main(["run", *args, "--data-root", directory, "--policy", str(policy)]) == 0
        assert launched["task"].model_dump() == selection["selection"]
        assert launched["config"].formatted_input == formatted.resolve()
        assert len(launched["config"].policy.allowed_da_operators) == 10
        assert launched["profile"]["metric_name"] == "Recall@5"


@pytest.mark.parametrize("invalid", ["wrong_metric", "reference_only", "conflicting_mode"])
def test_cli_refuses_to_launch_an_invalid_selection(monkeypatch, capsys, selection, invalid):
    def unexpected_launch(*args):
        pytest.fail("Invalid selection reached the training orchestrator")

    monkeypatch.setattr(cli, "HarnessOrchestrator", unexpected_launch)
    with TemporaryDirectory() as directory:
        selection_file = Path(directory) / "selection.json"
        extra = []
        if invalid == "wrong_metric":
            selection["selection"]["metric_name"] = "Acc@5"
            expected = "metric key"
        elif invalid == "reference_only":
            selection = reference("GraphMM", "Map_Matching", "tencent", "joint")
            expected = "requires status runnable"
        else:
            extra = ["--mode", "po"]
            expected = "--selection supplies"
        selection_file.write_text(json.dumps(selection), encoding="utf-8")
        assert cli.main(["run", "--selection", str(selection_file), *extra]) == 1
        assert expected in capsys.readouterr().err


def test_profiles_compile_model_scoped_routes_from_one_catalog(catalog):
    assert not (ROOT / "harness/profiles.json").exists()
    entry = catalog["models"]["DeepMove"]
    profile, model = load_profile(entry["task"], "foursquare", "DeepMove", catalog)
    assert profile["backend_task"] == "traj_loc_pred"
    assert profile["default_augmentation_proposals"] == [
        {"length": 3, "time_sort": "minimum"}, {"length": 3, "time_sort": "maximum"}]
    assert model["default_proposals"] == [{"learning_rate": 0.0005}, {"dropout_p": 0.25}]
    assert (model["batch_size"], model["learning_rate"]) == (32, 0.001)
    other = catalog["models"]["GETNext"]
    other["harness"] = dict(entry["harness"], datasets=["brightkite"], modes=["baseline"])
    with pytest.raises(ValueError, match="No Harness profile"):
        load_profile(entry["task"], "foursquare", "GETNext", catalog)
    with pytest.raises(ValueError, match="Unsupported Harness mode"):
        load_profile(entry["task"], "brightkite", "GETNext", catalog, mode="joint")


@pytest.mark.parametrize("field,proposal", [
    ("default_proposals", {"batch_size": 0}),
    ("default_proposals", {}),
    ("default_augmentation_proposals", {"operator": "Ti-delete"}),
])
def test_catalog_rejects_invalid_offline_proposals(catalog, field, proposal):
    catalog["models"]["DeepMove"]["harness"][field] = [proposal]
    with pytest.raises(ValueError):
        validate_catalog(catalog)


def test_upstream_reference_defaults_and_shared_latent_dimension(catalog):
    models = catalog["models"]
    assert all(spec["default"] is not None for entry in models.values() for spec in entry["parameters"].values())
    assert {k: v["default"] for k, v in models["GM-VSAE"]["parameters"].items()} == {
        "learning_rate": 0.001, "batch_size": 128, "hidden_size": 256, "latent_size": 256, "num_clusters": 10,
    }
    act = models["ActSTD"]["parameters"]
    assert act["hidden_size"]["default"] == 32
    assert (act["learning_rate"]["source_arg"], act["learning_rate"]["default"]) == ("lr", 0.001)
    assert models["GM-VSAE"]["harness"] is models["ActSTD"]["harness"] is None
    candidate = reference("GM-VSAE", "Trajectory_Anomaly_Detection", "porto", "po")
    assert validate_selection(catalog, candidate, {"hidden_size": 128})
    with pytest.raises(ValueError, match="latent_size must match"):
        validate_selection(catalog, candidate, {"hidden_size": 128, "latent_size": 64})


@pytest.mark.parametrize("routing", [
    ["--query", "Run PO-only S2TUL trajectory user linkage on Foursquare NYC (NewYork); "
     "model S2TUL; dataset foursquare; optimize parameters only; metric Acc@5."],
    ["--query", "使用S2TUL在纽约Foursquare做轨迹用户关联，仅调参，指标Acc@5"],
    ["--model", "S2TUL", "--dataset", "foursquare", "--task", "Trajectory_User_Linkage",
     "--city", "NYC", "--mode", "po", "--metric", "Acc@5"],
])
def test_evolve_explicit_selection_skips_provider(monkeypatch, tmp_path, routing):
    from traj_rsi import workflow

    def check_suite(args, task):
        assert (task.task, task.dataset, task.city, task.model, task.mode, task.metric_name,
                task.higher_is_better) == ("Trajectory_User_Linkage", "foursquare", "NewYork",
                                           "S2TUL", "po", "Acc@5", True)
        raise StopIteration

    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", lambda *a, **kw: pytest.fail("LLM selection"))
    monkeypatch.setattr(workflow, "prepare_suites", check_suite)
    with pytest.raises(StopIteration):
        cli.main(["evolve", "--llm-model", "offline", "--data-root", str(tmp_path), *routing])


def test_local_selection_checks_conflicts():
    from harness.selection import select_from_query
    catalog = cli.load_catalog()
    for query in ("S2TUL Foursquare NYC trajectory recovery", "S2TUL Foursquare Tokyo trajectory user linkage",
                  "S2TUL Foursquare NYC trajectory user linkage MAE"):
        with pytest.raises(ValueError, match="task for|requires"):
            select_from_query(query, None, catalog)


@pytest.mark.parametrize("execute", [True, False])
def test_cli_skill_selection_and_dispatch(monkeypatch, capsys, selection, execute):
    query = "纽约 Foursquare 做下一地点预测，联合优化"
    launches = []
    selection["selection"]["request"] = "discard model-written context"

    def complete(self, messages, tools, turn, timeout):
        assert self.model == "test-model"
        assert (SKILL / "SKILL.md").read_text(encoding="utf-8") in messages[0]["content"]
        assert '"paper_routes"' in messages[0]["content"]
        assert messages[1] == {"role": "user", "content": query}
        assert [tool["name"] for tool in tools] == ["submit_selection"]
        return ToolCall("submit_selection", selection)

    def orchestrator(task, config, profile, model, provider):
        launches.append((task, provider.model))
        return SimpleNamespace(state=SimpleNamespace(root=config.runs_dir), run=lambda: config.runs_dir)

    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)
    monkeypatch.setattr(cli, "HarnessOrchestrator", orchestrator)
    with TemporaryDirectory() as directory:
        csv = Path(directory) / "input.csv"
        csv.touch()
        args = ["run", "--auto-select", "--formatted-input", str(csv)] if execute else ["select"]
        assert cli.main([*args, "--query", query, "--llm-model", "test-model"]) == 0
    output = capsys.readouterr().out.splitlines()
    result = json.loads(output[0])
    assert result["selection"]["request"] == query
    if execute:
        assert launches[0][0].model_dump() == result["selection"]
        assert launches[0][1] == "test-model"
    else:
        assert len(output) == 1 and not launches


@pytest.mark.parametrize("response", [
    ToolCall("submit_selection", {"status": "needs_input", "reason": "Which city?"}),
    ToolCall("submit_selection", reference("GraphMM", "Map_Matching", "tencent", "joint")),
    ToolCall("try_parameters", {}),
    ToolCall("submit_selection", None),
    ToolCall("submit_selection", {"status": "runnable", "selection": {}}),
])
def test_auto_selection_never_falls_back_to_training(monkeypatch, capsys, response):
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", lambda *a, **kw: response)
    monkeypatch.setattr(cli, "HarnessOrchestrator", lambda *args: pytest.fail("Unexpected training"))
    with TemporaryDirectory() as directory:
        csv = Path(directory) / "input.csv"
        csv.touch()
        args = ["--query", "选择模型", "--llm-model", "test-model"]
        assert cli.main(["run", "--auto-select", "--formatted-input", str(csv), *args]) == 1
        output = capsys.readouterr()
        if response.arguments and "reason" in response.arguments:
            assert json.loads(output.out) == response.arguments
            assert cli.main(["select", *args]) == 0
            assert json.loads(capsys.readouterr().out) == response.arguments
        else:
            assert not output.out


def test_auto_selection_rejects_route_conflicts_before_provider(monkeypatch, capsys):
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", lambda *a, **kw: pytest.fail("Unexpected call"))
    args = ["run", "--auto-select", "--query", "joint", "--llm-model", "test-model"]
    assert cli.main([*args, "--mode", "baseline"]) == 1
    assert "supplies task" in capsys.readouterr().err
    assert cli.main(["select", "--query", "joint"]) == 1
    assert "--llm-model" in capsys.readouterr().err


def test_auto_selection_rejects_incorrect_metric(monkeypatch, capsys, selection):
    selection["selection"]["metric_name"] = "Acc@5"
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", lambda *a, **kw: ToolCall("submit_selection", selection))
    assert cli.main(["select", "--llm-model", "test-model", "--query", "joint"]) == 1
    output = capsys.readouterr()
    assert "metric key" in output.err and not output.out

