"""Validate the trajectory-modeling Skill catalog and selection output."""

import argparse
import ast
import json
import math
import operator
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Literal, Union

from pydantic import Field, TypeAdapter

from UniEnv.etc.settings import EVALUATE_METRIC, MODEL_TYPE

from .llm_provider import ModelProvider
from .skill_manager import document
from .orchestrator import BACKENDS, OPTIMIZATION_STAGES
from .profile import CATALOG_PATH as CATALOG, SKILL, load_profile, load_profiles, parameter_schema
from .schemas import (
    LEGACY_DA_OPERATOR_NAMES, PAPER_DA_OPERATOR_NAMES, CheckedModel, OptimizerPolicy, RunConfig, Stage, TaskSpec,
    augmentation_args, da_operator_names,
)


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_MODES = {*OPTIMIZATION_STAGES, "pro"}


class RunnableSelection(CheckedModel):
    status: Literal["runnable"]
    selection: TaskSpec


class ReferenceCandidate(CheckedModel):
    task: str
    dataset: str
    model: str
    mode: str
    evidence: Literal["paper", "candidate"]


class ReferenceSelection(CheckedModel):
    status: Literal["reference_only"]
    candidate: ReferenceCandidate
    reason: str = Field(min_length=1)


class NeedsInput(CheckedModel):
    status: Literal["needs_input"]
    reason: str = Field(min_length=1)


SELECTION = TypeAdapter(Annotated[Union[RunnableSelection, ReferenceSelection, NeedsInput],
                                 Field(discriminator="status")])
LIMITS = {"gt": operator.gt, "ge": operator.ge, "lt": operator.lt, "le": operator.le}
FIELD_TYPES = {"int": (int,), "float": (int, float), "str": (str,)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_parameters(entry, overrides):
    parameters = entry["parameters"]
    if not isinstance(overrides, dict):
        raise ValueError("Parameter overrides must be a JSON object.")
    unknown = overrides.keys() - parameters.keys()
    if unknown:
        raise ValueError(f"Unknown parameter(s): {', '.join(sorted(unknown))}.")
    for key in overrides:
        if not parameters[key].get("tunable", True):
            raise ValueError(f"{key} is fixed by the training budget.")
    values = {name: spec["default"] for name, spec in parameters.items()}
    values.update(overrides)
    for name, spec in parameters.items():
        if parent := spec.get("derived_from"):
            if spec["default"] != parameters[parent]["default"] or (
                    name in overrides and values[name] != values[parent]):
                raise ValueError(f"{name} must match {parent}.")
            if name not in overrides:
                values[name] = values[parent]
    for name, value in values.items():
        spec = parameters[name]
        if type(value) not in FIELD_TYPES[spec["type"]] or (type(value) is float and not math.isfinite(value)):
            raise ValueError(f"{name} must be a finite value of type {spec['type']}.")
        if "choices" in spec and value not in spec["choices"]:
            raise ValueError(f"{name} must be one of {spec['choices']}.")
        for limit, compare in LIMITS.items():
            if limit in spec and not compare(value, spec[limit]):
                raise ValueError(f"{name} violates {limit} {spec[limit]}.")
    for rule in entry.get("divisibility", []):
        dividend, divisor = rule["dividend"], rule["divisor"]
        if not values[divisor] or values[dividend] % values[divisor]:
            raise ValueError(f"{dividend} must be divisible by {divisor}.")


def validate_catalog(catalog):
    if catalog["schema_version"] != 2:
        raise ValueError("Expected catalog version 2.")

    from .budgets import registry
    plans = registry()
    for name, entry in catalog["models"].items():
        if entry.get("skill_enabled", True) and entry.get("harness"):
            if set(plans.get(name, {})) != set(entry["harness"]["datasets"]):
                raise ValueError(f"Training budget coverage mismatch: {name}")
            if entry["harness"]["backend"] != "libcity_trajectory" and any(
                    plan.split is None for plan in plans[name].values()):
                raise ValueError(f"Missing split registration: {name}")
    if not load_profiles(catalog):
        raise ValueError("Catalog has no registered Harness routes.")

    for name, entry in catalog["models"].items():
        card = (SKILL / entry["card"]).resolve()
        if (entry["task_category"] not in catalog["task_categories"] or
                SKILL.resolve() not in card.parents or not card.is_file()):
            raise ValueError(f"{name}: unknown task category or missing model card.")
        reference = entry["reference"]
        datasets = set(reference["candidate_datasets"])
        modes = set(reference["candidate_modes"])
        for route in reference["paper_routes"]:
            if route["source"] not in catalog["sources"]:
                raise ValueError(f"{name}: unknown paper source {route['source']}.")
            datasets.update(route["datasets"])
            modes.update(route["modes"])
        allowed_types = {entry["data_type"], *entry.get("additional_data_types", ())}
        if modes - REFERENCE_MODES or any(
            catalog["datasets"].get(dataset, {}).get("data_type") not in allowed_types for dataset in datasets
        ):
            raise ValueError(f"{name}: incompatible reference dataset or mode.")

        try:
            validate_parameters(entry, {})
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        defaults = {param: spec["default"] for param, spec in entry["parameters"].items()}
        source = entry["parameter_source"]
        configured = None
        if source and source.endswith(".json"):
            configured = read_json(ROOT / source)
            if "parameter_section" in entry:
                configured = configured[entry["parameter_section"]]
            if name == "MulT-TTE":
                cities = read_json((ROOT / source).with_name("data_config.json"))
                batches = {c["batch_size"] for c in cities.values()}
                if batches != {defaults["batch_size"]}:
                    raise ValueError("MulT-TTE batch size differs from the city configuration.")
                module = ast.parse((ROOT / source).parents[1].joinpath("main.py").read_text(encoding="utf8"))
                for node in ast.walk(module):
                    if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
                        for flag in node.args:
                            if isinstance(flag, ast.Constant) and flag.value.startswith("--"):
                                for kw in node.keywords:
                                    if kw.arg == "default":
                                        configured[flag.value[2:]] = ast.literal_eval(kw.value)
                configured["batch_size"] = defaults["batch_size"]
                if entry["upstream_epochs"] != configured["epochs"]:
                    raise ValueError("MulT-TTE epoch budget differs from main.py.")
        elif name == "LIMP":
            # Read the literal defaults without importing the legacy LLM stack.
            module = ast.parse((ROOT / source).read_text(encoding="utf-8"))
            method = next(node for node in ast.walk(module)
                          if isinstance(node, ast.FunctionDef) and node.name == "get_default_parameters")
            configured = ast.literal_eval(next(node.value for node in method.body if isinstance(node, ast.Return)))
        if configured is not None and defaults != {param: configured[param] for param in defaults}:
            raise ValueError(f"{name}: parameter defaults differ from {source}.")
        legacy_model = entry.get("legacy_model_id", name)
        # LIMP's separate PRO pipeline reports per-user accuracy.
        legacy_key = None if name == "LIMP" else EVALUATE_METRIC.get(MODEL_TYPE.get(legacy_model))
        if entry["metric"]["legacy_key"] != legacy_key:
            raise ValueError(f"{name}: legacy metric key differs from UniEnv.")
        gate = entry.get("gate")
        if (not isinstance(gate, dict) or set(gate) != {"min_gain", "unit"} or gate["unit"] not in ("abs", "relative")
                or isinstance(gate["min_gain"], bool) or not isinstance(gate["min_gain"], (int, float))
                or not math.isfinite(gate["min_gain"]) or gate["min_gain"] <= 0):
            raise ValueError(f"{name}: gate must set a positive finite min_gain and unit abs or relative.")
        if entry["harness"] is not None:
            validate_harness_entry(name, entry, load_profile(entry["task"], entry["harness"]["datasets"][0], name, catalog)[0], defaults)


def validate_harness_entry(name, entry, profile, defaults):
    model_profile = profile["models"][name]
    backend_type = BACKENDS.get(profile["backend"])
    if backend_type is None:
        raise ValueError(f"{name}: unknown execution route backend.")
    has_da = backend_type.augmentation is not None
    modes = [
        mode for mode, stages in OPTIMIZATION_STAGES.items() if has_da or Stage.OPTIMIZE_DA not in stages
    ]
    route = entry["harness"]
    if (not route["datasets"] or set(route["datasets"]) - set(backend_type.supported_datasets)
            or not route["modes"] or set(route["modes"]) - set(modes)
            or route["da_operators"] != (list(da_operator_names()) if has_da else [])):
        raise ValueError(f"{name}: execution route incompatible with the backend.")
    for proposal in model_profile["default_augmentation_proposals"]:
        if not has_da:
            raise ValueError(f"{name}: backend does not support augmentation.")
        augmentation_args(None).model_validate(proposal)
    for proposal in model_profile["default_proposals"]:
        if not proposal:
            raise ValueError(f"{name}: empty parameter proposal.")
        validate_parameters(entry, proposal)
    da_policies = {"paper_da_policy": PAPER_DA_OPERATOR_NAMES, "legacy_da_policy": LEGACY_DA_OPERATOR_NAMES}
    for field, operators in da_policies.items():
        if policy_path := entry.get(field):
            policy = OptimizerPolicy.model_validate(read_json(ROOT / policy_path))
            if not has_da or policy.allowed_da_operators != operators:
                raise ValueError(f"{name}: invalid {field}.")
    metric = entry["metric"]
    if (metric["name"], metric["higher_is_better"]) != (profile["metric_name"], profile["higher_is_better"]):
        raise ValueError(f"{name}: execution route metric differs from the model metric.")
    parameter_schema(model_profile, include_fixed=True).model_validate(defaults)
    task = TaskSpec(task=entry["task"], model=name, dataset=route["datasets"][0], city="Unknown",
                    mode="baseline", metric_name=profile["metric_name"], higher_is_better=profile["higher_is_better"])
    config = RunConfig(python=Path(sys.executable), formatted_input=ROOT, runs_dir=ROOT)
    state = SimpleNamespace(task=task, config=config, root=ROOT)
    # Compare with the installed baseline even when validating a proposed catalog in memory.
    installed, installed_model = load_profile(task.task, task.dataset, name)
    if profile["backend_task"] != installed["backend_task"]:
        raise ValueError(f"{name}: execution route differs from the installed backend task.")
    configured = backend_type(state, None, profile, installed_model).model_configuration({})
    if defaults != {param: configured[param] for param in defaults}:
        raise ValueError(f"{name}: parameter defaults differ from the effective Harness baseline.")


def validate_selection(catalog, payload, overrides=None):
    result = SELECTION.validate_python(payload, strict=True)
    if overrides is not None and (not isinstance(overrides, dict) or not overrides):
        raise ValueError("Parameter overrides must be a non-empty JSON object.")
    if isinstance(result, NeedsInput):
        if overrides is not None:
            raise ValueError("Parameter overrides require a model selection.")
        return result

    selected = result.selection if isinstance(result, RunnableSelection) else result.candidate
    entry = catalog["models"].get(selected.model)
    if entry is None or selected.task != entry["task"]:
        raise ValueError(f"Unknown model for task: {selected.model} / {selected.task}.")
    if not entry.get("skill_enabled", True):
        raise ValueError(f"Model temporarily disabled in Skill: {selected.model}")
    route = entry["harness"]
    is_runnable = route is not None and selected.dataset in route["datasets"] and selected.mode in route["modes"]
    if isinstance(result, RunnableSelection):
        if not is_runnable:
            raise ValueError("No executable Harness route for this task, model, dataset and mode.")
        if selected.model == "S2TUL" and selected.dataset == "foursquare" and selected.city != "NewYork":
            raise ValueError("S2TUL Foursquare requires NewYork.")
        if selected.city not in catalog["datasets"][selected.dataset]["cities"]:
            raise ValueError(f"Unknown city for {selected.dataset}: {selected.city}.")
        profile, model_profile = load_profile(selected.task, selected.dataset, selected.model, catalog)
        if (selected.metric_name, selected.higher_is_better) != (profile["metric_name"], profile["higher_is_better"]):
            raise ValueError("Selection metric key or direction differs from the Harness profile.")
        if overrides is not None:
            if Stage.OPTIMIZE_PO not in OPTIMIZATION_STAGES[selected.mode]:
                raise ValueError("Harness parameter proposals require po or joint mode.")
            parameter_schema(model_profile).model_validate(overrides)
    else:
        if is_runnable:
            raise ValueError("This combination has an executable Harness route.")
        reference = entry["reference"]
        paper = any(selected.dataset in item["datasets"] and selected.mode in item["modes"]
                    for item in reference["paper_routes"])
        candidate = (selected.dataset in reference["candidate_datasets"]
                     and selected.mode in reference["candidate_modes"])
        if not (paper or candidate) or selected.evidence != ("paper" if paper else "candidate"):
            raise ValueError("Reference combination or evidence does not match the catalog.")

    if overrides is not None:
        validate_parameters(entry, overrides)
    return result


TASK_NAMES = {
    "Trajectory_User_Linkage": ("轨迹用户关联", "轨迹用户链接", "TUL"),
    "Next_Location_Prediction": ("下一地点预测", "下一位置预测", "下一跳预测"),
    "Travel_Time_Estimation": ("行程时间估计", "旅行时间估计", "出行时间估计"),
    "Trajectory_Recovery": ("轨迹恢复", "轨迹补全"),
    "Trajectory_Retrieval": ("轨迹检索",),
    "Trajectory_Generation": ("轨迹生成",),
    "Trajectory_Representation": ("轨迹表征", "轨迹表示", "签到轨迹表征", "GPS轨迹表征"),
}
CITY_NAMES = {"NewYork": ("New York", "NYC", "纽约"), "Tokyo": ("东京",),
              "Beijing": ("北京",), "Chengdu": ("成都",), "Porto": ("波尔图",)}
MODE_NAMES = {"po": ("仅调参", "仅优化参数", "参数优化", "optimize parameters only"),
              "joint": ("联合优化",), "baseline": ("基线模式",), "da": ("仅数据增强",)}


def mentioned(query, names, aliases=None):
    """Match whole catalog identifiers, including Chinese text adjacent to Latin names."""
    found = set()
    for name in names:
        for term in (name, *(aliases or {}).get(name, ())):
            pattern = re.escape(term).replace("_", r"[\s_-]+")
            if re.search(r"(?<![a-z0-9])" + pattern + r"(?![a-z0-9])", query, re.I):
                found.add(name)
                break
    return found


def catalog_selection(catalog, *, model, dataset, task=None, city=None, mode=None, metric=None, query=""):
    """Resolve explicit fields using the same validation as an LLM selection."""
    def resolve(value, names, field, aliases=None):
        for name in names:
            if any(value.casefold() == term.casefold() for term in
                   (name, name.replace("_", " "), *(aliases or {}).get(name, ()))):
                return name
        raise ValueError(f"Unknown {field}: {value}")

    model = resolve(model, catalog["models"], "model")
    dataset = resolve(dataset, catalog["datasets"], "dataset")
    entry = catalog["models"][model]
    route = entry.get("harness")
    if not route or dataset not in route["datasets"]:
        raise ValueError(f"No executable route for {model} on {dataset}.")
    if task:
        resolve(task, [entry["task"]], f"task for {model}", TASK_NAMES)
    cities = catalog["datasets"][dataset]["cities"]
    if city:
        city = resolve(city, cities, "city", CITY_NAMES)
    elif len(cities) == 1:
        city = cities[0]
    elif model in ("S2TUL", "VOLUNTEER", "CACSR", "GETNext", "MHSA") and dataset == "foursquare":
        city = "NewYork"
    else:
        raise ValueError(f"Specify a city for {dataset}: {cities}")
    if metric and metric.casefold() != route["metric_name"].casefold():
        raise ValueError(f"{model} requires {route['metric_name']}, got {metric}.")
    selection = dict(model=model, dataset=dataset, task=entry["task"], city=city,
                     mode=mode or ("joint" if "joint" in route["modes"] else "po"),
                     metric_name=route["metric_name"], higher_is_better=route["higher_is_better"],
                     request=query)
    return validate_selection(catalog, dict(status="runnable", selection=selection))


def explicit_query(query, catalog):
    models = mentioned(query, catalog["models"])
    datasets = mentioned(query, catalog["datasets"])
    tasks = mentioned(query, {entry["task"] for entry in catalog["models"].values()}, TASK_NAMES)
    if any(len(items) != 1 for items in (models, datasets, tasks)):
        return None
    if re.search(r"\b(?:not|except|exclude|instead of)\b|不要|排除|不使用", query, re.I):
        return None
    model, dataset, task = models.pop(), datasets.pop(), tasks.pop()
    cities = mentioned(query, {c for d in catalog["datasets"].values() for c in d["cities"]}, CITY_NAMES)
    modes = mentioned(query, MODE_NAMES, MODE_NAMES)
    metrics = set(re.findall(r"(?<![a-z0-9])(?:[a-z]+@\d+|mae|rmse|mse|mape|accuracy|jsd)(?![a-z0-9])",
                             query.casefold()))
    if any(len(items) > 1 for items in (cities, modes, metrics)):
        return None
    if not cities and len(catalog["datasets"][dataset]["cities"]) > 1 and model not in ("S2TUL", "VOLUNTEER", "CACSR", "GETNext", "MHSA"):
        return None
    return catalog_selection(catalog, model=model, dataset=dataset, task=task, query=query,
                             city=next(iter(cities), None), mode=next(iter(modes), None),
                             metric=next(iter(metrics), None))


def select_from_query(query: str, provider: ModelProvider, catalog, timeout=None, log=None, *, eligible=None):
    """Resolve an unambiguous request locally before building the full selection prompt."""
    if not query or not query.strip() or len(query) > 4000:
        raise ValueError("Supply a non-empty --query of at most 4000 characters.")
    validate_catalog(catalog)
    direct = explicit_query(query, catalog)
    if direct is not None:
        return direct
    if provider is None:
        raise ValueError("Automatic selection requires --llm-model.")
    requested = mentioned(query, catalog["models"])
    if eligible is not None and requested:
        eligible = eligible | requested
    routes = {}
    for name, entry in catalog["models"].items():
        if not entry.get("skill_enabled", True):
            continue
        route = entry["harness"]
        if eligible is not None and name not in eligible:
            continue
        routes[name] = {
            "task": entry["task"],
            "harness": {key: route[key] for key in (
                "datasets", "modes", "metric_name", "higher_is_better"
            )} if route else None,
            "reference": entry["reference"],
        }
    skill = document("SKILL.md") + "\n" + document("references/datasets.md")
    routing = json.dumps({"datasets": catalog["datasets"], "models": routes},
                         ensure_ascii=False, separators=(",", ":"))
    messages = [
        {"role": "system", "content": (
            f"{skill}\n\n当前选型目录（以此为准）\n{routing}\n"
            "仅执行选型，调用一次 submit_selection，参数直接使用上面的选型 JSON。"
            "仅 harness 明确支持的组合可返回 runnable，不要替换用户指定的任务、数据或模型。"
            "信息不足时返回 needs_input。省略 request，程序会保留原始请求。"
        )},
        {"role": "user", "content": query},
    ]
    # Keep an object at the tool schema root for compatible APIs. The discriminated
    # union below enforces required and forbidden fields for each status.
    tool = {
        "name": "submit_selection", "description": "Return one trajectory model selection.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["status"],
            "properties": {
                "status": {"type": "string", "enum": ["runnable", "reference_only", "needs_input"]},
                "selection": TaskSpec.model_json_schema(),
                "candidate": ReferenceCandidate.model_json_schema(),
                "reason": {"type": "string", "minLength": 1},
            },
        },
    }
    call = provider.complete(messages, [tool], turn=1, timeout=timeout)
    if log is not None and call.exchange is not None:
        log.append({"kind": "model_selection", "query": query, **call.exchange})
    if call.name != tool["name"] or not isinstance(call.arguments, dict):
        raise ValueError("Model did not return a submit_selection tool call with JSON arguments.")
    result = validate_selection(catalog, call.arguments)
    if isinstance(result, RunnableSelection):
        if eligible is not None and result.selection.model not in eligible:
            raise ValueError("Automatic evolution is restricted to preferred models.")
        result.selection.request = query
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", nargs="?", type=Path, help="Selection JSON file to validate.")
    parser.add_argument("--overrides", type=Path, help="Optional parameter override JSON for the selected model.")
    args = parser.parse_args(argv)
    if args.overrides and args.selection is None:
        parser.error("--overrides requires a selection JSON file.")
    try:
        catalog = read_json(CATALOG)
        validate_catalog(catalog)
        if args.selection is not None:
            overrides = read_json(args.overrides) if args.overrides else None
            if args.overrides and not isinstance(overrides, dict):
                raise ValueError("Parameter overrides must be a JSON object.")
            result = validate_selection(catalog, read_json(args.selection), overrides)
            print(result.model_dump_json())
        else:
            print(f"Catalog v{catalog['schema_version']}: {len(catalog['models'])} models, "
                  f"{len(catalog['task_categories'])} task categories, {len(catalog['datasets'])} datasets.")
    except (KeyError, OSError, StopIteration, SyntaxError, TypeError, ValueError) as error:
        print(f"Validation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
