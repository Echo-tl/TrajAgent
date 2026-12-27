import json
from pathlib import Path
from typing import Literal, Union

from pydantic import Field, create_model

from .schemas import CheckedModel


SKILL = Path(__file__).resolve().parents[1] / "skills/traj-modeling"
CATALOG_PATH = SKILL / "specs/catalog.json"


def load_catalog(path=None):
    target = Path(path) if path is not None else CATALOG_PATH
    return json.loads(target.read_text(encoding="utf-8-sig"))


def load_profiles(catalog=None):
    """Compile executable routes only. Dataset and proposal scopes are per model."""
    data = load_catalog() if catalog is None else catalog
    tasks = {}
    for model_name, entry in data.get("models", {}).items():
        route = entry.get("harness")
        if route is None:
            continue
        task_name = entry["task"]
        task_profile = tasks.setdefault(task_name, {
            "backend": route["backend"],
            "backend_task": route["backend_task"],
            "metric_name": route["metric_name"],
            "higher_is_better": route["higher_is_better"],
            "datasets": list(route["datasets"]),
            "models": {},
        })
        for dataset in route["datasets"]:
            if dataset not in task_profile["datasets"]:
                task_profile["datasets"].append(dataset)
        parameters = entry.get("parameters", {})
        model_profile = {
            "divisibility": entry.get("divisibility", []),
            "datasets": list(route["datasets"]),
            "modes": list(route["modes"]),
            "parameters": parameters,
            "default_augmentation_proposals": list(route.get("default_augmentation_proposals", [])),
            "default_proposals": list(route.get("default_proposals", [])),
        }
        for key in ("batch_size", "learning_rate"):
            if key in parameters and parameters[key].get("default") is not None:
                model_profile[key] = parameters[key]["default"]
        task_profile["models"][model_name] = model_profile
    return tasks


def load_profile(task, dataset, model, catalog=None, *, mode=None):
    profile = load_profiles(catalog).get(task)
    selected = profile["models"].get(model) if profile else None
    if not selected or dataset not in selected["datasets"]:
        raise ValueError(f"No Harness profile for {task} / {dataset} / {model}.")
    if mode is not None and mode not in selected["modes"]:
        raise ValueError(f"Unsupported Harness mode for {model}: {mode}.")
    entry = (load_catalog() if catalog is None else catalog)["models"][model]["harness"]
    profile.update({key: entry[key] for key in ("backend", "backend_task", "metric_name", "higher_is_better")})
    profile["datasets"] = selected["datasets"]
    profile["default_augmentation_proposals"] = selected["default_augmentation_proposals"]
    return profile, selected


def parameter_groups(profile):
    """List only parameters available to this model's PO tool."""
    groups = {}
    for name, spec in profile["parameters"].items():
        if spec.get("tunable", True) and spec.get("category"):
            groups.setdefault(spec["category"], []).append(name)
    return groups


def parameter_schema(profile, *, include_fixed=False):
    fields = {}
    types = {"int": int, "float": float, "str": str}
    for name, spec in profile["parameters"].items():
        if not include_fixed and not spec.get("tunable", True):
            continue
        kind = types[spec["type"]]
        limits = {key: spec[key] for key in ("gt", "ge", "lt", "le") if key in spec}
        annotation = Literal[tuple(spec["choices"])] if "choices" in spec else kind
        if kind is not str and "choices" not in spec:
            limits["strict"] = True
        description = spec.get("description")
        if isinstance(description, str) and description.strip():
            limits["description"] = description.strip()
        fields[name] = (Union[annotation, None], Field(default=None, **limits))
    return create_model("ModelOverrides", __base__=CheckedModel, **fields)
