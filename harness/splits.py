"""Resolve the frozen validation indices shared by CLI, evolution and sealed evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

from .budgets import budget_for, registry
from .profile import load_catalog


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inputs_at(root):
    root = Path(root).resolve()
    if root.name == "input_format":
        if root.parent.name == "_splits_v2":
            return root.parent.parent
        return root
    if root.name == "dataset":
        return root / "input_format"
    return root / "dataset/input_format"


def resolve_source(root, model, dataset):
    inputs = inputs_at(root)
    spec = budget_for(model, dataset).split
    if (inputs / "_splits_v2").exists():
        if not spec:
            raise ValueError(f"No registered split for {model}/{dataset}")
        return (inputs / spec.source).resolve()
    if model == "MHSA" and dataset == "geolife":
        return inputs / "geolife/TrajGPT"
    if model in ("GETNext", "S2TUL", "MHSA", "VOLUNTEER", "CACSR"):
        return inputs / (f"{dataset}/NYC" if dataset == "foursquare" else f"{dataset}/global")
    folder = "MulTTTE" if model in ("MulT-TTE", "STHR", "MM-STGED", "MobilityGPT", "MMTEC") else model
    return inputs / ("Earthquake" if model == "DSTPP" else f"{dataset}/{folder}")


def _matches_for(source, model=None, dataset=None):
    inputs = inputs_at(next(p for p in source.parents if p.name == "input_format"))
    relative = source.relative_to(inputs).as_posix()
    return [
        (m, d) for m, datasets in registry().items() for d, plan in datasets.items()
        if plan.split and plan.split.source == relative
        and (model is None or m == model)
        and (dataset is None or d == dataset)
    ]


def identity(source, model=None, dataset=None):
    inputs = inputs_at(next(p for p in source.parents if p.name == "input_format"))
    matches = _matches_for(source, model=model, dataset=dataset)
    if len(matches) != 1:
        raise ValueError(f"Unregistered or ambiguous managed input: {source}. Use --data-root {inputs}")
    return matches[0]


def manifest(source, *, final=False, model=None, dataset=None):
    source = Path(source).resolve()
    inputs = next((p for p in source.parents if p.name == "input_format"), None)
    if inputs is None or not (inputs_at(inputs) / "_splits_v2").exists():
        return None
    inputs = inputs_at(inputs)
    if model is not None or dataset is not None:
        model, dataset = identity(source, model=model, dataset=dataset)
    else:
        matches = _matches_for(source)
        if not matches:
            raise ValueError(f"Unregistered or ambiguous managed input: {source}. Use --data-root {inputs}")
        if len(matches) == 1:
            model, dataset = matches[0]
        else:
            specs = [budget_for(m, d).split for m, d in matches]
            if any(spec != specs[0] for spec in specs[1:]):
                raise ValueError(f"Unregistered or ambiguous managed input: {source}. Use --data-root {inputs}")
            model, dataset = matches[0]
    spec = budget_for(model, dataset).split
    if not spec or source != (inputs / spec.source).resolve():
        raise ValueError(f"Wrong split directory for {model}/{dataset}. Use --data-root {inputs}")
    path = inputs / "_splits_v2" / spec.manifest
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec.sha256:
        raise ValueError(f"Split manifest changed: {path}")
    data = json.loads(raw)
    groups = [data["inner"], *data["evolve"]]
    ids = [i for group in groups for i in group]
    if (len(groups) not in (2, 5) or not all(groups) or len(set(ids)) != len(ids)
            or any(type(i) is not int or i < 0 for i in ids)):
        raise ValueError(f"Expected disjoint inner and one or four source groups: {path}")
    if set(data["sha256"]) != set(spec.files):
        raise ValueError("Manifest hash roles differ from the registered source")
    for key, expected in data["sha256"].items():
        if (key == "test" or key.startswith("test_")) and not final:
            continue
        filename = spec.files[key]
        if digest(source / filename) != expected:
            raise ValueError(f"Wrong data version: {source / filename}")
    if spec.unit == "journey_id":
        import numpy as np
        val_ids = np.load(source / spec.files["val"], allow_pickle=True)[:, 0].astype(int)
        if len(ids) != len(val_ids) or set(ids) != set(val_ids):
            raise ValueError("Journey IDs differ from the validation archive")
    elif spec.unit == "user_id":
        from .getnext_data import read_validation_users
        val_users = read_validation_users(source / spec.files["val"])
        if len(ids) != len(val_users) or set(ids) != set(val_users):
            raise ValueError("User IDs differ from the validation check-in file")
    elif spec.unit == "query_id":
        from .trajcl_data import read_validation_query_ids
        val_queries = read_validation_query_ids(source / spec.files["val_queries"])
        if len(ids) != len(val_queries) or set(ids) != set(val_queries):
            raise ValueError("Query IDs differ from the validation query file")
    else:
        from eval_harness.sequence import validation_indices
        allowed = validation_indices(source, model)
        if set(ids) != set(allowed):
            raise ValueError("Validation indices differ from the frozen holdout")
        if spec.unit == "archive_row":
            import numpy as np
            n = len(ids) + len(data["train"])
            if data["train"] != np.random.default_rng(42).permutation(n)[len(ids):].tolist():
                raise ValueError("TrajBERT training indices changed")
    # Verify the signed legacy shards before merging. Never resample validation IDs.
    outer = [item for group in data["evolve"] for item in group]
    return dict(inner=data["inner"], evolve=[outer], split_sha256=spec.sha256)


def fingerprint(source, legacy, *, model=None, dataset=None):
    split = manifest(source, model=model, dataset=dataset)
    if not split:
        return legacy
    return hashlib.sha256((legacy + split["split_sha256"]).encode()).hexdigest()


def inspect(root, model, dataset):
    entry = load_catalog()["models"][model]
    route = entry.get("harness")
    if not entry.get("skill_enabled", True) or not route or dataset not in route["datasets"]:
        raise ValueError(f"Not an active Harness route: {model}/{dataset}")
    source = resolve_source(root, model, dataset)
    part = manifest(source, model=model, dataset=dataset)
    if not part:
        raise ValueError(f"No _splits_v2 for {source}")
    if identity(source, model=model, dataset=dataset) != (model, dataset):
        raise ValueError("Wrong model or dataset directory")
    plan = budget_for(model, dataset)
    defaults = {k: v["default"] for k, v in entry["parameters"].items()}
    if "patience" in defaults:
        defaults["patience"] = plan.patience
    return dict(model=model, dataset=dataset, source=str(source), inner=len(part["inner"]),
                evolve=list(map(len, part["evolve"])), budget=plan.model_dump(),
                defaults=defaults)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--dataset")
    args = parser.parse_args()
    pairs = [(m, d) for m, datasets in registry().items() for d in datasets
             if args.model in (None, m) and args.dataset in (None, d)]
    if not pairs:
        parser.error("No registered model/dataset matches")
    print(json.dumps([inspect(args.data_root, *pair) for pair in pairs], indent=2, ensure_ascii=False))
