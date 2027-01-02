"""Outer cohorts for recovery archives and event sequences."""
import json
import os
import pickle
from pathlib import Path

import numpy as np

from harness import splits
from .suite import Suite, digest_file, digest_json


class EventReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Earthquake input must be plain numeric sequences.")


def source_dir(root, task):
    return splits.resolve_source(root, task.model, task.dataset)


def fingerprint(root, model=None):
    if root.name == "TrajCL" or (root / "val_queries.jsonl").is_file():
        files = [root / "train.csv", root / "val_queries.jsonl", root / "val_gallery.jsonl", root / "val_pairs.csv"]
    elif (root / "train.npy").is_file() and (root / "val.npy").is_file():
        files = [root / "train.npy", root / "val.npy"]
    elif root.name == "TrajGPT" or ((root / "train.csv").is_file() and (root / "val.csv").is_file()):
        files = [root / "train.csv", root / "val.csv"]
    elif root.name == "Earthquake":
        files = [root / "data_train.pkl", root / "data_val.pkl"]
    else:
        files = [root / f"TrajBERT_{root.parent.name}_train.npz"]
    return splits.fingerprint(root, digest_json({path.name: digest_file(path) for path in files}), model=model)


NESTED_MODELS = ("TrajBERT", "TrajGPT", "GETNext", "S2TUL", "TrajCL", "MHSA", "STHR", "MM-STGED", "MobilityGPT", "VOLUNTEER", "CACSR", "MMTEC")


def nested_validation(suite):
    return suite.model in (*NESTED_MODELS, "DSTPP") and suite.suite_id.endswith(("-v2", "-v2-screen"))


def validation_indices(root, model=None):
    if root.name == "TrajCL" or (root / "val_queries.jsonl").is_file():
        from harness.trajcl_data import read_validation_query_ids
        indices = np.asarray(read_validation_query_ids(root / "val_queries.jsonl"), dtype=np.int64)
    elif model in ("STHR", "MM-STGED", "MobilityGPT", "MMTEC") or (root / "val.npy").is_file():
        indices = np.load(root / "val.npy", allow_pickle=True)[:, 0].astype(np.int64)
    elif root.name == "TrajGPT":
        from harness.trajgpt_data import read_visits
        indices = np.arange(len(read_visits(root / "val.csv")))
    elif root.name == "Earthquake":
        with (root / "data_val.pkl").open("rb") as stream:
            count = len(EventReader(stream).load())
        indices = np.arange(count)
    elif model == "S2TUL" or root.name == "S2TUL":
        from harness.s2tul_data import sessions
        indices = np.arange(len(sessions(root / "val.csv")))
    elif (root / "val.csv").is_file():
        from harness.mhsa_data import detect_format
        if detect_format(root / "val.csv") == "staypoint":
            from harness.trajgpt_data import read_visits
            indices = np.arange(len(read_visits(root / "val.csv")))
        else:
            from harness.getnext_data import read_validation_users
            indices = np.asarray(read_validation_users(root / "val.csv"), dtype=np.int64)
    else:
        with np.load(root / f"TrajBERT_{root.parent.name}_train.npz", allow_pickle=False) as archive:
            count = len(archive["traj"])
        indices = np.random.default_rng(42).permutation(count)[:max(1, count // 10)]
    return indices


def cohorts(root):
    indices = validation_indices(root)
    if len(indices) < 4:
        raise ValueError("At least four validation sequences are required for evolution.")
    return [group.tolist() for group in np.array_split(indices, 4)]


def outer_groups(groups, purpose):
    if purpose not in ("diagnosis", "policy_selection"):
        raise ValueError("Unexpected outer role.")
    result = []
    for ids in groups:
        cut = len(ids) // 2
        if not cut:
            raise ValueError("Separate diagnosis and selection require at least two outer samples.")
        result.append(ids[:cut] if purpose == "diagnosis" else ids[cut:])
    return result


def partitions(root, model=None):
    saved = splits.manifest(root, model=model)
    if saved:
        return saved
    indices = validation_indices(root, model)
    if (root.name in ("TrajGPT", "TrajCL") or (root / "val.csv").is_file()
            or (root / "val.npy").is_file() or (root / "val_queries.jsonl").is_file()):
        indices = np.random.default_rng(42).permutation(indices)
    cut = len(indices) * 6 // 10
    if cut < 1 or cut >= len(indices):
        raise ValueError("Nested validation needs an inner set and a nonempty outer cohort.")
    return {"inner": indices[:cut].tolist(),
            "evolve": [indices[cut:].tolist()]}


def verify(root, suite):
    saved = splits.manifest(root, final=suite.purpose == "final_test", model=suite.model, dataset=suite.dataset)
    if saved and not nested_validation(suite):
        raise ValueError("Managed splits require a nested validation suite")
    if suite.purpose == "final_test":
        allowed = [[-1]]
    elif suite.suite_id.startswith("split-") and nested_validation(suite):
        allowed = outer_groups(partitions(root, suite.model)["evolve"], suite.purpose)
    elif suite.suite_id.startswith("split-") and suite.purpose in ("diagnosis", "policy_selection"):
        allowed = cohorts(root)[:2] if suite.purpose == "diagnosis" else cohorts(root)[2:]
    elif suite.purpose == "diagnosis":
        allowed = partitions(root, suite.model)["evolve"] if nested_validation(suite) else cohorts(root)
    else:
        raise ValueError("Unexpected sequence evaluation purpose.")
    for case in suite.cases:
        ids = list(case.partition.user_ids)
        if ids not in allowed or digest_json(ids) != case.partition.sha256:
            raise ValueError("Unauthorized sequence partition.")


def suites(args, task):
    root = source_dir(args.data_root, task)
    digest = fingerprint(root, task.model)
    from harness.budgets import budget_for
    plan = budget_for(task.model, task.dataset)
    budget = dict(epochs=1 if args.pilot else plan.formal_epochs,
                  sample_sequences=(plan.screen_samples or plan.formal_samples) if args.pilot else plan.formal_samples,
                  early_stopping_patience=None if args.pilot else plan.patience,
                  stage_turns=1 if args.pilot else plan.stage_turns,
                  threads=4, timeout_seconds=None, total_seconds=None)

    nested = task.model in NESTED_MODELS or splits.manifest(root, model=task.model, dataset=task.dataset) is not None
    turns = getattr(args, "search_turns", None)
    if nested and not args.pilot:
        budget["stage_turns"] = plan.stage_turns if turns is None else turns
    version = "v2" if nested else "v1"

    def build(role, groups, seeds):
        cases = [dict(case_id=f"{role}-{index}-{seed}", seed=seed,
                      partition=dict(user_ids=ids, sha256=digest_json(ids)))
                 for index, ids in enumerate(groups) for seed in seeds]
        return Suite(**task.model_dump(exclude={"request"}), purpose=role,
                     suite_id=f"{task.dataset}-{task.model}-{role}-{version}", data_sha256=digest,
                     cases=cases, budget=budget, llm_model=args.llm_model,
                     llm_tool_mode=args.llm_tool_mode, llm_extra_body=args.llm_extra_body)

    groups = partitions(root, task.model)["evolve"] if nested else cohorts(root)
    evolve = build("diagnosis", groups, [10] if args.pilot else ([10, 11, 12] if nested else [10, 11]))
    final = build("final_test", [[-1]], [100, 101, 102])
    return evolve, evolve, final


def score(harness, suite, case, source, *, skip_baseline=False, winners=None):
    """Read the outer fold only after inner search has committed to its winner."""
    from harness.state import write_json
    state = harness.state
    root = state.root
    summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
    final = suite.purpose == "final_test"
    experiments = [summary["best_exp_id"]] if final else [
        record.exp_id for record in state.records if record.status == "success"]
    if final and winners:
        experiments = list(dict.fromkeys(winners))
    if skip_baseline and suite.purpose in ("diagnosis", "policy_selection"):
        experiments.remove(summary["baseline_exp_id"])
        experiments = [eid for eid in experiments if eid not in getattr(state, "cached_outer", {})]
        if not experiments:
            write_json(root / "outer_metrics.json", {})
            return
    write_json(root / "outer_request.json", {
        "experiments": experiments, "ids": list(case.partition.user_ids),
        "source": str(source), "final": final, "seed": case.seed,
        "device": "cpu" if state.config.gpu_id is None else f"cuda:{state.config.gpu_id}",
    })
    with harness.runner.gpu_lock():
        harness.runner.run(["-m", "eval_harness.sequence"], root,
                           dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                                OMP_NUM_THREADS=str(suite.budget.threads)),
                           root / "logs/outer.log", train=False)


def held_out_file(model, dataset):
    return {
        "TrajGPT": "test.csv",
        "GETNext": "test.csv",
        "MHSA": "test.csv",
        "S2TUL": "test.csv",
        "STHR": "test.npy",
        "MM-STGED": "test.npy",
        "MobilityGPT": "test.npy",
        "VOLUNTEER": "test.csv",
        "CACSR": "test.csv",
        "MMTEC": "test.npy",
        "DSTPP": "data_test.pkl",
    }.get(model, f"TrajBERT_{dataset}_test.npz")


def held_out_files(root, model, dataset):
    if model == "TrajCL":
        return [root / name for name in ("test_queries.jsonl", "test_gallery.jsonl", "test_pairs.csv")]
    return [root / held_out_file(model, dataset)]


def evaluate_weights():
    import math
    from harness.sequence_train import score_saved

    root = Path.cwd()
    req = json.loads((root / "outer_request.json").read_text(encoding="utf8"))
    data = json.loads((root / "artifacts/splits.json").read_text(encoding="utf8"))
    source = Path(req["source"])
    if req["final"]:
        if data["model"] == "TrajCL":
            data["files"]["test_queries"] = str(source / "test_queries.jsonl")
            data["files"]["test_gallery"] = str(source / "test_gallery.jsonl")
            data["files"]["test_pairs"] = str(source / "test_pairs.csv")
        else:
            name = held_out_file(data["model"], data["dataset"])
            data["files"]["test"] = str(source / name)
        if data.get("cohort_version") == 1:
            from harness.cohorts import sealed_subset
            sealed_subset(data, root / "artifacts")
    else:
        data["validation_ids"] = req["ids"]
    results = {}
    for exp in req["experiments"]:
        directory = root / "artifacts/experiments" / exp
        cfg = json.loads((directory / "model.json").read_text(encoding="utf8"))
        metrics = score_saved(data, cfg, req["device"], req["seed"], directory / "weights.pt", req["final"])
        if not metrics or not all(math.isfinite(v) and v >= 0 for v in metrics.values()):
            raise ValueError("Invalid outer validation or final-test metrics.")
        results[exp] = metrics
    from harness.state import write_json
    write_json(root / "outer_metrics.json", results)


if __name__ == "__main__":
    evaluate_weights()
