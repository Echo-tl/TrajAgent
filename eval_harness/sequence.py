"""Outer cohorts for recovery archives and event sequences."""
import json
import os
import pickle
from pathlib import Path

import numpy as np

from .suite import Suite, digest_file, digest_json


class EventReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Earthquake input must be plain numeric sequences.")


def source_dir(root, task):
    inputs = root if root.name == "input_format" else root / "dataset/input_format"
    return (inputs / ("Earthquake" if task.dataset == "earthquake" else f"{task.dataset}/{task.model}")).resolve()


def fingerprint(root):
    if root.name == "TrajGPT":
        files = [root / "train.csv", root / "val.csv"]
    elif root.name == "Earthquake":
        files = [root / "data_train.pkl", root / "data_val.pkl"]
    else:
        files = [root / f"TrajBERT_{root.parent.name}_train.npz"]
    return digest_json({path.name: digest_file(path) for path in files})


NESTED_MODELS = ("TrajBERT", "TrajGPT")


def nested_validation(suite):
    return suite.model in NESTED_MODELS and suite.suite_id.endswith(("-v2", "-v2-screen"))


def validation_indices(root):
    if root.name == "TrajGPT":
        from harness.trajgpt_data import read_visits
        indices = np.arange(len(read_visits(root / "val.csv")))
    elif root.name == "Earthquake":
        with (root / "data_val.pkl").open("rb") as stream:
            count = len(EventReader(stream).load())
        indices = np.arange(count)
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


def partitions(root):
    indices = validation_indices(root)
    if root.name == "TrajGPT":
        indices = np.random.default_rng(42).permutation(indices)
    cut = len(indices) * 6 // 10
    if cut < 1 or len(indices) - cut < 4:
        raise ValueError("Nested validation needs an inner set and four nonempty outer cohorts.")
    return {"inner": indices[:cut].tolist(),
            "evolve": [group.tolist() for group in np.array_split(indices[cut:], 4)]}


def verify(root, suite):
    if suite.purpose == "final_test":
        allowed = [[-1]]
    elif suite.purpose == "diagnosis":
        allowed = partitions(root)["evolve"] if nested_validation(suite) else cohorts(root)
    else:
        raise ValueError("Unexpected sequence evaluation purpose.")
    for case in suite.cases:
        ids = list(case.partition.user_ids)
        if ids not in allowed or digest_json(ids) != case.partition.sha256:
            raise ValueError("Unauthorized sequence partition.")


def suites(args, task):
    root = source_dir(args.data_root, task)
    digest = fingerprint(root)
    budget = dict(epochs=1 if args.pilot else 5, stage_turns=1 if args.pilot else 2,
                  threads=4, timeout_seconds=None, total_seconds=None)

    nested = task.model in NESTED_MODELS
    version = "v2" if nested else "v1"

    def build(role, groups, seeds):
        cases = [dict(case_id=f"{role}-{index}-{seed}", seed=seed,
                      partition=dict(user_ids=ids, sha256=digest_json(ids)))
                 for index, ids in enumerate(groups) for seed in seeds]
        return Suite(**task.model_dump(exclude={"request"}), purpose=role,
                     suite_id=f"{task.dataset}-{task.model}-{role}-{version}", data_sha256=digest,
                     cases=cases, budget=budget, llm_model=args.llm_model,
                     llm_tool_mode=args.llm_tool_mode, llm_extra_body=args.llm_extra_body)

    groups = partitions(root)["evolve"] if nested else cohorts(root)
    evolve = build("diagnosis", groups, [10] if args.pilot else [10, 11])
    final = build("final_test", [[-1]], [100, 101, 102])
    return evolve, evolve, final


def score(harness, suite, case, source):
    """Read the outer fold only after inner search has committed to its winner."""
    from harness.state import write_json
    state = harness.state
    root = state.root
    summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
    final = suite.purpose == "final_test"
    experiments = [summary["best_exp_id"]] if final else [
        record.exp_id for record in state.records if record.status == "success"]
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


def evaluate_weights():
    import math
    from harness.sequence_train import score_saved

    root = Path.cwd()
    req = json.loads((root / "outer_request.json").read_text(encoding="utf8"))
    data = json.loads((root / "artifacts/splits.json").read_text(encoding="utf8"))
    source = Path(req["source"])
    if req["final"]:
        name = "test.csv" if data["model"] == "TrajGPT" else f"TrajBERT_{data['dataset']}_test.npz"
        data["files"]["test"] = str(source / name)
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
    (root / "outer_metrics.json").write_text(json.dumps(results), encoding="utf8")


if __name__ == "__main__":
    evaluate_weights()
