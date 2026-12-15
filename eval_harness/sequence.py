"""Outer cohorts for recovery archives and event sequences."""
import pickle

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


def cohorts(root):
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
    if len(indices) < 4:
        raise ValueError("At least four validation sequences are required for evolution.")
    return [group.tolist() for group in np.array_split(indices, 4)]


def verify(root, suite):
    if suite.purpose == "final_test":
        allowed = [[-1]]
    elif suite.purpose == "diagnosis":
        allowed = cohorts(root)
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

    def build(role, groups, seeds):
        cases = [dict(case_id=f"{role}-{index}-{seed}", seed=seed,
                      partition=dict(user_ids=ids, sha256=digest_json(ids)))
                 for index, ids in enumerate(groups) for seed in seeds]
        return Suite(**task.model_dump(exclude={"request"}), purpose=role,
                     suite_id=f"{task.dataset}-{task.model}-{role}-v1", data_sha256=digest,
                     cases=cases, budget=budget, llm_model=args.llm_model,
                     llm_tool_mode=args.llm_tool_mode, llm_extra_body=args.llm_extra_body)

    evolve = build("diagnosis", cohorts(root), [10] if args.pilot else [10, 11])
    final = build("final_test", [[-1]], [100, 101, 102])
    return evolve, evolve, final
