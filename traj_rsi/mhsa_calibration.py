"""MHSA GeoLife training budget calibration on the inner validation split."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import subprocess
import sys
from statistics import mean

from eval_harness import sequence
from eval_harness.suite import Suite
from harness.policy_registry import read_json
from harness.profile import load_profile
from harness.sequence_backend import MHSABackend
from harness.state import write_json

# Most frequent first edit in each 1231 memory arm, fixed before calibration.
EDITS = {
    "default": {},
    "B": dict(base_emb_size=64, dim_feedforward=256, lr=.001, batch_size=16),
    "C": dict(lr=.002),
}


def checkpoints(info):
    history = info["history"]
    for cap in (20, 40, 80):
        n = min(cap, len(history))
        best = max(range(n), key=lambda i: history[i]["Acc@5"])
        yield dict(budget=cap, epochs_run=n, best_epoch=best + 1,
                   best_acc5=history[best]["Acc@5"], last_acc5=history[n-1]["Acc@5"],
                   optimizer_steps=info["validation_steps"][n-1],
                   seconds=info["elapsed_seconds_by_check"][n-1],
                   early_stopped=info["early_stopped"] and n == len(history))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    suite = Suite.model_validate(read_json(args.suite))
    if (suite.model != "MHSA" or suite.dataset != "geolife" or suite.purpose != "diagnosis"
            or suite.budget.fixed_optimizer_updates is not None):
        raise ValueError("Expected an epoch-based MHSA GeoLife diagnosis suite")
    source = sequence.source_dir(args.data_root, suite)
    sequence.verify(source, suite)
    if sequence.fingerprint(source, suite.model) != suite.data_sha256:
        raise ValueError("Training data mismatch")
    _, profile = load_profile(suite.task, suite.dataset, suite.model, mode="po")
    budget = suite.budget.model_copy(update={"epochs": 80})
    options = {"sample_sequences": None, "sample_users": None, **budget.model_dump()}
    config = SimpleNamespace(**options, formatted_input=source.resolve(), fixed_partition=None,
                             calibration=True, sequence_outer_validation=True)
    state = SimpleNamespace(root=args.output_dir.resolve(), task=suite, config=config)
    backend = MHSABackend(state, None, {}, profile)
    configs = {arm: backend.model_configuration(edit) for arm, edit in EDITS.items()}
    print(configs, flush=True)
    if args.check:
        return
    state.root.mkdir(parents=True, exist_ok=False)
    manifest = backend.format_data()
    data = read_json(manifest)
    if "test" in data["files"] or not data["validation_ids"]:
        raise ValueError("Calibration requires inner validation only")
    device = "cpu" if args.gpu_id is None else f"cuda:{args.gpu_id}"
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
               OMP_NUM_THREADS=str(budget.threads), MKL_NUM_THREADS=str(budget.threads))
    results = []
    for seed in (10, 11, 12):
        for arm, cfg in configs.items():
            folder = state.root / arm / str(seed)
            write_json(folder / "model.json", cfg)
            with (folder / "train.log").open("w") as log:
                subprocess.run([sys.executable, "-m", "harness.sequence_train", str(manifest), device,
                                str(seed), "0"], cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            for row in checkpoints(read_json(folder / "split_info.json")):
                results.append(dict(arm=arm, seed=seed, **row))
            write_json(state.root / "results.json", results)
            print(arm, seed, results[-1], flush=True)
    summary = {}
    for cap in (20, 40, 80):
        scores = {arm: mean(r["best_acc5"] for r in results if r["arm"] == arm and r["budget"] == cap)
                  for arm in configs}
        summary[str(cap)] = {**scores, "C-B": scores["C"] - scores["B"],
                             "B-default": scores["B"]-scores["default"], "C-default": scores["C"]-scores["default"]}
    write_json(state.root / "summary.json", summary)


if __name__ == "__main__":
    main()
