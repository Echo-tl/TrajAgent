"""Independent MulT-TTE Porto screening calibration. No test input or LLM required."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from eval_harness import porto
from harness.budgets import budget_for
from harness.profile import load_catalog
from harness.state import write_json

LIMITS = (5, 10, 20)
SEEDS = (20, 21)
GRID = {"default": {}, "lr_half": {"lr": .0005}, "lr_double": {"lr": .002},
        "batch_double": {"batch_size": 96}}


def train(seed):
    import torch
    from harness.sequence_train import main
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniEnv/model_lib/MulT-TTE"))
    trainer = importlib.import_module("train.train_model")
    original = trainer.save_model

    def snapshot(path, **state):
        original(path, **state)
        if Path(path).name == "best_model.pkl":
            epoch = state["epoch"] + 1
            for limit in LIMITS:
                if epoch <= limit:
                    folder = Path("artifacts/experiments") / str(limit)
                    folder.mkdir(parents=True, exist_ok=True)
                    torch.save(state["model_state_dict"], folder / "weights.pt")
                    write_json(folder / "selection.json", {"best_epoch": epoch})
    trainer.save_model = snapshot
    try:
        main("splits.json", "cuda:0", seed, False)
    finally:
        trainer.save_model = original


def summarize(rows):
    from scipy.stats import spearmanr
    from statistics import mean
    summary = []
    for cap in LIMITS:
        ranks, hits, top1 = [], [], []
        for seed in SEEDS:
            group = [r for r in rows if r["seed"] == seed]
            assert [r["config"] for r in group] == list(GRID)
            full = [r["outer"][str(max(LIMITS))]["MAE"] for r in group]
            short = [r["outer"][str(cap)]["MAE"] for r in group]
            if min(len(set(full)), len(set(short))) < 2:
                ranks.append(0.)
                hits.append(False)
                top1.append(False)
                continue
            ranks.append(float(spearmanr(full, short).statistic))
            best = short[full.index(min(full))]
            hits.append(best <= sorted(short)[1])
            top1.append(best == min(short))
        summary.append(dict(epochs=cap, rho=mean(ranks), top2=mean(hits), top1=mean(top1),
                            rho_by_seed=ranks))
    # Require stability also at every larger tested cap.
    choice = next((r["epochs"] for i,r in enumerate(summary)
                   if all(s["rho"] >= .8 and s["top2"] >= .9 for s in summary[i:])), None)
    return dict(comparison=summary, recommended_epochs=choice, rows=rows)


def run(data_root, output):
    source = porto.source_dir(data_root.resolve())
    parts = porto.partitions(source)
    outer, = parts["evolve"]
    plan = budget_for("MulT-TTE", "porto")
    assert plan.formal_epochs == max(LIMITS) and plan.screen_samples == 10000
    defaults = {k:v["default"] for k,v in load_catalog()["models"]["MulT-TTE"]["parameters"].items()}
    files = {name:str(source / (name+".npy")) for name in ("train","val")}
    manifest = dict(files=files, dataset="porto", model="MulT-TTE", sample_sequences=plan.screen_samples,
                    validation_ids=parts["inner"], calibration=True)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
               MKL_NUM_THREADS="4", OMP_NUM_THREADS="4", TQDM_DISABLE="1", PYTHONUNBUFFERED="1")
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(fingerprint=porto.fingerprint(source), grid=GRID, seeds=list(SEEDS), caps=list(LIMITS),
                    defaults=defaults, patience=plan.patience, samples=plan.screen_samples,
                    inner=len(parts["inner"]), outer=len(outer))
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Use a fresh calibration directory for changed data or settings.")
    write_json(path, protocol)
    rows = []
    for seed in SEEDS:
        for name, changes in GRID.items():
            folder = output / f"{seed}-{name}"
            folder.mkdir(exist_ok=True)
            print(folder, flush=True)
            write_json(folder / "model.json", dict(defaults, **changes, epochs=max(LIMITS), patience=plan.patience))
            write_json(folder / "splits.json", manifest)
            write_json(folder / "outer_request.json", dict(experiments=list(map(str, LIMITS)), source=str(source),
                       ids=outer, purpose="diagnosis", seed=seed, device="cuda:0"))
            for result, module, args in [("split_info", "harness.calibrate_porto", ["--seed",str(seed)]),
                                         ("outer_metrics", "eval_harness.porto", [])]:
                if not (folder / (result+".json")).exists():
                    with (folder / (result+".log")).open("a") as log:
                        subprocess.run([sys.executable,"-m",module,*args], env=env, cwd=folder,
                                       stdout=log, stderr=subprocess.STDOUT, check=True)
            info = json.loads((folder / "split_info.json").read_text())
            assert info["train"] == plan.screen_samples and info["validation"] == len(parts["inner"])
            selected = {}
            for cap in LIMITS:
                entry = json.loads((folder/"artifacts/experiments"/str(cap)/"selection.json").read_text())
                best = min(info["history"][:cap], key=lambda row: row["MAE"])
                assert entry["best_epoch"] == best["epoch"]
                selected[str(cap)] = best
            rows.append(dict(seed=seed, config=name, selected=selected, epochs_run=info["epochs_run"],
                             outer=json.loads((folder / "outer_metrics.json").read_text())))
    write_json(output / "result.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--data-root", type=Path, default=Path("input_format"))
    parser.add_argument("--output", type=Path, default=Path("screen_calibration"))
    args = parser.parse_args()
    if args.seed is not None:
        train(args.seed)
    else:
        run(args.data_root, args.output)
