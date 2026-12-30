"""Porto PO protocol. FixedPartition.user_ids carries trajectory IDs here."""
import json
import os
from pathlib import Path

import numpy as np

from harness import splits
from harness.state import write_json
from .suite import Suite, digest_json, digest_file


def source_dir(root):
    return splits.resolve_source(root, "MulT-TTE", "porto")


def fingerprint(root):
    files = ("train.npy", "val.npy", "network-porto/porto_edges_new_simplify.pkl",
             "network-porto/porto_nodes_new.pkl")
    return splits.fingerprint(root, digest_json({name: digest_file(root / name) for name in files}))


def partitions(root):
    saved = splits.manifest(root)
    if saved:
        return dict(inner=saved["inner"], evolve=saved["evolve"], final_test=[[-1]])
    ids = sorted(int(row[0]) for row in np.load(root / "val.npy", allow_pickle=True))
    if len(ids) != len(set(ids)) or len(ids) < 10 or min(ids) < 0:
        raise ValueError("Porto validation requires unique nonnegative trajectory IDs.")
    shuffled = np.random.default_rng(42).permutation(ids)
    inner, outer = np.split(shuffled, [len(ids)*6//10])
    return {"inner": inner.tolist(), "evolve": [outer.tolist()], "final_test": [[-1]]}


def protocol():
    from harness.budgets import budget_for
    plan = budget_for("MulT-TTE", "porto")
    spec = json.loads(Path(__file__).with_name("porto_po_protocol.json").read_text())
    spec["final_budget"] = dict(epochs=plan.final_epochs or plan.formal_epochs, early_stopping_patience=plan.patience)
    formal = spec["formal"]
    formal["stage_turns"] = plan.stage_turns
    for role in ("diagnosis", "policy_selection"):
        formal[role].update(sample_sequences=plan.formal_samples, epochs=plan.formal_epochs, early_stopping_patience=plan.patience)
    formal["screen"].update(sample_sequences=plan.screen_samples, epochs=plan.screen_epochs, stage_turns=plan.screen_turns)
    return spec


def train_subset(rows, count):
    """Stable nested sampling across travel time and road segment count strata."""
    if count is None:
        return rows
    ids = np.asarray(rows[:, 0], dtype=np.int64)
    if len(np.unique(ids)) != len(rows) or count > len(rows):
        raise ValueError("Insufficient unique Porto training trajectories.")
    rng = np.random.default_rng(protocol()["sample_seed"])
    strata = np.zeros(len(rows), dtype=int)
    for values in (np.asarray(rows[:, -1], dtype=float), np.array([len(x) for x in rows[:, 1]])):
        cuts = np.quantile(values, [.2, .4, .6, .8])
        strata = strata * 5 + np.searchsorted(cuts, values)
    priority = np.empty(len(rows))
    for label in np.unique(strata):
        group = np.flatnonzero(strata == label)
        ordered = rng.permutation(group[np.argsort(ids[group])])
        priority[ordered] = (np.arange(len(group)) + rng.random()) / len(group)
    return rows[np.argsort(priority)[:count]]


def tier_for(suite):
    for tier in ("pilot", "formal"):
        if f"-{tier}-" in suite.suite_id:
            return tier
    raise ValueError("Missing Porto training tier.")


def suites(args, task):
    if (task.dataset, task.city, task.mode, task.metric_name, task.higher_is_better) != (
            "porto", "Porto", "po", "MAE", False):
        raise ValueError("MulT-TTE evolution requires Porto PO with MAE.")
    root = source_dir(args.data_root)
    groups = partitions(root)
    train_ids = {int(row[0]) for row in np.load(root / "train.npy", allow_pickle=True)}
    if any(train_ids.intersection(ids) for ids in [groups["inner"], *groups["evolve"]]):
        raise ValueError("Training and validation trajectories overlap.")
    digest = fingerprint(root)
    result = []
    spec = protocol()
    tier = "pilot" if args.pilot else "formal"
    for role in ("policy_selection", "final_test"):
        final = role == "final_test"
        budget = spec["final_budget"] if final else spec[tier][role]
        cohorts = groups[role] if final else groups["evolve"]
        name = "final_test" if final else "evolve"
        cases = [dict(case_id=f"porto-{name}-{i}-{seed}", seed=seed,
                      partition=dict(user_ids=ids, sha256=digest_json(ids)))
                 for i, ids in enumerate(cohorts) for seed in spec["seeds"][role]]
        result.append(Suite(**task.model_dump(exclude={"request"}), purpose=role if final else "diagnosis",
                            suite_id=f"porto-po-v3-{tier}-{name}", data_sha256=digest, cases=cases,
                            llm_model=args.llm_model, llm_tool_mode=args.llm_tool_mode,
                            llm_extra_body=args.llm_extra_body,
                            budget=dict(**budget, stage_turns=spec[tier].get("stage_turns", 2),
                                        threads=4, timeout_seconds=None, total_seconds=None)))
    evolve, final = result
    return evolve, evolve, final


def verify(root, suite):
    if suite.purpose == "final_test":
        splits.manifest(root, final=True)
    groups = partitions(root)
    allowed = groups.get(suite.purpose, [])
    if suite.purpose == "diagnosis" and suite.suite_id.startswith("porto-po-v3-"):
        allowed = groups["evolve"]
    if "-split-" in suite.suite_id:
        from .sequence import outer_groups
        allowed = outer_groups(groups["evolve"], suite.purpose)
    for case in suite.cases:
        ids = list(case.partition.user_ids)
        if ids not in allowed or digest_json(ids) != case.partition.sha256:
            raise ValueError("Unauthorized Porto evaluation partition.")


def score(harness, suite, case, source, *, skip_baseline=False, winners=None):
    """Only after inner PO has committed to its best experiment."""
    state = harness.state
    root = state.root
    summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
    selected = {summary["best_exp_id"], summary["baseline_exp_id"]}
    if suite.purpose in ("diagnosis", "policy_selection"):
        selected.update(r.exp_id for r in state.records if r.status == "success")
    if suite.purpose == "final_test":
        selected = set(winners or [summary["best_exp_id"]])
    device = "cpu" if state.config.gpu_id is None else f"cuda:{state.config.gpu_id}"
    if skip_baseline and suite.purpose in ("diagnosis", "policy_selection"):
        selected.discard(summary["baseline_exp_id"])
        selected.difference_update(getattr(state, "cached_outer", {}))
        if not selected:
            write_json(root / "outer_metrics.json", {})
            return
    write_json(root / "outer_request.json", dict(experiments=sorted(selected), source=str(source),
               ids=list(case.partition.user_ids), purpose=suite.purpose, seed=case.seed, device=device))
    with harness.runner.gpu_lock():
        harness.runner.run(["-m", "eval_harness.porto"], root,
                           dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                                OMP_NUM_THREADS=str(suite.budget.threads)), root / "logs/outer.log", train=False)


def evaluate_weights():
    import sys
    import torch
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "UniEnv/model_lib/MulT-TTE"))
    from train.training_main import test_model
    from utils.prepare import create_model, load_datadict, load_datadoct_pre
    req = json.loads(Path("outer_request.json").read_text())
    args = SimpleNamespace(data_path=req["source"], device=req["device"], model="MulT_TTE",
                           dataset="porto", mask_rate=0.4)
    load_datadoct_pre(args)
    final = req["purpose"] == "final_test"
    loaders, args.scaler = load_datadict(args, ("test",), test_ids=None if final else req["ids"])
    results = {}
    for exp in req["experiments"]:
        directory = Path("artifacts/experiments") / exp
        model = create_model(args).to(args.device)
        model.load_state_dict(torch.load(directory / "weights.pt", map_location="cpu", weights_only=True))
        np.random.seed(req["seed"])
        torch.manual_seed(req["seed"])
        results[exp] = test_model(model, loaders["test"], args, metrics_only=True)
        if not all(np.isfinite(v) for v in results[exp].values()):
            raise ValueError("Invalid holdout metrics.")
    write_json(Path("outer_metrics.json"), results)


if __name__ == "__main__":
    evaluate_weights()
