"""Replay validation histories locally. Never launch training or modify a budget."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from .budgets import budget_for
from .profile import load_catalog
from .trajgpt_data import effective_epochs


def replay(values, patience, minimum=1):
    best = 0
    for i, value in enumerate(values):
        if value > values[best]:
            best = i
        if i + 1 >= minimum and i - best >= patience:
            break
    return best + 1, i + 1


def recommend(records, metric, higher):
    curves = []
    for record in records:
        history = record["history"]
        if not history or record.get("epochs_budgeted", len(history)) != len(history) or record.get("early_stopped"):
            raise ValueError("Use complete, uncensored calibration histories")
        values = [float(row[metric]) for row in history]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Invalid validation metric")
        minimum = effective_epochs(1, record["steps_per_epoch"]) if metric == "Acc@5" else 1
        signed = values if higher else [-v for v in values]
        best = signed.index(max(signed)) + 1
        curves.append((signed, best, minimum))
    if not curves:
        raise ValueError("Missing calibration curves")
    best_epochs = sorted(b for _, b, _ in curves)
    n = len(curves)
    q = best_epochs[math.ceil(.9 * n) - 1]
    cap = 5 * math.ceil(1.2 * q / 5)
    results = []
    for patience in (3, 5, 6, 8, 10, 12, 15, 20):
        losses, stops = [], []
        for series, best, floor in curves:
            winner, stop = replay(series[:cap], patience, floor)
            optimum = series[best - 1]
            losses.append((optimum - series[winner - 1]) / max(abs(optimum), 1e-12))
            stops.append(stop)
        results.append(dict(patience=patience, mean_epochs=mean(stops), mean_loss=mean(losses),
                            max_loss=max(losses), accepted=mean(losses) <= .005 and max(losses) <= .01))
    choice = min((r for r in results if r["accepted"]), key=lambda r: r["mean_epochs"], default=None)
    extend = any(best >= .9 * len(v) or len(v) < cap for v, best, _ in curves)
    return dict(cases=n, best_epochs=best_epochs, formal_epochs=cap, extend_calibration=extend,
                patience=choice and choice["patience"], screen_initial=5 * math.ceil(.4 * cap / 5),
                review_required=extend or n < 3 or not choice, replay=results)


def screening(groups, metric, higher, cap, patience):
    """Each group contains paired candidates for the same partition and seed."""
    from scipy.stats import spearmanr
    if not groups or any(len(group) < 3 for group in groups):
        raise ValueError("Need at least three paired candidates per group")
    def score(record, limit):
        series = [float(r[metric]) * (1 if higher else -1) for r in record["history"]]
        if len(series) < cap or not all(map(math.isfinite, series)):
            raise ValueError("Incomplete or invalid candidate history")
        minimum = effective_epochs(1, record["steps_per_epoch"]) if metric == "Acc@5" else 1
        winner, _ = replay(series[:limit], patience or cap, minimum)
        return series[winner - 1]

    rows = []
    for limit in range(1, cap):
        ranks, hits = [], []
        for group in groups:
            full = [score(r, cap) for r in group]
            short = [score(r, limit) for r in group]
            if len(set(full)) < 2 or len(set(short)) < 2:
                ranks.append(0.)
                hits.append(False)
                continue
            ranks.append(float(spearmanr(full, short).statistic))
            hits.append(short[full.index(max(full))] >= sorted(short)[-2])
        if mean(ranks) >= .8 and mean(hits) >= .9:
            rows.append(dict(screen_epochs=limit, rho=mean(ranks), top2=mean(hits)))
            break
    return dict(groups=len(groups), recommendation=rows[0] if rows else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("dataset")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--screen", action="store_true",
                        help="Each file is a JSON array of paired candidate histories")
    args = parser.parse_args()
    plan = budget_for(args.model, args.dataset)
    metric = load_catalog()["models"][args.model]["metric"]
    if len({p.resolve() for p in args.files}) != len(args.files):
        parser.error("Duplicate history path")
    records = [json.loads(p.read_text(encoding="utf-8")) for p in args.files]
    records_to_check = [r for group in records for r in group] if args.screen else records
    for r in records_to_check:
        if (r.get("model", args.model), r.get("dataset", args.dataset)) != (args.model, args.dataset):
            parser.error("Mismatched model or dataset")
    versions = {r.get("split_sha256") for r in records_to_check}
    if len(versions) != 1 or (versions != {None} and (not plan.split or versions != {plan.split.sha256})):
        parser.error("Mixed or unregistered split versions")
    if args.screen:
        print(json.dumps(screening(records, metric["name"], metric["higher_is_better"],
                                   plan.formal_epochs, plan.patience), indent=2))
        return
    if len({(r.get("train"), r.get("validation")) for r in records}) != 1:
        parser.error("Mismatched train or validation sizes")
    seeds = [r["seed"] for r in records if "seed" in r]
    if len(set(seeds)) != len(seeds):
        parser.error("Use distinct seeds within a fixed partition")
    result = recommend(records, metric["name"], metric["higher_is_better"])
    if len(seeds) != len(records) or versions == {None}:
        result["review_required"] = True
    print(json.dumps(dict(model=args.model, dataset=args.dataset, current=plan.model_dump(),
                          proposal=result), indent=2))


if __name__ == "__main__":
    main()
