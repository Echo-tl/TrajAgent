"""Paired V29 objectives and scale-free statistical gating.

Every score is oriented so a positive difference favors the candidate.
"""
from math import isclose, isfinite, sqrt
from statistics import mean, stdev

STAGE_MIN_WINS = 2
STAGE_T_MIN = 1.0
# One-sided 95% Student t critical value for six paired seeds (df = 5).
POOLED_T_MIN = 2.015
NUMERIC_EPS = 1e-12


def _series_stats(values):
    if not values or any(v is None or not isfinite(v) for v in values):
        return None
    avg = mean(values)
    err = stdev(values) / sqrt(len(values)) if len(values) > 1 else None
    t_stat = avg / err if err is not None and err > 0 else None
    return dict(
        count=len(values),
        mean=avg,
        standard_error=err,
        t_stat=t_stat,
        constant_positive=err == 0 and avg > NUMERIC_EPS,
        wins=sum(v > NUMERIC_EPS for v in values),
        losses=sum(v < -NUMERIC_EPS for v in values),
        ties=sum(abs(v) <= NUMERIC_EPS for v in values),
    )


def _exceeds_noise(stats, threshold):
    if stats is None or stats["standard_error"] is None:
        return False
    return stats["mean"] > NUMERIC_EPS and stats["mean"] > threshold * stats["standard_error"]


def _stage_passes(stats):
    return _exceeds_noise(stats, STAGE_T_MIN) and stats["wins"] >= STAGE_MIN_WINS


def _confirmed(first, second, pooled):
    return (_stage_passes(first) and _stage_passes(second)
            and _exceeds_noise(pooled, POOLED_T_MIN) and pooled["wins"] > pooled["losses"])


def search_curve(row, turns, sign):
    """Outer validation only, after training. Missing/failed turns consume their budget."""
    scores = {}
    for trial in row.get("po_trials", []):
        if trial["status"] != "success":
            continue
        score = trial.get("outer_validation")
        turn = (trial.get("step_id") or "").split(":")[-1]
        if score is None or not isfinite(score) or not turn.isdigit() or not 1 <= int(turn) <= turns:
            return None
        scores[int(turn)] = sign * score
    if not scores:
        return None
    best = sign * row["baseline_validation"]
    curve = []
    for turn in range(1, turns + 1):
        best = max(best, scores.get(turn, best))
        curve.append(sign * best)
    return curve


def objectives(result, refs, candidates, turns, sign, memory):
    reference = {row["seed"]: row for row in refs}
    candidate = {row["seed"]: row for row in candidates}
    gains = []
    for pair in result["pairs"]:
        seed = pair["seed"]
        left = search_curve(reference[seed], turns, sign)
        right = search_curve(candidate[seed], turns, sign)
        if left and right:
            gain = sign * (mean(right) - mean(left))
            pair.update(reference_curve=left, candidate_curve=right, efficiency_gain=gain)
            gains.append(gain)
    complete = result["complete"] and len(gains) == len(result["pairs"])
    stats = _series_stats(gains) if complete else None
    result.update(
        efficiency_gain=stats["mean"] if stats else None,
        efficiency_standard_error=stats["standard_error"] if stats else None,
        efficiency_t_stat=stats["t_stat"] if stats else None,
        efficiency_wins=stats["wins"] if stats else 0,
        efficiency_losses=stats["losses"] if stats else 0,
        memory_delta=memory,
    )


def safety(result):
    reasons = list(result["errors"])
    if not result["complete"]:
        return reasons + ["Incomplete paired search."]
    if not result["behavior_changed"]:
        reasons.append("Unchanged search behavior.")
    if any(p["candidate_training_failures"] > p["reference_training_failures"] for p in result["pairs"]):
        reasons.append("Candidate increased training failures.")
    return reasons


def screen(result):
    reasons = safety(result)
    if reasons:
        return "Rejected", reasons
    perf = _series_stats([p["gain"] for p in result["pairs"]])
    if _stage_passes(perf):
        return "Performance", []
    eff = _series_stats([p.get("efficiency_gain") for p in result["pairs"]])
    if _stage_passes(eff):
        return "Efficiency", []
    if result["memory_delta"].get("gain", 0) > 0:
        return "Pending-M", ["Memory improvement alone requires future validation."]
    if (perf and perf["mean"] > NUMERIC_EPS) or (eff and eff["mean"] > NUMERIC_EPS):
        return "Rejected", ["Competition gain needs at least two wins and mean > 1 SE."]
    return "Rejected", ["No performance, efficiency or memory improvement."]


def _within_one_se(leader, candidate, metric):
    """Compare the two edits on the same seeds, cancelling their shared reference."""
    field = "mean_gain" if metric == "gain" else metric
    gap = leader[field] - candidate[field]
    if isclose(leader[field], candidate[field], abs_tol=NUMERIC_EPS):
        return True
    if "pairs" not in leader or "pairs" not in candidate:
        # Older summary-only reports lack the paired observations.
        se = "standard_error" if metric == "gain" else "efficiency_standard_error"
        return gap < max(leader.get(se) or 0, candidate.get(se) or 0)
    left = {p["seed"]: p[metric] for p in leader["pairs"]}
    right = {p["seed"]: p[metric] for p in candidate["pairs"]}
    if left.keys() != right.keys() or len(left) < 2:
        return False
    return gap < stdev(left[seed] - right[seed] for seed in left) / sqrt(len(left))


def rank(results, keys):
    best_key = max(keys, key=lambda key: (results[key]["mean_gain"], -(results[key].get("standard_error") or 0.0)))
    best = results[best_key]["mean_gain"]
    close = [key for key in keys if _within_one_se(results[best_key], results[key], "gain")]
    if not all(results[key].get("efficiency_gain") is not None for key in close):
        close = [key for key in close if isclose(best, results[key]["mean_gain"], abs_tol=NUMERIC_EPS)]
    else:
        fast_key = max(close, key=lambda key: (results[key]["efficiency_gain"], results[key]["mean_gain"]))
        close = [key for key in close if _within_one_se(results[fast_key], results[key], "efficiency_gain")]
    return max(close, key=lambda key: (results[key]["memory_delta"].get("gain", 0),
                                      results[key]["mean_gain"], -(results[key].get("standard_error") or 0.0)))


def decide(first, second):
    stages = (first, second)
    pairs = first["pairs"] + second["pairs"]
    first_perf = _series_stats([p["gain"] for p in first["pairs"]])
    second_perf = _series_stats([p["gain"] for p in second["pairs"]])
    pooled_perf = _series_stats([p["gain"] for p in pairs])
    first_eff = _series_stats([p.get("efficiency_gain") for p in first["pairs"]])
    second_eff = _series_stats([p.get("efficiency_gain") for p in second["pairs"]])
    pooled_eff = _series_stats([p.get("efficiency_gain") for p in pairs])

    pooled = dict(
        count=pooled_perf["count"] if pooled_perf else 0,
        mean_gain=pooled_perf["mean"] if pooled_perf else None,
        standard_error=pooled_perf["standard_error"] if pooled_perf else None,
        t_stat=pooled_perf["t_stat"] if pooled_perf else None,
        wins=pooled_perf["wins"] if pooled_perf else 0,
        losses=pooled_perf["losses"] if pooled_perf else 0,
        ties=pooled_perf["ties"] if pooled_perf else 0,
        efficiency_gain=pooled_eff["mean"] if pooled_eff else None,
        efficiency_standard_error=pooled_eff["standard_error"] if pooled_eff else None,
        efficiency_t_stat=pooled_eff["t_stat"] if pooled_eff else None,
        efficiency_wins=pooled_eff["wins"] if pooled_eff else 0,
        efficiency_losses=pooled_eff["losses"] if pooled_eff else 0,
    )
    reasons = safety(first) + safety(second)
    check = dict(
        second,
        pooled=pooled,
        constant_positive_gains=[
            label for label, stats in (
                ("competition_performance", first_perf), ("competition_efficiency", first_eff),
                ("recheck_performance", second_perf), ("recheck_efficiency", second_eff),
                ("pooled_performance", pooled_perf), ("pooled_efficiency", pooled_eff),
            ) if stats and stats["constant_positive"]
        ],
        recheck_t_stat=second_perf["t_stat"] if second_perf else None,
        recheck_efficiency_t_stat=second_eff["t_stat"] if second_eff else None,
        stage_t_threshold=STAGE_T_MIN,
        pooled_t_threshold=POOLED_T_MIN,
        recheck_mode="frozen_memory",
        passed=False,
        outcome="Rejected",
        reasons=reasons,
    )
    if check["reasons"]:
        return check

    # Each accepted objective must independently qualify in both stages.
    perf_ok = _confirmed(first_perf, second_perf, pooled_perf)
    means_protected = (
        second_perf is not None and pooled_perf is not None
        and second_perf["mean"] >= -NUMERIC_EPS
        and pooled_perf["mean"] >= -NUMERIC_EPS
    )
    nonlosses = second_perf["wins"] + second_perf["ties"] if second_perf else 0
    check["recheck_nonlosses"] = nonlosses
    efficiency_confirmed = _confirmed(first_eff, second_eff, pooled_eff)

    if perf_ok:
        check.update(passed=True, outcome="Accepted-P")
    elif not means_protected:
        check["reasons"].append("Paired validation regressed on independent recheck or pooled evaluation.")
    elif efficiency_confirmed and nonlosses < STAGE_MIN_WINS:
        check["reasons"].append("Efficiency promotion requires at least two non-regressing recheck seeds.")
    elif efficiency_confirmed:
        check.update(passed=True, outcome="Accepted-E")
    elif any(stage["memory_delta"].get("gain", 0) > 0 for stage in stages):
        check.update(outcome="Pending-M", reasons=["Memory gain needs stronger performance or efficiency evidence."])
    elif (second_perf and second_perf["mean"] > NUMERIC_EPS) or (second_eff and second_eff["mean"] > NUMERIC_EPS):
        check.update(outcome="Pending", reasons=["Insufficient wins or statistical evidence for the same objective across both stages."])
    else:
        check["reasons"].append("No gain on independent recheck.")
    return check
