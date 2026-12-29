"""Paired V29 objectives. Every score is oriented so a positive difference favors the candidate."""
from math import isfinite
from statistics import mean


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
    result.update(efficiency_gain=mean(gains) if complete else None,
                  efficiency_wins=sum(g > 0 for g in gains), memory_delta=memory)


def safety(result, minimum):
    reasons = list(result["errors"])
    if not result["complete"]:
        return reasons + ["Incomplete paired search."]
    if not result["behavior_changed"]:
        reasons.append("Unchanged search behavior.")
    if any(p["candidate_training_failures"] > p["reference_training_failures"] for p in result["pairs"]):
        reasons.append("Candidate increased training failures.")
    if any(p["gain"] < -3 * minimum for p in result["pairs"]) or result["mean_gain"] < -minimum:
        reasons.append("Paired validation regression exceeds safety margin.")
    return reasons


def screen(result, minimum):
    reasons = safety(result, minimum)
    if reasons:
        return "Rejected", reasons
    if result["mean_gain"] > 0:
        return "Performance", []
    if (result["efficiency_gain"] or 0) > 0:
        return "Efficiency", []
    if result["memory_delta"].get("gain", 0) > 0:
        return "Pending-M", ["Memory improvement alone requires future validation."]
    return "Rejected", ["No performance, efficiency or memory improvement."]


def rank(results, keys, minimum):
    best = max(results[key]["mean_gain"] for key in keys)
    close = [key for key in keys if best - results[key]["mean_gain"] < minimum]
    if not all(results[key]["efficiency_gain"] is not None for key in close):
        close = [key for key in close if results[key]["mean_gain"] == best]
    else:
        fastest = max(results[key]["efficiency_gain"] for key in close)
        close = [key for key in close if fastest - results[key]["efficiency_gain"] < minimum]
    return max(close, key=lambda key: (results[key]["memory_delta"].get("gain", 0),
                                      results[key]["mean_gain"], -results[key]["standard_error"]))


def decide(first, second, minimum):
    stages = (first, second)
    pairs = first["pairs"] + second["pairs"]
    gains = [p["gain"] for p in pairs]
    pooled = dict(count=len(gains), mean_gain=mean(gains), wins=sum(g > 0 for g in gains),
                  losses=sum(g < 0 for g in gains), ties=sum(g == 0 for g in gains))
    efficiency = [stage["efficiency_gain"] for stage in stages]
    pooled["efficiency_gain"] = mean(efficiency) if None not in efficiency else None
    reasons = safety(first, minimum) + safety(second, minimum)
    check = dict(second, pooled=pooled, minimum_gain=minimum, recheck_mode="frozen_memory",
                 passed=False, outcome="Rejected", reasons=reasons)
    if check["reasons"]:
        return check
    # Three fresh pairs, one-sided 95% Student t lower bound (df=2).
    lower = second["mean_gain"] - 2.920 * second["standard_error"]
    check.update(noninferiority_margin=minimum, recheck_gain_lower_bound=lower)
    if (all(stage["mean_gain"] > 0 for stage in stages) and pooled["mean_gain"] >= minimum
            and second["wins"] >= 2 and pooled["wins"] > pooled["losses"]):
        check.update(passed=True, outcome="Accepted-P")
    elif (lower >= -minimum and first["mean_gain"] >= -minimum
          and all(g is not None and g > 0 for g in efficiency)
          and pooled["efficiency_gain"] >= minimum and second["efficiency_wins"] >= 2):
        check.update(passed=True, outcome="Accepted-E")
    elif any(stage["memory_delta"].get("gain", 0) > 0 for stage in stages):
        check.update(outcome="Pending-M", reasons=["Memory gain needs stronger performance or efficiency evidence."])
    elif second["mean_gain"] > 0 or (second["efficiency_gain"] or 0) > 0:
        check.update(outcome="Pending", reasons=["Insufficient independent wins, gain or non-inferiority evidence."])
    else:
        check["reasons"].append("No gain on independent recheck.")
    return check
