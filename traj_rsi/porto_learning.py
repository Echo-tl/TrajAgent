"""Porto PO diagnosis and bounded, study-local proposer memory."""
from collections import defaultdict
from statistics import mean

from eval_harness.suite import digest_json


RULES = {
    "po_still_learning": (
        "Inner MAE fell by at least 1% at the last epoch of the allotted budget.",
        "Short training may favor early learning speed.",
        "Treat rankings as provisional and keep the training budget fixed."),
    "po_stalled": (
        "Two consecutive PO decisions failed to improve the running best MAE by one second.",
        "Recent trials may be revisiting an unproductive region.",
        "Test a different field or use the best configuration as parent."),
    "po_direction_success": (
        "Trials containing {operator} repeatedly reduced MAE by at least one second.",
        "Other simultaneous changes may also contribute.",
        "Retest the direction in isolation before generalizing."),
    "po_sensitive": (
        "Isolated changes to {operator} moved MAE by at least 5% of parent MAE.",
        "Large adjustments may be risky.",
        "Test smaller isolated steps and compare with the same parent."),
    "po_unstable": (
        "The same PO action on the same parent improved and worsened MAE across partitions or seeds.",
        "The gain may depend on the evaluation cohort.",
        "Avoid hard rules based on one cohort. Seek consistent improvements."),
}


def findings(group):
    rows = [r for r in group if r.get("suite_purpose") == "diagnosis"
            and r.get("partition_sha256") and r.get("stage") == "optimize_po"
            and r.get("gain") is not None]
    learning, stalled = [], []
    runs, directions, actions, isolated = (defaultdict(list) for _ in range(4))
    for r in rows:
        runs[r["run_id"]].append(r)
        if r.get("still_learning"):
            learning.append(r)
        changes = r.get("effective_changes") or []
        if r.get("parent_config_sha256") and changes:
            actions[digest_json([r["parent_config_sha256"], changes])].append(r)
        for change in changes:
            name = change["parameter"]
            a, b = change["before"], change["after"]
            if isinstance(a, (float, int)) and isinstance(b, (float, int)) and a != b:
                directions[name + (" up" if b > a else " down")].append(r)
                if len(changes) == 1 and abs(r["gain"]) >= .05 * max(1, r["parent_validation"]):
                    isolated[name].append(r)
    for trials in runs.values():
        best, streak, previous = None, 0, None
        for r in sorted(trials, key=lambda x: x["turn"]):
            if best is None:
                best = r["baseline_validation"]
            if previous is None or r["turn"] != previous + 1:
                streak = 0
            streak = streak + 1 if best - r["validation"] < 1 else 0
            best, previous = min(best, r["validation"]), r["turn"]
            if streak >= 2:
                stalled.append(r)
    yield "po_still_learning", None, learning, []
    yield "po_stalled", None, stalled, []
    for name, trials in directions.items():
        wins = [r for r in trials if r["gain"] >= 1]
        others = [r for r in trials if r["gain"] < 1]
        if len(wins) >= 2 and len(wins) > len(others):
            yield "po_direction_success", name, wins, others
    for name, trials in isolated.items():
        yield "po_sensitive", name, trials, []
    for key, trials in actions.items():
        wins = [r for r in trials if r["gain"] >= 1]
        losses = [r for r in trials if r["gain"] <= -1]
        if any((a["partition_sha256"], a.get("seed")) != (b["partition_sha256"], b.get("seed"))
               for a in wins for b in losses):
            yield "po_unstable", key, wins + losses, []


def study_memory(rows, ledger):
    """Only the proposer sees these hypotheses. Never import into the gated registry."""
    from .distill import distill
    if any(r.get("suite_purpose") != "diagnosis" for r in rows):
        raise ValueError("Study memory requires diagnosis evidence.")
    temporary, failures = [], []
    for rule in distill(rows):
        if rule.supporting_partitions != 1 or rule.validation_status != "provisional" or rule.counterexamples:
            continue
        gain = mean(e.validation_gain for e in rule.supporting_evidence)
        if abs(gain) < 1:
            continue
        item = dict(id=rule.experience_id, action=rule.action, gain_seconds=gain,
                    parent=rule.conditions["parent_config_sha256"], policies=rule.conditions["policy_versions"],
                    partition=rule.supporting_evidence[0].partition_sha256)
        (temporary if gain > 0 else failures).append(item)
    rejected = [dict(round=e["round_index"], patch_id=e["patch_id"], changes=e["changes"])
                for e in ledger if e["status"] == "rejected"]
    return dict(temporary=temporary[-8:], regressions=failures[-8:], rejected_patches=rejected[-8:])
