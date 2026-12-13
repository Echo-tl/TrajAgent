"""Selection-only A/A noise estimation and a single predeclared confirmation block."""
from math import ceil, isfinite
from statistics import mean
from random import Random

from eval_harness.report import check_pair_identity, compare
from eval_harness.suite import Suite, digest_json


def seed_block(suite, criteria, phase, round_index=1):
    """Calibration seeds come first; each round's confirmation then takes the next unused seeds."""
    if suite.purpose != "policy_selection" or phase not in ("calibration", "confirmation"):
        raise ValueError("Fresh seeds are only allowed on the policy-selection cohorts.")
    if round_index < 1:
        raise ValueError("Rounds are numbered from 1.")
    first = max(case.seed for case in suite.cases) + 1
    count = criteria.calibration_seeds
    if phase == "confirmation":
        first += count + (round_index - 1) * criteria.additional_seeds
        count = criteria.additional_seeds
    if suite.model == "MulT-TTE":
        from eval_harness.porto import protocol
        seeds = protocol()["seeds"]
        first = seeds[phase + "_start"]
        if phase == "confirmation":
            first += (round_index - 1) * count
        end = seeds["confirmation_start"] if phase == "calibration" else min(seeds["final_test"])
        if first + count > end:
            raise ValueError("Porto seed blocks would overlap.")
    partitions = {c.partition.sha256: c.partition for c in suite.cases}
    cases = [dict(case_id=f"{phase}-{i}-{seed}", partition=partition, seed=seed)
             for i, partition in enumerate(partitions.values())
             for seed in range(first, first + count)]
    return Suite.model_validate({**suite.model_dump(), "cases": cases})


def verify_block(suite, report):
    expected = {(c.case_id, c.seed, c.partition.sha256) for c in suite.cases}
    actual = {(c["case_id"], c["seed"], c["partition_sha256"]) for c in report["cases"]}
    if (suite.purpose != "policy_selection" or report["suite_purpose"] != suite.purpose
            or report["suite_config_sha256"] != digest_json(suite.model_dump(mode="json"))
            or actual != expected or len(actual) != len(report["cases"])):
        raise ValueError("Report does not match the frozen selection cases.")


def aggregate_samples(deltas, selection, extra=0):
    """Resample whole seeds, preserving cohort correlations and the actual case weights."""
    groups = {}
    for case in selection.cases:
        groups.setdefault(case.seed, []).append(case.partition.sha256)
    partitions = sorted({c.partition.sha256 for c in selection.cases})
    layout = list(groups.values()) + [partitions] * extra
    seeds = sorted(deltas)
    if len(layout) == 1:
        draws = [(seed,) for seed in seeds]
    else:
        rng = Random(0)
        draws = (rng.choices(seeds, k=len(layout)) for _ in range(2000))
    return [abs(mean(deltas[seed][part] for seed, parts in zip(draw, layout) for part in parts))
            for draw in draws]


def estimate_noise(suite, criteria, policy, left, right, selection=None):
    for report in (left, right):
        verify_block(suite, report)
        if report["policy"] != policy.model_dump(mode="json"):
            raise ValueError("A/A requires identical starting policies.")
    paired = compare(left, right, kind="po_policy", include_test=False)
    if left["evaluation_id"] == right["evaluation_id"] or paired["excluded"]:
        raise ValueError("A/A requires two independent complete evaluations.")
    other = {row["case_id"]: row for row in right["cases"]}
    deltas = {}
    for a in left["cases"]:
        b = other[a["case_id"]]
        if (a["run_id"] == b["run_id"] or any(
                r["training_failures"] or r.get("baseline_validation") is None
                or not isfinite(r["baseline_validation"]) or not isfinite(r["validation"])
                for r in (a, b)) or abs(a["baseline_validation"] - b["baseline_validation"])
                > criteria.max_baseline_validation_diff):
            raise ValueError("Invalid A/A training or baseline mismatch.")
        deltas.setdefault(a["seed"], {})[a["partition_sha256"]] = (
            (b["validation"] - b["baseline_validation"]) - (a["validation"] - a["baseline_validation"]))
    if selection is None:
        selection = suite.model_copy(update={"cases": [c for c in suite.cases if c.seed == min(deltas)]})
    elif seed_block(selection, criteria, "calibration") != suite:
        raise ValueError("Calibration must match the original selection layout.")
    samples = aggregate_samples(deltas, selection)
    pooled = aggregate_samples(deltas, selection, criteria.additional_seeds)

    def quantile(values):
        return sorted(values)[ceil(len(values) * criteria.noise_quantile) - 1]

    return {"noise_threshold": quantile(samples), "confirmation_noise_threshold": quantile(pooled),
            "absolute_net_deltas": samples, "independent_seed_count": len(deltas),
            "aggregation": "absolute_mean_paired_net_delta_seed_block_bootstrap",
            "confirmation_bootstrap_draws": len(pooled),
            "quantile": criteria.noise_quantile, "policy_version": policy.policy_version,
            "train_calls": sum(c["train_attempts"] for r in (left, right) for c in r["cases"])}


def pool_confirmation(patch, left, right, initial, suite, extra_left, extra_right, round_index=1):
    criteria = patch.validation_criteria
    if criteria.gate_mode != "noise_aware" or digest_json(suite.model_dump(mode="json")) != patch.selection_suite_sha256:
        raise ValueError("Confirmation requires the original adaptive suite.")
    extra_suite = seed_block(suite, criteria, "confirmation", round_index)
    merged = []
    for original, extra in ((left, extra_left), (right, extra_right)):
        verify_block(suite, original)
        verify_block(extra_suite, extra)
        check_pair_identity(original, extra, "po_policy")
        if any(original[k] != extra[k] for k in ("policy", "backend", "metric", "higher_is_better")):
            raise ValueError("Confirmation changed policy or execution context.")
        merged.append({**original, "cases": original["cases"] + extra["cases"]})
    additional = compare(extra_left, extra_right, kind="po_policy", include_test=False)
    pairs = initial["pairs"] + additional["pairs"]
    if len({p["case_id"] for p in pairs}) != len(pairs):
        raise ValueError("Overlapping confirmation case IDs.")
    return merged[0], merged[1], {"pairs": pairs, "excluded": initial["excluded"] + additional["excluded"],
                     "mean_delta": {k: mean(p[k] for p in pairs) for k in initial["mean_delta"]}}
