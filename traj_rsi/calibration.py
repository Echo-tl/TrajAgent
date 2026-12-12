"""Selection-only A/A noise estimation and a single predeclared confirmation block."""
from math import ceil, isfinite
from statistics import mean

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


def estimate_noise(suite, criteria, policy, left, right):
    for report in (left, right):
        verify_block(suite, report)
        if report["policy"] != policy.model_dump(mode="json"):
            raise ValueError("A/A requires identical starting policies.")
    paired = compare(left, right, kind="po_policy", include_test=False)
    if left["evaluation_id"] == right["evaluation_id"] or paired["excluded"]:
        raise ValueError("A/A requires two independent complete evaluations.")
    other = {row["case_id"]: row for row in right["cases"]}
    samples = []
    for a in left["cases"]:
        b = other[a["case_id"]]
        if (a["run_id"] == b["run_id"] or any(
                r["training_failures"] or r.get("baseline_validation") is None
                or not isfinite(r["baseline_validation"]) or not isfinite(r["validation"])
                for r in (a, b)) or abs(a["baseline_validation"] - b["baseline_validation"])
                > criteria.max_baseline_validation_diff):
            raise ValueError("Invalid A/A training or baseline mismatch.")
        samples.append(abs((b["validation"] - b["baseline_validation"])
                           - (a["validation"] - a["baseline_validation"])))
    threshold = sorted(samples)[ceil(len(samples) * criteria.noise_quantile) - 1]
    return {"noise_threshold": threshold, "absolute_net_deltas": samples,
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
