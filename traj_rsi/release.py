"""Check post-release paired validation and atomically restore the previous policy on regression."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from eval_harness.report import compare
from harness.policy_registry import read_json, registry_transaction
from harness.schemas import OptimizerPolicy

from .strategy import parent_signature


def assess(registry, stable, live):
    with registry_transaction(registry) as state:
        release = state.get("release")
        if not release or not release.get("monitoring") or state["current"] != release["policy"]:
            raise ValueError("The registry has no active, monitored release.")
        monitor = release["monitoring"]
        for report, expected in ((stable, release["previous"]), (live, release["policy"])):
            if (report.get("suite_purpose") != "post_release"
                    or report.get("suite_config_sha256") != monitor["suite_sha256"]
                    or report.get("backend") != release["backend"]
                    or report.get("experience_retrieval") != monitor["experience_retrieval"]
                    or OptimizerPolicy.model_validate(report.get("policy")) != OptimizerPolicy.model_validate(expected)):
                raise ValueError("Both reports must match the frozen monitoring suite and release policies.")
        result = compare(stable, live, kind="po_policy", include_test=False)
        if result["excluded"] or not result["pairs"]:
            raise ValueError("A rollback decision requires complete paired monitoring results.")
        stable_cases = {case["case_id"]: case for case in stable["cases"]}
        for case in live["cases"]:
            signature = parent_signature(case)
            if signature is None or signature != parent_signature(stable_cases[case["case_id"]]):
                raise ValueError(f"Monitoring parent configuration differs for {case['case_id']}.")
        direction = 1 if monitor["higher_is_better"] else -1
        gain = direction * result["mean_delta"]["validation"]
        case_gains = [(pair["case_id"], direction * pair["validation"]) for pair in result["pairs"]]
        worst_case_id, worst_case_gain = min(case_gains, key=lambda item: item[1])
        max_case_drop = monitor.get("max_case_validation_drop")
        mean_declined = gain <= -monitor["max_mean_validation_drop"]
        case_declined = max_case_drop is not None and worst_case_gain <= -max_case_drop
        rolled_back = mean_declined or case_declined
        current = release["previous"] if rolled_back else release["policy"]
        if mean_declined and case_declined:
            reason = (f"Monitoring mean decline and worst-case decline ({worst_case_id}: {worst_case_gain:+.4f}) "
                      "both reached the configured thresholds.")
        elif mean_declined:
            reason = "Monitoring mean decline reached the configured threshold."
        elif case_declined:
            reason = (f"Monitoring single-case decline ({worst_case_id}: {worst_case_gain:+.4f}) "
                      "reached the configured threshold.")
        else:
            reason = "Monitoring decline stayed within the configured limits."
        entry = {
            "time": datetime.now(timezone.utc).isoformat(),
            "release_id": release["release_id"], "backend": release["backend"],
            "stable_evaluation_id": stable["evaluation_id"], "active_evaluation_id": live["evaluation_id"],
            "from_policy_version": release["policy"]["policy_version"], "to_policy_version": current["policy_version"],
            "mean_validation_gain": gain, "max_mean_validation_drop": monitor["max_mean_validation_drop"],
            "worst_case_id": worst_case_id, "worst_case_validation_gain": worst_case_gain,
            "max_case_validation_drop": max_case_drop,
            "status": "rolled_back" if rolled_back else "retained",
            "reason": reason,
        }
        state.setdefault("monitoring_history", []).append(entry)
        if rolled_back:
            state["current"] = current
            state["release"] = None
        return entry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--stable-report", type=Path, required=True)
    parser.add_argument("--active-report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        event = assess(args.registry, read_json(args.stable_report), read_json(args.active_report))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Release monitoring failed: {error}\n")
    print(json.dumps(event, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
