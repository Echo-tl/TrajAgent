"""Gate offline distilled experience before it may enter online retrieval.

Only catalogs written by this module (status ``gated_online``) can be loaded by
``ExperienceMemory.import_distilled``. Raw ``distill`` output is rejected there.
"""

import argparse
import json
from pathlib import Path

from harness.experience import DistilledExperience
from harness.state import write_json

GATED_STATUS = "gated_online"
QUALITY_LABELS = ("helpful", "neutral", "harmful", "unverified")


def evidence_passes(entry, min_mean_abs_gain):
    """Evidence-based admission for rules whose retrieval quality has not been measured.

    Requires no counterexamples, one consistent direction, and a mean absolute validation
    change of at least ``min_mean_abs_gain`` across the supporting observations.
    """
    gains = [item.validation_gain for item in entry.supporting_evidence]
    if not gains or entry.counterexamples:
        return False
    if not (all(gain > 0 for gain in gains) or all(gain < 0 for gain in gains)):
        return False
    return abs(sum(gains) / len(gains)) >= min_mean_abs_gain


def gate(entries, *, llm_model, min_partitions=2, allowed_quality=("helpful",), min_mean_abs_gain=None):
    """Split distilled rules into accepted and rejected lists, with a reason for each rejection.

    Retrieval quality labels need a separate retrieval A/B comparison, so freshly distilled
    rules are ``unverified``. When ``min_mean_abs_gain`` is set, an unverified rule is still
    admitted if its own supporting evidence passes ``evidence_passes``. Measured ``neutral``
    or ``harmful`` labels are never overridden.
    """
    accepted, rejected = [], []
    for raw in entries:
        entry = raw if isinstance(raw, DistilledExperience) else DistilledExperience.model_validate(raw)
        reasons = []
        if entry.conditions.get("llm_model") != llm_model:
            reasons.append(f"Recorded under LLM {entry.conditions.get('llm_model')!r}, not {llm_model!r}.")
        if entry.validation_status != "corroborated":
            reasons.append(f"Validation status is {entry.validation_status}, not corroborated.")
        if entry.supporting_partitions < min_partitions:
            reasons.append(f"Supported by {entry.supporting_partitions} partition(s); {min_partitions} required.")
        if entry.quality not in allowed_quality:
            if (entry.quality == "unverified" and min_mean_abs_gain is not None
                    and evidence_passes(entry, min_mean_abs_gain)):
                pass
            elif entry.quality == "unverified" and min_mean_abs_gain is not None:
                reasons.append(f"Quality is unverified and its evidence does not reach a consistent mean "
                               f"validation change of {min_mean_abs_gain}.")
            else:
                reasons.append(f"Quality is {entry.quality}; allowed: {', '.join(allowed_quality)}.")
        if reasons:
            rejected.append({"experience_id": entry.experience_id, "reasons": reasons})
        else:
            accepted.append(entry)
    return accepted, rejected


def merge(*groups):
    """Keep the first occurrence of each experience ID, in input order."""
    seen, merged = set(), []
    for group in groups:
        for entry in group:
            if entry.experience_id not in seen:
                seen.add(entry.experience_id)
                merged.append(entry)
    return merged


def read_gated(path):
    catalog = json.loads(Path(path).read_text(encoding="utf-8"))
    if catalog.get("schema_version") != 1 or catalog.get("status") != GATED_STATUS:
        raise ValueError(f"Not a gated online experience catalog: {path}")
    return [DistilledExperience.model_validate(raw).require_diagnosis() for raw in catalog["entries"]]


def write_gated(path, accepted, rejected, config, sources):
    write_json(path, {
        "schema_version": 1, "status": GATED_STATUS, "gate": config, "sources": [str(item) for item in sources],
        "entries": [entry.model_dump(mode="json") for entry in accepted], "rejected": rejected,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True,
                        help="distilled_experiences.json produced by traj_rsi.distill (repeatable).")
    parser.add_argument("--llm-model", required=True, help="Only rules recorded under this LLM are admitted.")
    parser.add_argument("--min-partitions", type=int, default=2)
    parser.add_argument("--quality", nargs="+", choices=QUALITY_LABELS, default=["helpful"])
    parser.add_argument("--min-mean-abs-gain", type=float, default=None,
                        help="Also admit unverified rules whose own evidence is consistent with at least this mean change.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.min_partitions < 1:
            raise ValueError("--min-partitions must be positive.")
        entries = []
        for path in args.input:
            catalog = json.loads(path.read_text(encoding="utf-8"))
            if catalog.get("status") != "offline_candidates":
                raise ValueError(f"Expected offline distilled candidates in {path}.")
            entries.extend(catalog["entries"])
        config = {"llm_model": args.llm_model, "min_partitions": args.min_partitions,
                  "allowed_quality": args.quality, "min_mean_abs_gain": args.min_mean_abs_gain}
        accepted, rejected = gate(entries, llm_model=args.llm_model, min_partitions=args.min_partitions,
                                  allowed_quality=tuple(args.quality), min_mean_abs_gain=args.min_mean_abs_gain)
        write_gated(args.output, accepted, rejected, config, args.input)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Experience gating failed: {error}\n")
    print(f"Admitted {len(accepted)} of {len(accepted) + len(rejected)} rules: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
