"""Gate offline distilled experience before it may enter online retrieval.

Only catalogs written by this module (status ``gated_online``) can be loaded by
``ExperienceMemory.import_distilled``. Raw ``distill`` output is rejected there.
"""

import argparse
import json
from pathlib import Path

from harness.experience import DistilledExperience, independent_gains, unique_observations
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
    nonzero = [gain for gain in gains if gain != 0]
    if not nonzero or not (all(g > 0 for g in nonzero) or all(g < 0 for g in nonzero)):
        return False
    return abs(sum(gains) / len(gains)) >= min_mean_abs_gain


def consistency_failure(entry):
    gains = independent_gains(entry)
    if sum(gain != 0 for gain in gains) < 2:
        return "Fewer than two independent seeds or partitions."
    if entry.counterexamples or not evidence_passes(entry, 0):
        return "Conflicting directions or no directional support."
    return None


def admitted_grade(entry):
    """Only called after independent support and sign consistency have passed."""
    gains = independent_gains(entry)
    votes = sum(g != 0 for g in gains)
    stats = entry.support_statistics()
    if (votes >= 3 and votes / len(gains) >= 0.8
            and abs(stats["mean_support_gain"]) > stats["standard_error"]):
        return "A"
    return "B"


def gate(entries, *, llm_model, allowed_quality=None, min_mean_abs_gain=None, adaptive=None):
    """Use measured evidence by default. Explicit quality filters support legacy experiments."""
    if adaptive is None:
        adaptive = allowed_quality is None and min_mean_abs_gain is None
    accepted, rejected = [], []
    for raw in entries:
        entry = raw if isinstance(raw, DistilledExperience) else DistilledExperience.model_validate(raw)
        entry.require_diagnosis()
        reasons = []
        if entry.conditions.get("llm_model") != llm_model:
            reasons.append(f"Recorded under LLM {entry.conditions.get('llm_model')!r}, not {llm_model!r}.")
        failure = consistency_failure(entry)
        if failure:
            reasons.append(failure)
        if allowed_quality is not None and entry.quality not in allowed_quality:
            if entry.quality == "unverified" and min_mean_abs_gain is not None:
                if not evidence_passes(entry, min_mean_abs_gain):
                    reasons.append(f"Evidence does not reach a consistent mean change of {min_mean_abs_gain}.")
            else:
                reasons.append(f"Explicit quality filter excludes {entry.quality}.")
        elif not adaptive and allowed_quality is None and min_mean_abs_gain is not None:
            if not evidence_passes(entry, min_mean_abs_gain):
                reasons.append(f"Evidence does not reach a consistent mean change of {min_mean_abs_gain}.")
        # Recompute on each write, including inherited evidence and previously rejected edits.
        entry.applicability_type = entry.action_type()
        entry.evidence_grade = "C" if reasons else admitted_grade(entry)
        if entry.usage.get("positive_suspended") and entry.evidence_grade == "A":
            entry.evidence_grade = "B"
        if reasons:
            rejected.append({"experience_id": entry.experience_id, "reasons": reasons,
                             "evidence_grade": "C", "applicability_type": entry.applicability_type})
        else:
            accepted.append(entry)
    return accepted, rejected


def merge(*groups):
    """Combine equivalent measured actions before gating, retaining independent trials."""
    from eval_harness.suite import digest_json
    merged = {}
    for group in groups:
        for entry in group:
            conditions = dict(entry.conditions)
            versions = set(conditions.pop("policy_versions", []))
            versions.add(conditions.pop("policy_version", None))
            single = conditions.pop("single_outer", False)
            action = dict(entry.action)
            if action.get("changes"):
                action["changes"] = sorted(action["changes"], key=digest_json)
            key = digest_json([entry.scope.model_dump(), entry.stage.value, conditions, action])
            if not conditions.get("parent_config_sha256"):
                key = entry.experience_id
            if key not in merged:
                merged[key] = entry
                continue
            old = merged[key]
            versions.update(old.conditions.get("policy_versions", []))
            versions.add(old.conditions.get("policy_version"))
            single = single or old.conditions.get("single_outer", False)
            trials = {(e.run_id, e.step_id): e for rule in (old, entry)
                      for e in rule.supporting_evidence + rule.counterexamples}
            direction = next((item.outcome for item in trials.values() if item.outcome != "tied"), "tied")
            support = [e for e in trials.values() if e.outcome == direction]
            counter = [e for e in trials.values() if e.outcome not in (direction, "tied")]
            partitions = {e.partition_sha256 for e in support if e.partition_sha256}
            seeds = {e.seed for e in support if e.seed is not None}
            repeated = len(partitions) >= 2 or (single and len(partitions) == 1 and len(seeds) >= 2)
            status = "mixed" if counter else "corroborated" if repeated and direction != "tied" else "provisional"
            if direction != "tied":
                support.extend(e for e in trials.values() if e.outcome == "tied")
            labels = {old.quality, entry.quality}
            merged[key] = old.model_copy(update=dict(
                conditions=dict(conditions, policy_versions=sorted(versions - {None}), single_outer=single),
                supporting_evidence=support, counterexamples=counter, supporting_partitions=len(partitions),
                contrasts=list({(e.run_id, e.step_id): e for e in old.contrasts + entry.contrasts}.values()),
                validation_status=status, confidence="moderate" if status == "corroborated" else "low",
                quality=next(q for q in ("harmful", "neutral", "helpful", "unverified") if q in labels),
                quality_evidence=list({digest_json(q): q for q in old.quality_evidence + entry.quality_evidence}.values())))
    return [entry.model_copy(update={
        "supporting_evidence": unique_observations(entry.supporting_evidence),
        "counterexamples": unique_observations(entry.counterexamples),
    }) for entry in merged.values()]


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
    parser.add_argument("--quality", nargs="+", choices=QUALITY_LABELS, help="Optional explicit quality filter.")
    parser.add_argument("--min-mean-abs-gain", type=float, default=None,
                        help="Also admit unverified rules whose own evidence is consistent with at least this mean change.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        entries = []
        for path in args.input:
            catalog = json.loads(path.read_text(encoding="utf-8"))
            if catalog.get("status") != "offline_candidates":
                raise ValueError(f"Expected offline distilled candidates in {path}.")
            entries.extend(catalog["entries"])
        config = {"llm_model": args.llm_model, "allowed_quality": args.quality,
                  "min_mean_abs_gain": args.min_mean_abs_gain}
        accepted, rejected = gate(merge(DistilledExperience.model_validate(e).require_diagnosis() for e in entries),
                                  llm_model=args.llm_model,
                                  allowed_quality=args.quality, min_mean_abs_gain=args.min_mean_abs_gain)
        write_gated(args.output, accepted, rejected, config, args.input)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Experience gating failed: {error}\n")
    print(f"Admitted {len(accepted)} of {len(accepted) + len(rejected)} rules: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
