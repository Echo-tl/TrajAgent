"""Gate offline distilled experience before it may enter online retrieval.

Only catalogs written by this module (status ``gated_online``) can be loaded by
``ExperienceMemory.import_distilled``. Raw ``distill`` output is rejected there.
"""

import argparse
import math
from collections import defaultdict
from statistics import mean, median, stdev
import json
from pathlib import Path

from harness.experience import DistilledExperience, direction_vote, independent_gains, paired_gains, unique_observations
from harness.state import write_json

GATED_STATUS = "gated_online"
QUALITY_LABELS = ("helpful", "neutral", "harmful", "unverified")


def evidence_passes(entry, min_mean_abs_gain):
    """Evidence-based admission for rules whose retrieval quality has not been measured.

    Requires no counterexamples, one consistent direction outside noise, and a mean absolute validation
    change of at least ``min_mean_abs_gain`` across the supporting observations.
    """
    gains = [item.validation_gain for item in entry.supporting_evidence]
    if not gains or entry.counterexamples:
        return False
    nonzero = [direction_vote(item) for item in entry.supporting_evidence if direction_vote(item)]
    if not nonzero or not (all(g > 0 for g in nonzero) or all(g < 0 for g in nonzero)):
        return False
    return abs(sum(gains) / len(gains)) >= min_mean_abs_gain


def consistency_failure(entry):
    gains = independent_gains(entry, votes=True)
    if sum(gain != 0 for gain in gains) < 2:
        return "Fewer than two independent seeds or partitions."
    if entry.counterexamples or not evidence_passes(entry, 0):
        return "Conflicting directions or no directional support."
    return None


def admitted_grade(entry):
    """Only called after independent support and sign consistency have passed."""
    gains = independent_gains(entry)
    votes = sum(g != 0 for g in independent_gains(entry, votes=True))
    stats = entry.support_statistics()
    if (votes >= 3 and votes / len(gains) >= 0.8
            and abs(stats["mean_support_gain"]) > stats["standard_error"]):
        return "A"
    return "B"


def direction(value):
    return "up" if value > 0 else "down" if value < 0 else "tie"


def assess_transfer(entries):
    """Compare identical joint edits across parents within one protocol."""
    families = defaultdict(dict)
    for entry in entries:
        parent = entry.conditions.get("parent_config_sha256")
        changes = entry.action.get("changes")
        if not parent or not changes:
            continue
        context = {k: v for k, v in entry.conditions.items()
                   if k not in ("parent_config_sha256", "parent_config", "policy_version", "policy_versions")}
        key = json.dumps([entry.scope.model_dump(), entry.stage.value, context, changes], sort_keys=True)
        families[key][parent] = entry

    for members in families.values():
        parent_means = {}
        for parent, entry in members.items():
            seeds = defaultdict(list)
            for item in unique_observations(entry.supporting_evidence + entry.counterexamples):
                if item.seed is not None and item.partition_sha256:
                    seeds[item.partition_sha256, item.seed].append(item)
            counts = defaultdict(int)
            outer = []
            matched = []
            for group in seeds.values():
                gain = mean(x.validation_gain for x in group)
                outer.append(gain)
                inner = [x.inner_gain for x in group if x.inner_gain is not None and math.isfinite(x.inner_gain)]
                if len(inner) == len(group):
                    counts[direction(mean(inner)) + "_" + direction(gain)] += 1
                    matched.append((mean(inner), gain))
            if outer:
                parent_means[parent] = mean(outer)
            entry.usage["generalization"] = dict(inner_outer=dict(counts), seed_count=len({k[1] for k in seeds}),
                partition_count=len({k[0] for k in seeds}), parent_gain=parent_means.get(parent))
            # Compare on the same seeds only. Outer-only probes have no inner score.
            entry.usage.pop("inner_outer_conflict", None)
            if matched:
                inner_avg, outer_avg = (mean(values) for values in zip(*matched))
                if inner_avg * outer_avg < 0:
                    entry.usage["inner_outer_conflict"] = dict(
                        n=len(matched), inner_mean_gain=inner_avg, outer_mean_gain=outer_avg)
        for parent, entry in members.items():
            data = entry.usage["generalization"]
            own = data["parent_gain"]
            others = [v for k, v in parent_means.items() if k != parent]
            data.update(other_parents=len(others), other_positive=sum(v > 0 for v in others),
                        other_negative=sum(v < 0 for v in others),
                        other_mean_gain=mean(others) if others else None,
                        local_only=bool(own and any(v * own < 0 for v in others)))


def feedback_limits_grade(usage):
    evidence = usage.get("generalization", {})
    counts = evidence.get("inner_outer", {})
    conflicts = counts.get("up_down", 0) + counts.get("down_up", 0)
    agreements = counts.get("up_up", 0) + counts.get("down_down", 0)
    return (evidence.get("local_only") or (conflicts and conflicts >= agreements)
            or (usage.get("paired_losses", 0) > usage.get("paired_wins", 0)
                and usage.get("paired_mean_gain", 0) < 0))


def validation_noise(rows):
    """Typical outer score scatter of identical PO configurations, within a split."""
    scores = defaultdict(dict)
    for row in rows:
        if row.get("stage") != "optimize_po" or row.get("suite_purpose") != "diagnosis":
            continue
        key = (row.get("partition_sha256"), row.get("config_sha256"))
        value = row.get("validation")
        if all(key) and row.get("seed") is not None and value is not None and math.isfinite(value):
            scores[key].setdefault(row["seed"], set()).add(value)
    spreads = [stdev(mean(values) for values in group.values()) for group in scores.values() if len(group) >= 3]
    return median(spreads) if spreads else None


def paired_gate(entries, *, llm_model, noise):
    """Shared PO admission for gated and evolving catalogs. Recompute from raw paired gains."""
    from scipy.special import stdtr

    accepted, rejected = [], []
    assess_transfer(entries)
    for entry in entries:
        entry.require_diagnosis()
        gains = paired_gains(entry)
        n = len(gains)
        avg = mean(gains) if n else None
        spread = stdev(gains) if n >= 2 else None
        threshold = max(noise or 0., spread) / math.sqrt(n) if n >= 2 else None
        reasons = []
        if entry.conditions.get("llm_model") != llm_model:
            reasons.append("Different LLM model.")
        if n < 2:
            reasons.append("Fewer than two independent observations.")
        elif abs(avg) <= threshold:
            reasons.append("Mean effect does not exceed the adaptive threshold.")

        # Keep the ordinary paired test for reporting. Grade A must also clear
        # the same critical value with the gate's conservative noise floor.
        p = guarded_p = None
        if n >= 3:
            p = (float(2 * stdtr(n - 1, -abs(avg) * math.sqrt(n) / spread))
                 if spread else (0.0 if avg else 1.0))
            guarded_p = float(2 * stdtr(n - 1, -abs(avg) / threshold)) if threshold else p
        strong = p is not None and p < .05 and guarded_p < .05
        grade = "C" if reasons else "A" if strong else "B"
        entry.evidence_grade = grade
        entry.applicability_type = entry.action_type()
        entry.usage["paired_gate"] = dict(n=n, mean_gain=avg, stdev=spread, threshold=threshold,
                                          p_value=p, noise_guard_score=guarded_p)
        # Keep provenance for follow-up without changing grades or counting extra seeds.
        sources = {o.contrast_source or ("outer" if o.role == "automatic_contrast" else "direct")
                   for o in entry.supporting_evidence + entry.counterexamples}
        entry.usage["paired_gate"]["sources"] = sorted(sources)
        # Feedback can affect ranking, never act as a second admission veto.
        entry.usage.pop("positive_suspended", None)
        entry.usage.pop("verified_direction", None)
        if reasons:
            rejected.append(dict(experience_id=entry.experience_id, evidence_grade=grade,
                                 applicability_type=entry.applicability_type, reasons=reasons,
                                 **entry.usage["paired_gate"]))
            continue
        entry.usage["verified_direction"] = "positive" if avg > 0 else "negative"
        entry.confidence = "moderate" if grade == "A" else "low"
        if not entry.usage.get("interaction_id"):
            effect = "improved" if avg > 0 else "reduced"
            entry.rule = f"Under the recorded conditions this edit {effect} validation on average."
            if entry.usage.get("inner_outer_conflict"):
                entry.rule += " Inner and outer scores moved in opposite directions on matched seeds. Use caution."
            if entry.usage.get("retest_reversal"):
                entry.rule += " The latest fresh seeds reversed the earlier trend. Check both means."
        accepted.append(entry)
    return accepted, rejected


def local_observations(exact, llm_model):
    """Publish inconclusive local results separately from admitted recommendations."""
    for entry in exact:
        stats = entry.usage["paired_gate"]
        if (entry.evidence_grade != "C" or entry.conditions.get("llm_model") != llm_model
                or not entry.conditions.get("single_outer") or not entry.conditions.get("parent_config")
                or not entry.action.get("changes") or stats["n"] < 3):
            continue
        ref = entry.model_copy(deep=True)
        ref.usage = {k: entry.usage[k] for k in ("paired_gate", "inner_outer_conflict", "retest_reversal")
                     if k in entry.usage}
        ref.usage["local_observation"] = True
        ref.confidence = "low"
        ref.rule = ("Already tried on this configuration. Effect inconclusive. "
                    "Consider other edits before repeating. This is not a recommendation.")
        yield ref


def gate(entries, *, llm_model, allowed_quality=None, min_mean_abs_gain=None, adaptive=None, noise=None):
    """Legacy gate for pre-V30.10 studies and explicit quality-filter workflows."""
    """Use measured evidence by default. Explicit quality filters support legacy experiments."""
    if adaptive is None:
        adaptive = allowed_quality is None and min_mean_abs_gain is None
    accepted, rejected = [], []
    entries = [raw if isinstance(raw, DistilledExperience) else DistilledExperience.model_validate(raw)
               for raw in entries]
    assess_transfer(entries)
    for entry in entries:
        entry.require_diagnosis()
        reasons = []
        if entry.conditions.get("llm_model") != llm_model:
            reasons.append(f"Recorded under LLM {entry.conditions.get('llm_model')!r}, not {llm_model!r}.")
        failure = consistency_failure(entry)
        if failure:
            reasons.append(failure)
        if noise and entry.stage.value == "optimize_po" and not failure:
            gains = independent_gains(entry)
            threshold = noise / math.sqrt(len(gains))
            neutral = abs(mean(gains)) < threshold
            entry.usage.update(noise_threshold=threshold, noise_neutral=neutral)
            if neutral:
                reasons.append("Neutral: mean gain below estimated same-configuration noise.")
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
        if not reasons and entry.experience_id.startswith("transfer-"):
            entry.evidence_grade = "B"
        if entry.evidence_grade == "A" and (entry.usage.get("positive_suspended") or feedback_limits_grade(entry.usage)):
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


def read_gated(path, *, allow_basic=False, include_references=False):
    catalog = json.loads(Path(path).read_text(encoding="utf-8"))
    if catalog.get("schema_version") != 1 or catalog.get("status") not in ([GATED_STATUS, "basic_online"] if allow_basic else [GATED_STATUS]):
        raise ValueError(f"Not a gated online experience catalog: {path}")
    raw_entries = list(catalog["entries"])
    if include_references:
        raw_entries.extend(catalog.get("references", []))
    return [DistilledExperience.model_validate(raw).require_diagnosis() for raw in raw_entries]


def write_gated(path, accepted, rejected, config, sources, *, references=()):
    write_json(path, {
        "schema_version": 1, "status": GATED_STATUS, "gate": config, "sources": [str(item) for item in sources],
        "entries": [entry.model_dump(mode="json") for entry in accepted], "rejected": rejected,
        **({"references": [e.require_diagnosis().model_dump(mode="json") for e in references]} if references else {}),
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
