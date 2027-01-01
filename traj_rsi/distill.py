"""Derive candidate experience rules from recorded decision outcomes."""

import argparse
from collections import defaultdict
from statistics import mean
from pathlib import Path

from eval_harness.suite import digest_json
from harness.experience import DistilledExperience, RuleEvidence
from harness.state import write_json

from .diagnosis import read_json, report_runs


def measured_action(row):
    if row["outcome"] not in ("improved", "regressed", "tied") or row.get("parent_config_sha256") is None:
        return None
    if row["stage"] == "optimize_da":
        return row.get("augmentation")
    if row["stage"] == "optimize_po" and row["effective_changes"]:
        return {"changes": row["effective_changes"]}
    return None


def evidence(row):
    return RuleEvidence(**{key: row[key] for key in (
        "run_id", "step_id", "exp_id", "parent_exp_id", "partition_sha256", "seed", "outcome",
    )}, suite_purpose=row.get("suite_purpose"), validation_gain=row["gain"],
        reason=row.get("reason"), config_sha256=row.get("config_sha256"), role=row.get("role"),
        contrast_source="outer" if row.get("role") == "automatic_contrast" else row.get("contrast_source"),
        inner_gain=(row.get("inner_feedback") or {}).get("gain"))


def retrieval_quality(comparison):
    if not comparison:
        return {}
    reference, candidate = comparison["reference"], comparison["candidate"]
    if (comparison.get("kind") != "retrieval" or comparison.get("suite_purpose") != "diagnosis"
            or any(arm["backend"] != "real" for arm in (reference, candidate))
            or comparison["excluded"]):
        raise ValueError("Quality assessment requires a complete real retrieval comparison on diagnosis data.")
    on_is_candidate = candidate["experience_retrieval"]
    arm = "candidate" if on_is_candidate else "reference"
    factor = (1 if on_is_candidate else -1) * (1 if comparison["higher_is_better"] else -1)
    quality = defaultdict(list)
    for pair in comparison["pairs"]:
        exposure = pair.get("experience", {}).get(arm, {})
        injected = exposure.get("injected_ids", [])
        changed_steps = {f"{step['stage']}:{step['turn']}" for step in pair.get("changed_decisions", [])}
        if (len(injected) != 1 or injected != exposure.get("cited_ids")
                or not changed_steps.intersection(exposure.get("injection_steps", {}))):
            continue
        validation_gain = factor * pair["validation"]
        if validation_gain > 0:
            label = "helpful"
        elif validation_gain < 0:
            label = "harmful"
        else:
            label = "neutral"
        quality[injected[0]].append({
            "suite_purpose": "diagnosis",
            "reference_evaluation_id": reference["evaluation_id"],
            "candidate_evaluation_id": candidate["evaluation_id"], "case_id": pair["case_id"],
            "partition_sha256": pair["partition_sha256"], "validation_gain": validation_gain,
            "label": label,
        })
    return quality


def distill(rows, quality_by_experience=None, *, keep_ties=False, pool_states=False, noise=None):
    groups, siblings = defaultdict(list), defaultdict(list)
    for row in rows:
        if row.get("suite_purpose") != "diagnosis":
            raise ValueError("Reserved trajectories cannot be distilled.")
        action = measured_action(row)
        if action is None:
            continue
        conditions = {key: row.get(key) for key in (
            "llm_model", "protocol_sha256", "epochs", "parent_config_sha256", "parent_augmentation",
        )}
        for key in ("parent_config", "training_budget"):
            if row.get(key) is not None:
                conditions[key] = row[key]
        state = row.get("parent_training") or {}
        for key in ("capacity_level", "training_progress", "training_steps", "training_steps_budgeted", "early_stopped"):
            if state.get(key) is not None:
                conditions[key] = state[key]
        if action.get("changes"):
            action = {**action, "changes": sorted(action["changes"], key=digest_json)}
        identity = conditions
        if pool_states and row["stage"] == "optimize_po":
            identity = {k:v for k,v in conditions.items() if k not in (
                "capacity_level", "training_progress", "training_steps", "training_steps_budgeted", "early_stopped")}
        identifier = digest_json([row["scope"], row["stage"], identity, action])[:24]
        groups[identifier].append((row, conditions, action))
        siblings[(row["run_id"], row["stage"], row["parent_exp_id"])].append((row, identifier))

    rules = []
    quality_by_experience = quality_by_experience or {}
    for identifier, items in sorted(groups.items()):
        sample, conditions, action = items[0]
        if pool_states:
            for field in list(conditions):
                if any(c.get(field) != conditions[field] for _, c, _ in items):
                    conditions.pop(field)
        conditions["policy_versions"] = sorted({r.get("policy_version") or r.get("version")
                                                for r, _, _ in items} - {None})
        conditions["single_outer"] = bool(sample.get("single_outer"))
        outcomes = defaultdict(list)
        # Pool repeated runs of the same edit before assigning one vote per seed.
        grouped = defaultdict(list)
        for row, _, _ in items:
            key = (row["partition_sha256"], row.get("seed"))
            if noise and noise > 0 and row["stage"] == "optimize_po" and None not in key:
                grouped[key].append(row)
            else:
                outcomes[row["outcome"]].append(row)
        for group in grouped.values():
            gain = mean(sorted({r["gain"] for r in group}))
            label = "improved" if gain > noise else "regressed" if gain < -noise else "tied"
            outcomes[label].extend(dict(r, outcome=label) for r in group)
        directions = [label for label in ("improved", "regressed") if outcomes[label]]
        if not directions:
            if not keep_ties:
                continue
            directions = ["tied"]
        direction = max(directions, key=lambda label: (
            len({row["partition_sha256"] for row in outcomes[label] if row["partition_sha256"]}),
            len({(row["partition_sha256"], row.get("seed")) for row in outcomes[label]}),
        ))
        support = outcomes[direction]
        counter = [row for label, matches in outcomes.items() if label not in (direction, "tied") for row in matches]
        partitions = {row["partition_sha256"] for row in support if row["partition_sha256"]}
        seeds = {row["seed"] for row in support if row.get("single_outer") and row.get("seed") is not None}
        repeated = len(partitions) >= 2 or (len(partitions) == 1 and len(seeds) >= 2)
        status = "mixed" if counter else "corroborated" if repeated and direction != "tied" else "provisional"
        if direction != "tied":
            support = support + outcomes["tied"]
        contrasts = {}
        for row, _, _ in items:
            for peer, peer_id in siblings[row["run_id"], row["stage"], row["parent_exp_id"]]:
                if peer_id != identifier and peer["outcome"] != row["outcome"]:
                    contrasts[peer["run_id"], peer["step_id"]] = evidence(peer)
        online_ids = {row.get("online_experience_id") for row, _, _ in items} - {None}
        # The online identity can group different parent configurations.
        covered = {row["partition_sha256"] for row, _, _ in items if row["partition_sha256"]}
        quality_rows = [item for online_id in sorted(online_ids) for item in quality_by_experience.get(online_id, [])
                        if item["partition_sha256"] in covered]
        labels = {item["label"] for item in quality_rows}
        quality = next(iter(labels)) if len(labels) == 1 and len({
            item["partition_sha256"] for item in quality_rows
        }) >= 2 else "unverified"
        rules.append(DistilledExperience(
            experience_id=f"distilled-{identifier}", scope=sample["scope"], stage=sample["stage"],
            rule=f"Under the recorded conditions, this action {direction} validation relative to its parent.",
            conditions=conditions, action=action,
            supporting_evidence=[evidence(row) for row in support],
            counterexamples=[evidence(row) for row in counter], contrasts=list(contrasts.values()),
            supporting_partitions=len(partitions), validation_status=status,
            confidence="moderate" if status == "corroborated" else "low",
            quality=quality, quality_evidence=quality_rows,
        ))
    return rules


def render_po_analysis(rows):
    measured = [row for row in rows if row["stage"] == "optimize_po"
                and row["effective_changes"] is not None and row["gain"] is not None]
    lines = [
        "# PO 参数变化分析", "",
        f"共 {len(measured)} 条有配置快照和验证分的 PO 决策，覆盖 "
        f"{len({row['partition_sha256'] for row in measured if row['partition_sha256']})} 个已知划分。", "",
        "表中每项变化来自父实验与候选的实际配置快照。复跑保留为独立记录。"
        "多个参数一起变化时，观测到的分数变化适用于整组改动，单项效果待验证。", "",
        "| 案例 | Run | 轮次 | 父实验 → 候选 | 验证分变化 | 实际参数变化 |",
        "|---|---|---|---|---:|---|",
    ]
    for row in measured:
        changes = ", ".join(f"`{item['parameter']}` {item['before']} → {item['after']}"
                            for item in row["effective_changes"]) or "无"
        lines.append(f"| {row['case_id']} | `{row['run_id'][:12]}` | {row['step_id']} | "
                     f"{row['parent_exp_id']} → {row['exp_id']} | {row['gain']:+.4f} | {changes} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--run", type=Path, action="append", default=[])
    parser.add_argument("--retrieval-comparison", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.report and not args.run:
        parser.error("Provide at least one --report or --run.")
    try:
        rows = report_runs(args.report, args.run)
        if not rows:
            raise ValueError("The input logs contain no optimizer decisions.")
        quality = retrieval_quality(read_json(args.retrieval_comparison) if args.retrieval_comparison else None)
        rules = distill(rows, quality)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(args.output_dir / "distilled_experiences.json", {
            "schema_version": 1, "status": "offline_candidates",
            "entries": [rule.model_dump(mode="json") for rule in rules],
        })
        (args.output_dir / "po_parameter_analysis.md").write_text(render_po_analysis(rows), encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Experience distillation failed: {error}\n")
    print(f"Derived {len(rules)} rules in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
