import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from harness.diagnostic_context import DiagnosticReport
from harness.state import write_json

from .diagnosis import compare_within_runs, identify_patterns, report_runs


def agent_report(patterns):
    hints = []
    for pattern in patterns:
        if pattern["status"] != "recurring":
            continue
        identity = [pattern[key] for key in ("rule", "scope", "stage", "protocol_sha256", "llm_model", "version")]
        if pattern.get("subject"):
            identity.append(pattern["subject"])
        identifier = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        exemplars = {}
        for row in pattern["evidence"]:
            exemplars.setdefault((row["partition_sha256"], row.get("seed")), row)
        hints.append({
            "diagnostic_id": f"{pattern['rule']}-{identifier}",
            **{key: pattern[key] for key in ("scope", "stage", "llm_model", "module", "observation",
                                             "hypothesis", "suggestion", "observation_count")},
            "supporting_seeds": len(pattern.get("supporting_seeds", [])),
            "supporting_partitions": len(pattern["supporting_partitions"]),
            "counterexample_count": len(pattern["counterexamples"]),
            "evidence": [{key: row[key] for key in ("run_id", "step_id", "exp_id", "parent_exp_id")}
                         for row in list(exemplars.values())[:4]],
        })
    return DiagnosticReport.model_validate({"schema_version": 1, "findings": hints})


def render_markdown(rows, contrasts, patterns):
    outcomes = Counter((row["stage"], row["outcome"]) for row in rows)
    run_count = len({row["run_id"] for row in rows})
    partitions = {row["partition_sha256"] for row in rows if row["partition_sha256"]}
    lines = [
        "# Optim Agent 轨迹诊断", "",
        f"共分析 **{run_count} 个运行、{len(rows)} 条决策、{len(partitions)} 个已知评测划分**。", "",
        "同一运行内按阶段与父实验对照。验证分变化按照指标方向计算，正值表示改善。",
        "生效参数从父实验和候选各自的配置快照比较。缺失快照保留为空。",
        "重复现象按同一评测协议、策略模型与版本汇总。同一划分的复跑增加观察次数，划分数只计一次。", "",
        "## 决策结果", "", "| 阶段 | 结果 | 决策次数 |", "|---|---|---:|",
    ]
    for (stage, outcome), count in sorted(outcomes.items()):
        lines.append(f"| {stage} | {outcome} | {count} |")
    lines.extend(["", "## 同父实验对照", "", "| 案例 | 运行 | 阶段 | 父实验 | 改善 | 持平 | 退步 |",
                  "|---|---|---|---|---:|---:|---:|"])
    for contrast in contrasts:
        lines.append(f"| {contrast['case_id']} | `{contrast['run_id'][:12]}` | {contrast['stage']} | "
                     f"{contrast['parent_exp_id']} | {len(contrast['improved'])} | {len(contrast['tied'])} | "
                     f"{len(contrast['regressed'])} |")
    lines.extend(["", "## 诊断发现", ""])
    if not patterns:
        lines.append("在输入日志中未触发预设诊断规则。")
    for pattern in patterns:
        lines.extend([
            f"### {pattern['rule']}" + (f" · {pattern['subject']}" if pattern.get("subject") else ""), "",
            pattern["observation"], "",
            f"- {pattern['observation_count']}/{pattern['reference_count']} 条相关观察，"
            f"覆盖 {len(pattern['supporting_partitions'])} 个已知划分，"
            f"记录 {len(pattern['counterexamples'])} 条反例。状态为 `{pattern['status']}`。",
            f"- 候选责任模块为 `{pattern['module']}`。待验证假设为 {pattern['hypothesis']}",
            f"- Optim Agent 可用建议为 {pattern['suggestion']}", "",
            "| 案例 | 运行 | 轮次 | 实验 | 生效改动数 | 相对父实验验证变化 |",
            "|---|---|---|---|---:|---:|",
        ])
        for item in pattern["evidence"]:
            count = "—" if item["effective_changes"] is None else len(item["effective_changes"])
            gain = f"{item['gain']:+.4f}" if item["gain"] is not None else "—"
            lines.append(f"| {item['case_id']} | `{item['run_id'][:12]}` | {item['step_id']} | "
                         f"{item['exp_id'] or '—'} | {count} | {gain} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Diagnose Optim Agent trajectories from existing logs.")
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--run", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.report and not args.run:
        parser.error("Provide at least one --report or --run.")
    try:
        rows = report_runs(args.report, args.run)
        if not rows:
            raise ValueError("The input logs contain no optimizer decisions.")
        contrasts = compare_within_runs(rows)
        patterns = identify_patterns(rows)
        # Keep offline analyses separate from hints consumed by the optimizer.
        eligible = [row for row in rows if row.get("suite_purpose") == "diagnosis"]
        hints = agent_report(identify_patterns(eligible) if eligible else [])
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=False)
        with (output / "trajectories.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(output / "diagnosis.json", {
            "schema_version": 1, "decision_count": len(rows),
            "runs": {row["run_id"]: row["run_dir"] for row in rows},
            "contrasts": contrasts, "findings": patterns,
        })
        write_json(output / "optimizer_diagnosis.json", hints.model_dump(mode="json"))
        (output / "diagnosis.md").write_text(render_markdown(rows, contrasts, patterns), encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Diagnosis failed: {error}\n")
    print(f"Analyzed {len(rows)} decisions. Report: {(output / 'diagnosis.md').resolve()}")


if __name__ == "__main__":
    main()
