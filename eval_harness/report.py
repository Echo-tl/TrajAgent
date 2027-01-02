import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from harness.backend import config_diff, read_model_config
from harness.schemas import ExperimentRecord, OptimizerPolicy, effective_mode
from harness.state import write_json

from .suite import digest_file


def read_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def decision_stats(events):
    decisions = []
    active = None
    for event in events:
        if event["event"] == "decision":
            active = {**event, "valid_args": False}
            decisions.append(active)
        elif event["event"] == "tool_end" and active and event.get("tool") == active.get("tool"):
            active["valid_args"] = event.get("error_type") not in {
                "validation_error", "po_no_change", "po_change_limit", "policy_configuration_missing",
                "po_duplicate", "da_operator_disallowed", "da_duplicate",
            }
            active = None
    first_per_stage = {}
    for step in decisions:
        first_per_stage.setdefault(step["stage"], step["valid_args"])
    return {
        "decision_count": len(decisions), "valid_args_count": sum(step["valid_args"] for step in decisions),
        "first_attempt_count": len(first_per_stage), "first_attempt_valid": sum(first_per_stage.values()),
        "input_tokens": sum(step["input_tokens"] for step in decisions),
        "output_tokens": sum(step["output_tokens"] for step in decisions),
        "sources": dict(Counter(step["source"] for step in decisions)),
    }


def collect_case(root, case, suite, seconds, error=None):
    ledger = read_jsonl(root / "ledger.jsonl")
    events = read_jsonl(root / "trace.jsonl")
    failed_experiments = {entry["exp_id"] for entry in ledger
                          if entry["status"] in ("train_failed", "timeout")}
    failed_tools = [e for e in events if e["event"] == "tool_end" and not e.get("ok")]
    row = {
        "case_id": case.case_id, "seed": case.seed, "partition_sha256": case.partition.sha256,
        "run_id": root.name, "run_dir": str(root), "seconds": round(seconds, 3), "error": error,
        "completed": error is None, "status": "failed" if error else "done",
        "baseline_reused": any(e["event"] == "baseline_reused" for e in events),
        "baseline_weights_sha256": next((e["weights_sha256"] for e in events
                                         if e["event"] in ("baseline_created", "baseline_reused")), None),
        "train_attempts": sum(e["event"] in ("training_start", "po_reused") for e in events),
        "physical_train_calls": sum(e["event"] == "training_start" for e in events),
        "po_cache_hits": sum(e["event"] == "po_reused" for e in events),
        "successful_trainings": sum(entry["status"] == "success" for entry in ledger),
        "tool_calls": sum(e["event"] == "tool_start" for e in events),
        "tool_failures": dict(Counter(e.get("error_type") or "unknown" for e in failed_tools)),
        "non_training_tool_failures": dict(Counter(
            e.get("error_type") or "unknown" for e in failed_tools if e.get("exp_id") not in failed_experiments
        )),
        "training_failures": sum(entry["status"] in ("train_failed", "timeout") for entry in ledger),
        "retrieval_hits": sum(
            bool(event.get("items") or event.get("cognition") or event.get("transfer"))
            for event in events if event["event"] == "experience_retrieval"
        ),
        "experience_steps": experience_steps(events),
        "policy_contexts": [e for e in events if e["event"] == "policy_context"],
        "parameter_priority_feedback": [e for e in events if e["event"] == "parameter_priority_feedback"],
        "da_trials": [
            {"exp_id": entry["exp_id"], "status": entry["status"], "augmentation": entry.get("augmentation"),
             "validation": (entry.get("validation") or {}).get(suite.metric_name)}
            for entry in ledger if entry["stage"] == "optimize_da"
        ],
        "po_trials": po_trials(root, ledger, suite.metric_name),
        "response_models": sorted({event["response_model"] for event in events if event.get("response_model")}),
        "system_fingerprints": sorted({event["system_fingerprint"] for event in events if event.get("system_fingerprint")}),
        "fallback_calls": sum(bool(event.get("fallback_model")) for event in events if event["event"] == "decision"),
        "decisions": [
            {key: event[key] for key in ("stage", "turn", "tool", "arguments")}
            for event in events if event["event"] == "decision" and "arguments" in event
        ],
        **decision_stats(events),
    }
    if error is None:
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        baseline = next(item for item in ledger if item["stage"] == "baseline")
        if suite.mode == "joint":
            record = ExperimentRecord.model_validate(baseline)
            path = (root / record.artifacts.get("sessions", "")).resolve()
            config = read_model_config(root, record)
            if config is not None and path.is_relative_to(root.resolve()) and path.is_file():
                row["baseline_signature"] = {"sessions_sha256": digest_file(path), "config": config}
        successes = {item["stage"] for item in ledger if item["status"] == "success"}
        required = {"baseline": {"baseline"}, "da": {"baseline", "optimize_da"},
                    "po": {"baseline", "optimize_po"}, "joint": {"baseline", "optimize_da", "optimize_po"}}
        saved = json.loads((root / "state.json").read_text(encoding="utf-8"))
        raw = saved["config"].get("policy")
        mode = effective_mode(suite.mode, OptimizerPolicy.model_validate(raw) if raw else None)
        row["effective_mode"] = mode
        if (summary.get("effective_mode", mode) != mode or not required[mode] <= successes
                or (mode == "po" and row["da_trials"])):
            row.update(status="incomplete", error="Executed stages do not match the active policy or an expected training failed.")
        sign = 1 if suite.higher_is_better else -1
        if (root / "outer_metrics.json").exists():
            outer = json.loads((root / "outer_metrics.json").read_text())
            selected = outer[summary["best_exp_id"]]
            row.update(data=summary["data"], selected_exp_id=summary["best_exp_id"],
                       inner_validation=summary["best_validation"], effective_mode=mode)
            if suite.purpose == "final_test":
                row.update(validation=summary["best_validation"], baseline_validation=summary["baseline_validation"],
                           test=selected[suite.metric_name], test_metrics=selected)
            else:
                row.update(validation=selected[suite.metric_name], validation_metrics=selected,
                           baseline_validation=outer[baseline["exp_id"]][suite.metric_name])
            return row
        if suite.purpose in ("diagnosis", "policy_selection") and not summary["test"]:
            row.update(data=summary["data"], selected_exp_id=summary["best_exp_id"],
                       validation=summary["best_validation"], baseline_validation=summary["baseline_validation"])
            return row
        score = summary["test"][suite.metric_name]
        best_record = next((item for item in ledger if item["exp_id"] == summary["best_exp_id"]), None)
        row.update({
            "data": summary["data"], "selected_exp_id": summary["best_exp_id"],
            "validation": summary["best_validation"], "baseline_validation": summary["baseline_validation"],
            "validation_metrics": dict(best_record["validation"]) if best_record else {suite.metric_name: summary["best_validation"]},
            "test": score, "baseline_test": baseline["test"][suite.metric_name],
            "test_metrics": dict(summary["test"]),
            "test_gain": sign * (score - baseline["test"][suite.metric_name]),
        })
    return row


def experience_steps(events):
    steps = {}
    for event in events:
        if event["event"] == "experience_retrieval":
            steps[event["step_id"]] = {
                "step_id": event["step_id"], "snapshot_id": event["snapshot_id"],
                "enabled": event["enabled"], "trigger": event.get("trigger"),
                "retrieved": [entry["experience_id"] for entry in event["items"]],
                "injected": [entry["experience_id"] for entry in event["injected"]],
                "memory_modes": [entry.get("retrieval_match", {}).get("mode", "standard")
                                 for entry in event["injected"]],
                "cognition": [rule["id"] for rule in event.get("cognition", []) if isinstance(rule, dict) and "id" in rule],
                "transfer_count": len(event.get("transfer", [])),
            }
        elif event["event"] == "experience_feedback" and event.get("step_id") in steps:
            steps[event["step_id"]].update(exp_id=event.get("exp_id"), links=event.get("links", []))
    return list(steps.values())


def po_trials(root, ledger, metric):
    records = {entry["exp_id"]: ExperimentRecord.model_validate(entry) for entry in ledger}
    trials = []
    parent_digests = {}
    for trial in records.values():
        if trial.stage != "optimize_po":
            continue
        parent = records.get(trial.parent_exp_id)
        parent_config = read_model_config(root, parent)
        changes = config_diff(parent_config, read_model_config(root, trial))
        before = parent.validation.get(metric) if parent else None
        after = trial.validation.get(metric)
        parent_test = parent.test.get(metric) if parent else None
        test = trial.test.get(metric)
        if parent and parent.exp_id not in parent_digests:
            name = parent.artifacts.get("sessions")
            path = (root / name).resolve() if name else None
            parent_digests[parent.exp_id] = digest_file(path) if (
                path and path.is_relative_to(root.resolve()) and path.is_file()) else None
        trials.append({
            "exp_id": trial.exp_id, "step_id": trial.step_id, "parent_exp_id": trial.parent_exp_id,
            "status": trial.status, "effective_changes": changes, "parent_validation": before,
            "parent_config": parent_config, "parent_sessions_sha256": parent_digests.get(trial.parent_exp_id),
            "validation": after, "validation_delta": after - before if after is not None and before is not None else None,
            "test": test, "parent_test": parent_test,
            "test_delta": test - parent_test if test is not None and parent_test is not None else None,
        })
    return trials


def metric_stats(values):
    if not values:
        return None
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) >= 2 else 0.0,
        "n": len(values),
    }


def aggregate(rows):
    completed = [row for row in rows if row["status"] == "done"]
    total_first = sum(row["first_attempt_count"] for row in rows)
    total_proposals = sum(row["decision_count"] for row in rows)
    test_metric_names = sorted({
        name for row in completed for name in (row.get("test_metrics") or {})
        if isinstance(row["test_metrics"][name], (int, float))
    })
    test_metrics_summary = {
        name: metric_stats([row["test_metrics"][name] for row in completed if name in (row.get("test_metrics") or {})])
        for name in test_metric_names
    }
    return {
        "cases": len(rows), "workflow_completion_rate": sum(row["completed"] for row in rows) / len(rows),
        "valid_case_rate": len(completed) / len(rows),
        "first_attempt_pass_rate": sum(row["first_attempt_valid"] for row in rows) / total_first if total_first else None,
        "proposal_pass_rate": sum(row["valid_args_count"] for row in rows) / total_proposals if total_proposals else None,
        "mean_validation": mean(row["validation"] for row in completed) if completed else None,
        "std_validation": (stdev([row["validation"] for row in completed]) if len(completed) >= 2 else 0.0) if completed else None,
        "mean_test": mean(row["test"] for row in completed) if all("test" in row for row in completed) and completed else None,
        "std_test": (stdev([row["test"] for row in completed]) if len(completed) >= 2 else 0.0) if completed and all("test" in row for row in completed) else None,
        "mean_test_gain": mean(row["test_gain"] for row in completed) if completed and all("test_gain" in row for row in completed) else None,
        "std_test_gain": (stdev([row["test_gain"] for row in completed]) if len(completed) >= 2 else 0.0) if completed and all("test_gain" in row for row in completed) else None,
        "test_metrics_summary": test_metrics_summary,
        "mean_decisions": mean(row["decision_count"] for row in rows),
        "mean_train_attempts": mean(row["train_attempts"] for row in rows),
        "mean_tokens": mean(row["input_tokens"] + row["output_tokens"] for row in rows),
        "mean_seconds": mean(row["seconds"] for row in rows),
    }


COMPARISON_FIELDS = ("validation", "test", "train_attempts", "decision_count", "input_tokens", "output_tokens", "seconds")


# Observed per run, so they may differ between arms when one arm used the fallback model.
OBSERVED_IDENTITY = ("response_models", "system_fingerprints")


def served_names(model):
    """Names an endpoint may report for a requested model."""
    # The gateway's routing prefix is omitted from the underlying deployment's response.
    names = {model, model.removeprefix("self-hosted/")}
    # Hosted APIs report the base name without a date suffix, e.g. deepseek-v4.1-flash for deepseek-v4.1-flash-1017.
    return names | {re.sub(r"-\d{4}$", "", name) for name in names}


def check_pair_identity(reference, candidate, kind):
    if kind == "general":
        return
    for key in ("llm_model", "llm_identity", "harness_source"):
        if reference.get(key) is None or candidate.get(key) is None:
            raise ValueError(f"Paired evaluation differs in {key}.")
    configured = [{key: value for key, value in report["llm_identity"].items() if key not in OBSERVED_IDENTITY}
                  for report in (reference, candidate)]
    for key, left, right in (("llm_model", reference["llm_model"], candidate["llm_model"]),
                             ("llm_identity", *configured),
                             ("harness_source", reference["harness_source"], candidate["harness_source"])):
        if left != right:
            raise ValueError(f"Paired evaluation differs in {key}.")
    allowed = served_names(reference["llm_model"])
    for key, value in configured[0].items():
        if key.startswith("fallback") and key.endswith("_model") and value:
            allowed |= served_names(value)
    for report in (reference, candidate):
        if any(name not in allowed for name in report["llm_identity"].get("response_models", [])):
            raise ValueError("The serving endpoint reported a model different from the requested model.")
    if kind == "retrieval":
        states = (reference.get("experience_retrieval"), candidate.get("experience_retrieval"))
        if any(type(value) is not bool for value in states) or states[0] == states[1]:
            raise ValueError("A retrieval comparison requires opposite retrieval settings.")
        if reference.get("policy") != candidate.get("policy"):
            raise ValueError("A retrieval comparison requires the same optimizer policy.")
    elif reference.get("experience_retrieval") != candidate.get("experience_retrieval"):
        raise ValueError("A policy comparison requires the same retrieval setting.")
    elif reference.get("distilled_experiences_sha256") != candidate.get("distilled_experiences_sha256"):
        raise ValueError("A policy comparison requires the same gated experience catalog.")


def compare(reference, candidate, kind="general", include_test=True):
    if reference["protocol_sha256"] != candidate["protocol_sha256"]:
        raise ValueError("Evaluation protocols differ. Use identical data, partitions, seeds, backend and budgets.")
    check_pair_identity(reference, candidate, kind)
    reference_cases = {row["case_id"]: row for row in reference["cases"]}
    candidate_cases = {row["case_id"]: row for row in candidate["cases"]}
    if reference_cases.keys() != candidate_cases.keys():
        raise ValueError("Evaluation cases differ.")
    fields = [key for key in COMPARISON_FIELDS if include_test or key != "test"]
    pairs, excluded = [], []
    for case_id, baseline in reference_cases.items():
        other = candidate_cases[case_id]
        if baseline["seed"] != other["seed"] or baseline["partition_sha256"] != other["partition_sha256"]:
            raise ValueError(f"Evaluation seed or partition differs for {case_id}.")
        if baseline["status"] != "done" or other["status"] != "done":
            excluded.append({"case_id": case_id, "reference_status": baseline["status"],
                             "candidate_status": other["status"]})
            continue
        pair = {"case_id": case_id, "partition_sha256": baseline["partition_sha256"],
                **{key: other[key] - baseline[key] for key in fields}}
        if include_test and baseline.get("test_metrics") and other.get("test_metrics"):
            shared = sorted(set(baseline["test_metrics"]) & set(other["test_metrics"]))
            pair["test_metrics_delta"] = {
                name: other["test_metrics"][name] - baseline["test_metrics"][name]
                for name in shared
                if isinstance(baseline["test_metrics"][name], (int, float))
                and isinstance(other["test_metrics"][name], (int, float))
            }
        if all("experience_steps" in row for row in (baseline, other)):
            pair["experience"] = {
                side: {
                    "retrieval_hits": row["retrieval_hits"], "tool_calls": row["tool_calls"],
                    "injection_turns": sum(bool(step["injected"]) for step in row["experience_steps"]),
                    "injection_steps": {step["step_id"]: step["injected"] for step in row["experience_steps"]
                                        if step["injected"]},
                    "injected_ids": sorted({item for step in row["experience_steps"] for item in step["injected"]}),
                    "cited_ids": sorted({link["experience_id"] for step in row["experience_steps"]
                                         for link in step.get("links", []) if link["agent_cited"]}),
                }
                for side, row in (("reference", baseline), ("candidate", other))
            }
        if all("decisions" in row and len(row["decisions"]) == row["decision_count"]
               for row in (baseline, other)):
            before = {(step["stage"], step["turn"]): step for step in baseline["decisions"]}
            after = {(step["stage"], step["turn"]): step for step in other["decisions"]}
            pair["changed_decisions"] = [
                {"stage": stage, "turn": turn, "reference": before.get((stage, turn)),
                 "candidate": after.get((stage, turn))}
                for stage, turn in sorted(before.keys() | after.keys())
                if before.get((stage, turn)) != after.get((stage, turn))
            ]
        pairs.append(pair)
    def hide_test(agg):
        if include_test:
            return dict(agg)
        return {key: value for key, value in agg.items()
                if not key.startswith(("mean_test", "std_test", "test_metrics"))}

    shared_test_metrics = sorted({
        name for pair in pairs for name in (pair.get("test_metrics_delta") or {})
    }) if include_test else []
    test_metrics_delta = {
        name: metric_stats([pair["test_metrics_delta"][name] for pair in pairs if name in (pair.get("test_metrics_delta") or {})])
        for name in shared_test_metrics
    }
    return {
        "suite_id": reference["suite_id"], "protocol_sha256": reference["protocol_sha256"],
        "metric": reference["metric"], "higher_is_better": reference.get("higher_is_better", True), "kind": kind,
        "suite_purpose": reference.get("suite_purpose"),
        "reference": {key: reference.get(key) for key in
                      ("evaluation_id", "version", "llm_model", "harness_source", "experience_retrieval", "backend")},
        "candidate": {key: candidate.get(key) for key in
                      ("evaluation_id", "version", "llm_model", "harness_source", "experience_retrieval", "backend")},
        "reference_aggregate": hide_test(reference["aggregate"]),
        "candidate_aggregate": hide_test(candidate["aggregate"]),
        "paired_count": len(pairs), "pairs": pairs, "excluded": excluded,
        "mean_delta": {key: mean(pair[key] for pair in pairs) for key in fields} if pairs else {},
        "std_delta": {key: (stdev([pair[key] for pair in pairs]) if len(pairs) >= 2 else 0.0) for key in fields} if pairs else {},
        **({"test_metrics_delta": test_metrics_delta} if include_test else {}),
    }


def save_comparison(reference_path, candidate, folder: Path, kind="general"):
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    outer = (candidate.get("suite_purpose") in ("diagnosis", "policy_selection")
             and not any("test" in row for row in candidate["cases"]))
    result = compare(reference, candidate, kind, include_test=not outer)
    write_json(folder / "comparison.json", result)
    if outer:
        return result
    reference_id = result["reference"]["evaluation_id"]
    candidate_id = result["candidate"]["evaluation_id"]
    lines = [f"# Paired evaluation · {result['suite_id']}", "",
             f"Reference `{reference_id}` · Candidate `{candidate_id}`", "",
             f"Matched cases **{result['paired_count']} / {len(reference['cases'])}**", "",
             f"| Case | Δ validation {result['metric']} | Δ test {result['metric']} | Δ train calls | Changed decisions | Δ tokens | Δ seconds |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in result["pairs"]:
        tokens = row["input_tokens"] + row["output_tokens"]
        lines.append(f"| {row['case_id']} | {row['validation']:+.4f} | {row['test']:+.4f} | "
                     f"{row['train_attempts']:+d} | "
                     f"{len(row['changed_decisions']) if 'changed_decisions' in row else '—'} | "
                     f"{tokens:+d} | {row['seconds']:+.2f} |")
    if result["pairs"]:
        md, sd = result["mean_delta"], result["std_delta"]
        mean_tok = md["input_tokens"] + md["output_tokens"]
        lines.append(
            f"| **Mean ± Std** | {md['validation']:+.4f} ± {sd['validation']:.4f} | "
            f"{md['test']:+.4f} ± {sd['test']:.4f} | {md['train_attempts']:+.2f} | — | "
            f"{mean_tok:+.1f} | {md['seconds']:+.2f} ± {sd['seconds']:.2f} |"
        )
    if result.get("test_metrics_delta"):
        lines.extend(["", "## Multi-metric test summary (Δ candidate − reference)", "",
                      "| Metric | Mean Δ | Std Δ | Cases |",
                      "|---|---:|---:|---:|"])
        for name, stats in result["test_metrics_delta"].items():
            lines.append(f"| {name} | {stats['mean']:+.4f} | {stats['std']:.4f} | {stats['n']} |")
    if any("experience" in row for row in result["pairs"]):
        lines.extend(["", "## Experience activity", "",
                      "| Case | Arm | Retrieval hits | Injection turns | Distinct citations | Tool calls |",
                      "|---|---|---:|---:|---:|---:|"])
        for row in result["pairs"]:
            for side, summary in row.get("experience", {}).items():
                lines.append(f"| {row['case_id']} | {side} | {summary['retrieval_hits']} | "
                             f"{summary['injection_turns']} | {len(summary['cited_ids'])} | {summary['tool_calls']} |")
    changes = [(row["case_id"], item) for row in result["pairs"] for item in row.get("changed_decisions", [])]
    if changes:
        lines.extend(["", "## Decision changes", ""])
        for case, item in changes:
            before = json.dumps(item["reference"], ensure_ascii=False, sort_keys=True)
            after = json.dumps(item["candidate"], ensure_ascii=False, sort_keys=True)
            lines.append(f"- {case} · {item['stage']}:{item['turn']} · {before} → {after}")
    for row in result["excluded"]:
        lines.append(f"\nExcluded {row['case_id']} ({row['reference_status']} / {row['candidate_status']}).")
    if kind == "retrieval":
        enabled_side = "candidate" if result["candidate"]["experience_retrieval"] else "reference"
        lines.extend(["", f"Retrieval was enabled in the **{enabled_side}** arm. The table reports candidate minus reference.",
                      "Decision changes, training cost, and measured score changes are separate observations."])
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
