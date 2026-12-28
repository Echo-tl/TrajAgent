"""Join optimizer decisions to measured outcomes and summarize recurring patterns."""
import json
from collections import defaultdict
from pathlib import Path

from eval_harness.replay import replay_run
from eval_harness.report import read_jsonl
from eval_harness.suite import digest_json
from harness.backend import config_diff, read_model_config
from harness.context import training_state
from harness.memory import read_run, task_key
from harness.schemas import Stage
from . import porto_learning


RULES = {
    "multi_parameter_regression": {
        "module": "po_proposal",
        "observation": "PO changed more than two effective parameters and validation declined.",
        "hypothesis": "Changing several effective parameters together makes it harder to attribute results.",
        "suggestion": "Consider proposing an isolated change to the parent configuration and observe its effect.",
    },
    "repeated_non_improving_action": {
        "module": "proposal_and_memory",
        "observation": "An action with a non-improving result was repeated against the same parent.",
        "hypothesis": "The proposal or memory mechanism may be overlooking a tried configuration.",
        "suggestion": "Check the parent and previous effective configurations before proposing the next action.",
    },
    "invalid_tool_arguments": {
        "module": "tool_interface",
        "observation": "A tool rejected a proposed action as invalid.",
        "hypothesis": "The tool schema or response interpretation may be contributing to invalid calls.",
        "suggestion": "Inspect the tool schema and the recorded rejection before selecting the next action.",
    },
    "da_operator_regression": {
        "module": "da_selection",
        "observation": "DA operator `{operator}` lowered validation below its parent more often than it improved it.",
        "hypothesis": "This operator may distort the training trajectories for this dataset and model.",
        "suggestion": "Consider removing `{operator}` from allowed_da_operators or narrowing its parameters in da_guidance.",
    },
    "training_failure": {
        "module": "training_execution",
        "observation": "A training invocation ended without a successful experiment record.",
        "hypothesis": "The execution environment or configuration may be preventing evaluation.",
        "suggestion": "Use the linked training log to distinguish environment failure from parameter failure.",
    },
}


for name, (observation, hypothesis, suggestion) in porto_learning.RULES.items():
    RULES[name] = dict(module="po_proposal", observation=observation,
                       hypothesis=hypothesis, suggestion=suggestion)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract_run(root, case_id, version=None, provider_model=None, protocol=None, suite_purpose=None):
    root = root.resolve()
    saved, task, records = read_run(root)
    actual = saved["config"].get("evaluation_purpose")
    if actual and suite_purpose and actual != suite_purpose:
        raise ValueError("Run purpose does not match report.")
    suite_purpose = suite_purpose or actual
    if suite_purpose == "post_release":
        raise ValueError("Monitoring runs are reserved for rollback.")
    if suite_purpose == "final_test":
        raise ValueError("Final-test runs are reserved for reporting after strategy selection.")
    inner = {r.exp_id: r.validation.get(task.metric_name) for r in records}
    outer = None
    if ((task.model == "MulT-TTE" and saved["config"].get("fixed_partition"))
            or saved["config"].get("sequence_outer_validation")):
        if actual != "diagnosis":
            raise ValueError("Only outer diagnosis runs supply evidence.")
        outer = read_json(root / "outer_metrics.json")
        records = [r.model_copy(update={"validation": outer[r.exp_id]}) if r.status == "success" else r
                   for r in records]
    ledger = {record.exp_id: record for record in records}
    baseline = next((record for record in records if record.stage == Stage.BASELINE), None)
    rows = []
    by_action = {}
    fixed = saved["config"].get("fixed_partition") or {}
    partition = fixed.get("sha256")
    if provider_model is None:
        seen_models = {event.get("model") for event in read_jsonl(root / "trace.jsonl")
                       if event["event"] == "decision_policy" and event.get("model")}
        if len(seen_models) == 1:
            provider_model = next(iter(seen_models))
    contexts = {e["step_id"]: e for e in read_jsonl(root / "trace.jsonl")
                if e["event"] == "policy_context" and e.get("resolved") and e.get("step_id")}
    for step in replay_run(root, case_id, None):
        recorded_before = step["recorded_state_before"] or {}
        before = {**step["state_before"], **recorded_before}
        trial = ledger[step["experiment"]["exp_id"]] if step["experiment"] else None
        decision = step["decision"]
        stage = decision["stage"]
        parent_id = (trial.parent_exp_id if trial else None) or before["parent_exp_id"]
        if parent_id is None and stage == Stage.OPTIMIZE_DA.value and baseline is not None:
            parent_id = baseline.exp_id
        parent = ledger.get(parent_id)
        parent_config, chosen = read_model_config(root, parent), read_model_config(root, trial)
        changes = config_diff(parent_config, chosen)
        score = trial.validation.get(task.metric_name) if trial else None
        parent_score = parent.validation.get(task.metric_name) if parent else None
        delta = (1 if task.higher_is_better else -1) * (score - parent_score) if (
            score is not None and parent_score is not None) else None
        status = (step["tool_result"] or {}).get("error_type")
        outcome = "unmeasured"
        if trial and trial.status == "success" and delta is not None:
            outcome = "improved" if delta > 0 else "regressed" if delta < 0 else "tied"
        elif trial and trial.status != "success":
            outcome = trial.status
        elif status == "validation_error":
            outcome = "invalid_params"
        elif status in ("po_no_change", "po_rule_violation", "po_change_limit", "policy_configuration_missing", "po_duplicate",
                        "da_operator_disallowed", "da_duplicate"):
            outcome = status
        elif step["training_started"] and status:
            outcome = "timeout" if status == "timeout" else "train_failed"
        elif decision["tool"] == "finish_stage" and (step["tool_result"] or {}).get("ok"):
            outcome = "finished"
        elif not decision["tool"]:
            outcome = "no_tool_call"

        action = None
        if chosen is not None and trial:
            action = json.dumps([stage, parent_id, chosen, trial.augmentation], sort_keys=True)
        earlier = by_action.get(action) if action else None
        repeated = earlier if earlier and earlier["outcome"] in ("regressed", "tied") else None
        learning = False
        if task.model == "MulT-TTE" and actual == "diagnosis" and trial and trial.status == "success":
            path = root / "artifacts/experiments" / trial.exp_id / "split_info.json"
            if path.is_file():
                info = read_json(path)
                history = info["history"]
                learning = (len(history) >= 2 and not info["early_stopped"]
                            and info["best_epoch"] == len(history)
                            and history[-1]["MAE"] <= .99 * history[-2]["MAE"])
        feedback_pair = {}
        if outer is not None and trial and parent and delta is not None:
            value, base = inner.get(trial.exp_id), inner.get(parent_id)
            if value is not None and base is not None:
                inner_gain = (1 if task.higher_is_better else -1) * (value - base)
                inner_outcome = "improved" if inner_gain > 0 else "regressed" if inner_gain < 0 else "tied"
                feedback_pair = dict(
                    inner_feedback=dict(validation=value, parent_validation=base,
                                        gain=inner_gain, outcome=inner_outcome),
                    outer_feedback=dict(validation=score, parent_validation=parent_score,
                                        gain=delta, outcome=outcome),
                    feedback_consistent=inner_outcome == outcome)
        recorded = step["recorded_retrieval"] or {}
        feedback = step["recorded_feedback"] or {}
        context = contexts.get(step["step_id"], {})
        resolved = context.get("resolved", {})
        facts = context.get("rule_state", {}).get("facts", {})
        rows.append({
            "decision_facts": facts,
            "rule_trace": context.get("rule_trace", []),
            "fallback_index": resolved.get("fallback_index"),
            "retrieval_enabled": context.get("retrieval_enabled"),
            "parent_kind": ("best_config" if parent_id == context.get("best_parent_id") else
                            "fixed_baseline" if parent_id == context.get("fixed_parent_id") else "other"),
            **{k: resolved[k] for k in ("rule_id", "skipped_rules") if k in resolved},
            "run_id": saved["run_id"], "case_id": case_id, "run_dir": str(root), "version": version,
            **{key: saved.get(key) for key in ("policy_version", "patch_id", "evaluation_id")},
            "training_profile": saved.get("data", {}).get("preprocess", {}).get("training_profile"),
            "baseline_validation": baseline.validation.get(task.metric_name) if baseline else None,
            "da_enabled": task.mode in ("joint", "da") and (saved["config"].get("policy") or {}).get("da_enabled", True),
            "suite_purpose": suite_purpose, "epochs": saved["config"].get("epochs"),
            "llm_model": provider_model, "protocol_sha256": protocol, "seed": saved["config"].get("seed"),
            "partition_sha256": partition, "scope": dict(zip(
                ("task", "dataset", "city", "model", "metric", "higher_is_better"), task_key(task))),
            "stage": stage, "turn": decision["turn"], "step_id": step["step_id"],
            "snapshot_id": before["snapshot_id"],
            "state_source": ("trace" if recorded_before.keys() >= step["state_before"].keys()
                             else "trace_and_replay" if recorded_before else "replayed"),
            "state_before": before, "tool": decision["tool"], "tool_source": decision.get("source"),
            "arguments": decision["arguments"], "arguments_origin": decision["arguments_origin"],
            "injected_experience_ids": [item["experience_id"] for item in recorded.get("injected", [])
                                        if "experience_id" in item] if "injected" in recorded else None,
            "reason": decision.get("reason"),
            "agent_report": decision.get("agent_report"), "experience_feedback": feedback.get("links"),
            "applicable_ids": recorded.get("applicable_ids"),
            "online_experience_id": feedback.get("learned_experience_id"),
            "tool_result": step["tool_result"], "training_started": step["training_started"],
            "exp_id": trial.exp_id if trial else None, "parent_exp_id": parent_id,
            "parent_config": parent_config, "trial_config": chosen,
            "parent_training": training_state(root, parent, task.metric_name, task.higher_is_better),
            "trial_training": training_state(root, trial, task.metric_name, task.higher_is_better),
            "parent_config_sha256": digest_json(parent_config) if parent_config is not None else None,
            "config_sha256": digest_json(chosen) if chosen is not None else None,
            "augmentation": trial.augmentation if trial else None,
            "parent_augmentation": parent.augmentation if parent else None,
            "still_learning": learning,
            **feedback_pair,
            "validation": score, "parent_validation": parent_score, "gain": delta, "outcome": outcome,
            "effective_changes": changes, "repeats_step_id": repeated["step_id"] if repeated else None,
            "experiment_log": trial.artifacts.get("log") if trial else None,
        })
        if action:
            by_action[action] = rows[-1]
    return rows


def evidence(row):
    keys = ("run_id", "case_id", "partition_sha256", "seed", "step_id", "snapshot_id",
            "exp_id", "parent_exp_id", "tool", "outcome", "validation", "parent_validation", "gain",
            "effective_changes", "repeats_step_id", "experiment_log")
    return {key: row[key] for key in keys}


def compare_within_runs(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["parent_exp_id"] and row["outcome"] in ("improved", "regressed", "tied"):
            groups[(row["run_id"], row["stage"], row["parent_exp_id"])].append(row)
    contrasts = []
    for (run, stage, parent), group in groups.items():
        by_outcome = {outcome: [evidence(row) for row in group if row["outcome"] == outcome]
                      for outcome in ("improved", "regressed", "tied")}
        contrasts.append({
            "run_id": run, "case_id": group[0]["case_id"], "stage": stage, "parent_exp_id": parent,
            "parent_validation": group[0]["parent_validation"],
            "comparison": "improved_vs_regressed" if by_outcome["improved"] and by_outcome["regressed"]
            else "parent_reference", **by_outcome,
        })
    return contrasts


def identify_patterns(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(tuple(row["scope"].items()), row["stage"], row["protocol_sha256"],
                row["llm_model"], row["version"])].append(row)
    patterns = []
    for (scope, stage, protocol, model, version), group in groups.items():
        broad = [row for row in group if stage == Stage.OPTIMIZE_PO.value
                 and row["effective_changes"] is not None and len(row["effective_changes"]) > 2]
        categories = {
            "multi_parameter_regression": ([row for row in broad if row["outcome"] == "regressed"],
                                            [row for row in broad if row["outcome"] in ("improved", "tied")]),
            "repeated_non_improving_action": ([row for row in group if row["repeats_step_id"]], []),
            "invalid_tool_arguments": ([row for row in group if row["outcome"] == "invalid_params"], []),
            "training_failure": ([row for row in group if row["training_started"]
                                  and row["outcome"] in ("train_failed", "timeout")], []),
        }
        findings = [(rule, None, hits, counterexamples) for rule, (hits, counterexamples) in categories.items()]
        if stage == Stage.OPTIMIZE_DA.value:
            by_operator = defaultdict(list)
            for row in group:
                if row["outcome"] in ("improved", "regressed", "tied") and row["augmentation"]:
                    by_operator[row["augmentation"].get("operator")].append(row)
            for operator, trials in sorted(by_operator.items(), key=lambda item: str(item[0])):
                regressed = [row for row in trials if row["outcome"] == "regressed"]
                others = [row for row in trials if row["outcome"] != "regressed"]
                if operator and len(regressed) > sum(row["outcome"] == "improved" for row in trials):
                    findings.append(("da_operator_regression", operator, regressed, others))
        if dict(scope).get("model") == "MulT-TTE" and stage == Stage.OPTIMIZE_PO.value:
            findings.extend(porto_learning.findings(group))
        for rule, subject, hits, counterexamples in findings:
            if not hits:
                continue
            partitions = sorted({row["partition_sha256"] for row in hits if row["partition_sha256"]})
            seeds = sorted({row["seed"] for row in hits if row.get("single_outer") and row.get("seed") is not None and row["partition_sha256"]})
            text = {key: value.replace("{operator}", subject) if subject else value
                    for key, value in RULES[rule].items()}
            patterns.append({
                "rule": rule, "subject": subject, "scope": dict(scope), "stage": stage, "protocol_sha256": protocol,
                "llm_model": model, "version": version, **text,
                "status": "recurring" if max(len(partitions), len(seeds)) >= 2 and protocol and model and version else "observed",
                "supporting_seeds": seeds, "supporting_partitions": partitions, "observation_count": len(hits),
                "reference_count": (len(broad) if rule == "multi_parameter_regression"
                                    else len(hits) + len(counterexamples) if subject else len(group)),
                "evidence": [evidence(row) for row in hits],
                "counterexamples": [evidence(row) for row in counterexamples],
            })
    return patterns


def report_runs(reports, runs):
    seen = set()
    rows = []
    for report in reports:
        manifest = read_json(report)
        if manifest.get("suite_purpose") == "final_test":
            raise ValueError("Final-test reports are reserved for reporting after strategy selection.")
        for case in manifest["cases"]:
            root = report.parent / "cases" / case["case_id"] / case["run_id"]
            if case["run_id"] in seen:
                continue
            seen.add(case["run_id"])
            extracted = extract_run(root, case["case_id"], manifest.get("version"),
                                    manifest.get("llm_model"), manifest.get("protocol_sha256"),
                                    manifest.get("suite_purpose"))
            for row in extracted:
                row["single_outer"] = bool(manifest.get("single_outer"))
            rows.extend(extracted)
    for root in runs:
        run_id = read_json(root / "state.json")["run_id"]
        if run_id not in seen:
            seen.add(run_id)
            rows.extend(extract_run(root, root.name))
    return rows
