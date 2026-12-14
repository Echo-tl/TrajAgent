"""One bounded strategy study, with no final-test execution."""
import argparse
import json
from statistics import mean
from pathlib import Path
from uuid import uuid4

from eval_harness.runner import DEFAULT_SUITE, evaluate_suite
from eval_harness.suite import Suite, digest_json, harness_source
from harness.llm_provider import OpenAICompatibleProvider, append_llm_call
from harness.policy_registry import active_policy, read_json
from harness.profile import load_catalog
from harness.selection import RunnableSelection, select_from_query
from harness.state import write_json
from .__main__ import agent_report
from .diagnosis import identify_patterns, report_runs
from .evolution import cycle, parse_args, save_suite_paths
from .strategy import AcceptanceCriteria, check_suite_roles
from .writeback import read_gated


def prepare_suites(args, task):
    if getattr(args, "medium", False) and task.model != "MulT-TTE":
        raise ValueError("--medium requires MulT-TTE Porto PO.")
    entry = load_catalog()["models"][task.model]
    route = entry["harness"]
    if (task.task, task.metric_name, task.higher_is_better) != (
            entry["task"], entry["metric"]["name"], entry["metric"]["higher_is_better"]):
        raise ValueError("Task and metric must match the trajectory skill catalog.")
    if (not route or task.dataset not in route["datasets"] or task.mode not in ("po", "joint")
            or task.mode not in route["modes"]):
        raise ValueError("Evolution requires a runnable PO or joint Harness route.")
    if route["backend"] in ("generation", "recovery"):
        from eval_harness.sequence import suites as sequence_suites
        prepared = sequence_suites(args, task)
        check_suite_roles(*prepared)
        return prepared
    if route["backend"] == "travel_time":
        from eval_harness.porto import suites as porto_suites
        prepared = porto_suites(args, task)
        check_suite_roles(*prepared)
        return prepared
    suites = []
    for role in ("diagnosis", "selection", "final"):
        raw = read_json(DEFAULT_SUITE.with_name(f"foursquare_nyc_joint76_{role}.json"))
        if (task.dataset, task.city) != (raw["dataset"], raw["city"]) or route["backend"] != "libcity_trajectory":
            raise ValueError("No frozen user partitions for this dataset and city.")
        raw.update(task.model_dump(exclude={"request"}))
        raw.update(llm_model=args.llm_model, llm_tool_mode=args.llm_tool_mode, llm_extra_body=args.llm_extra_body)
        if args.pilot:
            raw["suite_id"] += "-pilot"
            raw["budget"].update(epochs=1, stage_turns=1)
            raw["cases"] = [c for c in raw["cases"] if c["seed"] == 10]
        suites.append(Suite.model_validate(raw))
    diagnosis, selection, final = suites
    # Keep the diagnosis evidence format for both uses of the shared evolve set.
    cases = [case for suite in (diagnosis, selection) for case in suite.cases if case.seed in (10, 11)]
    evolve = Suite.model_validate({
        **selection.model_dump(), "purpose": "diagnosis", "cases": cases,
        "suite_id": "foursquare-nyc-joint76-evolve-v1" + ("-pilot" if args.pilot else ""),
    })
    check_suite_roles(evolve, evolve, final)
    return evolve, evolve, final


def diagnose(report, directory, suite, output):
    if (report["suite_purpose"] != "diagnosis" or report["llm_model"] != suite.llm_model
            or report["suite_config_sha256"] != digest_json(suite.model_dump(mode="json"))
            or {c["case_id"] for c in report["cases"]} != {c.case_id for c in suite.cases}
            or not all(c["status"] == "done" for c in report["cases"])):
        raise ValueError(f"Incomplete or mismatched diagnosis. See {directory}/report.json")
    rows = report_runs([directory / "report.json"], [])
    partitions = {c.case_id: c.partition.sha256 for c in suite.cases}
    if not rows or any(r["suite_purpose"] != "diagnosis" or r["partition_sha256"] != partitions[r["case_id"]]
                       or r["evaluation_id"] != report["evaluation_id"] for r in rows):
        raise ValueError("Diagnosis evidence does not match its suite.")
    hints = agent_report(identify_patterns(rows))
    path = output / "optimizer_diagnosis.json"
    write_json(path, hints.model_dump(mode="json"))
    with (output / "trajectories.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


CANDIDATES_PER_ROUND = 5


def gate_profile(task):
    """Use task units for travel time and relative thresholds for other error metrics."""
    if task.task == "Travel_Time_Estimation" and task.metric_name == "MAE":
        return "criteria_porto_fixed.json", "absolute"
    return "criteria_joint76.json", "absolute" if task.higher_is_better else "initial_baseline"


def scaled_criteria(template, cases):
    scale = mean(abs(case["baseline_validation"]) for case in cases)
    values = dict(template)
    for key in ("min_mean_net_validation_gain", "max_case_validation_regression", "max_baseline_validation_diff"):
        values[key] *= scale
    values["max_baseline_validation_diff"] = min(1.0, values["max_baseline_validation_diff"])
    return AcceptanceCriteria.model_validate(values).model_dump(mode="json")


def run_workflow(args):
    if not args.llm_model or not args.data_root or not isinstance(args.llm_extra_body, dict):
        raise ValueError("Supply --llm-model, --data-root and a valid LLM configuration.")
    provider = OpenAICompatibleProvider(args.llm_model, args.llm_tool_mode, args.llm_base_url, args.llm_extra_body)
    selection_calls = []
    result = select_from_query(args.query, provider, load_catalog(), log=selection_calls)
    print(result.model_dump_json(), flush=True)
    if not isinstance(result, RunnableSelection):
        return 1
    suites = prepare_suites(args, result.selection)
    porto = result.selection.model == "MulT-TTE"
    filename, units = gate_profile(result.selection)
    criteria = DEFAULT_SUITE.with_name(filename)
    identity = {"candidates_per_round": CANDIDATES_PER_ROUND, "suites": [s.model_dump(mode="json") for s in suites[1:]],
                "source": harness_source(), "criteria": read_json(criteria), "criteria_units": units,
                "device": args.gpu_id, "endpoint_hash": digest_json(provider.base_url)}
    if porto:
        from eval_harness.porto import protocol
        identity["porto_protocol"] = protocol()
    base = args.output_dir.resolve() / digest_json(identity)
    registry = base / "real"
    output = base / "workflows" / uuid4().hex
    output.mkdir(parents=True)
    print(f"Workflow: {output}", flush=True)
    write_json(output / "selection.json", result.model_dump(mode="json"))
    for record in selection_calls:
        append_llm_call(output / "llm_calls.jsonl", record)
    write_json(output / "protocol.json", identity)
    suite_paths = save_suite_paths(output, suites)
    paths = []
    for role, path in suite_paths.items():
        paths.extend([f"--{role}-suite", str(path)])
    if porto:
        from eval_harness.porto import partitions, source_dir
        write_json(output / "trajectory_ids.json", partitions(source_dir(args.data_root)))
    memory = registry / "gated.json"
    prior = memory if memory.is_file() else None
    parent = active_policy(registry)
    write_json(output / "initial_policy.json", parent.model_dump(mode="json"))
    write_json(output / "initial_memory.json", read_json(prior) if prior else None)
    if prior:
        prior = output / "initial_memory.json"
    options = argparse.Namespace(
        suite=suite_paths["diagnosis"], backend="real", data_root=args.data_root,
        gpu_id=args.gpu_id, version=parent.policy_version, mock_fault=None, llm_model=args.llm_model,
        llm_base_url=args.llm_base_url, experience_retrieval=True, distilled_experiences=prior,
        compare_to=None, output_dir=output / "diagnosis", save_weights=args.save_weights)
    report, directory = evaluate_suite(options, parent)
    diagnosis = diagnose(report, directory, suites[0], output)
    if units == "initial_baseline":
        criteria = output / "criteria.json"
        resolved = scaled_criteria(identity["criteria"], report["cases"])
        write_json(criteria, resolved)
        write_json(output / "protocol.json", {**identity, "resolved_criteria": resolved})
    config = parse_args([*paths, "--diagnosis-report", str(diagnosis), "--backend", "real",
                         "--output-dir", str(base), "--rounds", str(args.rounds), "--criteria", str(criteria),
                         "--experience-retrieval", "--auto-writeback", "--candidates-per-round", str(CANDIDATES_PER_ROUND)])
    if units == "initial_baseline":
        config.writeback_min_gain = resolved["min_mean_net_validation_gain"]
    if porto:
        config.writeback_min_gain = 1.0
        if getattr(args, "medium", False):
            config.max_consecutive_rejections = args.rounds
    config.data_root, config.gpu_id = args.data_root, args.gpu_id
    config.llm_base_url, config.save_weights = args.llm_base_url, args.save_weights
    config.distilled_experiences = prior
    study, summary = cycle(config)
    rounds = summary["rounds"]
    def complete_pair(record):
        for arm in ("reference_report", "candidate_report"):
            report = read_json(Path(record["decision_path"]).parent / record[arm])
            if not all(case["status"] == "done" for case in report["cases"]):
                return False
        return "comparison_error" not in record

    # Early stops after completed rounds (consecutive rejections, budget, no candidate) are normal outcomes.
    success = bool(rounds) and summary["stop_reason"] not in ("evaluation_failed", "interrupted") and all(
        complete_pair(r) and r["diagnosis_refresh"]["status"] == "refreshed"
        and r["experience_writeback"]["status"] == "written" for r in rounds)
    if success:
        last = Path(rounds[-1]["experience_writeback"]["path"])
        read_gated(last)
        write_json(memory, read_json(last))
    if success:
        write_json(output / "frozen_policy.json", active_policy(registry).model_dump(mode="json"))
        write_json(output / "frozen_memory.json", read_json(memory))
        files = ("initial_policy", "initial_memory", "frozen_policy", "frozen_memory", "protocol", "final_suite")
        freeze = {name: digest_json(read_json(output / (name + ".json"))) for name in files}
    weights = {}
    if rounds:
        last = rounds[-1]
        arm = "candidate" if last["acceptance_status"] == "accepted" else "reference"
        folder = (Path(last["decision_path"]).parent / last[arm + "_report"]).parent
        for path in folder.glob("cases/*/*/summary.json"):
            info = read_json(path)
            if "best_weights" in info:
                weights[path.parent.parent.name] = str(path.parent / info["best_weights"])
    write_json(output / "workflow.json", {
        **({"freeze": freeze} if success else {}),
        "study": str(study / "study.json"), "initial_policy": parent.policy_version,
        "active_policy": summary["active_policy_version"], "rounds": len(rounds),
        "candidates_per_round": CANDIDATES_PER_ROUND, "candidate_audits": [str(study / p) for p in summary["candidate_audits"]],
        "stop_reason": summary["stop_reason"], "completed": success,
        "best_weights_by_case": weights, "final_test_run": False,
    })
    print(f"Workflow result: {output / 'workflow.json'}", flush=True)
    return 0 if success else 1
