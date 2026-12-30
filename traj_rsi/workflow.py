"""Shared experiment preparation and the V30 memory workflow entry point."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

from eval_harness.runner import DEFAULT_SUITE, evaluate_suite
from eval_harness.suite import Suite, digest_json, harness_source
from harness.llm_provider import OpenAICompatibleProvider, append_llm_call
from harness.policy_registry import active_policy, read_json
from harness.profile import load_catalog
from harness.selection import RunnableSelection, catalog_selection, select_from_query
from harness.state import write_json
from .__main__ import agent_report
from .diagnosis import identify_patterns, report_runs
from .initial_exploration import first_edit, propose_start
from .crr import MAX_ROUNDS, MHSA_MIN_GAIN, settings as competition_settings
from harness.shared_baseline import BaselinePool
from .evolution import DEFAULT_CANDIDATES_PER_ROUND, cycle, parse_args, save_suite_paths
from .strategy import Gate, check_suite_roles
from .task_memory import TaskMemory
from .policy_guard import quarantine
from .writeback import read_gated


from harness.budgets import budget_for


def comparison_budget(args, suite):
    updates = getattr(args, "fixed_optimizer_updates", None)
    if updates is not None:
        if suite.model != "MHSA" or type(updates) is not int or updates < 1:
            raise ValueError("--fixed-optimizer-updates requires MHSA and a positive integer.")
        suite = suite.model_copy(update={"budget": suite.budget.model_copy(update={"fixed_optimizer_updates": updates})})
    cap = getattr(args, "comparison_max_epochs", None)
    patience = getattr(args, "comparison_patience", None)
    if suite.model not in ("TrajBERT", "TrajGPT", "MulT-TTE", "GETNext", "S2TUL", "TrajCL", "MHSA", "STHR", "MM-STGED", "MobilityGPT", "VOLUNTEER", "CACSR", "MMTEC"):
        if cap is not None or patience is not None:
            raise ValueError("Adaptive comparison training is supported for TrajBERT, TrajGPT, MulT-TTE, GETNext, S2TUL, TrajCL, MHSA, STHR, MM-STGED, MobilityGPT, VOLUNTEER, CACSR and MMTEC.")
        return suite
    if cap is None and patience is None:
        return suite
    plan = budget_for(suite.model, suite.dataset)
    default_cap = suite.budget.epochs
    default_patience = suite.budget.early_stopping_patience or plan.patience
    budget = type(suite.budget).model_validate({
        **suite.budget.model_dump(), "epochs": default_cap if cap is None else cap,
        "early_stopping_patience": default_patience if patience is None else patience,
    })
    return suite.model_copy(update={"budget": budget})


def split_suites(args, evolve, final):
    from eval_harness.sequence import nested_validation, outer_groups
    legacy = getattr(args, "shared_evolve", False)
    if not args.pilot and evolve.mode == "po":
        turns = getattr(args, "search_turns", None) or (evolve.budget.stage_turns if legacy else 4)
        screen = getattr(args, "screen_turns", None)
        if screen is None and not legacy:
            screen = min(4, turns)
        if screen is not None and not 1 <= screen <= turns:
            raise ValueError("--screen-turns must be between 1 and --search-turns.")

        def set_turns(suite):
            budget = type(suite.budget).model_validate({**suite.budget.model_dump(), "stage_turns": turns})
            return suite.model_copy(update={"budget": budget, "screen_turns": screen})

        evolve, final = set_turns(evolve), set_turns(final)
    nested = nested_validation(evolve) or evolve.model == "MulT-TTE"
    if legacy or (nested and not getattr(args, "separate_evolve", False)):
        return evolve, evolve, final

    def build(role):
        if not nested:
            hashes = list(dict.fromkeys(c.partition.sha256 for c in evolve.cases))
            chosen = hashes[:2] if role == "diagnosis" else hashes[2:]
            return evolve.model_copy(update={"cases": [c for c in evolve.cases if c.partition.sha256 in chosen],
                                             "purpose": role, "suite_id": "split-" + evolve.suite_id.replace("diagnosis", role)})
        cases = []
        for case in evolve.cases:
            ids, = outer_groups([list(case.partition.user_ids)], role)
            partition = type(case.partition)(user_ids=ids, sha256=digest_json(ids))
            cases.append(case.model_copy(update={"partition": partition}))
        name = evolve.suite_id.replace("-evolve", "-split-" + role) if evolve.model == "MulT-TTE" else (
            "split-" + evolve.suite_id.replace("diagnosis", role))
        return evolve.model_copy(update={"cases": cases, "purpose": role, "suite_id": name})

    return build("diagnosis"), build("policy_selection"), final


def prepare_suites(args, task):
    entry = load_catalog()["models"][task.model]
    route = entry["harness"]
    if (task.task, task.metric_name, task.higher_is_better) != (
            entry["task"], entry["metric"]["name"], entry["metric"]["higher_is_better"]):
        raise ValueError("Task and metric must match the trajectory skill catalog.")
    if (not route or task.dataset not in route["datasets"] or task.mode not in ("po", "joint")
            or task.mode not in route["modes"]):
        raise ValueError("Evolution requires a runnable PO or joint Harness route.")
    turns = getattr(args, "search_turns", None)
    screen = getattr(args, "screen_turns", None)
    if (turns is not None or screen is not None) and (args.pilot or task.mode != "po"
            or route["backend"] not in ("generation", "recovery", "trajgpt", "getnext", "s2tul", "trajcl", "mhsa", "sthr", "mmstged", "mobilitygpt", "volunteer", "cacsr", "mmtec", "travel_time")):
        raise ValueError("Search budget overrides require a formal sequence or MulT-TTE PO study.")
    if getattr(args, "fixed_optimizer_updates", None) is not None and task.model != "MHSA":
        raise ValueError("--fixed-optimizer-updates is supported only for MHSA.")
    user_count = getattr(args, "sample_users", None)
    if user_count is not None and task.model != "VOLUNTEER":
        raise ValueError("--sample-users during evolution requires VOLUNTEER.")
    if route["backend"] in ("generation", "recovery", "trajgpt", "getnext", "s2tul", "trajcl", "mhsa", "sthr", "mmstged", "mobilitygpt", "volunteer", "cacsr", "mmtec"):
        from eval_harness.sequence import suites as sequence_suites
        evolve, _, final = sequence_suites(args, task)
        evolve = comparison_budget(args, evolve)
        final = final.model_copy(update={"budget": evolve.budget})
        if task.model == "VOLUNTEER":
            count = 1000 if user_count is None else user_count
            search = type(evolve.budget).model_validate({**evolve.budget.model_dump(), "sample_users": count})
            evolve = evolve.model_copy(update={"budget": search})
            final = final.model_copy(update={"budget": search})
        prepared = split_suites(args, evolve, final)
        check_suite_roles(*prepared)
        return prepared
    if route["backend"] == "travel_time":
        from eval_harness.porto import suites as porto_suites
        evolve, _, final = porto_suites(args, task)
        evolve = comparison_budget(args, evolve)
        prepared = split_suites(args, evolve, final)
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
    if not getattr(args, "shared_evolve", False):
        check_suite_roles(diagnosis, selection, final)
        return diagnosis, selection, final
    # Keep the diagnosis evidence format for both uses of the shared evolve set.
    cases = [case for suite in (diagnosis, selection) for case in suite.cases if case.seed in (10, 11)]
    evolve = Suite.model_validate({
        **selection.model_dump(), "purpose": "diagnosis", "cases": cases,
        "suite_id": "foursquare-nyc-joint76-evolve-v1" + ("-pilot" if args.pilot else ""),
    })
    comparison_budget(args, evolve)
    check_suite_roles(evolve, evolve, final)
    return evolve, evolve, final


def comparison_mode(args, suites):
    """Full-search competition is the default for nested PO studies that share one outer partition."""
    from eval_harness.sequence import nested_validation
    supported = (suites[0] == suites[1] and suites[1].mode == "po" and not args.pilot
                 and not getattr(args, "shared_evolve", False)
                 and (suites[1].model == "MulT-TTE" or nested_validation(suites[1])))
    chosen = getattr(args, "comparison", None)
    if chosen == "legacy-crr":
        if getattr(args, "v29", False) or getattr(args, "trajectory_policy", False):
            raise ValueError("legacy-crr is incompatible with trajectory policy versions.")
        chosen = "crr"
    if chosen is None:
        return "crr" if supported and not getattr(args, "fork_audit", False) else "full"
    if chosen == "crr" and (not supported or getattr(args, "fork_audit", False)):
        raise ValueError("--comparison crr needs a nested PO study without --pilot, --shared-evolve, "
                         "--separate-evolve or --fork-audit.")
    return chosen


def diagnose(report, directory, suite, output, branches=()):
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
    for path in branches:
        branch = read_json(path)["initial_branch"]
        for row in report_runs([path], []):
            rows.append(dict(row, initial_branch=branch))
    hints = agent_report(identify_patterns(rows))
    path = output / "optimizer_diagnosis.json"
    write_json(path, hints.model_dump(mode="json"))
    with (output / "trajectories.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


CANDIDATES_PER_ROUND = DEFAULT_CANDIDATES_PER_ROUND
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEMORY_ROOT = PROJECT_ROOT / "runtime" / "long_term_memory"


def run_workflow(args):
    from .memory_workflow import run_workflow as run_memory
    return run_memory(args)


def _legacy_policy_workflow(args):
    """Only for replaying historical regression fixtures."""
    if not args.llm_model or not args.data_root or not isinstance(args.llm_extra_body, dict):
        raise ValueError("Supply --llm-model, --data-root and a valid LLM configuration.")
    provider = OpenAICompatibleProvider(args.llm_model, args.llm_tool_mode, args.llm_base_url, args.llm_extra_body)
    selection_calls = []
    catalog = load_catalog()
    fields = {key: getattr(args, key, None) for key in ("model", "dataset", "task", "city", "mode", "metric")}
    if any(fields.values()):
        if not fields["model"] or not fields["dataset"] or args.query:
            raise ValueError("Use either --query or structured selection with --model and --dataset.")
        result = catalog_selection(catalog, **fields)
    else:
        eligible = set(catalog["models"]) - {"GETNext", "MulT-TTE", "TrajBERT", "MainTUL", "TrajGPT", "TrajGAT"}
        result = select_from_query(args.query, provider, catalog, log=selection_calls, eligible=eligible)
    print(result.model_dump_json(), flush=True)
    if not isinstance(result, RunnableSelection):
        return 1
    suites = prepare_suites(args, result.selection)
    from eval_harness import sequence
    comparison = comparison_mode(args, suites)
    v295 = (comparison == "crr" and getattr(args, "comparison", None) != "legacy-crr"
            and not getattr(args, "controls", None) and not getattr(args, "v29", False)
            and not getattr(args, "trajectory_policy", False))
    v29 = v295 or getattr(args, "v29", False)
    v1 = v29 or getattr(args, "trajectory_policy", False)
    if v1 and (comparison != "crr" or getattr(args, "controls", None)):
        raise ValueError("--trajectory-policy requires nested PO with CRR and no control policies.")
    controls = read_json(args.controls) if getattr(args, "controls", None) else None
    if controls and comparison != "crr":
        raise ValueError("--controls requires the full-search competition.")
    rounds_requested = args.rounds or 2
    if comparison == "crr":
        rounds_requested = min(args.rounds or MAX_ROUNDS, MAX_ROUNDS)
    parallel = getattr(args, "parallel", None)
    if parallel is None:
        parallel = 3 if comparison == "crr" and args.gpu_id is not None else 1
    porto = result.selection.model == "MulT-TTE"
    mhsa_policy = v1 and not v29 and result.selection.model == "MHSA"
    gate = None if v29 else (Gate(min_gain=MHSA_MIN_GAIN, unit="abs") if mhsa_policy else Gate.for_model(result.selection.model))
    identity = {"candidates_per_round": CANDIDATES_PER_ROUND, "suites": [s.model_dump(mode="json") for s in suites[1:]],
                "source": harness_source(), "gate": None if gate is None else gate.model_dump(),
                "device": args.gpu_id, "endpoint_hash": digest_json(provider.base_url)}
    isolated = suites[0] != suites[1]
    targeted = not getattr(args, "shared_evolve", False)
    explore = comparison == "crr" and not controls and len(suites[0].cases) == 3
    if explore:
        identity["initial_branches"] = ["initial", "explore_a", "explore_b"]
    identity["targeted"] = targeted
    if v1:
        identity["trajectory_policy"] = "v29" if v29 else "v1"
        identity.update(memory_execution="frozen" if v29 else "paired", policy_config_evidence=True)
    if v29:
        from .frozen_evidence import DEFAULT_MEMORY_TOKENS
        identity["strategy_version"] = "29.5" if v295 else "29.4"
        identity["memory_token_budget"] = getattr(args, "memory_token_budget", None) or DEFAULT_MEMORY_TOKENS
    if comparison == "crr":
        identity["comparison"] = {"kind": "crr", **competition_settings(
            None if gate is None else (gate.min_gain if gate.unit == "abs" else None), mhsa=mhsa_policy, v29=v29)}
    if isolated:
        identity["diagnosis"] = suites[0].model_dump(mode="json")
    if porto or sequence.nested_validation(suites[0]):
        identity["outer_evaluation"] = dict(partitions=2 if isolated else 1, screen_seeds=[20, 21],
                                             search_seeds=[c.seed for c in suites[0].cases],
                                             baseline_sharing="within_screen_or_pair", po_sharing=True,
                                             fork_audit=getattr(args, "fork_audit", False))
    if porto:
        from eval_harness.porto import protocol
        identity["porto_protocol"] = protocol()
    base = args.output_dir.resolve() / digest_json(identity)
    output = base / "workflows" / uuid4().hex
    registry = output / "real"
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
    nested = sequence.nested_validation(suites[0])
    if nested:
        write_json(output / "validation_partitions.json",
                   sequence.partitions(sequence.source_dir(args.data_root, result.selection), result.selection.model))
    shared = None
    if not getattr(args, "no_long_term_memory", False):
        default_root = DEFAULT_MEMORY_ROOT / "validation-single-outer" if nested or porto else DEFAULT_MEMORY_ROOT
        if isolated:
            default_root = DEFAULT_MEMORY_ROOT / "validation-separated"
        root = getattr(args, "memory_root", None) or default_root
        if v1:
            # Do not inherit free-form policies or mix checkpoints across protocols.
            root = root / ("trajectory-policy-v29" if v29 else "trajectory-policy-v1-config")
            if v295:
                root = root / "29.5"
        legacy = getattr(args, "import_memory", None)
        shared = TaskMemory(root.resolve(), identity, legacy)
        if not isolated and not nested and not shared.source and not getattr(args, "memory_root", None):
            for old in (PROJECT_ROOT / "long_term_memory", args.output_dir.resolve() / "long_term_memory"):
                if old != root and old.is_dir():
                    shared.source = TaskMemory(old, identity).source
                    if shared.source:
                        break
        if not shared.source and (base / "real" / "gated.json").is_file():
            shared = TaskMemory(root.resolve(), identity, base)
    count = shared.restore(registry) if shared else 0
    memory = registry / "gated.json"
    prior = memory if memory.is_file() else None
    parent, blocked = quarantine(registry, active_policy(registry))
    if v29 and parent.meta_policy is None:
        if (registry / "registry.json").exists():
            raise ValueError("V29 checkpoint has no meta-policy.")
        from harness.schemas import MetaPolicy, MetaPolicy295, OptimizerPolicy
        parent = OptimizerPolicy(policy_version="po-v295-initial" if v295 else "po-v29-initial",
                                 meta_policy=MetaPolicy295() if v295 else MetaPolicy())
        write_json(registry / "registry.json", {"current": parent.model_dump(mode="json"), "decisions": []})
    inherited = dict(enabled=bool(shared), source=str(shared.source) if shared and shared.source else None,
                     root=str(shared.root) if shared else None, policy=parent.policy_version, experiences=count,
                     quarantined_guidance=blocked)
    write_json(output / "inheritance.json", inherited)
    print("Memory:", inherited)
    write_json(output / "initial_policy.json", parent.model_dump(mode="json"))
    write_json(output / "initial_memory.json", read_json(prior) if prior else None)
    if prior:
        prior = output / "initial_memory.json"
    options = argparse.Namespace(
        suite=suite_paths["diagnosis"], backend="real", data_root=args.data_root,
        gpu_id=args.gpu_id, version=parent.policy_version, mock_fault=None, llm_model=args.llm_model,
        llm_base_url=args.llm_base_url, trajectory_policy=v1, experience_retrieval=True, distilled_experiences=prior,
        compare_to=None, output_dir=output / "diagnosis", save_weights=args.save_weights,
        baseline_pool=BaselinePool() if comparison == "crr" else None, parallel=parallel)
    report, directory = evaluate_suite(options, parent)
    branches = []
    if explore:
        missing = [c["seed"] for c in report["cases"] if c["status"] != "done"]
        if missing:
            write_json(output / "initial_collection.json", dict(missing_reference_seeds=missing,
                       collected=len(report["cases"]) - len(missing), expected=3 * len(report["cases"])))
            raise ValueError(f"Incomplete initial reference. See {directory}/report.json")
        tried = list(report["cases"])
        plans = {"reference": {c["case_id"]: first_edit(c) for c in tried}}
        for branch in ("explore_a", "explore_b"):
            if not any(first_edit(c) for c in tried):
                print("Skipping optional exploration: no successful first edit.", flush=True)
                break
            plan = propose_start(provider, suites[0], parent, tried, output / "llm_calls.jsonl", branch)
            plans[branch] = plan["overrides"]
            write_json(output / "initial_branches.json", plans)
            edit = plan["overrides"]
            branch_options = argparse.Namespace(**vars(options))
            branch_options.output_dir = output / branch
            branch_options.initial_branch = branch
            branch_options.initial_overrides = edit
            branch_options.initial_reason = plan["reason"]
            def valid_start(case):
                return (case["status"] == "done"
                        and case["baseline_reused"] and first_edit(case) == edit)

            branch_options.validate_exploration = valid_start
            extra, folder = evaluate_suite(branch_options, parent)
            missing = [c["seed"] for c in extra["cases"] if not valid_start(c)]
            if missing:
                write_json(output / f"{branch}_incomplete.json", dict(
                    missing_seeds=missing, report=str(folder / "report.json"),
                    collected=len(tried), skipped_branch=branch))
                print(f"Skipping {branch} after retry. Invalid seeds: {missing}", flush=True)
                continue
            tried.extend(extra["cases"])
            branches.append(folder / "report.json")
        write_json(output / "initial_collection.json", dict(collected=len(tried), expected=3 * len(report["cases"]),
                   branches=[str(path) for path in branches]))
    diagnosis = diagnose(report, directory, suites[0], output, branches)
    resolved = None if gate is None else gate.resolve(report["cases"])
    write_json(output / "protocol.json", {**identity, "resolved_criteria": None if resolved is None else resolved.model_dump()})
    config = parse_args([*paths, "--diagnosis-report", str(diagnosis), "--backend", "real",
                         "--output-dir", str(output), "--rounds", str(rounds_requested),
                         "--experience-retrieval", "--auto-writeback", "--candidates-per-round", str(CANDIDATES_PER_ROUND)])
    config.fork_audit = getattr(args, "fork_audit", False)
    config.targeted = targeted
    config.trajectory_policy = v1
    config.v29 = v29
    config.v295 = v295
    config.memory_token_budget = identity.get("memory_token_budget")
    config.comparison, config.controls, config.parallel = comparison, controls, parallel
    if comparison == "crr":
        config.baseline_pool = options.baseline_pool
    config.evidence_archive = registry / "gated.evidence.json"
    config.initial_evaluation = directory / "report.json"
    config.initial_branches = branches
    config.resolved_criteria = resolved
    config.data_root, config.gpu_id = args.data_root, args.gpu_id
    config.llm_base_url, config.save_weights = args.llm_base_url, args.save_weights
    config.distilled_experiences = prior
    config.inherited_task = bool(shared and shared.source)
    def complete_pair(record):
        if record.get("comparison") == "crr":
            return record["any_case_completed"]
        for arm in ("reference_report", "candidate_report"):
            report = read_json(Path(record["decision_path"]).parent / record[arm])
            if not all(case["status"] == "done" for case in report["cases"]):
                return False
        return "comparison_error" not in record

    def complete_round(record):
        return (complete_pair(record) and record["diagnosis_refresh"]["status"] == "refreshed"
                and record["experience_writeback"]["status"] == "written")

    if shared:
        def checkpoint(record, index):
            if complete_round(record):
                shared.publish(registry, Path(record["experience_writeback"]["path"]), index)
            else:
                config.checkpoint = None
        config.checkpoint = checkpoint
    study, summary = cycle(config)
    if comparison == "crr" and not getattr(args, "keep_weights", False):
        # Every score is recorded by now. The final test trains its own models.
        for path in output.rglob("weights.pt"):
            path.unlink()
    rounds = summary["rounds"]
    if controls:
        print(f"Controls: {study / 'controls.json'}", flush=True)
        return 0

    # Early stops after completed rounds (consecutive rejections, budget, no candidate) are normal outcomes.
    success = bool(rounds) and summary["stop_reason"] not in ("evaluation_failed", "interrupted") and all(
        complete_round(r) for r in rounds)
    if success:
        last = Path((summary.get("experience_writeback") or rounds[-1]["experience_writeback"])["path"])
        if shared and summary.get("experience_writeback"):
            shared.publish(registry, last, summary["experience_writeback"]["round_index"])
        read_gated(last)
        write_json(memory, read_json(last))
    if not rounds and summary["stop_reason"] in (
            "keep_policy", "no_pilot_improvement", "evidence_collected",
            *(("no_progress", "round_limit", "train_budget") if comparison == "crr" else ())):
        success = True
        if summary.get("experience_writeback"):
            last = Path(summary["experience_writeback"]["path"])
            read_gated(last)
            write_json(memory, read_json(last))
            if shared:
                # A diagnosis-only checkpoint may precede the first formal decision.
                if not (registry / "registry.json").exists():
                    write_json(registry / "registry.json", {"current": parent.model_dump(mode="json"), "decisions": []})
                (registry / "evolution_memory.jsonl").touch()
                shared.publish(registry, last, 0)
    if success:
        write_json(output / "frozen_policy.json", active_policy(registry).model_dump(mode="json"))
        write_json(output / "frozen_memory.json", read_json(memory) if memory.exists() else None)
        files = ("initial_policy", "initial_memory", "frozen_policy", "frozen_memory", "protocol", "final_suite")
        freeze = {name: digest_json(read_json(output / (name + ".json"))) for name in files}
    weights = {}
    if rounds and comparison != "crr":
        last = rounds[-1]
        arm = "candidate" if last["acceptance_status"] == "accepted" else "reference"
        folder = (Path(last["decision_path"]).parent / last[arm + "_report"]).parent
        for path in folder.glob("cases/*/*/summary.json"):
            info = read_json(path)
            if "best_weights" in info:
                weights[path.parent.parent.name] = str(path.parent / info["best_weights"])
    write_json(output / "workflow.json", {
        **({"freeze": freeze} if success else {}),
        "trajectory_memory": str(registry / "trajectories.sqlite3"),
        "study": str(study / "study.json"), "initial_policy": parent.policy_version,
        "active_policy": summary["active_policy_version"], "rounds": len(rounds),
        "candidates_per_round": CANDIDATES_PER_ROUND, "candidate_audits": [str(study / p) for p in summary["candidate_audits"]],
        "comparison": comparison, "stop_reason": summary["stop_reason"], "completed": success,
        "best_weights_by_case": weights, "final_test_run": False,
    })
    print(f"Workflow result: {output / 'workflow.json'}", flush=True)
    if success and not args.pilot and (porto or nested) and not getattr(args, "no_final_test", False):
        from .final import evaluate
        evaluate(argparse.Namespace(workflow=output / "workflow.json", data_root=args.data_root,
                                    llm_base_url=provider.base_url, ablation=True, automatic=True))
        print(f"Final comparison: {output / 'final/comparison.json'}", flush=True)
    return 0 if success else 1
