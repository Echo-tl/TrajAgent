import argparse
import json
import os
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from harness.llm_provider import OfflineProvider, OpenAICompatibleProvider, fallback_routes, load_dotenv_file
from harness.orchestrator import BACKENDS, HarnessOrchestrator
from harness.policy_registry import published_policy
from harness.profile import load_profile
from harness.schemas import ExperimentRecord, OptimizerPolicy, RunConfig, TaskSpec, da_operator_names, effective_mode
from harness.state import write_json

from . import porto, sequence
from .mock_env import MockBackend
from .report import aggregate, check_pair_identity, collect_case, save_comparison
from .suite import REPO, Suite, digest_file, digest_json, harness_source


DEFAULT_SUITE = Path(__file__).with_name("foursquare_nyc.json")
H0_LOCK = Path(__file__).with_name("h0.lock.json")


def runtime_versions():
    result = {"python": platform.python_version(), "system": platform.system(), "machine": platform.machine()}
    for package in ("numpy", "pandas", "scikit-learn", "torch", "pydantic", "openai"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def _sealed_inputs(root, winners):
    """Bind any interrupted scoring to the exact models selected before opening the test."""
    files = [root / name for name in ("state.json", "summary.json", "ledger.jsonl")]
    if (root / "artifacts/splits.json").exists():
        files.append(root / "artifacts/splits.json")
    best = json.loads((root / "summary.json").read_bytes())["best_exp_id"]
    for eid in sorted(set(winners or [best])):
        folder = root / "artifacts/experiments" / eid
        files.append(folder / "weights.pt")
        if (folder / "model.json").exists():
            files.append(folder / "model.json")
    return digest_json({p.relative_to(root).as_posix(): digest_file(p) for p in files})


def _final_row(root, case, suite, seconds, winners, turns):
    row = collect_case(root, case, suite, seconds)
    row["sealed_scoring_started"] = True
    if winners and row["status"] == "done":
        outer = json.loads((root / "outer_metrics.json").read_bytes())
        row["search_curve"] = [
            dict(turn=k, exp_id=eid, test=outer[eid][suite.metric_name], carried_forward=k not in turns)
            for k, eid in enumerate(winners, 1)]
    return row


def _resume_scoring(path, output, config, suite, case, source):
    from harness.env_runner import EnvRunner
    saved = json.loads(path.read_bytes())
    root = (config.runs_dir / saved["run_id"]).resolve()
    winners = saved["winners"]
    if (root.parent != config.runs_dir.resolve() or saved["evaluation"] != output.name
            or saved["case_id"] != case.case_id or saved["seed"] != case.seed
            or saved["inputs"] != _sealed_inputs(root, winners)):
        raise ValueError("Changed sealed scoring inputs")
    start = monotonic()
    if not (root / "outer_metrics.json").exists():
        # No new model decisions, no training, and no re-scoring a saved result.
        records = [ExperimentRecord.model_validate_json(s) for s in
                   (root / "ledger.jsonl").read_bytes().splitlines()]
        state = SimpleNamespace(root=root, config=config, records=records)
        harness = SimpleNamespace(state=state, runner=EnvRunner(state))
        scorer = porto.score if suite.model == "MulT-TTE" else sequence.score
        scorer(harness, suite, case, source, **({"winners": winners} if winners else {}))
    return _final_row(root, case, suite, saved["seconds"] + monotonic() - start, winners, saved["turns"])


def run_case(args, suite, case, source, output, evaluation_id, llm_model, policy):
    profile, model_profile = load_profile(suite.task, suite.dataset, suite.model, mode=suite.mode)
    from harness.training_actions import extend
    model_profile = extend(model_profile, suite)
    if profile["metric_name"] != suite.metric_name or profile["higher_is_better"] != suite.higher_is_better:
        raise ValueError("Configured Harness metric differs from the evaluation protocol.")
    task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                    mode=suite.mode, metric_name=suite.metric_name, higher_is_better=suite.higher_is_better)
    config = RunConfig(python=Path(sys.executable).absolute(), formatted_input=source,
                       runs_dir=output / "cases" / case.case_id, seed=case.seed, fixed_partition=case.partition,
                       gpu_id=getattr(args, "gpu_id", None),
                       experience_retrieval=args.experience_retrieval,
                       trajectory_policy=bool(getattr(args, "trajectory_policy", False)),
                       protocol_sha256=suite.training_protocol(),
                       distilled_experiences=getattr(args, "distilled_experiences", None),
                       save_weights=suite.model == "MulT-TTE" or sequence.nested_validation(suite) or getattr(args, "save_weights", False),
                       sequence_outer_validation=sequence.nested_validation(suite),
                       evaluation_id=evaluation_id, evaluation_purpose=suite.purpose, policy=policy,
                       **suite.budget.model_dump())
    sealed = suite.purpose == "final_test" and getattr(args, "final_checkpoint", False)
    scoring_path = output / f"scoring-{case.seed}.json"
    if sealed and scoring_path.exists():
        return _resume_scoring(scoring_path, output, config, suite, case, source)
    if args.backend == "mock":
        profile = {**profile, "backend": "eval_mock"}
        provider = OfflineProvider(profile, model_profile)
    elif getattr(args, "provider", None) is not None:
        provider = args.provider
    else:
        provider = OpenAICompatibleProvider(llm_model, suite.llm_tool_mode, args.llm_base_url,
                                            {**suite.llm_extra_body, "seed": getattr(args, "llm_seed", case.seed)})
    harness = HarnessOrchestrator(task, config, profile, model_profile, provider)
    if args.backend == "real" and suite.purpose in ("diagnosis", "policy_selection") and (
            suite.model == "MulT-TTE" or sequence.nested_validation(suite)):
        harness.state.baseline_pool = getattr(args, "baseline_pool", None)
    harness.loop.fork = getattr(args, "fork", None)
    harness.loop.shared_prefix = getattr(args, "shared_prefix", None)
    harness.loop.initial_overrides = getattr(args, "initial_overrides", None)
    harness.loop.initial_reason = getattr(args, "initial_reason", None)
    harness.state.dry_run = bool(getattr(harness.loop.fork, "samples", 0))
    print(f"{case.case_id} seed={case.seed} run={harness.state.root}", flush=True)
    start = monotonic()
    error = None
    scoring = False
    winners = []
    try:
        harness.run()
        if args.backend == "real" and (suite.model == "MulT-TTE" or sequence.nested_validation(suite)):
            if suite.purpose == "final_test":
                # Never open the sealed set for a search missing a required training stage.
                from harness.orchestrator import OPTIMIZATION_STAGES
                successful = {r.stage for r in harness.state.records if r.status == "success"}
                if not set(OPTIMIZATION_STAGES[harness.effective_mode]) <= successful:
                    raise ValueError("Incomplete search before sealed scoring.")
            scoring = True
            scorer = porto.score if suite.model == "MulT-TTE" else sequence.score
            pool = getattr(harness.state, "baseline_pool", None)
            if suite.purpose == "final_test" and getattr(args, "search_curve", False):
                state = harness.state
                if not state.po_winners:
                    raise ValueError("Missing per-turn validation selections")
                # Early termination spends no further training budget.
                best = state.po_winners[1]
                for k in range(1, suite.budget.stage_turns + 1):
                    best = state.po_winners.get(k, best)
                    winners.append(best)
                if winners[-1] != state.ranked()[0].exp_id:
                    raise ValueError("Last prefix winner differs from final selection")
                write_json(state.root / "validation_winners.json", winners)
            if sealed:
                state = harness.state
                write_json(scoring_path, dict(evaluation=evaluation_id, case_id=case.case_id, seed=case.seed,
                           run_id=state.run_id, winners=winners, turns=list(state.po_winners),
                           seconds=monotonic() - start, inputs=_sealed_inputs(state.root, winners)))
            if winners:
                scorer(harness, suite, case, source, winners=winners)
            elif pool is None:
                scorer(harness, suite, case, source)
            else:
                pool.score(harness, suite, case, source, scorer)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:1200]
    if scoring and suite.purpose == "final_test" and error is None:
        return _final_row(harness.state.root, case, suite, monotonic() - start, winners, harness.state.po_winners)
    row = collect_case(harness.state.root, case, suite, monotonic() - start, error)
    if scoring and suite.purpose == "final_test":
        row["sealed_scoring_started"] = True
    return row


def run_with_retry(args, case, output, attempt):
    """Retry one incomplete training seed, never a completed search or sealed score."""
    failed = attempt()
    validate = getattr(args, "validate_exploration", None)
    invalid_start = validate and not validate(failed)
    incomplete = failed["status"] != "done" and failed.get("training_failures", 0)
    if (args.backend != "real" or failed.get("sealed_scoring_started")
            or not (incomplete or invalid_start)):
        return failed
    write_json(output / f"failed_{case.case_id}.json", failed)
    row = attempt()
    row["retry_of"] = failed.get("run_dir")
    row["retry_training_failures"] = failed.get("training_failures", 0)
    for key in ("train_attempts", "physical_train_calls", "seconds"):
        if key in row:
            row[key] += failed.get(key, 0)
    return row


def evaluate_suite(args, policy=None):
    suite = Suite.model_validate_json(args.suite.read_text(encoding="utf-8"))
    if (args.backend == "real" and suite.purpose == "final_test"
            and (suite.model == "MulT-TTE" or sequence.nested_validation(suite) or suite.model in sequence.NESTED_MODELS)
            and not getattr(args, "sealed_final", False)):
        raise ValueError("Use python -m traj_rsi.final with a completed frozen workflow.")
    llm_model = args.llm_model or suite.llm_model
    source = Path("mock")
    adapter = {
        "travel_time": porto, "generation": sequence, "recovery": sequence, "trajgpt": sequence,
        "getnext": sequence, "s2tul": sequence, "trajcl": sequence, "mhsa": sequence, "sthr": sequence,
        "mmstged": sequence, "mobilitygpt": sequence,
        "volunteer": sequence, "cacsr": sequence, "mmtec": sequence,
    }.get(
        load_profile(suite.task, suite.dataset, suite.model, mode=suite.mode)[0]["backend"])
    source_digest = adapter.fingerprint if adapter else digest_file
    if adapter is sequence:
        from functools import partial
        source_digest = partial(sequence.fingerprint, model=suite.model)
    code = harness_source()
    if args.version == "H0":
        if policy is not None:
            raise ValueError("H0 does not accept an optimizer policy override.")
        lock = json.loads(H0_LOCK.read_text(encoding="utf-8"))
        if lock["harness_source"] != code or llm_model != lock["llm_model"]:
            raise ValueError("Harness source or LLM differs from the H0 lock. Use a distinct version label.")
    load_dotenv_file()
    endpoint = args.llm_base_url or os.environ.get("TRAJAGENT_LLM_BASE_URL")
    if args.backend == "real":
        if not args.data_root:
            raise ValueError("Supply --data-root or AUGMOVE_DATA_ROOT.")
        if not endpoint:
            raise ValueError("Supply --llm-base-url or TRAJAGENT_LLM_BASE_URL.")
        if adapter:
            source = (porto.source_dir(args.data_root) if adapter is porto
                      else sequence.source_dir(args.data_root, suite))
            adapter.verify(source, suite)
        else:
            source = (args.data_root / "dataset/input_format/target" / f"target_{suite.dataset}_{suite.city}.csv").resolve()
        if source_digest(source) != suite.data_sha256:
            raise ValueError("Input differs from the frozen evaluation suite.")
    gpu_id = getattr(args, "gpu_id", None)
    if gpu_id is not None and gpu_id < 0:
        raise ValueError("--gpu-id must be non-negative.")
    device = f"cuda:{gpu_id}" if gpu_id is not None else "cpu"
    protocol = {"suite": suite.protocol(), "backend": args.backend, "device": device,
                "mock_fault": args.mock_fault, "runtime": runtime_versions()}
    fingerprint = digest_json(protocol)
    model = llm_model if args.backend == "real" else "offline"
    identity = {"model": model, "endpoint_sha256": digest_json(endpoint.rstrip("/"))
                if args.backend == "real" else None}
    for index, fallback in enumerate(fallback_routes() if args.backend == "real" else [], start=1):
        name = "fallback" if index == 1 else f"fallback{index}"
        identity.update({f"{name}_model": fallback["model"],
                         f"{name}_endpoint_sha256": digest_json((fallback["base_url"] or "").rstrip("/"))})
    distilled = getattr(args, "distilled_experiences", None)
    if distilled is not None and not args.experience_retrieval:
        raise ValueError("Gated distilled experiences require experience retrieval to be enabled.")
    report_metadata = {
        "single_outer": (suite.purpose in ("diagnosis", "policy_selection") and
                         (suite.model == "MulT-TTE" or sequence.nested_validation(suite))
                         and len({case.partition.sha256 for case in suite.cases}) == 1),
        "suite_id": suite.suite_id, "suite_purpose": suite.purpose,
        "suite_config_sha256": digest_json(suite.model_dump(mode="json")),
        "higher_is_better": suite.higher_is_better,
        "protocol_sha256": fingerprint, "version": args.version, "harness_source": code,
        "metric": suite.metric_name, "backend": args.backend, "llm_model": model,
        "llm_identity": identity, "experience_retrieval": args.experience_retrieval,
        "distilled_experiences_sha256": digest_file(distilled) if distilled is not None else None,
        "policy": policy.model_dump(mode="json") if policy else None,
    }
    report_metadata["effective_mode"] = effective_mode(suite.mode, policy)
    if getattr(args, "initial_overrides", None) is not None:
        report_metadata.update(initial_branch=args.initial_branch, initial_overrides=args.initial_overrides)
    if suite.cacsr_da:
        report_metadata["integrated_da"] = True
        from harness.training_actions import extend
        report_metadata["da_operators"] = extend({"parameters": {}}, suite)["parameters"]["da_operator"]["choices"][1:]
    if suite.mode in ("da", "joint"):
        report_metadata["da_operators"] = list(da_operator_names(policy))
    if args.compare_to:
        reference = json.loads(args.compare_to.read_text(encoding="utf-8"))
        if reference["protocol_sha256"] != fingerprint:
            raise ValueError("Reference report uses a different evaluation protocol.")
        if args.comparison_kind != "general":
            preflight = {**reference, "llm_identity": {
                key: (reference.get("llm_identity") or {}).get(key) for key in identity
            }}
            check_pair_identity(preflight, report_metadata, args.comparison_kind)
    sealed = getattr(args, "final_checkpoint", False) and suite.purpose == "final_test"
    checkpoint = sealed or (getattr(args, "diagnosis_checkpoint", False) and suite.purpose == "diagnosis")
    marker = args.output_dir / "checkpoint.json"
    if checkpoint and marker.exists():
        saved = json.loads(marker.read_bytes())
        if saved["metadata"] != digest_json(report_metadata):
            raise ValueError(f"Incompatible {suite.purpose} checkpoint")
        evaluation_id = saved["evaluation"]
    else:
        evaluation_id = uuid4().hex
        if checkpoint:
            write_json(marker, dict(evaluation=evaluation_id, metadata=digest_json(report_metadata)))
    output = args.output_dir.resolve() / evaluation_id
    output.mkdir(parents=True, exist_ok=checkpoint)
    write_json(output / "protocol.json", protocol)
    with patch.dict(BACKENDS, eval_mock=lambda state, runner, profile, model_profile:
                    MockBackend(state, args.mock_fault, model_profile)):
        def run_one(case):
            path = output / f"seed-{case.seed}.json"
            partition = case.partition.sha256, case.seed
            if checkpoint and path.exists():
                saved = json.loads(path.read_bytes())
                if saved["row"]["case_id"] != case.case_id or saved["row"]["seed"] != case.seed:
                    raise ValueError("Invalid seed checkpoint")
                if sealed:
                    if (saved["row"]["status"] != "done" or saved.get("evaluation") != evaluation_id
                            or saved.get("digest") != digest_json(saved["row"])):
                        raise ValueError("Invalid sealed seed checkpoint")
                    return saved["row"]
                study_root = getattr(args, "baseline_root", None) or args.output_dir.parent
                args.baseline_pool.restore_baseline(partition, saved["baseline"], study_root)
                return saved["row"]
            row = run_with_retry(args, case, output, lambda: run_case(
                args, suite, case, source, output, evaluation_id, llm_model, policy))
            if sealed and row["status"] == "done":
                write_json(path, dict(row=row, evaluation=evaluation_id, digest=digest_json(row)))
            elif checkpoint and row["status"] == "done":
                validate = getattr(args, "validate_exploration", None)
                if not validate or validate(row):
                    write_json(path, dict(row=row, baseline=args.baseline_pool.checkpoint(partition)))
            print(f"{case.case_id}: {row['status']}", flush=True)
            return row
        workers = (getattr(args, "parallel", None) or 1) if args.backend == "real" else 1
        if len({(case.partition.sha256, case.seed) for case in suite.cases}) < len(suite.cases):
            workers = 1  # cases that share a baseline must run in order
        if workers > 1:
            # Training runs in its own process, so threads only wait. Small models leave most of the GPU idle alone.
            with ThreadPoolExecutor(workers) as pool:
                rows = list(pool.map(run_one, suite.cases))
        else:
            rows = [run_one(case) for case in suite.cases]
    if harness_source() != code or (args.backend == "real" and source_digest(source) != suite.data_sha256):
        raise ValueError("Harness source or input CSV changed during evaluation.")
    report = {
        **report_metadata, "evaluation_id": evaluation_id,
        "cases": rows, "aggregate": aggregate(rows),
    }
    for key in ("response_models", "system_fingerprints"):
        identity[key] = sorted({value for row in rows for value in row[key]})
    write_json(output / "report.json", report)
    print(f"Report: {output / 'report.json'}", flush=True)
    if args.compare_to:
        save_comparison(args.compare_to, report, output, args.comparison_kind)
        print(f"Comparison: {output / 'comparison.md'}", flush=True)
    return report, output


def run_suite(args):
    policy = (OptimizerPolicy.model_validate_json(args.policy.read_text(encoding="utf-8")) if args.policy else
              published_policy(args.policy_registry, args.backend) if args.policy_registry else None)
    report, _ = evaluate_suite(args, policy)
    return 0 if all(row["status"] == "done" for row in report["cases"]) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="TrajAgent fixed-task evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    run.add_argument("--version", default="H0")
    run.add_argument("--backend", choices=("real", "mock"), default="real")
    run.add_argument("--gpu-id", type=int, default=None, help="Optional CUDA GPU index (e.g., 0); omit for CPU.")
    run.add_argument("--mock-fault", choices=("timeout", "oom", "invalid_metrics"))
    run.add_argument("--data-root", type=Path, default=os.environ.get("AUGMOVE_DATA_ROOT"))
    run.add_argument("--llm-base-url")
    run.add_argument("--llm-model", help="Optional policy model intervention for a version other than H0.")
    run.add_argument("--output-dir", type=Path, default=REPO / "eval_runs")
    run.add_argument("--compare-to", type=Path)
    run.add_argument("--comparison-kind", choices=("general", "retrieval", "po_policy"), default="general")
    policy_args = run.add_mutually_exclusive_group()
    policy_args.add_argument("--policy", type=Path, help="Saved optimizer policy version JSON.")
    policy_args.add_argument("--policy-registry", type=Path, help="Directory containing the published policy registry.")
    run.add_argument("--experience-retrieval", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--distilled-experiences", type=Path,
                     help="Gated online experience catalog from traj_rsi.writeback (requires retrieval).")
    compare = commands.add_parser("compare")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--output-dir", type=Path)
    compare.add_argument("--comparison-kind", choices=("general", "retrieval", "po_policy"), default="general")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            if args.mock_fault and args.backend != "mock":
                raise ValueError("--mock-fault requires --backend mock.")
            return run_suite(args)
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
        folder = args.output_dir or args.candidate.parent
        save_comparison(args.reference, candidate, folder, args.comparison_kind)
        print(f"Comparison: {folder / 'comparison.md'}")
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
