import argparse
import json
import os
import sys
from pathlib import Path

from harness.llm_provider import OfflineProvider, OpenAICompatibleProvider
from harness.orchestrator import HarnessOrchestrator
from harness.policy_registry import published_policy
from harness.profile import load_catalog, load_profile
from harness.schemas import OptimizerPolicy, RunConfig, TaskSpec
from harness.selection import RunnableSelection, read_json, select_from_query, validate_selection


def main(argv=None):
    parser = argparse.ArgumentParser(description="TrajAgent Harness")
    commands = parser.add_subparsers(dest="command", required=True)
    llm = argparse.ArgumentParser(add_help=False)
    llm.add_argument("--llm-model", help="OpenAI-compatible model. Required for automatic selection.")
    llm.add_argument("--llm-tool-mode", choices=("auto", "native", "text"), default="auto",
                     help="auto: native tool calls with JSON-text fallback; text: JSON in the reply only.")
    llm.add_argument("--llm-base-url", help="OpenAI-compatible endpoint. Defaults to TRAJAGENT_LLM_BASE_URL.")
    llm.add_argument("--llm-extra-body", type=json.loads, default={},
                     help="Additional JSON object merged into each model request.")
    select = commands.add_parser("select", parents=[llm], help="Select with the Skill and print JSON without training.")
    select.add_argument("--query", required=True, help="Describe the modeling task, data and desired mode.")
    run = commands.add_parser("run", parents=[llm], help="Run a trajectory modeling experiment.")
    routing = run.add_mutually_exclusive_group()
    routing.add_argument("--selection", type=Path, help="Runnable selection JSON from the trajectory-modeling Skill.")
    routing.add_argument("--auto-select", action="store_true", help="Read the Skill and select from --query before running.")
    run.add_argument("--task", help="Task name. Inferred from the selected model.")
    run.add_argument("--dataset", "--source", help="Dataset ID. Defaults to the first executable dataset for the model.")
    run.add_argument("--city", help="City name. Inferred from the dataset.")
    run.add_argument("--model", help="Model name. Defaults to DeepMove.")
    run.add_argument("--mode", choices=("baseline", "da", "po", "joint"), help="Defaults to joint for DeepMove and baseline for sequence models.")
    run.add_argument("--query", help="Request for --auto-select, otherwise optional optimization context.")
    run.add_argument("--formatted-input", type=Path, help="Check-in CSV or model-specific NPZ/PKL directory.")
    run.add_argument("--sample-sequences", type=int, help="Smoke test only: cap sequences per split.")
    run.add_argument("--save-weights", action="store_true")
    run.add_argument("--data-root", type=Path, default=os.environ.get("AUGMOVE_DATA_ROOT"))
    run.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    run.add_argument("--python", type=Path, default=Path(sys.executable))
    run.add_argument("--epochs", type=int)
    run.add_argument("--sample-users", type=int)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--gpu-id", type=int, help="GPU index. Defaults to CPU.")
    run.add_argument("--timeout", type=int, help="Time limit for one training process in seconds.")
    run.add_argument("--total-time", type=int, help="Time budget for the run in seconds.")
    run.add_argument("--stage-turns", type=int, default=1)
    run.add_argument("--evaluation-purpose", choices=("diagnosis", "policy_selection", "post_release", "final_test"),
                     help="Only explicitly marked diagnosis runs may supply experience to later runs.")
    run.add_argument("--experience-run", action="append", type=Path, default=[],
                     help="Earlier run directory to retrieve validation-based experience from. May be repeated.")
    run.add_argument("--experience-retrieval", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--target-validation", type=float, help="Optional target for the Working Memory score gap.")
    run.add_argument("--diagnosis-report", type=Path, help="Optional Optim Agent diagnostic hints JSON.")
    policy_args = run.add_mutually_exclusive_group()
    policy_args.add_argument("--policy", type=Path, help="Saved optimizer policy version JSON.")
    policy_args.add_argument("--policy-registry", type=Path, help="Directory containing the published policy registry.")
    evolve = commands.add_parser("evolve", parents=[llm], help="Evolve a supported PO or joint policy on fixed cohorts with a sealed final set.")
    evolve.add_argument("--query", required=True)
    evolve.add_argument("--data-root", type=Path, default=os.environ.get("AUGMOVE_DATA_ROOT"))
    evolve.add_argument("--gpu-id", type=int)
    evolve.add_argument("--output-dir", type=Path, default=Path("eval_runs/workflows"))
    evolve.add_argument("--memory-root", type=Path, help="Optional override; defaults to project/runtime/long_term_memory regardless of --output-dir")
    memory = evolve.add_mutually_exclusive_group()
    memory.add_argument("--no-long-term-memory", action="store_true", help="Run without reading or publishing shared memory")
    memory.add_argument("--import-memory", type=Path, help="Seed empty memory from a legacy experiment hash directory or its real/ folder")
    evolve.add_argument("--rounds", type=int, choices=range(1, 21), default=2)
    evolve.add_argument("--pilot", action="store_true", help="One epoch for user, recovery and event tasks. MulT-TTE Porto uses 1024 training rows for two epochs.")
    evolve.add_argument("--comparison-max-epochs", type=int,
                        help="Override the per-training epoch cap for diagnosis and paired evaluation.")
    evolve.add_argument("--comparison-patience", type=int,
                        help="Stop after this many epochs without validation improvement.")
    evolve.add_argument("--save-weights", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "evolve":
            from traj_rsi.workflow import run_workflow
            return run_workflow(args)
        if not isinstance(args.llm_extra_body, dict):
            raise ValueError("--llm-extra-body must be a JSON object.")
        automatic = args.command == "select" or args.auto_select
        if automatic and not args.llm_model:
            raise ValueError("Automatic selection requires --llm-model.")
        if args.command == "run" and (automatic or args.selection is not None):
            if any(field is not None for field in (args.task, args.dataset, args.city, args.model, args.mode)):
                raise ValueError("Automatic selection or --selection supplies task, dataset, city, model, and mode.")
            if not automatic and args.query is not None:
                raise ValueError("--selection supplies the request. Omit --query.")
        provider = (OpenAICompatibleProvider(args.llm_model, args.llm_tool_mode, args.llm_base_url,
                                            args.llm_extra_body) if args.llm_model else None)
        catalog = load_catalog()
        if automatic or args.selection is not None:
            selection = (select_from_query(args.query, provider, catalog) if automatic else
                         validate_selection(catalog, read_json(args.selection)))
            if automatic:
                print(selection.model_dump_json(), flush=True)
                if args.command == "select":
                    return 0
            if not isinstance(selection, RunnableSelection):
                raise ValueError(f"Training requires status runnable. {selection.reason}")
            task = selection.selection
            profile, model_profile = load_profile(task.task, task.dataset, task.model, catalog, mode=task.mode)
        else:
            model = args.model or "DeepMove"
            entry = catalog["models"][model]
            route = entry.get("harness") or {}
            task_name = args.task or entry["task"]
            dataset = args.dataset or route.get("datasets", ["foursquare"])[0]
            city = args.city or catalog["datasets"][dataset]["cities"][0]
            mode = args.mode or ("joint" if model == "DeepMove" else "baseline")
            profile, model_profile = load_profile(task_name, dataset, model, catalog, mode=mode)
            task = TaskSpec(task=task_name, dataset=dataset, city=city, model=model,
                            mode=mode, metric_name=profile["metric_name"],
                            higher_is_better=profile["higher_is_better"], request=args.query or "")
        budget = catalog["models"][task.model].get("training_defaults", {})
        epochs = args.epochs if args.epochs is not None else budget.get("epochs", 1)
        timeout = args.timeout if args.timeout is not None else budget.get("timeout_seconds", 1800)
        total = args.total_time if args.total_time is not None else budget.get("total_seconds", 7200)
        sequence = profile["backend"] in ("recovery", "generation", "trajgpt", "travel_time")
        if sequence and task.city not in catalog["datasets"][task.dataset]["cities"]:
            raise ValueError("City does not match the selected dataset.")
        if not sequence and args.sample_sequences is not None:
            raise ValueError("--sample-sequences requires a pre-split sequence model.")
        source = args.formatted_input
        if source is None and args.data_root is not None:
            inputs = args.data_root if args.data_root.name == "input_format" else args.data_root / "dataset/input_format"
            if profile["backend"] == "travel_time":
                source = inputs / task.dataset / "MulTTTE"
            elif sequence:
                source = inputs / ("Earthquake" if task.model == "DSTPP" else f"{task.dataset}/{task.model}")
            else:
                source = inputs / "target" / f"target_{task.dataset}_{task.city}.csv"
        if source is None:
            raise ValueError("Supply --formatted-input, --data-root, or AUGMOVE_DATA_ROOT.")
        registry = args.policy_registry or os.environ.get("TRAJRSI_POLICY_REGISTRY")
        policy = (OptimizerPolicy.model_validate_json(args.policy.read_text(encoding="utf-8")) if args.policy else
                  published_policy(Path(registry), "real") if registry else None)
        config = RunConfig(
            python=args.python.absolute(), formatted_input=source.resolve(), runs_dir=args.runs_dir.resolve(),
            epochs=epochs, seed=args.seed, gpu_id=args.gpu_id, timeout_seconds=timeout,
            total_seconds=total, stage_turns=args.stage_turns, sample_users=args.sample_users,
            evaluation_purpose=args.evaluation_purpose,
            experience_runs=tuple(path.resolve() for path in args.experience_run),
            experience_retrieval=args.experience_retrieval,
            target_validation=args.target_validation,
            diagnosis_report=args.diagnosis_report.resolve() if args.diagnosis_report else None,
            policy=policy, sample_sequences=args.sample_sequences, save_weights=args.save_weights,
        )
        if not sequence and not config.formatted_input.is_file():
            raise ValueError(f"Formatted CSV not found: {config.formatted_input}")
        if provider is None:
            provider = OfflineProvider(profile, model_profile)
        harness = HarnessOrchestrator(task, config, profile, model_profile, provider)
        print(f"Run directory: {harness.state.root}", flush=True)
        root = harness.run()
    except (ValueError, KeyError, OSError, RuntimeError, ImportError, KeyboardInterrupt) as error:
        print(f"Harness failed: {error or type(error).__name__}", file=sys.stderr)
        return 1
    print(f"Summary: {root / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
