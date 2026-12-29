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
    llm.add_argument("--balance-wait-seconds", type=int, help="Maximum HTTP 402 wait per request (default 86400, 0 disables).")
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
    run.add_argument("--model", help="Model name for manual runs.")
    run.add_argument("--mode", choices=("baseline", "da", "po", "joint"), help="Defaults to joint for DeepMove and baseline for sequence models.")
    run.add_argument("--query", help="Request for --auto-select, otherwise optional optimization context.")
    run.add_argument("--formatted-input", type=Path, help="Check-in CSV or model-specific NPZ/PKL directory.")
    run.add_argument("--sample-sequences", type=int, help="Smoke test only: cap sequences per split.")
    run.add_argument("--save-weights", action="store_true")
    run.add_argument("--data-root", type=Path, default=os.environ.get("AUGMOVE_DATA_ROOT"))
    run.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    run.add_argument("--python", type=Path, default=Path(sys.executable))
    run.add_argument("--budget", choices=("formal", "calibration"), default="formal")
    run.add_argument("--epochs", type=int)
    run.add_argument("--sample-users", type=int)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--gpu-id", type=int, help="GPU index. Defaults to CPU.")
    run.add_argument("--timeout", type=int, help="Time limit for one training process in seconds.")
    run.add_argument("--total-time", type=int, help="Time budget for the run in seconds.")
    run.add_argument("--stage-turns", type=int)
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
    from harness.token_budget import TokenBudget
    for field, spec in TokenBudget.model_fields.items():
        evolve.add_argument("--" + field.replace("_", "-"), type=int,
                            help=f"Token budget for {field} (default {spec.default}).")
    evolve.add_argument("--query", help="Describe the task, or specify --model and --dataset directly.")
    evolve.add_argument("--model")
    evolve.add_argument("--dataset", "--source")
    evolve.add_argument("--task", help="Checked against the model catalog.")
    evolve.add_argument("--city")
    evolve.add_argument("--mode", choices=("po", "joint"))
    evolve.add_argument("--metric", "--metric-name")
    evolve.add_argument("--data-root", type=Path, default=os.environ.get("AUGMOVE_DATA_ROOT"))
    evolve.add_argument("--gpu-id", type=int)
    evolve.add_argument("--output-dir", type=Path, default=Path("eval_runs/workflows"))
    evolve.add_argument("--memory-token-budget", type=int,
                        help="Estimated token cap for frozen examples per outer request (default 8192).")
    evolve.add_argument("--memory-root", type=Path, help="Optional override; defaults to project/runtime/long_term_memory regardless of --output-dir")
    memory = evolve.add_mutually_exclusive_group()
    memory.add_argument("--no-long-term-memory", action="store_true", help="Run without reading or publishing shared memory")
    memory.add_argument("--import-memory", type=Path, help="Seed empty memory from a legacy experiment hash directory or its real/ folder")
    partition = evolve.add_mutually_exclusive_group()
    partition.add_argument("--separate-evolve", action="store_true",
                           help="Split nested outer validation between diagnosis and policy selection.")
    partition.add_argument("--shared-evolve", action="store_true",
                           help="Replay legacy shared data, candidate-only screening and original turn defaults.")
    evolve.add_argument("--fork-audit", action="store_true", help="Audit active PO decisions with an independent R repeat and candidate fork.")
    evolve.add_argument("--comparison", choices=("crr", "full"),
                        help="crr runs full searches and independent RC validation (default for nested PO studies). "
                        "full runs separate complete searches.")
    evolve.add_argument("--parallel", type=int, choices=range(1, 9),
                        help="Trainings that share the GPU at the same time. Default: 3 for crr on a GPU, otherwise 1.")
    evolve.add_argument("--v29", "--v29.1", "--v29.2", "--v29.3", "--v29.4", action="store_true",
                        help="V29.4: frozen memory evidence, diagnosis, mutation, critique and reflection with frozen-memory CRR.")
    evolve.add_argument("--trajectory-policy", action="store_true",
                        help="V1: run with memory, then compare three PO strategies without retrieval, "
                             "keep memory write-back and run four arms at final evaluation.")
    evolve.add_argument("--keep-weights", action="store_true",
                        help="Keep model weights after a crr study. By default they are deleted once everything is scored.")
    evolve.add_argument("--controls", type=Path,
                        help="JSON list of control policies. Tests the comparison itself, then exits without evolving.")
    evolve.add_argument("--rounds", type=int, choices=range(1, 21), help="CRR defaults to and caps at 3 rounds. Other modes default to 2.")
    evolve.add_argument("--pilot", action="store_true", help="One epoch for user, recovery and event tasks. MulT-TTE Porto uses 1024 training rows for two epochs.")
    evolve.add_argument("--fixed-optimizer-updates", type=int,
                        help="MHSA control: exact optimizer updates per trial, including baseline and final arms.")
    evolve.add_argument("--search-turns", type=int, choices=range(1, 21),
                        help="Formal PO turns per case for sequence models and MulT-TTE (default 4).")
    evolve.add_argument("--screen-turns", type=int, choices=range(1, 21),
                        help="PO turns per screening arm (default min(4, search turns)).")
    evolve.add_argument("--comparison-max-epochs", type=int,
                        help="Override the per-training epoch cap for diagnosis and paired evaluation.")
    evolve.add_argument("--comparison-patience", type=int,
                        help="Stop after this many epochs without validation improvement.")
    evolve.add_argument("--save-weights", action=argparse.BooleanOptionalAction, default=True)
    evolve.add_argument("--sample-users", type=int, help="VOLUNTEER training users during search (default 1000). Final evaluation uses the same users.")
    evolve.add_argument("--no-final-test", action="store_true",
                        help="Freeze the formal workflow without starting the sealed four-arm test.")
    args = parser.parse_args(argv)
    if getattr(args, "memory_token_budget", None) is not None and args.memory_token_budget <= 0:
        parser.error("--memory-token-budget must be positive")
    previous_wait = os.environ.get("TRAJAGENT_BALANCE_WAIT_SECONDS")
    if getattr(args, "balance_wait_seconds", None) is not None:
        if args.balance_wait_seconds < 0:
            parser.error("--balance-wait-seconds must be non-negative")
        os.environ["TRAJAGENT_BALANCE_WAIT_SECONDS"] = str(args.balance_wait_seconds)

    try:
        if args.command == "evolve":
            from traj_rsi.workflow import run_workflow
            if isinstance(args.llm_extra_body, dict):
                custom = {key: getattr(args, key) for key in TokenBudget.model_fields if getattr(args, key) is not None}
                if custom:
                    if not isinstance(args.llm_extra_body.get("token_budget", {}), dict):
                        raise ValueError("token_budget must be a JSON object.")
                    args.llm_extra_body.setdefault("token_budget", {}).update(custom)
                TokenBudget.from_options(args.llm_extra_body)
            return run_workflow(args)
        if not isinstance(args.llm_extra_body, dict):
            raise ValueError("--llm-extra-body must be a JSON object.")
        automatic = args.command == "select" or args.auto_select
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
            if not args.model:
                raise ValueError("Specify --model or use Skill selection.")
            model = args.model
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
        from harness.budgets import budget_for
        from harness.splits import resolve_source, manifest
        calibration = args.budget == "calibration"
        if calibration and (task.mode != "baseline" or automatic or args.evaluation_purpose):
            raise ValueError("Calibration requires a manual baseline without evaluation purpose.")
        if not catalog["models"][task.model].get("skill_enabled", True):
            raise ValueError(f"Model temporarily disabled in Skill: {task.model}")
        plan = budget_for(task.model, task.dataset)
        cap = plan.calibration_epochs if calibration else plan.formal_epochs
        epochs = args.epochs if args.epochs is not None else cap
        patience = epochs if calibration else plan.patience
        timeout = args.timeout if args.timeout is not None else budget.get("timeout_seconds", 1800)
        total = args.total_time if args.total_time is not None else budget.get("total_seconds", 7200)
        if calibration:
            timeout, total = args.timeout, args.total_time
        sequence = profile["backend"] in ("recovery", "generation", "trajgpt", "travel_time", "getnext", "s2tul", "trajcl", "mhsa", "sthr", "mmstged", "mobilitygpt", "volunteer", "cacsr", "mmtec")
        if sequence and task.city not in catalog["datasets"][task.dataset]["cities"]:
            raise ValueError("City does not match the selected dataset.")
        if not sequence and args.sample_sequences is not None:
            raise ValueError("--sample-sequences requires a pre-split sequence model.")
        source = args.formatted_input
        if source is None and args.data_root is not None:
            inputs = args.data_root if args.data_root.name == "input_format" else args.data_root / "dataset/input_format"
            if sequence:
                source = resolve_source(args.data_root, task.model, task.dataset)
            else:
                source = inputs / "target" / f"target_{task.dataset}_{task.city}.csv"
        if source is None:
            raise ValueError("Supply --formatted-input, --data-root, or AUGMOVE_DATA_ROOT.")
        if sequence and manifest(source, model=task.model, dataset=task.dataset):
            from harness.splits import identity
            if identity(source.resolve(), model=task.model, dataset=task.dataset) != (task.model, task.dataset):
                raise ValueError("Input does not match selected model/dataset")
            if args.sample_sequences is None:
                args.sample_sequences = plan.formal_samples
        registry = args.policy_registry or os.environ.get("TRAJRSI_POLICY_REGISTRY")
        if calibration:
            if args.policy or args.policy_registry:
                raise ValueError("Calibration uses the default baseline without a policy.")
            registry = None
        policy = (OptimizerPolicy.model_validate_json(args.policy.read_text(encoding="utf-8")) if args.policy else
                  published_policy(Path(registry), "real") if registry else None)
        config = RunConfig(
            python=args.python.absolute(), formatted_input=source.resolve(), runs_dir=args.runs_dir.resolve(),
            epochs=epochs, seed=args.seed, gpu_id=args.gpu_id, timeout_seconds=timeout,
            total_seconds=total, stage_turns=plan.stage_turns if args.stage_turns is None else args.stage_turns,
            calibration=calibration, early_stopping_patience=patience, sample_users=args.sample_users,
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
    finally:
        if getattr(args, "balance_wait_seconds", None) is not None:
            if previous_wait is None:
                os.environ.pop("TRAJAGENT_BALANCE_WAIT_SECONDS", None)
            else:
                os.environ["TRAJAGENT_BALANCE_WAIT_SECONDS"] = previous_wait
    print(f"Summary: {root / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
