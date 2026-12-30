"""Isolated argument parser for pre-V30 policy regression tests only."""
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
    evolve.add_argument("--comparison", choices=("crr", "full", "legacy-crr"),
                        help="Eligible nested PO studies default to V29.5 with CRR. "
                        "legacy-crr selects the original competition without trajectory policies. "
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
    from traj_rsi.workflow import _legacy_policy_workflow as run_workflow
    custom = {k: getattr(args, k) for k in TokenBudget.model_fields if getattr(args, k) is not None}
    if custom:
        args.llm_extra_body.setdefault("token_budget", {}).update(custom)
    TokenBudget.from_options(args.llm_extra_body)
    return run_workflow(args)
