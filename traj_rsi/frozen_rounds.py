"""Read-only round diagnostics. No archive, proposer, writeback or sealed scoring."""
from argparse import Namespace
from statistics import mean, stdev
from uuid import uuid4

from eval_harness import porto, sequence
from eval_harness.runner import evaluate_suite
from eval_harness.suite import Suite, digest_file, digest_json, harness_source
from harness.policy_registry import INITIAL_POLICY, read_json
from harness.shared_baseline import BaselinePool
from harness.state import write_json
from .writeback import read_gated


SEEDS = (20000, 20001, 20002)


def with_turns(suite, turns):
    raw = suite.model_dump(mode="json")
    raw["budget"]["stage_turns"] = raw["screen_turns"] = turns
    return Suite.model_validate(raw)


def diagnostic_suite(source, turns):
    if (source.purpose != "diagnosis" or source.mode != "po"
            or not (sequence.nested_validation(source) or source.model == "MulT-TTE")
            or len({c.partition.sha256 for c in source.cases}) != 1):
        raise ValueError("Expected a nested PO diagnosis suite with one outer partition")
    cases = [source.cases[0].model_copy(update=dict(seed=s, case_id=f"frozen-{s}")) for s in SEEDS]
    return with_turns(source.model_copy(update=dict(cases=cases)), turns)


def catalogs(folder, suite):
    paths = {"B": folder / "distilled.json", "C": folder / "evolved.json"}
    protocol = suite.training_protocol()
    for arm, path in paths.items():
        for entry in read_gated(path, include_references=True, allow_basic=arm == "B" or folder.name == "round-00"):
            scope = entry.scope
            if (entry.conditions.get("protocol_sha256") != protocol or
                    (scope.task, scope.dataset, scope.model, scope.city, scope.metric, scope.higher_is_better)
                    != (suite.task, suite.dataset, suite.model, suite.city, suite.metric_name, suite.higher_is_better)):
                raise ValueError(f"Incompatible training evidence in {path}")
    return paths


def discover(root):
    if not (root / "round-00").is_dir():
        matches = list(root.rglob("round-00"))
        if len(matches) != 1:
            raise ValueError("Specify one model's rounds directory containing round-00")
        root = matches[0].parent
    folders = sorted(p for p in root.glob("round-[0-9][0-9]") if p.is_dir())
    if not folders:
        raise ValueError("Missing frozen rounds")
    return folders


def summarize(report, suite, arm):
    cases = report["cases"]
    if (len(cases) != len(SEEDS) or {c["seed"] for c in cases} != set(SEEDS)
            or any(c["status"] != "done" or not c.get("validation_metrics")
                   or (arm == "A" and c["retrieval_hits"])
                   or len(c["po_trials"]) > suite.budget.stage_turns for c in cases)):
        raise ValueError(f"Incomplete or invalid frozen evaluation for arm {arm}")
    values = {str(c["seed"]): c["validation"] for c in cases}
    return dict(by_seed=values, mean=mean(values.values()), std=stdev(values.values()),
                train_calls=sum(c["physical_train_calls"] for c in cases))


def _shared_baseline_pool(target, suite):
    """Restore arm A's verified default baselines so B and C across rounds never retrain baseline."""
    pool = BaselinePool(share_po=False)
    marker = target / "baseline" / "A" / "checkpoint.json"
    if not marker.exists():
        return pool
    eval_dir = target / "baseline" / "A" / read_json(marker)["evaluation"]
    for case in suite.cases:
        seed_file = eval_dir / f"seed-{case.seed}.json"
        if seed_file.exists():
            saved = read_json(seed_file)
            if "baseline" in saved:
                pool.restore_baseline((case.partition.sha256, case.seed), saved["baseline"], target)
    return pool


def evaluate_round(args, source, folder, output, index):
    suite = diagnostic_suite(source, args.eval_search_turns)
    paths = catalogs(folder, suite)
    target = output / "frozen_eval"
    suite_path = target / "suite.json"
    raw = suite.model_dump(mode="json")
    if suite_path.exists() and read_json(suite_path) != raw:
        raise ValueError("Frozen evaluation suite changed")
    write_json(suite_path, raw)
    pool = _shared_baseline_pool(target, suite)
    result = {}
    for arm, memory in {"A": None, **paths}.items():
        # A has no round-dependent input. Cache it once, including its actual seed scores.
        directory = target / ("baseline" if arm == "A" else folder.name) / arm
        key = dict(suite=digest_json(raw), memory=digest_file(memory) if memory else None,
                   endpoint=digest_json(args.llm_base_url), device=args.gpu_id)
        saved = directory / "scores.json"
        if saved.exists():
            record = read_json(saved)
            if record["key"] != key:
                raise ValueError(f"Frozen inputs changed for {saved}")
        else:
            opts = Namespace(suite=suite_path, backend="real", data_root=args.data_root,
                gpu_id=args.gpu_id, version=INITIAL_POLICY.policy_version, mock_fault=None,
                llm_model=suite.llm_model, llm_base_url=args.llm_base_url,
                trajectory_policy=False, experience_retrieval=memory is not None,
                distilled_experiences=memory, compare_to=None, output_dir=directory,
                save_weights=True, parallel=args.parallel or 1, diagnosis_checkpoint=True,
                baseline_pool=pool, baseline_root=target)
            report, run = evaluate_suite(opts, INITIAL_POLICY)
            if memory and digest_file(memory) != key["memory"]:
                raise ValueError(f"Catalog changed during evaluation: {memory}")
            record = dict(key=key, report=str(run / "report.json"), **summarize(report, suite, arm))
            write_json(saved, record)
        result[arm] = record
    sign = 1 if suite.higher_is_better else -1
    gains = {f"{a}-{b}": {s: sign * (result[a]["by_seed"][s] - result[b]["by_seed"][s])
                          for s in result[a]["by_seed"]} for a, b in ("BA", "CA", "CB")}
    row = dict(round=index, arms=result, paired_gains=gains, reused_A=index > 0)
    write_json(target / folder.name / "comparison.json", row)
    rows = [read_json(target / f"round-{i:02d}" / "comparison.json") for i in range(index + 1)]
    write_json(target / "curve.json", dict(memory_version="30.10", metric=suite.metric_name,
        higher_is_better=suite.higher_is_better, split="shared_outer_validation", seeds=SEEDS,
        turns=suite.budget.stage_turns, rounds=rows))
    print("Frozen validation", index, {k: v["mean"] for k, v in result.items()}, flush=True)


def replay(args):
    folders = discover(args.reuse_rounds.resolve())
    source = Suite.model_validate(read_json(folders[0] / "suite.json"))
    suite = diagnostic_suite(source, args.eval_search_turns)
    hashes = {}
    for key in ("model", "dataset", "llm_model", "city", "task"):
        if getattr(args, key, None) and getattr(args, key) != getattr(source, key):
            raise ValueError(f"Archived {key} differs from the requested value")
    for i, folder in enumerate(folders):
        current = Suite.model_validate(read_json(folder / "suite.json"))
        if (folder.name != f"round-{i:02d}" or read_json(folder / "budget.json")["round"] != i
                or diagnostic_suite(current, args.eval_search_turns) != suite
                or current.budget != source.budget or set(SEEDS).intersection(c.seed for c in current.cases)):
            raise ValueError(f"Inconsistent or missing round: {folder}")
        paths = catalogs(folder, suite)
        hashes[folder.name] = {k: digest_file(p) for k, p in paths.items()}
        print(folder.name, {arm: len(read_json(path)["entries"]) for arm, path in paths.items()})
    print(suite.model, suite.dataset, suite.llm_model, "turns", source.budget.stage_turns,
          "->", suite.budget.stage_turns, "evaluation seeds", SEEDS)
    memory_budget = (getattr(args, "llm_extra_body", {}) or {}).get("token_budget", {}).get("inner_memory_tokens")
    if memory_budget is not None:
        body = dict(source.llm_extra_body)
        body["token_budget"] = dict(body.get("token_budget", {}), inner_memory_tokens=memory_budget)
        source = source.model_copy(update={"llm_extra_body": body})
        suite = diagnostic_suite(source, args.eval_search_turns)
    if args.check_rounds:
        if args.data_root:
            travel = suite.model == "MulT-TTE"
            adapter = porto if travel else sequence
            root = porto.source_dir(args.data_root) if travel else sequence.source_dir(args.data_root, suite)
            adapter.verify(root, suite)
            if (porto.fingerprint(root) if travel else sequence.fingerprint(root, suite.model)) != suite.data_sha256:
                raise ValueError("Data fingerprint differs from archive")
            print("Data fingerprint and outer validation partition verified")
        return 0
    if not args.data_root or not args.llm_base_url:
        raise ValueError("Provide --data-root and --llm-base-url or TRAJAGENT_LLM_BASE_URL")
    resume = getattr(args, "resume", None)
    output = resume.resolve() if resume else args.output_dir.resolve() / "memory-v30.10" / uuid4().hex
    if output.is_relative_to(folders[0].parent):
        raise ValueError("Output must be outside the source rounds")
    print(f"Replay: {output}", flush=True)
    manifest = dict(source=str(folders[0].parent), rounds=len(folders), catalogs=hashes,
                    memory_version="30.10", final_test_run=False, code=harness_source(),
                    suite=digest_json(suite.model_dump(mode="json")), endpoint=digest_json(args.llm_base_url),
                    device=args.gpu_id)
    if resume and read_json(output / "replay.json") != manifest:
        raise ValueError("Replay inputs differ from the previous run")
    write_json(output / "replay.json", manifest)
    for i, folder in enumerate(folders):
        if hashes[folder.name] != {k: digest_file(p) for k, p in catalogs(folder, suite).items()}:
            raise ValueError(f"Catalog changed after preflight: {folder}")
        evaluate_round(args, source, folder, output, i)
    return 0
