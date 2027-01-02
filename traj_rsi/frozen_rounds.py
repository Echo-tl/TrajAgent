"""Read-only round diagnostics. No archive, proposer, writeback or sealed scoring."""
from argparse import Namespace
import json
from pathlib import Path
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
                efficiency=efficiency(cases, suite.higher_is_better, suite.budget.stage_turns),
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
    transfer = getattr(args, "transfer_from", None)
    paths = transfer_inputs(transfer, suite, folder) if transfer else catalogs(folder, suite)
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
    pairs = [("B", "A"), ("C", "A"), ("C", "B")]
    if "BG" in result:
        pairs.extend([("BG", "A"), ("BG", "B"), ("C", "BG")])
    gains = {f"{a}-{b}": {s: sign * (result[a]["by_seed"][s] - result[b]["by_seed"][s])
                          for s in result[a]["by_seed"]} for a, b in pairs}
    row = dict(round=index, arms=result, paired_gains=gains, reused_A=index > 0)
    if transfer:
        audit_transfer(output, suite, paths, result, gains)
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


def audit_transfer(output, suite, paths, result, gains):
    """Count source advice in the retrieval payload, not local hits or causal adoption."""
    arms, missing = {}, []
    for arm, record in result.items():
        by_seed = {}
        report = Path(record["report"])
        for case in read_json(report)["cases"]:
            trace = report.parent / "cases" / case["case_id"] / case["run_id"] / "trace.jsonl"
            examples = rules = hits = 0
            with trace.open(encoding="utf8") as stream:
                for line in stream:
                    event = json.loads(line)
                    if event["event"] != "experience_retrieval":
                        continue
                    n = len(event.get("transfer", []))
                    m = len(event.get("cognition", []))
                    examples += n
                    rules += m
                    hits += int(n + m > 0)
            seed = str(case["seed"])
            by_seed[seed] = dict(examples=examples, rules=rules, injected_turns=hits)
            if bool(hits) != (arm != "A"):
                missing.append(f"{arm}:{seed}")
        arms[arm] = dict(injection=by_seed, efficiency=record["efficiency"],
                         train_calls=record["train_calls"], validation=record["by_seed"])
    contrasts = {}
    for pair, values in gains.items():
        negative = [s for s, gain in values.items() if gain < 0]
        contrasts[pair] = dict(validation_gain_by_seed=values, mean_gain=mean(values.values()),
                               negative_seeds=negative, negative_rate=len(negative) / len(values))
    write_json(output / "transfer_report.json", dict(
        source=read_json(paths["B"])["transfer"]["source"], target=suite.dataset, model=suite.model,
        metric=suite.metric_name, higher_is_better=suite.higher_is_better, valid=not missing,
        injection_mismatches=missing, arms=arms, paired_validation=contrasts))
    if missing:
        raise ValueError(f"Transfer injection mismatch: {missing}. See transfer_report.json")


def transfer_inputs(root, target, folder):
    """Freeze both source catalogs as unverified advice. No target rows enter the source."""
    workflow = read_json(root / "workflow.json")
    if not workflow.get("completed") or workflow.get("pilot"):
        raise ValueError("Transfer requires a completed non-pilot diagnosis")

    def snapshot(key):
        data = read_json(root / (key + ".json"))
        if digest_json(data) != workflow["freeze"][key]:
            raise ValueError("Changed frozen transfer input: " + key)
        return data

    source = Suite.model_validate(snapshot("evolve_suite"))
    for key in ("task", "model", "metric_name", "higher_is_better", "training_algorithms", "cacsr_da"):
        if getattr(source, key) != getattr(target, key):
            raise ValueError("Incompatible transfer field: " + key)
    if (source.purpose != "diagnosis" or target.purpose != "diagnosis"
            or source.dataset == target.dataset or source.data_sha256 == target.data_sha256):
        raise ValueError("Transfer requires distinct source and target diagnosis datasets")
    arms = [("B", "distilled_memory")]
    if "distilled_gated_memory" in workflow.get("freeze", {}):
        arms.append(("BG", "distilled_gated_memory"))
    arms.append(("C", "frozen_memory"))
    paths = {}
    for arm, key in arms:
        data = snapshot(key)
        path = folder / (key + ".json")
        data["transfer"] = dict(source=source.dataset, target=target.dataset,
                                protocol=target.training_protocol(), city=target.city)
        write_json(path, data)
        for entry in read_gated(path, allow_basic=arm == "B", include_references=True):
            if (entry.scope.dataset != source.dataset or entry.scope.model != source.model
                    or entry.conditions.get("protocol_sha256") != source.training_protocol()):
                raise ValueError("Source evidence mismatch")
        paths[arm] = path
    return paths


def efficiency(cases, higher, turns):
    """Inner validation only. Carry forward the incumbent after early stopping."""
    curves = {}
    for case in cases:
        trials = case["po_trials"]
        if not trials or trials[0].get("parent_validation") is None:
            continue
        best = trials[0]["parent_validation"]
        curve = [best]
        for t in range(turns):
            score = trials[t].get("validation") if t < len(trials) else None
            if score is not None:
                best = (max if higher else min)(best, score)
            curve.append(best)
        curves[str(case["seed"])] = curve
    if len(curves) != len(cases) or not curves:
        return None
    values = [mean(column) for column in zip(*curves.values())]
    return dict(inner_best_at_k=values, by_seed=curves, mean_best=mean(values[1:]))
