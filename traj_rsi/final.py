"""Paired final evaluation of frozen policies without publication or memory updates."""
import argparse
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from eval_harness import porto, sequence
from eval_harness.porto import protocol as porto_protocol
from eval_harness.runner import evaluate_suite
from eval_harness.suite import Suite, digest_file, digest_json, harness_source
from harness.llm_provider import load_dotenv_file
from harness.policy_registry import read_json
from harness.schemas import OptimizerPolicy
from harness.state import write_json


def memory_rates(cases):
    steps = [step for case in cases for step in case.get("experience_steps", [])]
    result = {}
    for mode in ("all", "standard", "verified", "advisory", "reference", "weak_reference",
                 "interaction", "interaction_local", "conditional"):
        hits = exposures = adopted = wins = 0
        for step in steps:
            links = [link for link in step.get("links", [])
                     if mode == "all" or link.get("memory_mode", "standard") == mode]
            modes = step.get("memory_modes", ["standard"] * len(step["injected"]))
            count = len(modes) if mode == "all" else modes.count(mode)
            hits += bool(count)
            exposures += count
            for link in links:
                if link["agent_cited"] and link["action_matches"] and link["validation_gain"] is not None:
                    adopted += 1
                    wins += link["validation_gain"] > 0
        result[mode] = dict(turns=len(steps), hits=hits, exposures=exposures, adopted=adopted,
                            wins=wins, hit_rate=hits / len(steps) if steps else None,
                            adoption_rate=adopted / exposures if exposures else None,
                            win_rate=wins / adopted if adopted else None)
    return result


def summarize(scores):
    seeds = porto_protocol()["seeds"]["final_test"]
    def stats(values):
        return {"mean": mean(values), "std": stdev(values)}
    metrics = {arm: {m: stats([values[s][m] for s in seeds]) for m in ("MAE", "RMSE", "MAPE")}
               for arm, values in scores.items()}
    gains = [scores["initial"][s]["MAE"] - scores["frozen"][s]["MAE"] for s in seeds]
    return dict(scores=scores, metrics=metrics, paired_mae_gain_seconds=stats(gains),
                mae_gain_seconds=mean(gains), memory="initial")


def summarize_sequence(scores, suite):
    seeds = sorted(case.seed for case in suite.cases)
    def stats(values):
        return {"mean": mean(values), "std": stdev(values)}
    names = ("MAE", "RMSE") if suite.model in ("TrajBERT", "DSTPP") else (suite.metric_name,)
    metrics = {arm: {name: stats([values[seed][name] for seed in seeds]) for name in names}
               for arm, values in scores.items()}
    direction = 1 if suite.higher_is_better else -1
    gains = [direction * (scores["frozen"][s][suite.metric_name] -
                          scores["initial"][s][suite.metric_name]) for s in seeds]
    return dict(scores=scores, metrics=metrics, metric=suite.metric_name,
                paired_test_gain=stats(gains), memory="initial")


def curve_summary(cases, suite):
    """Integrate each seed's test curve on the original metric scale."""
    turns = suite.budget.stage_turns
    by_seed = {}
    for case in cases:
        points = case["search_curve"]
        values = [point["test"] for point in points]
        if len(values) != turns or values[-1] != case["test_metrics"][suite.metric_name]:
            raise ValueError("Search curve does not match the final metric")
        row = {f"Best@{k}": value for k, value in enumerate(values, 1)}
        if turns > 1:
            row["AUC"] = sum((a + b) / 2 for a, b in zip(values, values[1:]))
            row["normalized_AUC"] = row["AUC"] / (turns - 1)
        by_seed[case["seed"]] = row
    stats = {}
    for key in next(iter(by_seed.values())):
        samples = [row[key] for row in by_seed.values()]
        stats[key] = dict(mean=mean(samples), std=stdev(samples))
    return dict(metric=suite.metric_name, higher_is_better=suite.higher_is_better,
                by_seed=by_seed, stats=stats)


def ablation_summary(scores, suite):
    """Compute paired gains with positive values always denoting improvement."""
    direction = 1 if suite.higher_is_better else -1
    metric = suite.metric_name
    comparisons = {}
    if set(scores) == {"A", "B", "C"}:
        pairs = (("A", "B"), ("A", "C"), ("B", "C"))
    elif set(scores) == {"A", "B", "BG", "C"}:
        pairs = (("A", "B"), ("A", "BG"), ("A", "C"), ("B", "BG"), ("B", "C"), ("BG", "C"))
    else:
        pairs = (("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D"))
    for left, right in pairs:
        gains = {seed: direction * (scores[right][seed][metric] - row[metric])
                 for seed, row in scores[left].items()}
        comparisons[f"{right}_vs_{left}"] = dict(by_seed=gains, mean=mean(gains.values()),
                                                   std=stdev(gains.values()))
    metrics = {}
    for arm, rows in scores.items():
        metrics[arm] = {}
        for name in next(iter(rows.values())):
            values = [v[name] for v in rows.values()]
            metrics[arm][name] = dict(mean=mean(values), std=stdev(values))
    return dict(metric=metric, scores=scores, metrics=metrics, paired_gains=comparisons)


def workflow_source():
    root = Path(__file__).resolve().parents[1]
    return digest_json({p.relative_to(root).as_posix(): digest_json(p.read_text("utf8"))
                        for sub in ("traj_rsi", "eval_harness") for p in (root / sub).glob("*.py")})


def _verify_transfer_memories(folder, protocol, suite, arms, memories):
    """Verify source transfer catalogs can inject into the target final suite before opening test."""
    if not protocol.get("transfer_from"):
        return
    from types import SimpleNamespace
    from harness.cognition import transfer_advice
    from harness.experience import ExperienceMemory
    from harness.schemas import Stage

    probe = SimpleNamespace(
        stage=Stage.OPTIMIZE_PO, dataset=suite.dataset, city=suite.city, model=suite.model,
        task=suite.task, metric=suite.metric_name, higher_is_better=suite.higher_is_better,
        protocol_sha256=suite.training_protocol(),
    )
    for arm, (_, memory_key) in arms.items():
        if arm == "A":
            continue
        raw = memories[memory_key]
        if not raw or not raw.get("transfer"):
            raise ValueError(f"Missing transfer metadata in frozen memory for final arm {arm}.")
        store = ExperienceMemory()
        store.import_distilled(folder / (memory_key + "_memory.json"))
        rules, examples = transfer_advice(store, probe, parent=None)
        if not rules and not examples:
            raise ValueError(f"No injectable source transfer memory for final arm {arm}.")
        if arm == "C" and raw.get("cognition") and not rules:
            raise ValueError("Source cognition rules failed transfer validation for final arm C.")


def evaluate(args):
    folder = args.workflow.resolve().parent
    result = read_json(args.workflow)
    if not result["completed"] or not result.get("freeze"):
        raise ValueError("Requires a completed frozen workflow.")
    resume = bool(getattr(args, "resume", False))
    if result.get("final_test_run") or ((folder / "final").exists() and not resume):
        raise ValueError("Final evaluation already started for this workflow.")

    def snapshot(name):
        obj = read_json(folder / (name + ".json"))
        if digest_json(obj) != result["freeze"][name]:
            raise ValueError(f"Changed snapshot: {name}")
        return obj

    protocol = snapshot("protocol")
    checkpoint = protocol.get("memory_version") == "30.10"
    if resume and not checkpoint:
        raise ValueError("Only V30.10 final checkpoints can be resumed.")
    if checkpoint and "workflow_hash" in protocol and protocol["workflow_hash"] != workflow_source():
        raise ValueError("Changed workflow code since diagnosis.")
    v30 = protocol.get("memory_version") in (30, "30.1", "30.2", "30.3", "30.4", "30.5", "30.6", "30.7", "30.8", "30.9", "30.10")
    if v30 and result.get("pilot"):
        raise ValueError("Pilot runs cannot open the sealed test.")
    suite = Suite.model_validate(snapshot("final_suite"))
    travel = suite.model == "MulT-TTE"
    if travel:
        root = porto.source_dir(args.data_root)
        adapter = porto
        formal = protocol.get("porto_protocol") == porto_protocol() and "-formal-" in suite.suite_id
        seeds = set(porto_protocol()["seeds"]["final_test"])
        test = root / "test.npy"
        test_files = [test]
    elif sequence.nested_validation(suite):
        adapter = sequence
        root = sequence.source_dir(args.data_root, suite)
        formal = True
        seeds = {100, 101, 102}
        test_files = sequence.held_out_files(root, suite.model, suite.dataset)
    else:
        raise ValueError("Final evaluation requires MulT-TTE or a nested sequence workflow.")
    isolated = "diagnosis" in protocol
    evolve = read_json(folder / ("selection_suite.json" if isolated else "evolve_suite.json"))
    outer, = (porto.partitions(root) if travel else sequence.partitions(root, suite.model))["evolve"]
    if isolated:
        diagnosis = read_json(folder / "diagnosis_suite.json")
        formal = (formal and diagnosis == protocol["diagnosis"] and evolve["purpose"] == "policy_selection"
                  and diagnosis["purpose"] == "diagnosis" and len(diagnosis["cases"]) == 3
                  and all(c["partition"]["user_ids"] == outer[:len(outer)//2] for c in diagnosis["cases"]))
        outer = outer[len(outer)//2:]
    formal = (formal and evolve == protocol["suites"][0] and len(evolve["cases"]) == 3
              and {case["seed"] for case in evolve["cases"]} == {10, 11, 12}
              and all(case["partition"]["sha256"] == digest_json(outer)
                      and case["partition"]["user_ids"] == outer for case in evolve["cases"]))
    if (suite.purpose != "final_test" or not formal
            or {case.seed for case in suite.cases} != seeds or len(suite.cases) != len(seeds)
            or suite.model_dump(mode="json") != protocol["suites"][-1]
            or protocol["source"] != harness_source()
            or protocol["endpoint_hash"] != digest_json(args.llm_base_url)
            or (adapter.fingerprint(root) if travel else sequence.fingerprint(root, suite.model)) != suite.data_sha256):
        raise ValueError("Final protocol, code, endpoint or data mismatch.")
    adapter.verify(root, suite)
    policies = {arm: OptimizerPolicy.model_validate(snapshot(arm + "_policy"))
                for arm in ("initial", "frozen")}
    if (policies["initial"].policy_version != result["initial_policy"]
            or policies["frozen"].policy_version != result["active_policy"]):
        raise ValueError("Policy version mismatch.")
    memories = {key: snapshot(key + "_memory") for key in policies}
    v1 = protocol.get("trajectory_policy") in ("v1", "v29")
    ablation = v30 or v1 or getattr(args, "ablation", False)
    arms = {"initial": ("initial", "initial"), "frozen": ("frozen", "initial")}
    if ablation:
        arms = {"A": ("initial", "initial"), "B": ("frozen", "initial"),
                "C": ("initial", "frozen"), "D": ("frozen", "frozen")}
    same_policy = policies["initial"] == policies["frozen"]
    same_memory = ((memories["initial"] or {}).get("entries", []) == (memories["frozen"] or {}).get("entries", []))
    if v1:
        same_memory = not (memories["frozen"] or {}).get("entries")
    automatic = getattr(args, "automatic", False)
    if not v30 and not automatic and not v1 and same_policy and (same_memory or not ablation):
        print("Final evaluation skipped: the policy did not change"
              + (" and neither did the memory." if ablation else ". Use --ablation to test the memory."))
        return {"skipped": "unchanged_policy"}
    # Identical arms would only repeat the same search, so they share one evaluation.
    reused = {"B": "A", "D": "C"} if ablation and same_policy else {}
    if automatic and ablation and not v1 and memories["initial"] == memories["frozen"]:
        reused.update(C="A", D="A" if same_policy else "B")
    if v30:
        if not same_policy or memories["initial"] is not None:
            raise ValueError("V30 requires a fixed optimizer and a clean baseline.")
        memories["distilled"] = snapshot("distilled_memory")
        if "distilled_gated_memory" in result["freeze"]:
            memories["distilled_gated"] = snapshot("distilled_gated_memory")
            arms = {arm: ("initial", name) for arm, name in
                    (("A", "initial"), ("B", "distilled"), ("BG", "distilled_gated"), ("C", "frozen"))}
        else:
            arms = {arm: ("initial", name) for arm, name in
                    (("A", "initial"), ("B", "distilled"), ("C", "frozen"))}
        reused = {}
        same_memory = memories["distilled"]["entries"] == memories["frozen"]["entries"]
    is_transfer = bool(protocol.get("transfer_from"))
    if v30 and is_transfer:
        _verify_transfer_memories(folder, protocol, suite, arms, memories)
    output = folder / "final"
    def held_out_hash():
        if len(test_files) == 1:
            return digest_file(test_files[0])
        return digest_json({path.name: digest_file(path) for path in test_files})

    test_hash = held_out_hash()
    if travel:
        ids = [int(row[0]) for row in np.load(test, allow_pickle=True)]
        held = set(ids)
        if not ids or len(ids) != len(held) or any(
            int(row[0]) in held for name in ("train.npy", "val.npy")
            for row in np.load(root / name, allow_pickle=True)
        ):
            raise ValueError("Invalid or overlapping Porto test IDs.")
    output.mkdir(exist_ok=resume)
    scores = {}
    plan = {arm: dict(policy=p, memory=m) for arm, (p, m) in arms.items()}
    if v30:
        for arm in plan:
            plan[arm]["experience_retrieval"] = arm != "A"
    if v1:
        for arm, item in plan.items():
            item.update(memory="disabled" if arm in ("A", "B") else "frozen",
                        experience_retrieval=arm in ("C", "D"))
    identity = digest_json(dict(freeze=result["freeze"], test=test_hash, plan=plan, reused=reused))
    marker = output / "checkpoint.json"
    if checkpoint:
        if marker.exists():
            if read_json(marker)["identity"] != identity:
                raise ValueError("Incompatible final checkpoint")
        else:
            if any(output.iterdir()):
                raise ValueError("Missing final checkpoint. Cannot safely resume existing scores.")
            write_json(marker, dict(identity=identity))
    write_json(output / "plan.json", plan)
    for arm, (policy_key, memory_key) in arms.items():
        if arm in reused:
            continue
        policy = policies[policy_key]
        memory = folder / (memory_key + "_memory.json") if memories[memory_key] is not None else None
        if snapshot(memory_key + "_memory") != memories[memory_key]:
            raise ValueError("Memory changed during final evaluation.")
        options = argparse.Namespace(
            suite=folder / "final_suite.json", backend="real", data_root=args.data_root,
            gpu_id=protocol["device"], version=policy.policy_version, mock_fault=None,
            llm_model=suite.llm_model, llm_base_url=args.llm_base_url,
            trajectory_policy=v1, experience_retrieval=plan[arm].get("experience_retrieval", True),
            distilled_experiences=None if v1 and arm in ("A", "B") else memory,
            search_curve=protocol.get("memory_version") in ("30.5", "30.6", "30.7", "30.8", "30.9", "30.10"),
            compare_to=None, output_dir=output / arm, save_weights=True, sealed_final=True,
            final_checkpoint=checkpoint)
        directory = options.output_dir
        completed = directory / "completed.json"
        if checkpoint and completed.exists():
            saved = read_json(completed)
            cases = saved["cases"]
            if saved["digest"] != digest_json([identity, arm, cases]):
                raise ValueError(f"Invalid completed arm: {arm}")
        else:
            report, directory = evaluate_suite(options, policy)
            cases = report["cases"]
        if not options.experience_retrieval and any(c["retrieval_hits"] for c in cases):
            raise ValueError("Unexpected retrieval in a memory-disabled final arm.")
        if is_transfer and options.experience_retrieval:
            for case in cases:
                steps = case.get("experience_steps", [])
                injected_transfer = sum(
                    step.get("transfer_count", 0) + len(step.get("cognition", [])) for step in steps
                )
                if injected_transfer <= 0:
                    raise ValueError(f"Source transfer memory was not injected for final arm {arm}, seed {case['seed']}.")
        if (len(cases) != len(suite.cases) or any(c["status"] != "done" for c in cases)
                or {c["seed"] for c in cases} != seeds
                or held_out_hash() != test_hash):
            raise ValueError(f"Invalid final evaluation: {directory}")
        if v1 or v30:
            if snapshot(memory_key + "_memory") != memories[memory_key]:
                raise ValueError("Memory changed during final evaluation.")
            if checkpoint and not completed.exists():
                write_json(completed, dict(cases=cases, digest=digest_json([identity, arm, cases])))
            if protocol.get("memory_version") in ("30.4", "30.5", "30.6", "30.7", "30.8", "30.9", "30.10"):
                plan[arm]["memory_rates"] = memory_rates(cases)
            if options.search_curve:
                plan[arm]["search_curve"] = curve_summary(cases, suite)
            if is_transfer:
                plan[arm]["transfer_injections"] = {
                    str(c["seed"]): {
                        "examples": sum(step.get("transfer_count", 0) for step in c.get("experience_steps", [])),
                        "cognition": sum(len(step.get("cognition", [])) for step in c.get("experience_steps", [])),
                    }
                    for c in cases
                }
                plan[arm]["distilled_injections"] = {
                    str(c["seed"]): (
                        plan[arm]["transfer_injections"][str(c["seed"])]["examples"]
                        + plan[arm]["transfer_injections"][str(c["seed"])]["cognition"]
                    )
                    for c in cases
                }
            else:
                plan[arm]["distilled_injections"] = {
                    str(c["seed"]): sum(len(ctx.get("selected_ids", [])) for ctx in c.get("policy_contexts", []))
                    for c in cases}
        scores[arm] = {c["seed"]: c["test_metrics"] for c in cases}
    for arm, original in reused.items():
        scores[arm] = scores[original]
        if "memory_rates" in plan[original]:
            plan[arm]["memory_rates"] = plan[original]["memory_rates"]
        if v1:
            plan[arm]["distilled_injections"] = plan[original]["distilled_injections"]
    if ablation:
        if v30:
            write_json(output / "plan.json", plan)
        summary = ablation_summary(scores, suite)
        summary["arms"] = plan
        if v1 or v30:
            mem_arms = tuple(arm for arm in ("B", "BG", "C") if arm in plan) if v30 else ("C", "D")
            summary["paired_memory_seeds"] = sorted(seed for seed in seeds if all(
                plan[arm]["distilled_injections"][str(seed)] for arm in mem_arms))
        summary.update(same_policy=same_policy, same_memory_entries=same_memory, reused_arms=reused)
    else:
        summary = summarize(scores) if travel else summarize_sequence(scores, suite)
    summary["test_sha256"] = test_hash
    write_json(output / "comparison.json", summary)
    write_json(args.workflow, {**result, "final_test_run": True, "final_comparison": "final/comparison.json"})
    print(summary)
    return summary


def main():
    load_dotenv_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true",
                        help="Legacy four-arm evaluation. V30 selects arms from frozen snapshots.")
    parser.add_argument("--workflow", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted V30.10 final evaluation.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--llm-base-url", default=os.environ.get("TRAJAGENT_LLM_BASE_URL"))
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
