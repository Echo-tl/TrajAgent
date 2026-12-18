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
    names = ("MAE", "RMSE") if suite.model == "TrajBERT" else ("Acc@5",)
    metrics = {arm: {name: stats([values[seed][name] for seed in seeds]) for name in names}
               for arm, values in scores.items()}
    direction = 1 if suite.higher_is_better else -1
    gains = [direction * (scores["frozen"][s][suite.metric_name] -
                          scores["initial"][s][suite.metric_name]) for s in seeds]
    return dict(scores=scores, metrics=metrics, metric=suite.metric_name,
                paired_test_gain=stats(gains), memory="initial")


def evaluate(args):
    folder = args.workflow.resolve().parent
    result = read_json(args.workflow)
    if not result["completed"] or not result.get("freeze"):
        raise ValueError("Requires a completed frozen workflow.")
    if result.get("final_test_run") or (folder / "final").exists():
        raise ValueError("Final evaluation already started for this workflow.")

    def snapshot(name):
        obj = read_json(folder / (name + ".json"))
        if digest_json(obj) != result["freeze"][name]:
            raise ValueError(f"Changed snapshot: {name}")
        return obj

    protocol = snapshot("protocol")
    suite = Suite.model_validate(snapshot("final_suite"))
    travel = suite.model == "MulT-TTE"
    if travel:
        root = porto.source_dir(args.data_root)
        adapter = porto
        formal = protocol.get("porto_protocol") == porto_protocol() and "-formal-" in suite.suite_id
        seeds = set(porto_protocol()["seeds"]["final_test"])
        test = root / "test.npy"
    elif sequence.nested_validation(suite):
        adapter = sequence
        root = sequence.source_dir(args.data_root, suite)
        # Pilot sequence suites use only seed 10; formal evolution uses both seeds.
        evolve = read_json(folder / "evolve_suite.json")
        formal = (len(evolve["cases"]) == 8
                  and {case["seed"] for case in evolve["cases"]} == {10, 11}
                  and {case["partition"]["sha256"] for case in evolve["cases"]} ==
                      {digest_json(group) for group in sequence.partitions(root)["evolve"]}
                  and evolve == protocol["suites"][0])
        seeds = {100, 101, 102}
        name = "test.csv" if suite.model == "TrajGPT" else f"TrajBERT_{suite.dataset}_test.npz"
        test = root / name
    else:
        raise ValueError("Final evaluation requires MulT-TTE or a nested TrajBERT/TrajGPT workflow.")
    if (suite.purpose != "final_test" or not formal
            or {case.seed for case in suite.cases} != seeds or len(suite.cases) != len(seeds)
            or suite.model_dump(mode="json") != protocol["suites"][-1]
            or protocol["source"] != harness_source()
            or protocol["endpoint_hash"] != digest_json(args.llm_base_url)
            or adapter.fingerprint(root) != suite.data_sha256):
        raise ValueError("Final protocol, code, endpoint or data mismatch.")
    adapter.verify(root, suite)
    policies = {arm: OptimizerPolicy.model_validate(snapshot(arm + "_policy"))
                for arm in ("initial", "frozen")}
    if (policies["initial"].policy_version != result["initial_policy"]
            or policies["frozen"].policy_version != result["active_policy"]):
        raise ValueError("Policy version mismatch.")
    memory = folder / "initial_memory.json" if snapshot("initial_memory") is not None else None
    snapshot("frozen_memory")
    output = folder / "final"
    test_hash = digest_file(test)
    if travel:
        ids = [int(row[0]) for row in np.load(test, allow_pickle=True)]
        held = set(ids)
        if not ids or len(ids) != len(held) or any(
            int(row[0]) in held for name in ("train.npy", "val.npy")
            for row in np.load(root / name, allow_pickle=True)
        ):
            raise ValueError("Invalid or overlapping Porto test IDs.")
    output.mkdir(exist_ok=False)
    scores = {}
    for arm, policy in policies.items():
        options = argparse.Namespace(
            suite=folder / "final_suite.json", backend="real", data_root=args.data_root,
            gpu_id=protocol["device"], version=policy.policy_version, mock_fault=None,
            llm_model=suite.llm_model, llm_base_url=args.llm_base_url,
            experience_retrieval=True, distilled_experiences=memory,
            compare_to=None, output_dir=output / arm, save_weights=True, sealed_final=True)
        report, directory = evaluate_suite(options, policy)
        cases = report["cases"]
        if (len(cases) != len(suite.cases) or any(c["status"] != "done" for c in cases)
                or {c["seed"] for c in cases} != seeds
                or digest_file(test) != test_hash):
            raise ValueError(f"Invalid final evaluation: {directory}")
        scores[arm] = {c["seed"]: c["test_metrics"] for c in cases}
    summary = dict(summarize(scores) if travel else summarize_sequence(scores, suite), test_sha256=test_hash)
    write_json(output / "comparison.json", summary)
    write_json(args.workflow, {**result, "final_test_run": True, "final_comparison": "final/comparison.json"})
    print(summary)
    return summary


def main():
    load_dotenv_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--llm-base-url", default=os.environ.get("TRAJAGENT_LLM_BASE_URL"))
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
