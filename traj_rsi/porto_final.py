"""Explicit paired Porto final evaluation. No publication or memory updates."""
import argparse
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from eval_harness.porto import fingerprint, source_dir, verify, protocol as porto_protocol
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


def evaluate(args):
    folder = args.workflow.resolve().parent
    result = read_json(args.workflow)
    if not result["completed"] or not result.get("freeze"):
        raise ValueError("Requires a completed frozen Porto workflow.")
    def snapshot(name):
        obj = read_json(folder / (name + ".json"))
        if digest_json(obj) != result["freeze"][name]:
            raise ValueError(f"Changed snapshot: {name}")
        return obj

    protocol = snapshot("protocol")
    suite = Suite.model_validate(snapshot("final_suite"))
    root = source_dir(args.data_root)
    if (suite.model != "MulT-TTE" or suite.purpose != "final_test"
            or suite.model_dump(mode="json") != protocol["suites"][-1]
            or protocol["porto_protocol"] != porto_protocol()
            or "-formal-" not in suite.suite_id
            or protocol["source"] != harness_source()
            or protocol["endpoint_hash"] != digest_json(args.llm_base_url)
            or fingerprint(root) != suite.data_sha256):
        raise ValueError("Final protocol, code, endpoint or data mismatch.")
    verify(root, suite)
    policies = {arm: OptimizerPolicy.model_validate(snapshot(arm + "_policy"))
                for arm in ("initial", "frozen")}
    if (policies["initial"].policy_version != result["initial_policy"]
            or policies["frozen"].policy_version != result["active_policy"]):
        raise ValueError("Policy version mismatch.")
    memory = folder / "initial_memory.json" if snapshot("initial_memory") is not None else None
    output = folder / "final"
    output.mkdir(exist_ok=False)
    test = root / "test.npy"
    test_hash = digest_file(test)
    ids = [int(row[0]) for row in np.load(test, allow_pickle=True)]
    held = set(ids)
    if not ids or len(ids) != len(held) or any(
        int(row[0]) in held for name in ("train.npy", "val.npy")
        for row in np.load(root / name, allow_pickle=True)
    ):
        raise ValueError("Invalid or overlapping Porto test IDs.")
    scores = {}
    for arm, policy in policies.items():
        options = argparse.Namespace(
            suite=folder / "final_suite.json", backend="real", data_root=args.data_root,
            gpu_id=protocol["device"], version=policy.policy_version, mock_fault=None,
            llm_model=suite.llm_model, llm_base_url=args.llm_base_url,
            experience_retrieval=True, distilled_experiences=memory,
            compare_to=None, output_dir=output / arm, save_weights=True)
        report, directory = evaluate_suite(options, policy)
        cases = report["cases"]
        if (len(cases) != len(suite.cases) or any(c["status"] != "done" for c in cases)
                or {c["seed"] for c in cases} != set(porto_protocol()["seeds"]["final_test"])
                or digest_file(test) != test_hash):
            raise ValueError(f"Invalid final evaluation: {directory}")
        scores[arm] = {c["seed"]: c["test_metrics"] for c in cases}
    summary = dict(summarize(scores), test_sha256=test_hash)
    write_json(output / "comparison.json", summary)
    print(summary)


if __name__ == "__main__":
    load_dotenv_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--llm-base-url", default=os.environ.get("TRAJAGENT_LLM_BASE_URL"))
    evaluate(parser.parse_args())
