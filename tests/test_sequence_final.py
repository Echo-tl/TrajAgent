from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eval_harness import sequence
from eval_harness.runner import evaluate_suite
from eval_harness.suite import digest_json, harness_source
from harness.schemas import OptimizerPolicy, TaskSpec
from harness.state import write_json
from traj_rsi import final
from traj_rsi.evolution import save_suite_paths


@pytest.mark.parametrize("model", ["TrajBERT", "TrajGPT"])
@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize("ablation", [False, True])
def test_frozen_sequence_final(model, tmp_path, monkeypatch, ablation, isolated):
    bert = model == "TrajBERT"
    dataset = "porto" if bert else "geolife"
    task = TaskSpec(task="Trajectory_Recovery" if bert else "Trajectory_Generation",
                    model=model, dataset=dataset, city="Porto" if bert else "Beijing",
                    mode="po", metric_name="MAE" if bert else "Acc@5",
                    higher_is_better=not bert)
    data_root = tmp_path / "input_format"
    source = sequence.source_dir(data_root, task)
    source.mkdir(parents=True)
    if bert:
        np.savez(source / "TrajBERT_porto_train.npz", traj=np.zeros((80, 2, 4)))
        test_path = source / "TrajBERT_porto_test.npz"
    else:
        for split in ("train", "val"):
            lines = ["sequence_id,region_id,x,y,arrival_time,departure_time"]
            for i in range(8):
                lines += [f"{split}-{i},a,0,0,0,1", f"{split}-{i},b,1,1,2,3"]
            (source / f"{split}.csv").write_text("\n".join(lines))
        test_path = source / "test.csv"
    test_path.write_bytes(b"held-out")
    args = SimpleNamespace(data_root=data_root, pilot=False, llm_model="offline",
                           llm_tool_mode="auto", llm_extra_body={})
    suites = sequence.suites(args, task)
    if isolated:
        from traj_rsi.workflow import split_suites
        args.separate_evolve = True
        suites = split_suites(args, suites[0], suites[-1])
    workflow = tmp_path / "workflow"
    workflow.mkdir()
    save_suite_paths(workflow, suites)
    policies = {arm: OptimizerPolicy(policy_version=arm).model_dump(mode="json")
                for arm in ("initial", "frozen")}
    protocol = dict(suites=[suite.model_dump(mode="json") for suite in suites[1:]],
                    source=harness_source(), endpoint_hash=digest_json("example"), device=None)
    if isolated:
        protocol["diagnosis"] = suites[0].model_dump(mode="json")
    snapshots = dict(initial_policy=policies["initial"], frozen_policy=policies["frozen"],
                     initial_memory=None, frozen_memory={"entries": []}, protocol=protocol,
                     final_suite=suites[-1].model_dump(mode="json"))
    for name, value in snapshots.items():
        write_json(workflow / (name + ".json"), value)
    manifest = workflow / "workflow.json"
    write_json(manifest, dict(completed=True, final_test_run=False, initial_policy="initial",
                             active_policy="frozen",
                             freeze={name: digest_json(value) for name, value in snapshots.items()}))
    opts = SimpleNamespace(ablation=ablation, workflow=manifest, data_root=data_root, llm_base_url="example")
    with pytest.raises(ValueError, match="completed frozen workflow"):
        evaluate_suite(SimpleNamespace(suite=workflow / "final_suite.json", backend="real"))

    calls = []
    def fake_evaluate(options, policy):
        assert options.sealed_final and options.save_weights
        expected = workflow / "frozen_memory.json" if len(calls) >= 2 else None
        assert options.distilled_experiences == expected
        calls.append(policy.policy_version)
        value = 2.0 if bert else 0.5
        if policy.policy_version == "frozen":
            value = 1.0 if bert else 0.7
        metrics = {"MAE": value, "RMSE": value} if bert else {"Acc@5": value}
        return {"cases": [{"seed": seed, "status": "done", "test_metrics": metrics}
                          for seed in (100, 101, 102)]}, options.output_dir
    monkeypatch.setattr(final, "evaluate_suite", fake_evaluate)

    write_json(workflow / "frozen_policy.json", dict(policies["frozen"], system_guidance="changed"))
    with pytest.raises(ValueError, match="Changed snapshot"):
        final.evaluate(opts)
    assert not calls and not (workflow / "final").exists()
    write_json(workflow / "frozen_policy.json", policies["frozen"])

    result = final.evaluate(opts)
    assert calls == ["initial", "frozen"] * (2 if ablation else 1)
    if ablation:
        assert set(result["scores"]) == set("ABCD")
        assert result["paired_gains"]["D_vs_B"]["mean"] == 0
        assert result["paired_gains"]["D_vs_A"]["mean"] == pytest.approx(1.0 if bert else 0.2)
    else:
        assert result["paired_test_gain"]["mean"] == pytest.approx(1.0 if bert else 0.2)
    assert final.read_json(manifest)["final_test_run"] is True

    with pytest.raises(ValueError, match="already started"):
        final.evaluate(opts)
    assert calls == ["initial", "frozen"] * (2 if ablation else 1)


def test_only_winner_passed_to_sealed_inference(tmp_path):
    from harness.state import write_json
    from contextlib import nullcontext

    write_json(tmp_path / "summary.json", {"best_exp_id": "exp-002"})
    calls = []
    def run(*args, **kwargs):
        assert kwargs["train"] is False
        calls.append(final.read_json(tmp_path / "outer_request.json"))
    harness = SimpleNamespace(state=SimpleNamespace(root=tmp_path,
                               config=SimpleNamespace(gpu_id=None)),
                               runner=SimpleNamespace(gpu_lock=nullcontext, run=run))
    suite = SimpleNamespace(purpose="final_test", budget=SimpleNamespace(threads=1))
    case = SimpleNamespace(seed=100, partition=SimpleNamespace(user_ids=[-1]))
    sequence.score(harness, suite, case, tmp_path)
    assert calls[0]["experiments"] == ["exp-002"]
    assert calls[0]["final"] is True


@pytest.mark.parametrize("ablation, memory, expected", [
    (False, {"entries": [1]}, None), (True, None, None), (True, {"entries": [1]}, ["A", "C"])])
def test_unchanged_policy_skips_repeated_searches(tmp_path, monkeypatch, ablation, memory, expected):
    """The same policy is never searched twice. Only a changed memory still needs a comparison."""
    from harness.profile import load_catalog
    model = "TrajBERT"
    task = TaskSpec(model=model, dataset="porto", city="Porto", mode="po", metric_name="MAE",
                    higher_is_better=False, task=load_catalog()["models"][model]["task"])
    args = SimpleNamespace(data_root=tmp_path, pilot=False, llm_model="offline", llm_tool_mode="auto", llm_extra_body={})
    source = sequence.source_dir(tmp_path, task)
    source.mkdir(parents=True)
    np.savez(source / "TrajBERT_porto_train.npz", traj=np.zeros((100, 2, 4)))
    np.savez(source / "TrajBERT_porto_test.npz", traj=np.zeros((10, 2, 4)))
    suites = sequence.suites(args, task)
    folder = tmp_path / "workflow"
    save_suite_paths(folder, suites)
    policy = OptimizerPolicy(policy_version="same").model_dump(mode="json")
    protocol = dict(suites=[s.model_dump(mode="json") for s in suites[1:]], source=harness_source(),
                    endpoint_hash=digest_json("example"), device=None)
    snapshots = dict(initial_policy=policy, frozen_policy=policy, initial_memory=None, frozen_memory=memory,
                     protocol=protocol, final_suite=suites[-1].model_dump(mode="json"))
    for name, value in snapshots.items():
        write_json(folder / (name + ".json"), value)
    write_json(folder / "workflow.json", dict(
        completed=True, final_test_run=False, initial_policy="same", active_policy="same",
        freeze={name: digest_json(value) for name, value in snapshots.items()}))
    arms = []

    def fake(options, _):
        arms.append(options.output_dir.name)
        return {"cases": [{"seed": s, "status": "done", "test_metrics": {"MAE": len(arms)}}
                          for s in (100, 101, 102)]}, options.output_dir
    monkeypatch.setattr(final, "evaluate_suite", fake)
    result = final.evaluate(SimpleNamespace(ablation=ablation, workflow=folder / "workflow.json",
                                            data_root=tmp_path, llm_base_url="example"))
    if expected is None:
        assert result == {"skipped": "unchanged_policy"} and not arms and not (folder / "final").exists()
    else:
        assert arms == expected and result["reused_arms"] == {"B": "A", "D": "C"}
        assert result["paired_gains"]["B_vs_A"]["mean"] == 0 and result["paired_gains"]["C_vs_A"]["mean"] == -1
