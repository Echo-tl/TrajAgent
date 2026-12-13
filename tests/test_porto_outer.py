from types import SimpleNamespace

import numpy as np
import pytest

from eval_harness import porto
from eval_harness.runner import DEFAULT_SUITE
from harness.schemas import TaskSpec
from harness.state import write_json
from traj_rsi.calibration import seed_block
from traj_rsi.strategy import AcceptanceCriteria, check_suite_roles
from traj_rsi.workflow import prepare_suites
from traj_rsi.porto_final import evaluate


@pytest.fixture
def tmp_path():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    with TemporaryDirectory() as folder:
        yield Path(folder)


def test_porto_protocol(tmp_path):
    root = porto.source_dir(tmp_path)
    net = root / "network-porto"
    net.mkdir(parents=True)
    for name in ("edges_new_simplify", "nodes_new"):
        (net / f"porto_{name}.pkl").touch()
    np.save(root / "val.npy", np.arange(100).reshape(-1, 1))
    np.save(root / "train.npy", [[123]])
    task = TaskSpec(task="Travel_Time_Estimation", dataset="porto", city="Porto", model="MulT-TTE",
                    mode="po", metric_name="MAE", higher_is_better=False)
    args = SimpleNamespace(data_root=tmp_path, llm_model="offline", llm_tool_mode="auto",
                           llm_extra_body={}, pilot=False)
    diagnosis, selection, final = prepare_suites(args, task)
    check_suite_roles(diagnosis, selection, final)
    from traj_rsi.evolution import pilot_suite
    assert pilot_suite(diagnosis, 1).budget.sample_sequences == 10000
    assert selection.budget.sample_sequences == 20000
    assert {c.seed for c in selection.cases} == {20, 21}
    assert final.budget.sample_sequences is None and final.budget.epochs == 50
    assert [c.seed for c in final.cases] == [100, 101, 102]
    args.pilot = True
    quick = prepare_suites(args, task)
    assert quick[1].budget.sample_sequences == 1024
    assert pilot_suite(quick[0], 1).budget.epochs == 1
    assert selection.budget.epochs == 20 and selection.budget.timeout_seconds is None
    args.pilot, args.medium = False, True
    diag, select, seal = prepare_suites(args, task)
    assert select.budget.stage_turns == 3
    assert (diag.budget.sample_sequences, select.budget.epochs) == (10000, 10)
    assert pilot_suite(diag, 1).budget.sample_sequences == 5000
    assert pilot_suite(diag, 1).budget.epochs == 5
    assert seal.budget.sample_sequences is None
    groups = porto.partitions(root)
    assert len(groups["inner"]) == 60
    ids = groups["inner"] + sum(groups["diagnosis"] + groups["policy_selection"], [])
    assert sorted(ids) == list(range(100))
    np.save(root / "val.npy", np.arange(100)[::-1].reshape(-1, 1))
    assert groups == porto.partitions(root)
    with pytest.raises(ValueError, match="Unauthorized"):
        porto.verify(root, selection.model_copy(update={"cases": diagnosis.cases}))
    for gate in ("fixed", "noise_aware"):
        criteria = AcceptanceCriteria.model_validate_json(
            DEFAULT_SUITE.with_name(f"criteria_porto_{gate}.json").read_text())
        blocks = [seed_block(selection, criteria, "confirmation", i) for i in (1, 2)]
        assert not {c.seed for c in blocks[0].cases} & {c.seed for c in blocks[1].cases}
        porto.verify(root, blocks[0])
    np.save(root / "train.npy", [[13]])
    with pytest.raises(ValueError, match="overlap"):
        prepare_suites(args, task)


def test_unfinished_porto_cannot_open_test(tmp_path):
    path = tmp_path / "workflow.json"
    write_json(path, {"completed": False})
    with pytest.raises(ValueError, match="completed"):
        evaluate(SimpleNamespace(workflow=path))
    assert not (tmp_path / "final").exists()


def test_nested_train_and_paired_final():
    from traj_rsi.porto_final import summarize
    data = np.array([[i, [1]*(1+i%10), i*3] for i in range(200)], dtype=object)
    small = porto.train_subset(data, 50)
    large = porto.train_subset(data[::-1], 100)
    assert list(small[:, 0]) == list(large[:50, 0])
    assert len(set(large[:, 0])) == 100
    scores = {arm: {s: dict(MAE=s-delta, RMSE=s, MAPE=.1) for s in (100,101,102)}
              for arm, delta in (("initial",0), ("frozen",2))}
    summary = summarize(scores)
    assert summary["metrics"]["initial"]["MAE"]["std"] == 1
    assert summary["paired_mae_gain_seconds"] == {"mean": 2, "std": 0}


def test_porto_study_memory_and_diagnostics():
    from traj_rsi.porto_learning import study_memory, findings
    from traj_rsi.distill import distill
    from traj_rsi.writeback import gate
    from traj_rsi.diagnosis import identify_patterns
    from traj_rsi.__main__ import agent_report
    scope = dict(model="MulT-TTE", task="Travel_Time_Estimation", dataset="porto",
                 city="Porto", metric="MAE", higher_is_better=False)
    row = dict(suite_purpose="diagnosis", stage="optimize_po", scope=scope,
               partition_sha256="a", parent_config_sha256="parent", protocol_sha256="proto",
               effective_changes=[{"parameter":"lr", "before":.001, "after":.0005}],
               policy_version="v1", version="v1", llm_model="llm", turn=1, seed=10, run_id="r1",
               case_id="c1", exp_id="exp-002", step_id="po1", parent_exp_id="exp-001",
               outcome="improved", gain=10., validation=90., parent_validation=100.,
               baseline_validation=100., still_learning=True, snapshot_id="snap",
               training_started=True, repeats_step_id=None, experiment_log=None, tool="po")
    other = dict(row, run_id="r2", partition_sha256="b")
    rejection = dict(round_index=1, patch_id="p", changes={"skip_repeated_po":True}, status="rejected")
    memory = study_memory([row], [rejection])
    assert len(memory["temporary"]) == len(memory["rejected_patches"]) == 1
    assert not gate(distill([row]), llm_model="llm", min_mean_abs_gain=1)[0]
    assert not study_memory([row, other], [])["temporary"]
    assert gate(distill([row, other]), llm_model="llm", min_mean_abs_gain=1)[0]
    assert len(agent_report(identify_patterns([row, other])).findings) == 3
    bad = dict(other, gain=-10., validation=110., outcome="regressed")
    assert study_memory([bad], [])["regressions"]
    assert not study_memory([row, bad], [])["temporary"]
    assert any(k=="po_unstable" and hits for k,_,hits,_ in findings([row,bad]))
    assert any(k=="po_stalled" and hits for k,_,hits,_ in findings([bad,dict(bad,turn=2)]))
    for role in ("policy_selection","final_test",None):
        with pytest.raises(ValueError):
            study_memory([dict(row,suite_purpose=role)], [])
