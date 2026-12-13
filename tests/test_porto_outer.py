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
