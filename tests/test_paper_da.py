import csv
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from eval_harness.mock_env import MockBackend
from eval_harness.suite import Suite
from harness.libcity_data import augment_training_sessions, split_sessions
from harness.llm_provider import ToolCall
from harness.orchestrator import BACKENDS, HarnessOrchestrator
from harness.profile import load_profile
from harness.schemas import (
    LEGACY_DA_OPERATOR_NAMES, PAPER_DA_OPERATOR_NAMES, OptimizerPolicy, PaperAugmentationArgs, RunConfig, TaskSpec,
    augmentation_args, da_operator_names,
)
from harness.selection import ROOT, read_json
from harness.state import write_json
from UniEnv.etc.settings import AUG_LIST


LIBRARY = ROOT / "UniEnv/model_lib/libcity"
POLICIES = ROOT / "eval_harness/policies"


@pytest.fixture
def scratch():
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


@pytest.fixture
def trajectories(scratch):
    config = read_json(LIBRARY / "config/data/TrajectoryDataset.json")
    config.update(train_rate=0.6, eval_rate=0.2, num_workers=0, batch_size=4, evaluate_method="all", distance_upper=1,
                  dataset="foursquare", city="NewYork")
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    sessions = {}
    for user in (1, 2):
        sessions[str(user)] = [
            [[index * 6 + pos, "trajectory", (start + timedelta(days=index, minutes=2 * pos)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"), user, user * 100 + (0 if index < 6 else index * 6) + pos]
             for pos in range(6)]
            for index in range(10)
        ]
    source = scratch / "original" / "1000_1000.json"
    write_json(source, sessions)
    return source, sessions, config


def test_default_exposes_paper_ten_and_explicit_legacy_policy_exposes_five():
    paper = OptimizerPolicy.model_validate(read_json(POLICIES / "da-paper10-v1.json"))
    legacy = OptimizerPolicy.model_validate(read_json(POLICIES / "da-legacy5-v1.json"))
    assert PAPER_DA_OPERATOR_NAMES == tuple(AUG_LIST)
    default_policy = OptimizerPolicy(policy_version="po-only-guard", max_effective_changes=1)
    for active, names in ((None, PAPER_DA_OPERATOR_NAMES), (default_policy, PAPER_DA_OPERATOR_NAMES),
                          (paper, PAPER_DA_OPERATOR_NAMES), (legacy, LEGACY_DA_OPERATOR_NAMES)):
        assert da_operator_names(active) == names
        assert augmentation_args(active).model_json_schema()["properties"]["operator"]["enum"] == list(names)
    with pytest.raises(ValueError, match="operator"):
        augmentation_args(None)(operator="Ti-delete")
    with pytest.raises(ValueError, match="either"):
        OptimizerPolicy(policy_version="mixed", allowed_da_operators=("Ti-delete", "Ti-mask"))
    with pytest.raises(ValueError, match="only used"):
        PaperAugmentationArgs(operator="Ti-mask", subset_split_n_times=2)


def test_default_run_executes_paper_operator_and_records_pool(monkeypatch, scratch):
    suite = Suite.model_validate(read_json(ROOT / "eval_harness/foursquare_nyc_joint76_repeatability.json"))
    profile, model = load_profile(suite.task, suite.dataset, suite.model)
    task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model, mode="da",
                    metric_name=suite.metric_name, higher_is_better=suite.higher_is_better)
    config = RunConfig(python=Path(sys.executable), formatted_input=scratch / "mock.csv", runs_dir=scratch,
                       fixed_partition=suite.cases[0].partition)

    class MaskProvider:
        def complete(self, messages, tools, turn, timeout):
            tool = next(item for item in tools if item["name"] == "try_augmentation")
            assert tool["parameters"]["properties"]["operator"]["enum"] == list(PAPER_DA_OPERATOR_NAMES)
            return ToolCall("try_augmentation", {"operator": "Ti-mask"})

    monkeypatch.setitem(BACKENDS, "fixture", lambda state, *_: MockBackend(state, None, model))
    run = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, MaskProvider())
    output = run.run()
    assert read_json(output / "summary.json")["da_operators"] == list(PAPER_DA_OPERATOR_NAMES)
    assert run.state.records[-1].augmentation["operator"] == "Ti-mask"
    assert run.state.records[-1].status == "success"


@pytest.mark.parametrize("operator", PAPER_DA_OPERATOR_NAMES)
def test_paper_operators_preserve_partitions_and_repeat_exactly(trajectories, scratch, operator):
    source, sessions, config = trajectories
    first = scratch / "first.json"
    second = scratch / "second.json"
    action = PaperAugmentationArgs(operator=operator, length=4, ratio=0.34)
    for destination in (first, second):
        result = augment_training_sessions(source, destination, action, config, seed=143)
        assert result.data["changed_sessions"] > 0
    assert first.read_bytes() == second.read_bytes()
    generated = read_json(first)
    subsets = generated["training_subsets"] if operator == "subset-split" else {}
    augmented = generated["sessions"] if subsets else generated
    original = {user: split_sessions(items, config) for user, items in sessions.items()}
    train_pois = {point[4] for train, _, _ in original.values() for session in train for point in session}
    for user, items in augmented.items():
        before, validation, test = original[user]
        after, got_validation, got_test = split_sessions(items, config)
        assert len(after) == len(before)
        assert (got_validation, got_test) == (validation, test)
        user_pois = {point[4] for session in before for point in session}
        for old, new in zip(before, after):
            actual = {point[4] for point in new}
            assert actual <= train_pois
            assert [point[2] for point in new] == sorted(point[2] for point in new)
            if operator.endswith("unvisited"):
                assert actual - {point[4] for point in old} <= train_pois - user_pois
            elif operator.endswith("memorybased"):
                assert actual <= user_pois
            if operator == "Ti-mask":
                assert [point[4] for point in new] == [point[4] for point in old]
                assert any(point[-1] == {"mask_input": True} for point in new)
        for index, views in subsets.get(user, {}).items():
            assert 0 < int(index) < len(before)
            assert len(views) == 2
            for view in views:
                assert config["min_session_len"] <= len(view) < len(before[int(index)])
                assert all(point in before[int(index)] for point in view)


@pytest.mark.parametrize("operator", ["Ti-mask", "subset-split"])
def test_libcity_encodes_paper_views_as_training_only(monkeypatch, trajectories, scratch, operator):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(LIBRARY.parent))
    from UniEnv.etc import settings
    from libcity.data.dataset.trajectory_dataset import TrajectoryDataset
    from libcity.model.trajectory_loc_prediction.DeepMove import DeepMove

    # Load the actual DeepMove encoder without optional dependencies of unrelated encoders.
    name = "libcity.data.dataset.trajectory_encoder"
    encoders = ModuleType(name)
    encoders.__path__ = [str(LIBRARY / "data/dataset/trajectory_encoder")]
    monkeypatch.setitem(sys.modules, name, encoders)
    from libcity.data.dataset.trajectory_encoder.standard_trajectory_encoder import StandardTrajectoryEncoder

    encoders.StandardTrajectoryEncoder = StandardTrajectoryEncoder
    source, sessions, config = trajectories
    monkeypatch.setattr(settings, "PROCESS_DATA_INPUT_PATH", str(scratch))
    geo = scratch / "libcity/foursquare_NewYork/foursquare_NewYork.geo"
    geo.parent.mkdir(parents=True)
    unique_pois = sorted({point[4] for items in sessions.values() for session in items for point in session})
    with geo.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([["geo_id", "coordinates"], *[
            [poi, json.dumps([float(poi) / 100, 1.0])] for poi in unique_pois
        ]])

    def load(path):
        args = SimpleNamespace(input_session_path=str(path.parent), aug_name=path.stem, use_aug=True)
        dataset = TrajectoryDataset(args, config)
        return dataset, dataset.get_data()[0]

    baseline, _ = load(source)
    artifact = scratch / operator / source.name
    augment_training_sessions(source, artifact, PaperAugmentationArgs(operator=operator, ratio=0.35),
                              config, seed=15)
    experimental, train_loader = load(artifact)
    original = baseline.data["encoded_data"]
    modified = experimental.data["encoded_data"]
    for user in original:
        assert original[user][1:] == modified[user][1:]
        if operator == "Ti-mask":
            mask = experimental.get_data_feature()["loc_mask"]
            assert [trace[4] for trace in original[user][0]] == [trace[4] for trace in modified[user][0]]
            assert any(mask in trace[0] or mask in trace[2] for trace in modified[user][0])
        else:
            assert len(modified[user][0]) > len(original[user][0])

    defaults = read_json(LIBRARY / "config/model/traj_loc_pred/DeepMove.json")
    defaults.update(device=torch.device("cpu"), evaluate_method="all", hidden_size=8, loc_emb_size=8, tim_emb_size=4)
    model = DeepMove(defaults, experimental.get_data_feature())
    batch = next(iter(train_loader))
    batch.to_tensor(torch.device("cpu"))
    loss = model.calculate_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
