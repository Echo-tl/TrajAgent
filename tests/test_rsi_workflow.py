import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import pytest

import legacy_cli as cli
from eval_harness.mock_env import MockBackend
from eval_harness.runner import evaluate_suite
from harness.experience import ExperienceMemory
from harness.llm_provider import ToolCall
from harness.context import build_context
from harness.libcity_data import training_profile
from harness.schemas import Stage, TaskSpec, OptimizerPolicy, effective_mode
from traj_rsi.proposer import training_evidence
from harness.skill_manager import stage_knowledge
from traj_rsi import workflow
from traj_rsi.distill import distill


def task():
    return TaskSpec(task="Next_Location_Prediction", dataset="foursquare", city="NewYork",
                    model="DeepMove", mode="joint", metric_name="Recall@5", higher_is_better=True)


@pytest.mark.parametrize("purpose", ["final_test", "post_release", "policy_selection", None])
def test_reserved_evidence_blocked_before_catalog_read(purpose):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "state.json").write_text(json.dumps({"config": {"evaluation_purpose": purpose}}))
        (root / "experience_memory.json").write_text("invalid")
        with pytest.raises(ValueError, match="Reserved"):
            ExperienceMemory().import_run(root)
        with pytest.raises(ValueError, match="Reserved"):
            distill([{"suite_purpose": purpose}])


def test_phase_documents():
    da = stage_knowledge(task(), Stage.OPTIMIZE_DA)
    po = stage_knowledge(task(), Stage.OPTIMIZE_PO)
    assert "subset-split" in da["references/da_operators.md"]
    assert "hidden_size" in po["references/models/DeepMove.md"]
    assert "references/da_operators.md" not in po


@pytest.mark.parametrize("toggle", [False, True])
def test_evolve_two_rounds(legacy_catalog, monkeypatch, toggle):
    reports = []
    original = MockBackend.preprocess

    def preprocess(self):
        stats, paths = original(self)
        stats["training_profile"] = {"repeat_visit_rate": .375}
        return stats, paths

    monkeypatch.setattr(MockBackend, "preprocess", preprocess)
    requests = []
    feedback = []

    def complete(self, messages, tools, turn, timeout):
        assert "Foursquare NewYork" in messages[0]["content"]
        return ToolCall("submit_selection", {"status": "runnable", "selection": task().model_dump()})

    def evaluate(args, policy):
        requests.append(json.loads(args.suite.read_text())["purpose"])
        args.backend = "mock"
        result = evaluate_suite(args, policy)
        reports.append(result[0])
        return result

    diagnoses = []

    def diagnose(messages, **kwargs):
        evidence = messages[1]["content"]
        assert evidence.count("Partition ") == 4
        diagnoses.append(evidence)
        case = evidence.split("\nCase ", 1)[1].split(":")[0]
        return json.dumps(dict(problem="search", observation="edits", hypothesis="Compare actions across partitions",
                               confidence="low", supporting_cases=[case], counterexamples=[],
                               suggested_strategy="Compare alternative directions"))

    monkeypatch.setattr("traj_rsi.trajectory_memory.call_proposer_llm", diagnose)

    def propose(messages, **kwargs):
        payload = json.loads(messages[1]["content"])
        assert all(set(entry["observed_outcome"]) == {"acceptance_status", "mean_validation_gain",
                                                      "worst_case_gain", "reasons"}
                   for entry in payload["sim_evolution_ledger"])
        assert "noise_threshold" not in payload["selector_criteria"]
        assert payload["trajectory_diagnosis"]["hypotheses"]["hypothesis"] == "Compare actions across partitions"
        assert "paired" in payload["trajectory_diagnosis"]["summary"]
        feedback.append(len(payload["sim_evolution_ledger"]))
        slot = len(payload.get("other_candidates_in_this_round", []))
        changes = [{"skip_repeated_da": True} if feedback[-1] == 0 else {"tool_description_hint": "Compare prior trials."},
                   {"max_effective_changes": 3}, {"include_previous_overrides": True},
                   {"po_parent_mode": "fixed_baseline"}, {"max_effective_changes": 1}][slot]
        if toggle and len(feedback) == 1:
            payload = json.loads(messages[1]["content"])
            assert payload["da_toggle_allowed"]
            evidence = payload["train_profiles_and_validation_gains_vs_baseline"]
            assert len(evidence) == 4
            assert all(e["training_profile"]["repeat_visit_rate"] == .375 and e["da"] for e in evidence)
            changes = {"da_enabled": False}
        return json.dumps(dict(rationale="avoid repeats", expected_effect="save training", changes=changes))

    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)
    monkeypatch.setattr(workflow, "evaluate_suite", evaluate)
    monkeypatch.setattr("traj_rsi.evolution.evaluate_suite", evaluate)
    monkeypatch.setattr("traj_rsi.proposer.call_proposer_llm", propose)
    with TemporaryDirectory() as directory:
        monkeypatch.setattr(workflow, "DEFAULT_MEMORY_ROOT", Path(directory) / "shared")
        assert cli.main(["evolve", "--shared-evolve", "--query", "joint NYC", "--llm-model", "offline", "--pilot",
                         "--data-root", directory, "--output-dir", directory, "--rounds", "2"]) == 0
        manifest = json.loads(next(Path(directory).rglob("workflow.json")).read_bytes())
        assert manifest["completed"] and not manifest["final_test_run"]
        from traj_rsi.task_memory import TaskMemory
        root = Path(directory)
        protocol = json.loads(next(root.rglob("workflow.json")).with_name("protocol.json").read_bytes())
        protocol.update(device=987, source="changed", endpoint_hash="new")
        shared = TaskMemory(root / "shared", protocol)
        assert shared.previous["round_index"] == 2
        restored = root / "restored"
        shared.restore(restored)
        assert workflow.active_policy(restored).policy_version == manifest["active_policy"]
        assert len((restored / "evolution_memory.jsonl").read_text(encoding="utf8").splitlines()) == 2
        assert (restored / "gated.json").is_file()
        assert (restored / "trajectories.sqlite3").is_file()
        study = json.loads(Path(manifest["study"]).read_bytes())
        assert len(diagnoses) == 2
        with closing(sqlite3.connect(manifest["trajectory_memory"])) as db:
            assert dict(db.execute("SELECT role, count(*) FROM trajectories GROUP BY role")) == {
                "initial": 4, "candidate": 8, "reference": 8}
            if toggle:
                assert db.execute("SELECT count(*) FROM trajectories WHERE round_index=1 AND accepted=0").fetchone()[0] == 4
                assert "(reference, round 1," in diagnoses[1]
                assert "Shared prefix:" in diagnoses[1]
        assert feedback == [0] * 3 + [1] * 3
        assert study["candidates_per_round"] == 3 and len(manifest["candidate_audits"]) == 2
        pilot_calls = 0
        for path, decision in zip(manifest["candidate_audits"], study["rounds"]):
            audit = json.loads(Path(path).read_text(encoding="utf8"))
            assert audit["valid_candidates"] == 3
            assert audit["selected_patch_id"] in audit["pareto_front"]
            pilot_calls += audit["pilot_train_calls"]
            assert all(len(r["pilot_gains"]) == 2 for r in audit["candidates"])
            assert sorted(c["rank"] for c in audit["candidates"]) == [1, 2, 3]
            assert [c["patch_id"] for c in audit["candidates"] if c["status"] == "selected"] == [decision["patch_id"]]
        assert next(Path(directory).rglob("gated.json")).is_file()
        assert {"frozen_policy", "frozen_memory", "final_suite"} <= manifest["freeze"].keys()
        assert next(Path(directory).rglob("evolve_suite.json")).is_file()
        assert study["evidence_train_calls_per_accepted_round"] == 0
        for record in study["rounds"]:
            assert "evidence_run" not in record
            if record["acceptance_status"] == "accepted":
                assert Path(record["reused_evidence_report"]) == Path(record["decision_path"]).parent / record["candidate_report"]
                assert record["diagnosis_refresh"]["decisions"] > 0
            else:
                assert "reused_evidence_report" not in record
        pilots = [r for r in reports if r["suite_id"].endswith("-screen")]
        assert len(pilots) == 6
        reports = [r for r in reports if r not in pilots]
        assert len(reports) == 5
        assert requests == ["diagnosis"] * 11
        assert study["max_train_calls"] == 2 * (24 + 18)
        assert study["max_train_calls"] - study["remaining_train_calls"] == (
            sum(r["train_calls"] for r in study["rounds"]) + pilot_calls)
        if toggle:
            first = study["rounds"][0]
            # Turning DA off saves training but no longer passes without a validation gain.
            assert first["acceptance_status"] == "rejected"
            assert any("Mean net validation gain" in reason for reason in first["reasons"])
            assert len(first["cases"]) == 4 and first["train_calls"] == 20
            assert reports[1]["effective_mode"] == "joint"
            assert reports[2]["effective_mode"] == "po" and reports[2]["da_operators"] == []
            for case in reports[2]["cases"]:
                assert case["status"] == "done" and case["effective_mode"] == "po"
                assert case["da_trials"] == [] and len(case["po_trials"]) == 1
                assert case["train_attempts"] == 2


def test_train_only_profile_and_context():
    config = dict(min_sessions=1, min_session_len=2, max_session_len=10, train_rate=.5,
                  eval_rate=.25, min_session_len_test=2, max_session_len_test=10)
    def session(a, b):
        return [[0, 0, "2025-01-01T00:00:00Z", 0, a], [0, 0, "2025-01-01T00:01:00Z", 0, b]]
    mapping = {str(i): {"lat": 0, "lon": i} for i in range(3)}
    train = [session(0, 1), session(1, 2)]
    profile = training_profile({"1": train + [session(0, 0)] * 2}, config, mapping)
    assert profile == training_profile({"1": train + [session(99, 98)] * 2}, config, mapping)
    assert profile["visits"] == 4 and profile["repeat_visit_rate"] == .25
    assert profile["singleton_poi_fraction"] == pytest.approx(2 / 3)
    assert profile["mean_gap_seconds"] == 60 and profile["median_step_km"] == pytest.approx(111.195, abs=.01)
    policy = OptimizerPolicy(policy_version="v", da_enabled=False)
    state = SimpleNamespace(task=task(), config=SimpleNamespace(policy=policy), records=[], ranked=lambda: [],
                            data={"preprocess": {"training_profile": profile, "test": 999}})
    payload = json.loads(build_context(state, "", [])[1]["content"])
    assert payload["data_summary"] == profile and not payload["da_enabled"]
    with pytest.raises(ValueError):
        effective_mode("da", policy)
    with pytest.raises(ValueError):
        OptimizerPolicy(policy_version="v", da_enabled="false")


def test_partition_evidence_filters():
    policy = OptimizerPolicy(policy_version="parent")
    scope = {"higher_is_better": True}
    row = dict(scope=scope, policy_version="parent", partition_sha256="a", suite_purpose="diagnosis",
               da_enabled=True, stage="optimize_da", outcome="regressed", baseline_validation=.5,
               validation=.25, training_profile={"users": 2, "test": 9})
    rows = [row, dict(row, seed=11), dict(row, partition_sha256="b", suite_purpose="final_test"),
            dict(row, partition_sha256="c", suite_purpose="post_release"),
            dict(row, partition_sha256="d", policy_version="other"),
            dict(row, partition_sha256="e", outcome="timeout")]
    evidence = training_evidence(rows, scope, policy)
    assert len(evidence) == 2 and evidence[0]["training_profile"] == {"users": 2}
    assert [group["da"] for group in evidence] == [[-.25], [-.25]]


def test_shared_partition_keeps_all_searches():
    from traj_rsi.proposer import action_outcomes, gains_over_best
    policy = OptimizerPolicy(policy_version="parent")
    scope = {"higher_is_better": True}
    rows = [dict(scope=scope, policy_version="parent", partition_sha256="shared", suite_purpose="diagnosis",
                 seed=seed, run_id=run, turn=turn, da_enabled=False, stage="optimize_po",
                 baseline_validation=seed, validation=seed + turn % 3 - 1,
                 effective_changes=[{"parameter": "dim"}], outcome=["regressed", "tied", "improved"][turn % 3])
            for seed in range(3) for run in range(3) for turn in range(1, 7)]
    groups = training_evidence(rows, scope, policy, "po")
    assert len(groups) == 9 and all(len(g["trials"]) == 6 for g in groups)
    assert action_outcomes(groups) == [dict(stage="optimize_po", po_edit_size=1,
                                            improved=18, tied=18, regressed=18)]
    gains = gains_over_best(rows)
    assert all(gains[id(row)] == 0 for row in rows if row["turn"] == 1)


def test_po_evidence_lists_each_trial_with_parameters_and_validation():
    policy = OptimizerPolicy(policy_version="parent")
    assert policy.da_enabled
    scope = {"model": "TrajBERT", "higher_is_better": False}
    row = dict(scope=scope, policy_version="parent", partition_sha256="a", suite_purpose="diagnosis",
               da_enabled=False, stage="optimize_po", outcome="improved", baseline_validation=.0157,
               case_id="diagnosis-0-10", seed=10, turn=1, validation=.0137, augmentation=None,
               effective_changes=[{"parameter": "hidden_size", "before": 128, "after": 256}])
    rows = [row, dict(row, turn=2, validation=.0153,
                      effective_changes=[{"parameter": "hidden_size", "before": 128, "after": 512}])]
    assert training_evidence(rows, scope, policy) == []
    evidence = training_evidence(rows, scope, policy, "po")
    assert len(evidence) == 1 and evidence[0]["po"] == pytest.approx([.002, .0004])
    assert evidence[0]["trials"] == [
        {"case_id": "diagnosis-0-10", "seed": 10, "stage": "optimize_po", "turn": 1,
         "changes": {"hidden_size": [128, 256]}, "baseline_validation": .0157, "validation": .0137,
         "outcome": "improved"},
        {"case_id": "diagnosis-0-10", "seed": 10, "stage": "optimize_po", "turn": 2,
         "changes": {"hidden_size": [128, 512]}, "baseline_validation": .0157, "validation": .0153,
         "outcome": "improved"},
    ]
    assert training_evidence([dict(row, da_enabled=True)], scope, policy, "joint")


def test_joint_evolve_partitions():
    from traj_rsi.evolution import pilot_suite

    args = SimpleNamespace(pilot=False, llm_model="offline", llm_tool_mode="auto", llm_extra_body={})
    evolve, selection, final = workflow.prepare_suites(args, task())
    assert selection.purpose == "policy_selection"
    assert {u for c in evolve.cases for u in c.partition.user_ids}.isdisjoint(
        u for c in selection.cases for u in c.partition.user_ids)
    args.shared_evolve = True
    evolve, selection, final = workflow.prepare_suites(args, task())
    assert evolve == selection and len(evolve.cases) == 8
    assert evolve.budget.epochs == 5 and {c.seed for c in evolve.cases} == {10, 11}
    users = {u for c in evolve.cases for u in c.partition.user_ids}
    held = {u for c in final.cases for u in c.partition.user_ids}
    assert len(users) == 304 and len(held) == 153 and users.isdisjoint(held)
    assert {c.seed for c in final.cases} == {10, 11, 12}
    pairs = set()
    for index in range(1, 7):
        pilot = pilot_suite(evolve, index)
        assert pilot.budget.epochs == 1 and len(pilot.cases) == 2
        pair = frozenset(c.partition.sha256 for c in pilot.cases)
        assert len(pair) == 2
        pairs.add(pair)
    assert len(pairs) == 6
