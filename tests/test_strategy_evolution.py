import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from eval_harness.mock_env import MockBackend
from eval_harness.runner import DEFAULT_SUITE
from eval_harness.suite import Suite
from harness.diagnostic_context import DiagnosticReport
from harness.llm_provider import ToolCall
from harness.orchestrator import BACKENDS, HarnessOrchestrator
from harness.profile import load_profile
from harness.schemas import OptimizerPolicy, RunConfig, TaskSpec
from traj_rsi.evolution import active_policy, commit_decision, main, prior_feedback
from traj_rsi.strategy import PolicyPatch, check_suite_roles, propose, select


class EvolvingPODecisions:
    def complete(self, messages, tools, turn, timeout):
        overrides = [
            {"learning_rate": 0.001},
            {"learning_rate": 0.0005, "batch_size": 64},
            {"learning_rate": 0.0005, "batch_size": 32},
            {"batch_size": 64},
        ]
        return ToolCall("try_parameters", {"overrides": overrides[turn - 1]})


def diagnosis_input():
    return {"schema_version": 1, "findings": [{
        "diagnostic_id": "multi_parameter_regression-fixture",
        "scope": {"task": "Next_Location_Prediction", "dataset": "foursquare", "city": "NewYork",
                  "model": "DeepMove", "metric": "Recall@5", "higher_is_better": True},
        "stage": "optimize_po", "llm_model": "qwen3.5-9b", "module": "po_proposal",
        "observation": "Several parameters changed and validation declined.",
        "hypothesis": "Try one change.", "suggestion": "Compare with the same parent.",
        "observation_count": 4, "supporting_partitions": 2, "counterexample_count": 0,
        "evidence": [{"run_id": "one", "step_id": "optimize_po:1", "exp_id": "exp-002", "parent_exp_id": "exp-001"}],
    }]}


class StrategyEvolutionTest(unittest.TestCase):
    def test_effective_change_guard_rejects_before_training_and_keeps_fixed_parent(self):
        suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf-8"))
        profile, model = load_profile(suite.task, suite.dataset, suite.model)
        task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                        mode="po", metric_name=suite.metric_name, higher_is_better=True)
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                BACKENDS, fixture=lambda state, *_: MockBackend(state, None, model)):
            root = Path(folder)
            policy = OptimizerPolicy(policy_version="single", patch_id="patch-fixture", max_effective_changes=1)
            config = RunConfig(python=Path(sys.executable), formatted_input=root / "mock.csv", runs_dir=root,
                               stage_turns=4, policy=policy, evaluation_id="evaluation-fixture",
                               fixed_partition=suite.cases[0].partition)
            harness = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, EvolvingPODecisions())
            runs = harness.run()
            events = [json.loads(line) for line in (runs / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            checks = [event for event in events if event["event"] == "po_proposal_check"]
            self.assertEqual([event["error_type"] for event in checks], ["po_no_change", "po_change_limit", None, None])
            self.assertEqual(sum(event["event"] == "training_start" for event in events), 3)
            ledger = [json.loads(line) for line in (runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()][1:]
            self.assertEqual([row["overrides"] for row in ledger], [{"learning_rate": 0.0005}, {"batch_size": 64}])
            for record, check in zip(ledger, checks[2:]):
                self.assertEqual(record["parent_exp_id"], "exp-001")
                self.assertEqual(record["policy_version"], "single")
                self.assertEqual(record["patch_id"], "patch-fixture")
                self.assertEqual(record["evaluation_id"], "evaluation-fixture")
                self.assertEqual(record["snapshot_id"], check["snapshot_id"])

    def test_cycle_rejection_keeps_parent_and_selection_can_publish_a_passing_candidate(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            diagnostic = root / "diagnosis.json"
            diagnostic.write_text(json.dumps(diagnosis_input()), encoding="utf-8")
            self.assertEqual(main(["--diagnosis-report", str(diagnostic), "--output-dir", str(root)]), 0)
            registry = root / "mock"
            round_dir = next((registry / "rounds").iterdir())
            decision = json.loads((round_dir / "decision.json").read_text(encoding="utf-8"))
            self.assertEqual(decision["acceptance_status"], "rejected")
            self.assertEqual(decision["retained_policy_version"], "po-unrestricted-v1")
            self.assertEqual(active_policy(registry).policy_version, "po-unrestricted-v1")
            self.assertFalse((root / "real").exists())
            reference = json.loads((round_dir / decision["reference_report"]).read_text(encoding="utf-8"))
            candidate = json.loads((round_dir / decision["candidate_report"]).read_text(encoding="utf-8"))
            proposal = PolicyPatch.model_validate_json((round_dir / "patch.json").read_text(encoding="utf-8"))
            for case in candidate["cases"]:
                case["validation"] += 0.05
            outcome = select(proposal, reference, candidate)
            self.assertEqual(outcome["acceptance_status"], "accepted")
            failed = deepcopy(candidate)
            failed["cases"][0]["status"] = "failed"
            self.assertEqual(select(proposal, reference, failed)["acceptance_status"], "rejected")
            mismatched = deepcopy(candidate)
            mismatched["cases"][0]["po_trials"][0]["parent_sessions_sha256"] = "different"
            self.assertEqual(select(proposal, reference, mismatched)["acceptance_status"], "rejected")
            commit_decision(registry, proposal, outcome)
            self.assertEqual(active_policy(registry).policy_version, proposal.changes.policy_version)
            selection = Suite.model_validate_json((round_dir / "selection_suite.json").read_text(encoding="utf-8"))
            following = propose(DiagnosticReport(schema_version=1, findings=[proposal.diagnostic]),
                                selection, active_policy(registry), proposal.validation_criteria,
                                prior_feedback(registry))
            self.assertEqual(following.rule, "skip_repeated_po")
            self.assertEqual(following.changes.max_effective_changes, 1)
            self.assertEqual(following.parent_policy_version, proposal.changes.policy_version)

    def test_two_rounds_use_saved_rejection_and_respect_budget(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            diagnostic = root / "diagnosis.json"
            diagnostic.write_text(json.dumps(diagnosis_input()), encoding="utf-8")
            command = ["--diagnosis-report", str(diagnostic), "--rounds", "2"]
            for budget, expected_rounds, stop in ((32, 2, "consecutive_rejections"), (16, 1, "train_budget")):
                out = root / str(budget)
                self.assertEqual(main([*command, "--max-train-calls", str(budget), "--output-dir", str(out)]), 0)
                path = next(out.glob("mock/studies/*/study.json"))
                result = json.loads(path.read_text(encoding="utf-8"))
                rounds = result["rounds"]
                self.assertEqual(len(rounds), expected_rounds)
                self.assertEqual(result["stop_reason"], stop)
                self.assertEqual(result["remaining_train_calls"], budget - sum(row["train_calls"] for row in rounds))
                if expected_rounds == 2:
                    self.assertEqual([row["policy_rule"] for row in rounds], ["single_change", "skip_repeated_po"])
                    self.assertEqual(rounds[1]["parent_policy_version"], rounds[0]["retained_policy_version"])
                    patch_file = Path(rounds[1]["decision_path"]).with_name("patch.json")
                    second = PolicyPatch.model_validate_json(patch_file.read_text(encoding="utf-8"))
                    self.assertEqual(second.feedback["patch_id"], rounds[0]["patch_id"])
                    self.assertEqual(second.feedback["acceptance_status"], "rejected")

    def test_duplicate_policy_blocks_equivalent_config_before_training(self):
        class RepeatedProvider:
            def complete(self, messages, tools, turn, timeout):
                values = {"learning_rate": 0.0005}
                if turn == 2:
                    values["batch_size"] = 32
                return ToolCall("try_parameters", {"overrides": values})

        suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf-8"))
        profile, model = load_profile(suite.task, suite.dataset, suite.model)
        task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                        mode="po", metric_name=suite.metric_name, higher_is_better=True)
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                BACKENDS, fixture=lambda state, *_: MockBackend(state, None, model)):
            root = Path(folder)
            config = RunConfig(python=Path(sys.executable), formatted_input=root / "mock.csv", runs_dir=root,
                               stage_turns=2, policy=OptimizerPolicy(policy_version="skip", skip_repeated_po=True),
                               fixed_partition=suite.cases[0].partition)
            run = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, RepeatedProvider()).run()
            trace = [json.loads(line) for line in (run / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sum(event["event"] == "training_start" for event in trace), 2)
            duplicate = next(event for event in trace if event["event"] == "po_duplicate_skipped")
            self.assertEqual(duplicate["step_id"], "optimize_po:2")
            self.assertEqual(duplicate["previous_exp_id"], "exp-002")

    def test_selection_and_final_protocols_cannot_share_users(self):
        base = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf-8"))
        selection = Suite.model_validate_json(DEFAULT_SUITE.with_name(
            "foursquare_nyc_po_policy_selection.json").read_text(encoding="utf-8"))
        final = Suite.model_validate_json(DEFAULT_SUITE.with_name(
            "foursquare_nyc_po_final_test.json").read_text(encoding="utf-8"))
        check_suite_roles(base, selection, final)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            check_suite_roles(base, selection, final.model_copy(update={"cases": selection.cases}))

    def test_noop_rejection_routes_to_avoid_noop_without_manual_flag(self):
        selection = Suite.model_validate_json(DEFAULT_SUITE.with_name(
            "foursquare_nyc_po_policy_selection.json").read_text(encoding="utf-8"))
        report = DiagnosticReport.model_validate(diagnosis_input())
        with tempfile.TemporaryDirectory() as folder:
            registry = Path(folder)
            parent = active_policy(registry)
            first = propose(report, selection, parent, PolicyPatch.model_fields["validation_criteria"].annotation())
            self.assertEqual(first.rule, "single_change")
            rejection = {
                "patch_id": first.patch_id,
                "candidate_policy_version": first.changes.policy_version,
                "parent_policy_version": parent.policy_version,
                "reference_evaluation_id": "ref-eval",
                "candidate_evaluation_id": "cand-eval",
                "acceptance_status": "rejected",
                "reasons": ["nyc-policy_selection-1: tool or training failures increased."],
                "policy_rule": first.rule,
                "selection_suite_sha256": first.selection_suite_sha256,
                "any_case_completed": True,
                "repeated_po_trials": {"reference": 0, "candidate": 0},
                "cases": [{
                    "case_id": "nyc-policy_selection-1",
                    "reference_tool_failures": {},
                    "candidate_tool_failures": {"po_no_change": 1},
                }],
            }
            commit_decision(registry, first, rejection)
            history = prior_feedback(registry)
            self.assertEqual(history[-1]["candidate_tool_failures"], {"po_no_change": 1})
            second = propose(report, selection, active_policy(registry), first.validation_criteria, history)
            self.assertEqual(second.rule, "single_change_avoid_noop")
            self.assertEqual(second.changes.max_effective_changes, 1)
            self.assertTrue(second.changes.avoid_noop_po)
            self.assertIn("po_no_change", second.reason)

    def test_no_feedback_flag_disables_history_and_changes_second_round_behavior(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            diagnostic = root / "diagnosis.json"
            diagnostic.write_text(json.dumps(diagnosis_input()), encoding="utf-8")
            out = root / "ablation"
            self.assertEqual(main([
                "--diagnosis-report", str(diagnostic), "--rounds", "2",
                "--no-feedback", "--max-train-calls", "32", "--output-dir", str(out),
            ]), 0)
            study = json.loads(next(out.glob("mock/studies/*/study.json")).read_text(encoding="utf-8"))
            self.assertFalse(study["use_feedback"])
            self.assertEqual([row["policy_rule"] for row in study["rounds"]], ["single_change", "single_change"])
            second_patch = PolicyPatch.model_validate_json(
                Path(study["rounds"][1]["decision_path"]).with_name("patch.json").read_text(encoding="utf-8"))
            self.assertIsNone(second_patch.feedback)

    def test_diagnosis_refresh_and_auto_writeback_in_evolution_cycle(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            diagnostic = root / "diagnosis.json"
            diagnostic.write_text(json.dumps(diagnosis_input()), encoding="utf-8")
            # 1) Default --refresh-diagnosis + --experience-retrieval + --auto-writeback
            out_on = root / "on"
            self.assertEqual(main([
                "--diagnosis-report", str(diagnostic), "--rounds", "2",
                "--experience-retrieval", "--auto-writeback", "--writeback-quality", "helpful", "unverified",
                "--max-train-calls", "32", "--output-dir", str(out_on),
            ]), 0)
            study_path = next(out_on.glob("mock/studies/*/study.json"))
            study_on = json.loads(study_path.read_text(encoding="utf-8"))
            self.assertTrue(study_on["refresh_diagnosis"])
            self.assertTrue(study_on["auto_writeback"])
            first_round = study_on["rounds"][0]
            self.assertEqual(first_round["diagnosis_refresh"]["status"], "refreshed")
            self.assertTrue(Path(first_round["diagnosis_refresh"]["path"]).is_file())
            self.assertEqual(first_round["experience_writeback"]["status"], "written")
            wb_path = Path(first_round["experience_writeback"]["path"])
            self.assertTrue(wb_path.is_file())
            self.assertEqual(json.loads(wb_path.read_text(encoding="utf-8"))["status"], "gated_online")
            self.assertEqual(study_on["rounds"][1]["distilled_experiences"], str(wb_path))

            # 2) --no-refresh-diagnosis disables per-round re-diagnosis
            out_off = root / "off"
            self.assertEqual(main([
                "--diagnosis-report", str(diagnostic), "--rounds", "1",
                "--no-refresh-diagnosis", "--output-dir", str(out_off),
            ]), 0)
            study_off = json.loads(next(out_off.glob("mock/studies/*/study.json")).read_text(encoding="utf-8"))
            self.assertFalse(study_off["refresh_diagnosis"])
            self.assertNotIn("diagnosis_refresh", study_off["rounds"][0])
