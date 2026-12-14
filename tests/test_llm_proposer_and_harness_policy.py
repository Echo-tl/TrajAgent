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
from harness.libcity_data import augment_training_sessions, split_sessions
from harness.llm_provider import ToolCall
from harness.orchestrator import BACKENDS, HarnessOrchestrator
from harness.profile import load_profile
from harness.schemas import AugmentationArgs, OptimizerPolicy, RunConfig, TaskSpec
from traj_rsi.evolution import main as evolution_main
from traj_rsi.proposer import (
    append_sim_entry,
    extract_failure_snippets,
    policy_fingerprint,
    propose_with_llm,
    read_sim_ledger,
)
from traj_rsi.strategy import AcceptanceCriteria, select


def sample_diagnosis():
    return {
        "schema_version": 1,
        "findings": [{
            "diagnostic_id": "multi_parameter_regression-fixture",
            "scope": {
                "task": "Next_Location_Prediction", "dataset": "foursquare", "city": "NewYork",
                "model": "DeepMove", "metric": "Recall@5", "higher_is_better": True,
            },
            "stage": "optimize_po", "llm_model": "qwen3.5-9b", "module": "po_proposal",
            "observation": "PO changed several parameters and validation declined.",
            "hypothesis": "Changing too many parameters together causes regression.",
            "suggestion": "Guide PO to make focused 1-2 parameter changes.",
            "observation_count": 4, "supporting_partitions": 2, "counterexample_count": 0,
            "evidence": [{"run_id": "r1", "step_id": "optimize_po:1", "exp_id": "exp-002", "parent_exp_id": "exp-001"}],
        }],
    }


class ImprovingMockBackend(MockBackend):
    def train(self, exp_id, sessions, overrides):
        validation, test, artifacts = super().train(exp_id, sessions, overrides)
        bonus = 0.0
        if overrides.get("learning_rate") == 0.0005:
            bonus += 0.04
        if overrides.get("batch_size") == 64:
            bonus += 0.03
        if overrides.get("dropout_p") == 0.25:
            bonus += 0.02
        for key in validation:
            validation[key] = round(validation[key] + bonus, 4)
        for key in test:
            test[key] = round(test[key] + bonus, 4)
        return validation, test, artifacts


class LLMProposerAndHarnessPolicyTest(unittest.TestCase):
    def test_best_overall_accumulates_overrides_and_enforces_dynamic_limit(self):
        class StepProvider:
            def __init__(self):
                self.seen_messages = []
                self.seen_tools = []

            def complete(self, messages, tools, turn, timeout):
                self.seen_messages.append(messages)
                self.seen_tools.append(tools)
                proposals = [
                    {"learning_rate": 0.0005},
                    {"batch_size": 64, "dropout_p": 0.25, "hidden_size": 256},  # 3 changes -> exceeds limit=2
                    {"batch_size": 64, "dropout_p": 0.25},                      # 2 changes on top of exp-002 -> ok!
                ]
                return ToolCall("try_parameters", {"overrides": proposals[turn - 1]})

        suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf-8"))
        profile, model = load_profile(suite.task, suite.dataset, suite.model)
        task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                        mode="po", metric_name=suite.metric_name, higher_is_better=True)
        policy = OptimizerPolicy(
            policy_version="po-climb-2",
            max_effective_changes=2,
            po_parent_mode="best_overall",
            system_guidance="Prefer tuning learning_rate then dropout_p.",
            tool_description_hint="Change at most 2 correlated parameters.",
            include_previous_overrides=True,
            recent_trials_window=2,
            experience_top_k=0,
        )
        provider = StepProvider()
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                BACKENDS, fixture=lambda state, *_: ImprovingMockBackend(state, None, model)):
            root = Path(folder)
            config = RunConfig(python=Path(sys.executable), formatted_input=root / "mock.csv", runs_dir=root,
                               stage_turns=3, policy=policy, fixed_partition=suite.cases[0].partition,
                               experience_retrieval=True)
            run_dir = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, provider).run()
            ledger = [json.loads(line) for line in (run_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
            events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            checks = [e for e in events if e["event"] == "po_proposal_check"]
            self.assertEqual([c["error_type"] for c in checks], [None, "po_change_limit", None])
            # exp-001 (baseline), exp-002 (lr=0.0005), exp-003 (accumulates lr=0.0005 + batch_size=64 + dropout_p=0.25)
            self.assertEqual(len(ledger), 3)
            self.assertEqual(ledger[1]["parent_exp_id"], "exp-001")
            self.assertEqual(ledger[2]["parent_exp_id"], "exp-002")
            self.assertEqual(ledger[2]["overrides"], {"learning_rate": 0.0005, "batch_size": 64, "dropout_p": 0.25})
            # Verify prompt & tool description hooks + experience_top_k=0
            self.assertIn("Prefer tuning learning_rate then dropout_p.", provider.seen_messages[0][0]["content"])
            po_tool = next(t for t in provider.seen_tools[0] if t["name"] == "try_parameters")
            self.assertIn("Change at most 2 correlated parameters.", po_tool["description"])
            self.assertIn("between 1 and 2 effective changes", po_tool["description"])
            payload_turn2 = json.loads(provider.seen_messages[1][1]["content"])
            self.assertEqual(payload_turn2["po_parent_exp_id"], "exp-002")
            self.assertIn("po_previous_overrides", payload_turn2)
            self.assertEqual(payload_turn2["retrieved_experience"]["items"], [])

    def test_llm_proposer_retries_preflight_dedups_sim_ledger_and_blocks_final_test_traces(self):
        with self.assertRaises(ValueError):
            extract_failure_snippets([{"suite_purpose": "final_test", "outcome": "regressed", "validation_delta": -0.1}])

        suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf-8"))
        report = DiagnosticReport.model_validate(sample_diagnosis())
        parent = OptimizerPolicy(policy_version="po-unrestricted-v1")
        criteria = AcceptanceCriteria()
        already_tried = OptimizerPolicy(policy_version="po-tried", skip_repeated_po=True)
        sim_ledger = [{
            "round_index": 1,
            "candidate_fingerprint": policy_fingerprint(already_tried),
            "candidate_policy": already_tried.model_dump(mode="json"),
            "policy_diff": {"skip_repeated_po": {"before": False, "after": True}},
            "rationale": "Avoid repeats",
            "expected_effect": "Save budget",
            "observed_outcome": {"acceptance_status": "rejected", "reasons": ["Mean validation gain too low."]},
            "eval_context": {"selection_suite_sha256": None},
        }]

        sim_ledger.extend({"round_index": i} for i in range(2, 11))
        replies = [
            # Attempt 0: illegal key
            json.dumps({"rationale": "bad", "expected_effect": "bad", "changes": {"eval_metric": "hack"}}),
            # Attempt 1: duplicate of already_tried in SIM ledger
            json.dumps({"rationale": "dup", "expected_effect": "dup", "changes": {"skip_repeated_po": True}}),
            # Attempt 2: valid novel policy wrapped in think + markdown fence
            "<think>Let us allow hill climbing with soft guidance.</think>\n```json\n"
            + json.dumps({
                "rationale": "Accumulate PO gains with best_overall and cap changes at 2.",
                "expected_effect": "Improve validation Recall@5 without excessive tool failures.",
                "changes": {
                    "po_parent_mode": "best_overall",
                    "max_effective_changes": 2,
                    "system_guidance": "Change 1-2 correlated parameters per turn.",
                },
            }) + "\n```",
        ]
        captured = []

        def fake_llm(messages, attempt):
            captured.append(list(messages))
            return replies[attempt]

        patch_obj = propose_with_llm(
            report, suite, parent, criteria, (),
            sim_ledger=sim_ledger,
            trace_rows=[{"suite_purpose": "diagnosis", "case_id": "c1", "stage": "optimize_po",
                         "turn": 1, "outcome": "regressed", "gain": -0.040983606557377},
                        {"suite_purpose": "diagnosis", "case_id": "c2", "stage": "optimize_po",
                         "turn": 1, "outcome": "regressed", "validation_delta": -0.02}],
            llm_callable=fake_llm,
            max_retries=2,
            max_policy_edits=3,
        )
        self.assertIsNotNone(patch_obj)
        self.assertEqual(len(captured), 3)
        snippets = json.loads(captured[0][1]["content"])["failed_or_regressed_trace_snippets"]
        self.assertEqual([(row["case_id"], row["validation_delta"]) for row in snippets],
                         [("c1", -0.04098), ("c2", -0.02)])
        self.assertIn("Unsupported policy field", captured[1][-1]["content"])
        self.assertIn("already evaluated", captured[2][-1]["content"])
        self.assertEqual(patch_obj.rule, "llm_proposal")
        self.assertEqual(patch_obj.changes.po_parent_mode, "best_overall")
        self.assertEqual(patch_obj.changes.max_effective_changes, 2)
        self.assertIn("Change 1-2 correlated", patch_obj.changes.system_guidance)

    def test_selector_supports_best_overall_and_dynamic_limit(self):
        suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf-8"))
        report = DiagnosticReport.model_validate(sample_diagnosis())
        parent = OptimizerPolicy(policy_version="po-unrestricted-v1")
        criteria = AcceptanceCriteria()
        patch_obj = propose_with_llm(
            report, suite, parent, criteria, (),
            llm_callable=lambda _m, _a: json.dumps({
                "rationale": "Hill climb with limit 2.",
                "expected_effect": "Higher validation score.",
                "changes": {"po_parent_mode": "best_overall", "max_effective_changes": 2},
            }),
        )
        base_trial = {
            "parent_exp_id": "exp-001", "parent_sessions_sha256": "sess-1",
            "parent_config": {"lr": 0.001}, "parent_validation": 0.25,
            "status": "success", "effective_changes": [{"parameter": "lr", "before": 0.001, "after": 0.0005}],
        }
        second_trial_climbed = {
            "parent_exp_id": "exp-002", "parent_sessions_sha256": "sess-1",
            "parent_config": {"lr": 0.0005}, "parent_validation": 0.29,
            "status": "success",
            "effective_changes": [
                {"parameter": "batch_size", "before": 32, "after": 64},
                {"parameter": "dropout_p", "before": 0.1, "after": 0.25},
            ],
        }
        common_report = {
            "suite_id": suite.suite_id,
            "suite_purpose": "policy_selection",
            "suite_config_sha256": patch_obj.selection_suite_sha256,
            "higher_is_better": True,
            "protocol_sha256": "proto",
            "harness_source": {"sha256": "code"},
            "backend": "mock",
            "llm_model": "offline",
            "llm_identity": {"model": "offline", "endpoint_sha256": None},
            "experience_retrieval": False,
            "distilled_experiences_sha256": None,
            "metric": "Recall@5",
            "aggregate": {},
        }
        reference = {
            **common_report,
            "evaluation_id": "eval-ref",
            "policy": parent.model_dump(mode="json"),
            "cases": [{
                "case_id": "c1", "seed": 10, "partition_sha256": "p1", "run_id": "r1",
                "status": "done", "completed": True, "validation": 0.25, "test": 0.24,
                "train_attempts": 3, "decision_count": 2, "tool_calls": 3, "tool_failures": {}, "training_failures": 0,
                "input_tokens": 100, "output_tokens": 50, "seconds": 10.0,
                "po_trials": [base_trial, base_trial],
            }],
        }
        candidate = deepcopy(reference)
        candidate["evaluation_id"] = "eval-cand"
        candidate["policy"] = patch_obj.changes.model_dump(mode="json")
        candidate["cases"][0]["validation"] = 0.30
        candidate["cases"][0]["po_trials"] = [base_trial, second_trial_climbed]
        self.assertEqual(select(patch_obj, reference, candidate)["acceptance_status"], "accepted")

        slow = deepcopy(candidate)
        slow["cases"][0]["seconds"] += 3600
        slow["cases"][0]["train_attempts"] += 1
        slow["cases"][0]["tool_calls"] += 1
        for arm in (reference, slow):
            arm["cases"][0]["baseline_validation"] = 0.25
        result = select(patch_obj, reference, slow)
        self.assertEqual(result["mean_seconds_delta"], 3600)
        self.assertEqual(result["acceptance_status"], "accepted", result["reasons"])
        expensive = deepcopy(slow)
        expensive["cases"][0]["input_tokens"] += 5000
        self.assertEqual(select(patch_obj, reference, expensive)["acceptance_status"], "rejected")

        # Violating dynamic limit=2 (3 changes) must be rejected
        too_many = deepcopy(candidate)
        too_many["cases"][0]["po_trials"][1]["effective_changes"].append(
            {"parameter": "hidden_size", "before": 128, "after": 256}
        )
        rejected = select(patch_obj, reference, too_many)
        self.assertEqual(rejected["acceptance_status"], "rejected")
        self.assertTrue(any("effective-change limit (2)" in reason for reason in rejected["reasons"]))

    def test_evolution_cycle_with_llm_proposer_and_sim_ledger(self):
        replies = [
            json.dumps({
                "rationale": "Try hill climbing first.",
                "expected_effect": "Better validation.",
                "changes": {"po_parent_mode": "best_overall", "system_guidance": "Focus on lr."},
            }),
            json.dumps({
                "rationale": "Round 1 was rejected; try skip_repeated_po with concise prompt.",
                "expected_effect": "Avoid redundant training.",
                "changes": {"skip_repeated_po": True, "system_guidance": "Avoid repeating configs."},
            }),
        ]
        seen_ledgers = []

        def fake_call(messages, model, base_url=None, timeout=90, temperature=0.2, extra_body=None):
            payload = json.loads(messages[1]["content"])
            seen_ledgers.append(payload["sim_evolution_ledger"])
            return replies[len(seen_ledgers) - 1]

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()), \
                patch("traj_rsi.proposer.call_proposer_llm", side_effect=fake_call):
            root = Path(folder)
            diagnostic = root / "diagnosis.json"
            diagnostic.write_text(json.dumps(sample_diagnosis()), encoding="utf-8")
            code = evolution_main([
                "--diagnosis-report", str(diagnostic),
                "--proposer", "llm",
                "--rounds", "2",
                "--output-dir", str(root),
            ])
            self.assertEqual(code, 0)
            registry = root / "mock"
            ledger = read_sim_ledger(registry)
            self.assertEqual(len(ledger), 2)
            self.assertEqual(len(seen_ledgers), 2)
            self.assertEqual(len(seen_ledgers[0]), 0)
            self.assertEqual(len(seen_ledgers[1]), 1)
            self.assertEqual(seen_ledgers[1][0]["observed_outcome"]["acceptance_status"], "rejected")
            self.assertEqual(ledger[0]["policy_rule"], "llm_proposal")

    def test_incomplete_candidate_pool_never_starts_paired_training(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            diagnostic = root / "diagnosis.json"
            diagnostic.write_text(json.dumps(sample_diagnosis()), encoding="utf-8")
            reply = json.dumps({"rationale": "Avoid repeats", "expected_effect": "Reduce cost",
                                "changes": {"skip_repeated_po": True}})
            with patch("traj_rsi.proposer.call_proposer_llm", return_value=reply), patch(
                    "traj_rsi.evolution.evaluate_round") as evaluate:
                evolution_main(["--diagnosis-report", str(diagnostic), "--proposer", "llm",
                                "--candidates-per-round", "5", "--output-dir", str(root)])
                evaluate.assert_not_called()
            study_path = next(root.rglob("study.json"))
            study = json.loads(study_path.read_text(encoding="utf-8"))
            self.assertEqual(study["stop_reason"], "insufficient_distinct_candidates")
            audit = json.loads((study_path.parent / study["candidate_audits"][0]).read_text(encoding="utf-8"))
            self.assertEqual(audit["valid_candidates"], 1)
            self.assertIsNone(audit["selected_patch_id"])

    def test_evolution_screens_five_distinct_proposals_with_separate_pilot_budget(self):
        changes = [
            {"system_guidance": "Focus on learning rate.", "max_effective_changes": 2},
            {"skip_repeated_po": True},
            {"avoid_noop_po": True},
            {"po_parent_mode": "best_overall"},
            {"recent_trials_window": 1},
        ]
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            diagnostic = root / "diagnosis.json"
            diagnostic.write_text(json.dumps(sample_diagnosis()), encoding="utf-8")
            for count in (1, 5):
                run_root = root / str(count)
                replies = changes[:1] if count == 1 else [changes[0], changes[0], {"system_guidance": "Different wording.", "max_effective_changes": 3}, *changes[1:]]
                with patch("traj_rsi.proposer.call_proposer_llm", side_effect=[
                    json.dumps({"rationale": "Address tuning failures.", "expected_effect": "Better validation.",
                                "changes": change})
                    for change in replies
                ]):
                    self.assertEqual(evolution_main([
                        "--diagnosis-report", str(diagnostic), "--proposer", "llm",
                        "--candidates-per-round", str(count), "--output-dir", str(run_root),
                    ]), 0)
                study_path = next(run_root.rglob("study.json"))
                study = json.loads(study_path.read_text(encoding="utf-8"))
                audit = json.loads((study_path.parent / study["candidate_audits"][0]).read_text(encoding="utf-8"))
                self.assertEqual(audit["valid_candidates"], count)
                self.assertEqual(len({row["patch_id"] for row in audit["candidates"]}), count)
                self.assertEqual(sum(row["status"] == "selected" for row in audit["candidates"]), 1)
                self.assertEqual(audit["selected_patch_id"], audit["evaluation"]["patch_id"])
                self.assertEqual(audit["evaluation"]["acceptance_status"], study["rounds"][0]["acceptance_status"])
                if count == 1:
                    budget = study["max_train_calls"]
                else:
                    self.assertEqual(study["max_train_calls"], budget + study["pilot_budget_per_round"])
                    self.assertEqual(audit["candidates"][1]["attempts"][0]["status"], "screened_out")
                    self.assertIn("already exists in this round", audit["candidates"][1]["attempts"][0]["reason"])
                    self.assertIn("already targets these fields", audit["candidates"][1]["attempts"][1]["reason"])
                    self.assertTrue(all(row["reason"] for row in audit["candidates"] if row["status"] == "screened_out"))

    def test_all_five_da_operators_are_deterministic_and_preserve_val_test_splits(self):
        split_cfg = {
            "min_session_len": 2, "max_session_len": 20, "min_sessions": 5,
            "train_rate": 0.6, "eval_rate": 0.2,
            "min_session_len_test": 2, "max_session_len_test": 20,
            "sample_one_traj_of_user": False, "prompt_num": 500,
        }
        # Build 10 valid sessions (len 6 each) for 2 users so train=6, val=2, test=2
        raw_sessions = {}
        for uid in ("1", "2"):
            user_sess = []
            for s in range(10):
                pts = []
                for p in range(6):
                    hour = (s * 2 + p) % 24
                    day = 1 + (s * 2 + p) // 24
                    poi = int(uid) * 100 + s * 10 + p
                    pts.append([int(uid), 0, f"2026-01-{day:02d}T{hour:02d}:00:00Z", 0, poi])
                user_sess.append(pts)
            raw_sessions[uid] = user_sess

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "1000_1000.json"
            src.write_text(json.dumps(raw_sessions), encoding="utf-8")
            orig_splits = {u: split_sessions(t, split_cfg) for u, t in raw_sessions.items()}

            for op in ("Ti-crop", "Ti-delete", "Ti-reorder", "Ti-replace", "Ti-insert"):
                with self.subTest(operator=op):
                    action = AugmentationArgs(operator=op, length=4, ratio=0.34, time_sort="minimum")
                    out1 = root / f"{op}_1.json"
                    out2 = root / f"{op}_2.json"
                    res1 = augment_training_sessions(src, out1, action, split_cfg, seed=10)
                    res2 = augment_training_sessions(src, out2, action, split_cfg, seed=10)
                    self.assertGreater(res1.data["changed_sessions"], 0)
                    self.assertEqual(out1.read_text(encoding="utf-8"), out2.read_text(encoding="utf-8"))
                    aug = json.loads(out1.read_text(encoding="utf-8"))
                    for u, orig in orig_splits.items():
                        mod = split_sessions(aug[u], split_cfg)
                        self.assertEqual(len(mod[0]), len(orig[0]))
                        self.assertEqual(mod[1], orig[1])
                        self.assertEqual(mod[2], orig[2])

    def test_da_operator_guard_and_duplicate_skip_in_joint_mode(self):
        class JointStepProvider:
            def __init__(self):
                self.da_messages = []

            def complete(self, messages, tools, turn, timeout):
                names = {t["name"] for t in tools}
                if "try_augmentation" in names:
                    self.da_messages.append(messages)
                    da_calls = [
                        {"operator": "Ti-crop", "length": 3, "time_sort": "minimum"},   # disallowed
                        {"operator": "Ti-insert", "ratio": 0.2, "time_sort": "minimum"},  # allowed
                        {"operator": "Ti-insert", "ratio": 0.2, "time_sort": "minimum"},  # duplicate
                    ]
                    return ToolCall("try_augmentation", da_calls[turn - 1])
                return ToolCall("try_parameters", {"overrides": {"learning_rate": 0.0005}})

        suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf-8"))
        profile, model = load_profile(suite.task, suite.dataset, suite.model)
        task = TaskSpec(task=suite.task, dataset=suite.dataset, city=suite.city, model=suite.model,
                        mode="joint", metric_name=suite.metric_name, higher_is_better=True)
        policy = OptimizerPolicy(
            policy_version="joint-da-guard",
            da_guidance="Prefer Ti-insert over cropping.",
            allowed_da_operators=("Ti-insert", "Ti-replace"),
            skip_repeated_da=True,
            po_parent_mode="best_overall",
        )
        provider = JointStepProvider()
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                BACKENDS, fixture=lambda state, *_: ImprovingMockBackend(state, None, model)):
            root = Path(folder)
            config = RunConfig(python=Path(sys.executable), formatted_input=root / "mock.csv", runs_dir=root,
                               stage_turns=3, policy=policy, fixed_partition=suite.cases[0].partition)
            run_dir = HarnessOrchestrator(task, config, {**profile, "backend": "fixture"}, model, provider).run()
            events = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            disallowed = [e for e in events if e["event"] == "da_proposal_check"]
            dups = [e for e in events if e["event"] == "da_duplicate_skipped"]
            self.assertEqual(len(disallowed), 1)
            self.assertEqual(disallowed[0]["error_type"], "da_operator_disallowed")
            self.assertEqual(len(dups), 1)
            self.assertIn("Prefer Ti-insert over cropping.", provider.da_messages[0][0]["content"])
            da_payload = json.loads(provider.da_messages[0][1]["content"])
            self.assertEqual(da_payload["allowed_da_operators"], ["Ti-insert", "Ti-replace"])

    def test_joint_mode_llm_evolution_cycle_and_selector(self):
        eh = Path(__file__).resolve().parents[1] / "eval_harness"
        diag_path = eh / "foursquare_nyc_joint42_diagnosis.json"
        sel_path = eh / "foursquare_nyc_joint42_selection.json"
        fin_path = eh / "foursquare_nyc_joint42_final.json"

        def fake_call(messages, model, base_url=None, timeout=90, temperature=0.2, extra_body=None):
            return json.dumps({
                "rationale": "Guide joint DA+PO to avoid repeated augmentations and allow PO hill climbing.",
                "expected_effect": "Improve end-to-end validation Recall@5.",
                "changes": {
                    "da_guidance": "Prefer Ti-insert or Ti-replace on short check-in sessions.",
                    "skip_repeated_da": True,
                    "po_parent_mode": "best_overall",
                },
            })

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()), \
                patch("traj_rsi.proposer.call_proposer_llm", side_effect=fake_call):
            root = Path(folder)
            # Shrink selection/final to 1 case each in temp dir so mock test finishes in <1s
            sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
            sel_data["cases"] = sel_data["cases"][:1]
            sel_small = root / "sel_joint.json"
            sel_small.write_text(json.dumps(sel_data), encoding="utf-8")
            fin_data = json.loads(fin_path.read_text(encoding="utf-8"))
            fin_data["cases"] = fin_data["cases"][:1]
            fin_small = root / "fin_joint.json"
            fin_small.write_text(json.dumps(fin_data), encoding="utf-8")

            diagnostic = root / "diagnosis.json"
            diagnostic.write_text(json.dumps(sample_diagnosis()), encoding="utf-8")
            code = evolution_main([
                "--diagnosis-report", str(diagnostic),
                "--diagnosis-suite", str(diag_path),
                "--selection-suite", str(sel_small),
                "--final-suite", str(fin_small),
                "--proposer", "llm",
                "--rounds", "1",
                "--max-policy-edits", "3",
                "--output-dir", str(root / "out"),
            ])
            self.assertEqual(code, 0)
            study = json.loads(next((root / "out/mock/studies").glob("*/study.json")).read_text(encoding="utf-8"))
            # 1 case * 2 arms * (1 baseline + 2 stages * 2 turns) = 10 train calls per round
            self.assertEqual(study["reserved_train_calls_per_round"], 10)
            round_dir = Path(study["rounds"][0]["decision_path"]).parent
            patch_data = json.loads((round_dir / "patch.json").read_text(encoding="utf-8"))
            self.assertEqual(patch_data["target"], "joint_harness")
            ledger = read_sim_ledger(root / "out/mock")
            self.assertEqual(len(ledger), 1)
            self.assertIn("da_guidance", ledger[0]["policy_diff"])

    def test_po76_and_joint76_2_plus_2_plus_1_suites_and_aux_users(self):
        from harness.libcity_data import partition_fingerprint, prepare_sessions
        from harness.schemas import FixedPartition
        from traj_rsi.strategy import check_suite_roles

        eh = Path(__file__).resolve().parents[1] / "eval_harness"
        for prefix in ("po76", "joint76"):
            diag = Suite.model_validate_json((eh / f"foursquare_nyc_{prefix}_diagnosis.json").read_text(encoding="utf-8"))
            sel = Suite.model_validate_json((eh / f"foursquare_nyc_{prefix}_selection.json").read_text(encoding="utf-8"))
            fin = Suite.model_validate_json((eh / f"foursquare_nyc_{prefix}_final.json").read_text(encoding="utf-8"))
            check_suite_roles(diag, sel, fin)
            self.assertEqual((len(diag.cases), len(sel.cases), len(fin.cases)), (6, 6, 3))
            self.assertEqual({len(c.partition.user_ids) for c in diag.cases}, {76})
            self.assertEqual({len(c.partition.user_ids) for c in sel.cases}, {76})
            self.assertEqual({len(c.partition.user_ids) for c in fin.cases}, {153})

        # Verify prepare_sessions accepts mixed full + short-history users (10 sessions -> train=8, val=1, test=1)
        split_cfg = {
            "min_session_len": 3, "max_session_len": 30,
            "min_session_len_test": 1, "max_session_len_test": 500,
            "min_sessions": 3, "train_rate": 0.8, "eval_rate": 0.1,
            "sample_one_traj_of_user": False, "prompt_num": 500,
        }
        def make_sessions(n):
            return [
                [[i * 3 + j, 0, f"2012-04-{(i + 1):02d}T10:0{j}:00Z", 1, j + 1, -74.0, 40.7, "Cat"]
                 for j in range(3)]
                for i in range(n)
            ]
        sessions = {"1": make_sessions(20), "2": make_sessions(10)}
        mapping = {str(k): {"lon": -74.0, "lat": 40.7} for k in (1, 2, 3)}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, mp = root / "sessions.json", root / "map.json"
            src.write_text(json.dumps(sessions), encoding="utf-8")
            mp.write_text(json.dumps(mapping), encoding="utf-8")
            fp = partition_fingerprint(sessions, split_cfg, mapping)
            stats = prepare_sessions(
                src, mp, root / "out.json", root / "geo", split_cfg, None,
                FixedPartition(user_ids=[1, 2], sha256=fp),
            )
            self.assertEqual(stats["users"], 2)
            self.assertGreater(stats["samples"]["train"], 0)
            self.assertGreater(stats["samples"]["validation"], 0)
            self.assertGreater(stats["samples"]["test"], 0)
            # Only short-history user -> empty val/test aggregate must still fail
            fp_short = partition_fingerprint({"2": sessions["2"]}, split_cfg, mapping)
            with self.assertRaises(ValueError):
                prepare_sessions(
                    src, mp, root / "out2.json", root / "geo2", split_cfg, None,
                    FixedPartition(user_ids=[2], sha256=fp_short),
                )

    def test_llm_max_tokens_default_and_selector_baseline_tolerance(self):
        from harness.llm_provider import OpenAICompatibleProvider
        from eval_harness.suite import digest_json
        from traj_rsi.strategy import PolicyPatch, parent_signatures_match

        provider = OpenAICompatibleProvider("dummy-model")
        self.assertEqual(provider.max_tokens, 800)
        custom = OpenAICompatibleProvider("dummy-model", extra_body={"max_tokens": 1024})
        self.assertEqual(custom.max_tokens, 1024)
        self.assertNotIn("max_tokens", custom.extra_body)

        # Structural mismatch always fails regardless of validation tolerance
        self.assertFalse(parent_signatures_match(["shaA", {"lr": 0.001}, 0.40], ["shaB", {"lr": 0.001}, 0.40], 0.05))
        self.assertFalse(parent_signatures_match(["shaA", {"lr": 0.001}, 0.40], ["shaA", {"lr": 0.002}, 0.40], 0.05))
        # Numeric drift within tolerance passes, beyond fails
        self.assertTrue(parent_signatures_match(["shaA", {"lr": 0.001}, 0.400], ["shaA", {"lr": 0.001}, 0.404], 0.005))
        self.assertFalse(parent_signatures_match(["shaA", {"lr": 0.001}, 0.400], ["shaA", {"lr": 0.001}, 0.410], 0.005))

        eh = Path(__file__).resolve().parents[1] / "eval_harness"
        criteria = AcceptanceCriteria.model_validate_json((eh / "criteria_joint76.json").read_text(encoding="utf-8"))
        self.assertEqual(criteria.max_baseline_validation_diff, 0.005)
        self.assertEqual(criteria.min_positive_case_fraction, 0.5)
        self.assertEqual(criteria.min_mean_net_validation_gain, 0.01)
        fixed = OptimizerPolicy.model_validate_json((eh / "fixed_patch_joint76.json").read_text(encoding="utf-8"))
        self.assertEqual(fixed.max_effective_changes, 1)
        self.assertTrue(fixed.avoid_noop_po)
        rep = Suite.model_validate_json((eh / "foursquare_nyc_joint76_repeatability.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rep.cases), 2)

        # Verify select() uses max_baseline_validation_diff, min_mean_net_validation_gain, and min_positive_case_fraction
        suite_sha = digest_json(rep.model_dump(mode="json"))
        parent = OptimizerPolicy(policy_version="po-unrestricted-v1")
        cand = OptimizerPolicy(policy_version="po-cand-v1", parent_policy_version="po-unrestricted-v1",
                               patch_id="patch-1", skip_repeated_da=True)
        def make_multi_report(eval_id, policy, case_scores):
            cases = []
            for idx, (base_val, best_val) in enumerate(case_scores):
                cases.append({
                    "case_id": f"case-{idx}", "seed": 10 + idx,
                    "partition_sha256": f"part-{idx}",
                    "run_id": f"run-{eval_id}-{idx}", "status": "done", "completed": True,
                    "validation": best_val, "baseline_validation": base_val, "test": best_val,
                    "train_attempts": 5, "decision_count": 6, "tool_calls": 6,
                    "tool_failures": {}, "training_failures": 0,
                    "input_tokens": 1000, "output_tokens": 200, "seconds": 100.0,
                    "decisions": [], "da_trials": [], "po_trials": [],
                    "response_models": [rep.llm_model], "system_fingerprints": ["fp-1"],
                })
            return {
                "evaluation_id": eval_id, "suite_id": rep.suite_id, "suite_purpose": "policy_selection",
                "suite_config_sha256": suite_sha, "protocol_sha256": "proto-sha",
                "data_sha256": rep.data_sha256, "backend": "real", "llm_model": rep.llm_model,
                "llm_identity": {"model": rep.llm_model, "response_models": [rep.llm_model], "system_fingerprints": ["fp-1"]},
                "harness_source": {"sha256": "src-sha"}, "experience_retrieval": False,
                "distilled_experiences_sha256": None,
                "higher_is_better": True, "metric": "Recall@5", "metric_name": "Recall@5",
                "aggregate": {"mean_validation": sum(v for _, v in case_scores) / len(case_scores)},
                "policy": policy.model_dump(mode="json"),
                "cases": cases,
            }

        patch_obj = PolicyPatch(
            patch_id="patch-1", parent_policy_version=parent.policy_version, target="joint_harness",
            reason="test", changes=cand, expected_effect="test", validation_criteria=criteria,
            selection_suite_sha256=suite_sha, rule="llm_proposal", parent_policy=parent,
        )

        # 1) Small baseline drift (0.003 <= 0.005) with genuine net gain (+0.012 >= 0.01) and 100% positive -> accepted
        ref = make_multi_report("ref", parent, [(0.400, 0.410)])
        cand_ok = make_multi_report("cand-ok", cand, [(0.403, 0.425)])
        decision_ok = select(patch_obj, ref, cand_ok)
        self.assertEqual(decision_ok["acceptance_status"], "accepted")
        self.assertAlmostEqual(decision_ok["mean_baseline_validation_delta"], 0.003, places=6)
        self.assertAlmostEqual(decision_ok["mean_net_validation_gain"], 0.012, places=6)
        self.assertEqual(decision_ok["positive_case_metric"], "net_validation_gain")
        self.assertEqual(decision_ok["positive_case_fraction"], 1.0)

        lower_start = make_multi_report("lower-start", cand, [(0.396, 0.418)])
        self.assertEqual(select(patch_obj, ref, lower_start)["acceptance_status"], "accepted")

        # 2) Baseline drift illusion: raw gain +0.012 >= 0.01, baseline drift +0.004 <= 0.005, but net gain +0.008 < 0.01 -> rejected
        cand_illusion = make_multi_report("cand-illusion", cand, [(0.404, 0.422)])
        decision_illusion = select(patch_obj, ref, cand_illusion)
        self.assertEqual(decision_illusion["acceptance_status"], "rejected")
        self.assertTrue(any("Mean net validation gain" in r for r in decision_illusion["reasons"]))

        # 3) Skewed outlier: 1/4 improves (+0.09), 3/4 regress (-0.015) -> mean +0.01125 >= 0.01, no reg > 0.02,
        #    but positive_case_fraction = 0.25 < 0.5 -> rejected!
        ref_4 = make_multi_report("ref4", parent, [(0.40, 0.41)] * 4)
        cand_skew = make_multi_report("cand-skew", cand, [(0.40, 0.50), (0.40, 0.395), (0.40, 0.395), (0.40, 0.395)])
        decision_skew = select(patch_obj, ref_4, cand_skew)
        self.assertEqual(decision_skew["acceptance_status"], "rejected")
        self.assertAlmostEqual(decision_skew["positive_case_fraction"], 0.25, places=6)
        self.assertTrue(any("positive-case fraction" in r for r in decision_skew["reasons"]))

        # 4) Steady candidate: 2/4 improve (+0.025, +0.025), 2/4 tie (0.0, 0.0) -> 0.5 >= 0.5, mean +0.0125 -> accepted!
        cand_steady = make_multi_report("cand-steady", cand, [(0.40, 0.435), (0.40, 0.435), (0.40, 0.41), (0.40, 0.41)])
        decision_steady = select(patch_obj, ref_4, cand_steady)
        self.assertEqual(decision_steady["acceptance_status"], "accepted")
        self.assertAlmostEqual(decision_steady["positive_case_fraction"], 0.5, places=6)

        paired = make_multi_report("reliability-ref", parent, [(0.40, 0.41)] * 2)
        improved = make_multi_report("reliability-cand", cand, [(0.40, 0.43)] * 2)
        improved["cases"][0]["tool_failures"] = {
            "po_change_limit": 1, "po_no_change": 1, "po_duplicate": 1, "da_duplicate": 1,
        }
        self.assertEqual(select(patch_obj, paired, improved)["acceptance_status"], "accepted")
        paired["cases"][0].update(training_failures=1, tool_failures={"runtime_error": 1})
        improved["cases"][1].update(training_failures=1, tool_failures={"runtime_error": 1})
        self.assertEqual(select(patch_obj, paired, improved)["acceptance_status"], "accepted")
        improved["cases"][1]["training_failures"] = 2
        self.assertEqual(select(patch_obj, paired, improved)["acceptance_status"], "rejected")
        improved["cases"][1].update(training_failures=0, tool_failures={"runtime_error": 2})
        self.assertEqual(select(patch_obj, paired, improved)["acceptance_status"], "rejected")

        # 5) Strict default criteria (1e-9) rejects the 0.003 baseline diff
        strict_patch = patch_obj.model_copy(update={"validation_criteria": AcceptanceCriteria()})
        decision_strict = select(strict_patch, ref, cand_ok)
        self.assertEqual(decision_strict["acceptance_status"], "rejected")
        self.assertTrue(any("same baseline validation" in r for r in decision_strict["reasons"]))

        # 6) Efficiency saving pass: non-declining validation with >=20% train call saving -> accepted without gain
        cand_efficient = make_multi_report("cand-eff", cand, [(0.400, 0.410)])
        cand_efficient["cases"][0]["train_attempts"] = 4  # 20% saving vs ref's 5
        decision_eff = select(patch_obj, ref, cand_efficient)
        self.assertEqual(decision_eff["acceptance_status"], "accepted", decision_eff["reasons"])
        self.assertAlmostEqual(decision_eff["training_saving_fraction"], 0.2, places=6)
        for scores, expected, fraction in [
            ([0.435, 0.410, 0.400, 0.400], "accepted", 0.5),
            ([0.445, 0.400, 0.400, 0.400], "rejected", 0.25),
        ]:
            report = make_multi_report("eff-mixed", cand, [(0.40, score) for score in scores])
            for case in report["cases"]:
                case["train_attempts"] = 4
            decision = select(patch_obj, ref_4, report)
            self.assertEqual(decision["acceptance_status"], expected, decision["reasons"])
            self.assertEqual(decision["nonnegative_case_fraction"], fraction)
        cand_eff_decline = make_multi_report("cand-eff-bad", cand, [(0.400, 0.409)])
        cand_eff_decline["cases"][0]["train_attempts"] = 4
        self.assertEqual(select(patch_obj, ref, cand_eff_decline)["acceptance_status"], "rejected")


if __name__ == "__main__":
    unittest.main()
