import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from eval_harness.report import aggregate, check_pair_identity, compare, decision_stats, save_comparison
from eval_harness.runner import main
from harness.libcity_data import partition_fingerprint


class EvaluationTest(unittest.TestCase):
    def test_pair_identity_accepts_self_hosted_routing_prefix_only(self):
        requested = "self-hosted/deepseek-v4.1-flash-1017"
        report = {"llm_model": requested, "harness_source": "source",
                  "llm_identity": {"model": requested, "response_models": ["deepseek-v4.1-flash-1017"]}}
        check_pair_identity(report, report, "po_policy")
        report["llm_identity"]["response_models"] = ["deepseek-v4.1-flash-9999"]
        with self.assertRaisesRegex(ValueError, "different from the requested model"):
            check_pair_identity(report, report, "po_policy")

    def test_pair_identity_allows_configured_fallback_in_either_arm(self):
        requested = "self-hosted/deepseek-v4.1-flash-1017"
        configured = {"model": requested, "endpoint_sha256": "a",
                      "fallback_model": "deepseek-v4.1-flash-1017", "fallback_endpoint_sha256": "a"}
        reference = {"llm_model": requested, "harness_source": "source",
                     "llm_identity": {**configured, "response_models": ["deepseek-v4.1-flash-1017"]}}
        # The hosted API reports the fallback without its date suffix.
        candidate = {**reference, "llm_identity": {
            **configured, "response_models": ["deepseek-v4.1-flash", "deepseek-v4.1-flash-1017"]}}
        check_pair_identity(reference, candidate, "po_policy")
        other = {**candidate, "llm_identity": {**candidate["llm_identity"], "fallback_model": "other-model"}}
        with self.assertRaisesRegex(ValueError, "differs in llm_identity"):
            check_pair_identity(reference, other, "po_policy")
        unknown = {**candidate, "llm_identity": {**configured, "response_models": ["other-model"]}}
        with self.assertRaisesRegex(ValueError, "different from the requested model"):
            check_pair_identity(reference, unknown, "po_policy")
        # Without a configured fallback, the hosted name of another deployment is still rejected.
        plain = {"llm_model": requested, "harness_source": "source",
                 "llm_identity": {"model": requested, "response_models": ["deepseek-v4.1-flash-1017"]}}
        mixed = {**plain, "llm_identity": {"model": requested, "response_models": ["deepseek-v4.2-flash"]}}
        with self.assertRaisesRegex(ValueError, "different from the requested model"):
            check_pair_identity(plain, mixed, "po_policy")
        # A second fallback on another provider adds its own served name.
        tiered = {**configured, "fallback2_model": "deepseek-flash", "fallback2_endpoint_sha256": "b"}
        three = {"llm_model": requested, "harness_source": "source",
                 "llm_identity": {**tiered, "response_models": ["deepseek-flash", "deepseek-v4.1-flash"]}}
        check_pair_identity(three, {**three, "llm_identity": {**tiered, "response_models": []}}, "po_policy")
        with self.assertRaisesRegex(ValueError, "differs in llm_identity"):
            check_pair_identity(three, {**three, "llm_identity": {**configured, "response_models": []}}, "po_policy")
        with self.assertRaisesRegex(ValueError, "different from the requested model"):
            check_pair_identity(reference, {**reference, "llm_identity": {
                **configured, "response_models": ["deepseek-flash"]}}, "po_policy")

    def test_mock_suite_and_automatic_comparison(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            args = ["run", "--backend", "mock", "--version", "fixture", "--output-dir", str(root)]
            self.assertEqual(main(args), 0)
            reference = next(root.glob("*/report.json"))
            self.assertEqual(main([*args, "--no-experience-retrieval", "--comparison-kind", "retrieval",
                                   "--compare-to", str(reference)]), 0)
            comparison = json.loads(next(root.glob("*/comparison.json")).read_text(encoding="utf-8"))
            self.assertEqual(comparison["paired_count"], 2)
            self.assertEqual(comparison["mean_delta"]["test"], 0)
            self.assertEqual(comparison["mean_delta"]["train_attempts"], 0)
            self.assertTrue(comparison["reference"]["experience_retrieval"])
            self.assertFalse(comparison["candidate"]["experience_retrieval"])
            self.assertEqual(comparison["pairs"][0]["changed_decisions"], [])
            self.assertEqual(comparison["kind"], "retrieval")
            self.assertEqual(comparison["pairs"][0]["experience"]["candidate"]["injection_turns"], 0)
            report = json.loads(reference.read_text(encoding="utf-8"))
            self.assertEqual(report["aggregate"]["valid_case_rate"], 1)
            self.assertAlmostEqual(report["aggregate"]["mean_test_gain"], -0.05)
            with self.assertRaisesRegex(ValueError, "protocols differ"):
                compare(report, {**report, "protocol_sha256": "changed"})
            with self.assertRaisesRegex(ValueError, "llm_model"):
                compare(report, {**report, "llm_model": "different-model"}, "retrieval")
            with self.assertRaisesRegex(ValueError, "llm_identity"):
                compare(report, {**report, "llm_identity": {"endpoint_sha256": "different"}}, "retrieval")
            with self.assertRaisesRegex(ValueError, "opposite retrieval"):
                compare(report, report, "retrieval")
            candidate_cases = [dict(case) for case in report["cases"]]
            first, *later = candidate_cases[0]["decisions"]
            candidate_cases[0]["decisions"] = [{**first, "arguments": {"length": 7}}, *later]
            result = compare(report, {**report, "cases": candidate_cases})
            changes = result["pairs"][0]["changed_decisions"]
            self.assertEqual(len(changes), 1)
            self.assertEqual(changes[0]["candidate"]["arguments"], {"length": 7})

    def test_mock_failures_do_not_get_counted_as_valid_cases(self):
        for fault in ("timeout", "oom", "invalid_metrics"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    status = main(["run", "--backend", "mock", "--version", "fixture",
                                   "--output-dir", directory, "--mock-fault", fault])
                self.assertEqual(status, 1)
                path = next(Path(directory).glob("*/report.json"))
                report = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(report["aggregate"]["workflow_completion_rate"], 1)
                self.assertEqual(report["aggregate"]["valid_case_rate"], 0)
                self.assertIsNone(report["aggregate"]["mean_test"])

    def test_no_call_and_invalid_arguments_count_as_failed_proposals(self):
        decision = {"event": "decision", "stage": "optimize_da", "source": "tool_call",
                    "tool": "try_augmentation", "input_tokens": 10, "output_tokens": 2}
        invalid = {"event": "tool_end", "tool": "try_augmentation", "error_type": "validation_error"}
        no_call = {**decision, "stage": "optimize_po", "source": "none", "tool": ""}
        oom = {"event": "tool_end", "tool": "try_augmentation", "error_type": "oom"}
        stats = decision_stats([decision, invalid, decision, oom, no_call])
        self.assertEqual(stats["first_attempt_valid"], 0)
        self.assertEqual(stats["valid_args_count"], 1)
        self.assertEqual(stats["decision_count"], 3)

    def test_partition_fingerprint_tracks_session_order_and_coordinates(self):
        split = {"min_session_len": 1, "max_session_len": 10, "min_sessions": 1,
                 "train_rate": 0.5, "eval_rate": 0.25,
                 "min_session_len_test": 1, "max_session_len_test": 10}
        sessions = {"1": [[1], [2], [3], [4]]}
        mapping = {"1": {"lon": 0, "lat": 0}}
        base = partition_fingerprint(sessions, split, mapping)
        self.assertNotEqual(base, partition_fingerprint({"1": list(reversed(sessions["1"]))}, split, mapping))
        self.assertNotEqual(base, partition_fingerprint(sessions, split, {"1": {"lon": 1, "lat": 0}}))

    def test_multi_metric_summary_and_std_reporting(self):
        def make_report(eval_id, vals, tests, r1, mrr):
            cases = []
            for idx, (v, t, a, m) in enumerate(zip(vals, tests, r1, mrr), 1):
                cases.append({
                    "case_id": f"case-{idx}", "seed": idx, "partition_sha256": f"p{idx}",
                    "run_id": f"r{idx}", "status": "done", "completed": True,
                    "validation": v, "test": t, "test_gain": t - 0.1,
                    "test_metrics": {"Recall@5": t, "Recall@1": a, "MRR@5": m},
                    "train_attempts": 3, "decision_count": 2, "first_attempt_count": 1,
                    "first_attempt_valid": 1, "valid_args_count": 2,
                    "input_tokens": 100, "output_tokens": 20, "seconds": 10.0,
                })
            return {
                "suite_id": "fixture", "protocol_sha256": "proto", "metric": "Recall@5",
                "higher_is_better": True, "evaluation_id": eval_id, "version": eval_id,
                "llm_model": "offline", "harness_source": {"sha256": "x"},
                "llm_identity": {"model": "offline"}, "experience_retrieval": False,
                "backend": "mock", "cases": cases, "aggregate": aggregate(cases),
            }

        ref = make_report("ref", [0.20, 0.40], [0.20, 0.30], [0.10, 0.20], [0.15, 0.25])
        cand = make_report("cand", [0.25, 0.41], [0.22, 0.36], [0.12, 0.26], [0.17, 0.31])
        self.assertAlmostEqual(ref["aggregate"]["test_metrics_summary"]["Recall@1"]["mean"], 0.15)
        self.assertGreater(ref["aggregate"]["std_test"], 0)
        full = compare(ref, cand, include_test=True)
        self.assertIn("std_delta", full)
        self.assertAlmostEqual(full["test_metrics_delta"]["Recall@1"]["mean"], 0.04)
        self.assertAlmostEqual(full["test_metrics_delta"]["MRR@5"]["mean"], 0.04)
        hidden = compare(ref, cand, include_test=False)
        self.assertNotIn("test_metrics_delta", hidden)
        self.assertNotIn("test_metrics_summary", hidden["reference_aggregate"])
        self.assertNotIn("std_test", hidden["reference_aggregate"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref_path = root / "ref.json"
            ref_path.write_text(json.dumps(ref), encoding="utf-8")
            save_comparison(ref_path, cand, root)
            markdown = (root / "comparison.md").read_text(encoding="utf-8")
            self.assertIn("Mean ± Std", markdown)
            self.assertIn("Multi-metric test summary", markdown)
            self.assertIn("MRR@5", markdown)


if __name__ == "__main__":
    unittest.main()
