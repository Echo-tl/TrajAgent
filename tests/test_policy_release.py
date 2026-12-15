import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from eval_harness.runner import DEFAULT_SUITE
from eval_harness.suite import REPO, Suite, digest_json
from harness.diagnostic_context import DiagnosticReport
from harness.policy_registry import INITIAL_POLICY, read_json
from harness.state import write_json
from test_strategy_evolution import diagnosis_input
from traj_rsi.evolution import commit_decision
from traj_rsi.release import assess
from traj_rsi.strategy import AcceptanceCriteria, propose, select


def run_drill(root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    registry = root / "registry"
    registry.mkdir()
    suites = {}
    for role in ("selection", "monitoring"):
        source = DEFAULT_SUITE.with_name(f"foursquare_nyc_po_release_{role}.json")
        suite = read_json(source)
        suite["cases"] = suite["cases"][:1]
        suites[role] = Suite.model_validate(suite)
        write_json(root / f"{role}.json", suite)

    def run_python(module, args):
        completed = subprocess.run([sys.executable, "-B", "-m", module, *args], cwd=REPO, check=True,
                                   capture_output=True, encoding="utf-8",
                                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        return completed.stdout

    def evaluate(label, role, *policy_args):
        batch = root / label
        run_python("eval_harness.runner", [
            "run", "--backend", "mock", "--version", label, "--suite", str(root / f"{role}.json"),
            "--output-dir", str(batch), "--no-experience-retrieval", *policy_args,
        ])
        path = next(batch.glob("*/report.json"))
        return read_json(path)

    patch = propose(DiagnosticReport.model_validate(diagnosis_input()), suites["selection"],
                    INITIAL_POLICY, AcceptanceCriteria(min_mean_net_validation_gain=0.01), avoid_noop=True)
    write_json(root / "patch.json", patch.model_dump(mode="json"))
    write_json(root / "stable_policy.json", INITIAL_POLICY.model_dump(mode="json"))
    write_json(root / "candidate_policy.json", patch.changes.model_dump(mode="json"))
    stable_args = ("--policy", str(root / "stable_policy.json"))
    reference = evaluate("selection-parent", "selection", *stable_args)
    candidate = evaluate("selection-candidate", "selection", "--policy", str(root / "candidate_policy.json"))
    candidate["evaluation_id"] += "-controlled"
    for row in candidate["cases"]:
        row["validation"] += 0.05
    write_json(root / "controlled_selection_candidate.json", candidate)
    decision = select(patch, reference, candidate)
    decision.update(backend="mock", monitoring={
        "suite_sha256": digest_json(suites["monitoring"].model_dump(mode="json")),
        "max_mean_validation_drop": 0.02, "higher_is_better": True, "experience_retrieval": False,
    })
    if decision["acceptance_status"] != "accepted":
        raise AssertionError(decision["reasons"])
    commit_decision(registry, patch, decision)
    write_json(root / "publication.json", decision)
    write_json(root / "registry_after_publication.json", read_json(registry / "registry.json"))
    active_args = ("--policy-registry", str(registry))
    live = evaluate("first-process-after-publication", "monitoring", *active_args)
    stable = evaluate("monitoring-stable-policy", "monitoring", *stable_args)
    healthy = assess(registry, stable, live)
    if healthy["status"] != "retained":
        raise AssertionError(healthy)
    degraded = {**live, "evaluation_id": live["evaluation_id"] + "-controlled",
                "cases": [{**row, "validation": row["validation"] - 0.1} for row in live["cases"]]}
    write_json(root / "controlled_monitoring_active.json", degraded)
    write_json(root / "monitoring_stable_report.json", stable)
    result = run_python("traj_rsi.release", [
        "--registry", str(registry), "--stable-report", str(root / "monitoring_stable_report.json"),
        "--active-report", str(root / "controlled_monitoring_active.json"),
    ])
    rollback = json.loads(result)
    write_json(root / "rollback.json", rollback)
    restored = evaluate("second-process-after-rollback", "monitoring", *active_args)

    def evidence(report):
        case = report["cases"][0]
        path = Path(case["run_dir"])
        state = read_json(path / "state.json")
        events = [json.loads(line) for line in (path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        checks = [event for event in events if event["event"] == "po_proposal_check"]
        return {"policy_version": state["policy_version"], "trace": str(path / "trace.jsonl"),
                "policy_checks": len(checks)}

    record = {"kind": "controlled_mock_release_drill", "publication": decision["acceptance_status"],
              "healthy_monitoring": healthy["status"], "rollback": rollback,
              "first_process": evidence(live), "second_process": evidence(restored)}
    write_json(root / "drill.json", record)
    return record


class PolicyReleaseTest(unittest.TestCase):
    def test_publish_and_rollback_reach_new_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            result = run_drill(Path(folder) / "drill")
        self.assertEqual(result["publication"], "accepted")
        self.assertEqual(result["healthy_monitoring"], "retained")
        self.assertEqual(result["rollback"]["status"], "rolled_back")
        self.assertEqual(result["first_process"]["policy_version"], result["rollback"]["from_policy_version"])
        self.assertGreater(result["first_process"]["policy_checks"], 0)
        self.assertEqual(result["second_process"]["policy_version"], INITIAL_POLICY.policy_version)
        self.assertEqual(result["second_process"]["policy_checks"], 0)

    def test_single_case_regression_triggers_rollback_even_when_mean_passes(self):
        with tempfile.TemporaryDirectory() as folder:
            registry = Path(folder)
            candidate_policy = INITIAL_POLICY.model_copy(update={
                "policy_version": "po-candidate", "parent_policy_version": INITIAL_POLICY.policy_version,
                "patch_id": "patch-test", "max_effective_changes": 1, "avoid_noop_po": True,
            })
            suite_hash = "suite-hash-fixture"
            write_json(registry / "registry.json", {
                "current": candidate_policy.model_dump(mode="json"),
                "backend": "mock",
                "decisions": [],
                "release": {
                    "policy": candidate_policy.model_dump(mode="json"),
                    "previous": INITIAL_POLICY.model_dump(mode="json"),
                    "release_id": "rel-1",
                    "backend": "mock",
                    "monitoring": {
                        "suite_sha256": suite_hash,
                        "max_mean_validation_drop": 0.02,
                        "max_case_validation_drop": 0.05,
                        "higher_is_better": True,
                        "experience_retrieval": False,
                    },
                },
            })

            def make_report(eval_id, policy, validations):
                cases = []
                for idx, val in enumerate(validations, 1):
                    cases.append({
                        "case_id": f"monitor-{idx}", "seed": idx, "partition_sha256": f"part-{idx}",
                        "run_id": f"run-{idx}", "status": "done", "completed": True,
                        "validation": val, "test": val, "train_attempts": 3, "decision_count": 2,
                        "input_tokens": 100, "output_tokens": 20, "seconds": 10.0,
                        "po_trials": [{
                            "parent_sessions_sha256": f"sess-{idx}",
                            "parent_config": {"lr": 0.001},
                            "parent_validation": 0.2,
                        }],
                    })
                return {
                    "suite_id": "monitoring", "suite_purpose": "post_release",
                    "suite_config_sha256": suite_hash, "protocol_sha256": "proto",
                    "metric": "Recall@5", "higher_is_better": True, "evaluation_id": eval_id,
                    "version": eval_id, "llm_model": "offline", "harness_source": {"sha256": "h"},
                    "llm_identity": {"model": "offline"}, "experience_retrieval": False,
                    "backend": "mock", "policy": policy.model_dump(mode="json"),
                    "cases": cases, "aggregate": {},
                }

            stable = make_report("stable", INITIAL_POLICY, [0.30, 0.30])
            # Case 1 drops by -0.08 (> 0.05 case threshold), Case 2 gains +0.07 -> mean delta is -0.005 (< 0.02 mean threshold).
            live = make_report("live", candidate_policy, [0.22, 0.37])
            event = assess(registry, stable, live)
            self.assertEqual(event["status"], "rolled_back")
            self.assertEqual(event["worst_case_id"], "monitor-1")
            self.assertAlmostEqual(event["worst_case_validation_gain"], -0.08)
            self.assertIn("single-case decline", event["reason"])
            state = read_json(registry / "registry.json")
            self.assertEqual(state["current"]["policy_version"], INITIAL_POLICY.policy_version)
            self.assertIsNone(state["release"])
