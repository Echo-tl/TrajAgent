import unittest

from traj_rsi.__main__ import agent_report
from traj_rsi.diagnosis import compare_within_runs, config_diff, identify_patterns


def row(run, partition, outcome, **changes):
    scope = {"task": "task", "dataset": "dataset", "city": "city", "model": "model",
             "metric": "score", "higher_is_better": True}
    return {
        "run_id": run, "case_id": partition, "scope": scope, "stage": "optimize_po",
        "step_id": "optimize_po:1", "snapshot_id": f"{run}/optimize_po:1/before",
        "exp_id": "exp-002", "parent_exp_id": "exp-001", "partition_sha256": partition,
        "seed": 0, "tool": "try_parameters", "outcome": outcome, "validation": 0.2,
        "parent_validation": 0.3, "gain": -0.1, "experiment_log": None,
        "effective_changes": config_diff({"a": 1, "b": 2, "c": 3}, {"a": 2, "b": 3, "c": 4}),
        "repeats_step_id": None, "training_started": True,
        "protocol_sha256": "protocol", "llm_model": "qwen", "version": "H0", **changes,
    }


class TraceDiagnosisTest(unittest.TestCase):
    def test_effective_changes_and_unknown_snapshots(self):
        changes = config_diff({"unchanged": 32, "learning_rate": 0.1},
                              {"unchanged": 32, "learning_rate": 0.01, "new": None})
        self.assertEqual([change["parameter"] for change in changes], ["learning_rate", "new"])
        self.assertFalse(changes[1]["present_before"])
        self.assertIsNone(config_diff(None, {}))

    def test_repeats_do_not_count_as_distinct_partitions_and_counterexamples_remain(self):
        examples = [row("first", "a", "regressed"), row("repeat", "a", "regressed")]
        observed = identify_patterns(examples)[0]
        self.assertEqual(observed["status"], "observed")
        self.assertEqual(agent_report([observed]).findings, [])
        examples.extend([row("other", "b", "regressed"), row("tie", "b", "tied", gain=0.0)])
        recurring = identify_patterns(examples)[0]
        self.assertEqual(recurring["status"], "recurring")
        self.assertEqual(len(recurring["counterexamples"]), 1)
        hints = agent_report([recurring]).findings
        self.assertEqual(hints[0].supporting_partitions, 2)
        self.assertEqual({record.run_id for record in hints[0].evidence}, {"first", "other"})
        self.assertNotIn("test", hints[0].model_dump_json())

    def test_different_protocols_and_versions_are_not_pooled(self):
        examples = [row("r1", "a", "regressed"), row("r2", "b", "regressed", version="H1"),
                    row("r3", "c", "regressed", protocol_sha256="different")]
        self.assertTrue(all(pattern["status"] == "observed" for pattern in identify_patterns(examples)))

    def test_within_run_contrast_respects_parent(self):
        examples = [row("one", "a", "regressed"), row("one", "a", "improved", gain=0.1),
                    row("one", "a", "tied", parent_exp_id="exp-004", gain=0.0)]
        contrasts = compare_within_runs(examples)
        self.assertEqual([item["comparison"] for item in contrasts], ["improved_vs_regressed", "parent_reference"])
        self.assertEqual(len(contrasts[0]["improved"]), 1)
        self.assertEqual(len(contrasts[1]["tied"]), 1)
