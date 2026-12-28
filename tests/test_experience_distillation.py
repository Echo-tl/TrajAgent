import json
import tempfile
import unittest
from pathlib import Path

from harness.experience import ExperienceMemory
from harness.memory import WorkingMemory
from harness.schemas import Stage
from traj_rsi.distill import distill, retrieval_quality
from traj_rsi.writeback import GATED_STATUS, gate, write_gated


def observation(run, partition, step=1, outcome="improved", length=3):
    return {
        "suite_purpose": "diagnosis", "scope": {"task": "task", "dataset": "dataset", "city": "city", "model": "model",
                  "metric": "score", "higher_is_better": True},
        "stage": "optimize_da", "run_id": run, "step_id": f"optimize_da:{step}", "exp_id": f"exp-{step + 1:03d}",
        "partition_sha256": partition, "seed": 7, "parent_exp_id": "exp-001", "parent_config_sha256": "config",
        "epochs": 1, "augmentation": {"operator": "Ti-crop", "length": length, "time_sort": "minimum"},
        "outcome": outcome, "gain": 0.03 if outcome == "improved" else -0.02,
    }


class ExperienceDistillationTest(unittest.TestCase):
    def test_same_parent_contrast_preserves_counterevidence_and_deduplicates_partitions(self):
        first = observation("first", "a")
        sibling = observation("first", "a", step=2, outcome="regressed", length=5)
        retry = observation("retry", "a")
        by_length = {rule.action["length"]: rule for rule in distill([first, sibling, retry])}
        positive = by_length[3]
        self.assertEqual(len(positive.supporting_evidence), 2)
        self.assertEqual(positive.supporting_partitions, 1)
        self.assertEqual(positive.contrasts[0].step_id, "optimize_da:2")
        self.assertEqual(positive.validation_status, "provisional")
        second = observation("second", "b")
        self.assertEqual(distill([first, second])[0].validation_status, "corroborated")
        contradiction = observation("third", "c", outcome="regressed")
        result = distill([first, retry, second, contradiction])[0]
        self.assertEqual(result.validation_status, "mixed")
        self.assertEqual(result.counterexamples[0].run_id, "third")
        self.assertEqual(result.quality, "unverified")

    def test_unverified_rules_pass_on_consistent_evidence_but_not_on_noise(self):
        strong = [observation("s1", "a"), observation("s2", "b")]
        weak = [dict(observation("w1", "a", length=5), gain=0.002),
                dict(observation("w2", "b", length=5), gain=0.002)]
        mixed = [observation("m1", "a", length=7), observation("m2", "b", length=7),
                 observation("m3", "c", length=7, outcome="regressed")]
        rules = distill([*strong, *weak, *mixed])
        for row in rules:
            self.assertEqual(row.quality, "unverified")
        kwargs = dict(llm_model=None, allowed_quality=("helpful",))
        rules = [rule.model_copy(update={"conditions": {**rule.conditions, "llm_model": None}}) for rule in rules]
        accepted, _ = gate(rules, **kwargs)
        self.assertEqual(accepted, [])
        accepted, rejected = gate(rules, min_mean_abs_gain=0.01, **kwargs)
        self.assertEqual([rule.action["length"] for rule in accepted], [3])
        reasons = " ".join(reason for item in rejected for reason in item["reasons"])
        self.assertIn("does not reach a consistent mean", reasons)
        harmful = rules[0].model_copy(update={"quality": "harmful"})
        self.assertEqual(gate([harmful], min_mean_abs_gain=0.01, **kwargs)[0], [])

    def test_retrieval_quality_requires_isolation_and_multiple_partitions(self):
        rows = [dict(observation("first", "a"), online_experience_id="online-1"),
                dict(observation("second", "b"), online_experience_id="online-1")]
        case = {"experience": {"candidate": {"injected_ids": ["online-1"], "cited_ids": ["online-1"],
                                             "injection_steps": {"optimize_da:1": ["online-1"]}}},
                "changed_decisions": [{"stage": "optimize_da", "turn": 1}], "validation": 0.03, "test": 0.01}
        comparison = {"suite_purpose": "diagnosis", "kind": "retrieval", "higher_is_better": True, "excluded": [],
                      "candidate": {"backend": "real", "experience_retrieval": True, "evaluation_id": "on"},
                      "reference": {"backend": "real", "experience_retrieval": False, "evaluation_id": "off"},
                      "pairs": [dict(case, case_id="one", partition_sha256="a")]}
        self.assertEqual(distill(rows, retrieval_quality(comparison))[0].quality, "unverified")
        comparison["pairs"].append(dict(case, case_id="two", partition_sha256="b"))
        self.assertEqual(distill(rows, retrieval_quality(comparison))[0].quality, "helpful")
        comparison["pairs"][1]["changed_decisions"] = []
        self.assertEqual(distill(rows, retrieval_quality(comparison))[0].quality, "unverified")

    def test_writeback_gate_filters_and_enables_online_retrieval(self):
        rows = [
            dict(observation("r1", "a"), llm_model="qwen3.5-9b", online_experience_id="online-1"),
            dict(observation("r2", "b"), llm_model="qwen3.5-9b", online_experience_id="online-1"),
            dict(observation("r3", "a", length=5), llm_model="qwen3.5-9b"),
            dict(observation("r4", "a", length=7), llm_model="other-llm"),
            dict(observation("r5", "b", length=7), llm_model="other-llm"),
        ]
        case = {"experience": {"candidate": {"injected_ids": ["online-1"], "cited_ids": ["online-1"],
                                             "injection_steps": {"optimize_da:1": ["online-1"]}}},
                "changed_decisions": [{"stage": "optimize_da", "turn": 1}], "validation": 0.03, "test": 0.01}
        comparison = {"suite_purpose": "diagnosis", "kind": "retrieval", "higher_is_better": True, "excluded": [],
                      "candidate": {"backend": "real", "experience_retrieval": True, "evaluation_id": "on"},
                      "reference": {"backend": "real", "experience_retrieval": False, "evaluation_id": "off"},
                      "pairs": [dict(case, case_id="one", partition_sha256="a"),
                                dict(case, case_id="two", partition_sha256="b")]}
        rules = distill(rows, retrieval_quality(comparison))
        accepted, rejected = gate(rules, llm_model="qwen3.5-9b", allowed_quality=("helpful",))
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].action["length"], 3)
        self.assertEqual(len(rejected), 2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw_path = root / "offline.json"
            raw_path.write_text(json.dumps({
                "schema_version": 1, "status": "offline_candidates",
                "entries": [rule.model_dump(mode="json") for rule in rules],
            }), encoding="utf-8")
            memory = ExperienceMemory()
            with self.assertRaisesRegex(ValueError, "Only gated distilled catalogs"):
                memory.import_distilled(raw_path)
            gated_path = root / "gated.json"
            write_gated(gated_path, accepted, rejected,
                        {"llm_model": "qwen3.5-9b", "allowed_quality": ["helpful"]},
                        [raw_path])
            payload = json.loads(gated_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], GATED_STATUS)
            memory.import_distilled(gated_path)
            wm = WorkingMemory(
                snapshot_id="s1", run_id="run", task="task", dataset="dataset",
                city="city", model="model", metric="score", higher_is_better=True,
                stage=Stage.OPTIMIZE_DA, turn=1, turns_remaining=2, seconds_remaining=60.0,
                target_gap=None, best_validation=0.2, best_exp_id="exp-001",
                parent_exp_id="exp-001", parent_augmentation=None, last_error_type=None,
                problem_type="no_gain", attempts=[],
            )
            self.assertFalse(memory.retrieve(wm.model_copy(update={"problem_type": "stage_entry"})))
            self.assertFalse(memory.retrieve(wm.model_copy(update={"last_error_type": "timeout"})))
            from types import SimpleNamespace
            def attempt(stage, score, change):
                return SimpleNamespace(stage=stage, status="success", validation_score=score,
                                       change_from_parent=change, arguments={"length": score}, parent_exp_id="base")
            wm.problem_type = "continue"
            wm.attempts.extend([attempt(Stage.BASELINE, 1, None), attempt(wm.stage, 4, 3)])
            self.assertFalse(memory.retrieve(wm))
            wm.attempts.append(attempt(wm.stage, 3, 2))
            self.assertFalse(memory.retrieve(wm))
            wm.attempts.append(attempt(wm.stage, 2, 1))
            self.assertTrue(memory.retrieve(wm))
            wm.attempts[-1].change_from_parent = -1
            retrieved = memory.retrieve(wm)
            self.assertEqual(len(retrieved), 1)
            self.assertEqual(retrieved[0].experience_id, accepted[0].experience_id)
            self.assertEqual(retrieved[0].prompt_item()["source"], "distilled")
            from harness.experience import experience_feedback
            rule = retrieved[0]
            trial = SimpleNamespace(stage=rule.stage, arguments=rule.action, status="success", change_from_parent=1)
            self.assertTrue(experience_feedback(rule, trial, False)["action_matches"])
            edit = dict(parameter="lr", before=1, after=2)
            trial.stage = Stage.OPTIMIZE_PO
            po = rule.model_copy(update=dict(stage=trial.stage, action={"changes": [edit]},
                                             supporting_evidence=[SimpleNamespace(outcome="regressed")]))
            self.assertEqual(experience_feedback(po, trial, False, [edit])["feedback"], "repeated_improved")
            other = dict(parameter="batch", before=4, after=8)
            self.assertEqual(experience_feedback(po, trial, True, [other])["feedback"], "avoided_cited")
            self.assertEqual(experience_feedback(po, trial, False, [other])["feedback"], "observation_only")
            self.assertEqual(experience_feedback(po, trial, True, [other, edit])["match_type"], "partial")
            self.assertEqual(experience_feedback(po, trial, True)["match_type"], "unknown")


def test_merge_across_policies_keeps_counterexamples():
    from traj_rsi.writeback import merge
    a = dict(observation("r1", "p"), policy_version="v1", single_outer=True)
    b = dict(a, run_id="r2", policy_version="v2", seed=8)
    c = dict(b, run_id="r3", outcome="regressed", gain=-.2)
    first, = merge(distill([a]), distill([b]), distill([b]))
    assert first.validation_status == "corroborated" and len(first.supporting_evidence) == 2
    assert first.conditions["policy_versions"] == ["v1", "v2"]
    mixed, = merge([first], distill([c]))
    assert mixed.validation_status == "mixed" and mixed.counterexamples[0].run_id == "r3"
    assert len(distill([a, dict(b, epochs=2)])) == 2
    assert len(distill([a, dict(b, parent_config_sha256="other")])) == 2


def test_behavioral_failure_gate_and_lesson(monkeypatch, tmp_path):
    import json
    from traj_rsi import lessons
    from traj_rsi.writeback import merge

    def trial(seed, value, gain):
        return dict(observation(str(seed), "partition"), stage="optimize_po", seed=seed,
                    single_outer=True, gain=gain, outcome="regressed" if gain < 0 else "improved",
                    reason="Lower dropout to improve fit.", role="candidate",
                    effective_changes=[dict(parameter="dropout", before=.1, after=value)])

    first = trial(1, .05, -.002)
    second = trial(2, .08, -.003)
    exact = merge(distill([first, dict(first, run_id="reuse"), second]))
    assert sum(len(e.supporting_evidence) for e in exact) == 2
    pooled, = lessons.directional_rules(exact)
    assert not list(lessons.directional_rules(merge(distill([first, trial(1, .08, -.003)]))))
    assert not list(lessons.directional_rules(merge(distill([first, trial(2, .08, .003)]))))
    neutral = dict(trial(3, .06, 0), outcome="tied")
    with_tie, = lessons.directional_rules(merge(distill([first, second, neutral], keep_ties=True)))
    assert with_tie.prompt_item()["applicability_type"] == "directional"
    assert with_tie.prompt_item()["direction"] == "negative"
    assert with_tie.support_statistics()["independent_count"] == 3
    accepted, rejected = gate([*exact, pooled], llm_model=None, adaptive=True)
    assert accepted == [pooled] and len(rejected) == 2

    def respond(messages, **kwargs):
        assert first["reason"] in messages[1]["content"]
        return json.dumps({"lessons": [dict(id=0, direction="regressed", behavior="Avoid reducing dropout",
                            when="Starting at 0.1", boundary="Only two tested values")]})
    monkeypatch.setattr(lessons, "call_proposer_llm", respond)
    lessons.summarize(accepted, "offline", None, {}, tmp_path, 1)
    assert pooled.prompt_item()["direction"] == "negative"
    assert pooled.prompt_item()["independent_count"] == 2
    assert pooled.prompt_item()["independent_unit"] == "seed"
    assert abs(pooled.prompt_item()["standard_error"] - 0.0005) < 1e-12
    assert exact[0].prompt_item()["standard_error"] is None
    assert pooled.prompt_item()["lesson"]["when"] == "Starting at 0.1"


def test_default_writeback_uses_evidence_independently_of_labels():
    sufficient, = distill([observation("a", "p"), observation("b", "q")])
    for quality in ("helpful", "unverified", "neutral", "harmful"):
        entry = sufficient.model_copy(update=dict(quality=quality, validation_status="provisional"))
        assert gate([entry], llm_model=None)[0] == [entry]
    limited, = distill([observation("a", "p")])
    limited = limited.model_copy(update=dict(validation_status="corroborated", quality="helpful"))
    assert not gate([limited], llm_model=None)[0]


def test_edit_that_agrees_across_parents_becomes_a_general_rule():
    from traj_rsi.lessons import general_rules
    from traj_rsi.writeback import gate, merge

    def trial(seed, gain, parent, after=.2):
        return dict(observation(f"{seed}-{parent}", "partition"), stage="optimize_po", seed=seed, single_outer=True,
                    gain=gain, outcome="regressed" if gain < 0 else "improved", parent_config_sha256=parent,
                    effective_changes=[dict(parameter="dropout", before=.1, after=after)])

    rows = [trial(1, -.02, "a"), trial(2, -.03, "b"), trial(3, -.01, "c")]
    exact = merge(distill(rows))
    assert not gate(exact, llm_model=exact[0].conditions["llm_model"])[0]
    rule, = general_rules(exact)
    assert gate([rule], llm_model=rule.conditions["llm_model"])[0] == [rule]
    assert rule.applicability_type == "general" and rule.evidence_grade == "A"
    assert rule.action["directions"] == [dict(parameter="dropout", before=.1, direction="increase")]
    assert "parent_config_sha256" not in rule.conditions and len(rule.supporting_evidence) == 3
    # Two seeds, one opposite result, one parent only, or different values are not enough.
    assert not list(general_rules(merge(distill([*rows[:2], trial(2, -.01, "c")]))))
    assert not list(general_rules(merge(distill([*rows, trial(4, .01, "d")]))))
    assert not list(general_rules(merge(distill([trial(s, -.02, "a") for s in (1, 2, 3)]))))
    assert not list(general_rules(merge(distill([*rows[:2], trial(3, -.01, "c", .3)]))))


def test_neutral_is_measured_but_not_a_directional_vote():
    from traj_rsi.writeback import merge

    def rule(*values):
        rows = [dict(observation(str(i), "same"), seed=i, single_outer=True, gain=g,
                     outcome="improved" if g > 0 else "regressed" if g < 0 else "tied")
                for i, g in enumerate(values)]
        return distill(rows, keep_ties=True)

    for sign, label in [(1, "positive"), (-1, "negative")]:
        merged = merge(rule(0), rule(0, sign*.01, sign*.02))
        accepted, rejected = gate(merged, llm_model=None)
        assert not rejected and len(accepted) == 1
        item = accepted[0].prompt_item()
        assert item["direction"] == label and item["independent_count"] == 3
        assert item["mean_support_gain"] == sign*.01
    for values in [(0, 0, 0), (.01, 0, 0), (.01, .02, -.001)]:
        assert not gate(rule(*values), llm_model=None)[0]


def test_same_configuration_noise_neutralizes_tiny_effects():
    from traj_rsi.writeback import validation_noise
    rows = [dict(observation(str(seed), "p"), stage="optimize_po", seed=seed, single_outer=True,
                 gain=.001, config_sha256="x", validation=score,
                 effective_changes=[dict(parameter="width", before=1, after=2)])
            for seed, score in enumerate([.5, .51, .52])]
    noise = validation_noise(rows + rows)
    assert abs(noise - .01) < 1e-9
    accepted, rejected = gate(distill(rows), llm_model=None, noise=noise)
    assert not accepted and "Neutral" in rejected[0]["reasons"][0]


def test_transfer_grade_and_adoption():
    rows = []
    for parent, gain in (("a", .01), ("b", -.01), ("c", .01)):
        for seed in range(3):
            rows.append(dict(observation(parent + str(seed), "partition"), stage="optimize_po",
                             parent_config_sha256=parent, seed=seed, gain=gain, single_outer=True,
                             outcome="improved" if gain > 0 else "regressed",
                             inner_feedback={"gain": .01},
                             effective_changes=[dict(parameter="lr", before=.001, after=.002)]))
    entries = distill(rows)
    accepted, _ = gate(entries, llm_model=None)
    assert len(accepted) == 3
    assert all(e.evidence_grade == "B" and e.usage["generalization"]["local_only"] for e in accepted)
    positive = next(e for e in entries if e.conditions["parent_config_sha256"] == "a")
    assert positive.usage["generalization"]["other_negative"] == 1
    gate([positive], llm_model=None)
    assert positive.evidence_grade == "A"
    positive.usage.update(paired_losses=2, paired_mean_gain=-.01)
    gate([positive], llm_model=None)
    assert positive.evidence_grade == "B"
    negative = next(e for e in entries if e.conditions["parent_config_sha256"] == "b")
    gate([negative], llm_model=None)
    assert negative.usage["generalization"]["inner_outer"] == {"up_down": 3}
    assert negative.evidence_grade == "B"


def test_grade_recomputed_when_evidence_changes():
    from traj_rsi.writeback import merge
    archive = []
    for seed, (gain, grade) in enumerate(zip([.01, .02, .015, 0, .012, -.001], "CBABAC")):
        row = dict(observation(str(seed), "partition"), single_outer=True, seed=seed,
                   gain=gain, outcome="improved" if gain > 0 else "regressed" if gain else "tied")
        archive = merge(archive, distill([row], keep_ties=True))
        accepted, rejected = gate(archive, llm_model=None)
        assert archive[0].evidence_grade == grade
        assert archive[0].applicability_type == "exact"
        assert bool(accepted) == (grade != "C")
        if rejected:
            assert rejected[0]["evidence_grade"] == "C"


def test_mhsa_parent_training_evidence_and_cited_rule_override():
    from harness.experience import digest
    from harness.memory import working_memory
    from harness.schemas import TaskSpec
    from harness.search_space import memory_bundles, cited_bundle

    parent = {"base_emb_size": 32, "nhead": 8, "epochs": 3}
    task = TaskSpec(model="MHSA", dataset="geolife", city="Beijing", task="Next_Location_Prediction",
                    mode="po", metric_name="Acc@5", higher_is_better=True)
    scope = dict(task=task.task, dataset=task.dataset, model=task.model, city=task.city,
                 metric=task.metric_name, higher_is_better=True)
    state = dict(capacity_level="small", training_progress="improving", training_steps=7,
                 training_steps_budgeted=7, early_stopped=False)
    changes = [dict(parameter="base_emb_size", before=32, after=64)]
    rows = [dict(observation(str(i), "partition"), seed=i, single_outer=True, stage="optimize_po",
                 scope=scope, epochs=3, protocol_sha256="stable", parent_config=parent,
                 parent_config_sha256=digest(parent), parent_training=state,
                 training_budget=dict(epochs=3, fixed_optimizer_updates=7), effective_changes=changes)
            for i in range(3)]
    catalog = ExperienceMemory()
    entry, = distill(rows)
    assert entry.conditions["parent_config"] == parent and entry.conditions["training_budget"]["fixed_optimizer_updates"] == 7
    entry.evidence_grade = "A"
    catalog.distilled = [entry]
    current = working_memory(task, "new", [], Stage.OPTIMIZE_PO, 2, 4, None).model_copy(
        update=dict(state, epochs=3, protocol_sha256="stable"))
    def lookup(memory, config=parent):
        return [x.prompt_item() for x in catalog.retrieve(memory, triggers=(), parent_config=config)]
    assert not lookup(current.model_copy(update={"protocol_sha256": "different"}))
    assert not lookup(current.model_copy(update={"epochs": 4}))
    items = lookup(current)
    assert items[0]["retrieval_match"]["class"] == "exact"
    data = dict(model="MHSA", facts={"turn": 2}, configs={"p": parent},
                space={"base_emb_size": dict(type="int", ge=16, le=256)},
                divisibility=[dict(dividend="base_emb_size", divisor="nhead")])
    decision = dict(source="rules", allowed={"nhead": {}}, step_size="small")
    bundles = memory_bundles(items, data, "p", 1, decision)
    assert cited_bundle(bundles, [entry.experience_id], changes) == entry.experience_id
    assert not cited_bundle(bundles, [], changes)
    for other in (lookup(current, dict(parent, nhead=4)),
                  lookup(current.model_copy(update={"training_progress": "plateau"})),
                  lookup(current.model_copy(update={"training_steps": 2}))):
        assert other[0]["retrieval_match"]["class"] == "similar"
        assert not memory_bundles(other, data, "p", 1, decision)
    assert not memory_bundles([dict(items[0], action=dict(changes=[dict(changes[0], after=33)]))], data, "p", 1, decision)
    data["configs"]["tried"] = dict(parent, base_emb_size=64)
    assert not memory_bundles(items, data, "p", 1, decision)
