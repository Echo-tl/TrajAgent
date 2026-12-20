import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from eval_harness.suite import digest_json
from traj_rsi import trajectory_memory as tm


@pytest.fixture
def workspace():
    with TemporaryDirectory() as folder:
        yield Path(folder)


def test_retrieve_rejected_and_isolate_protocols(workspace, monkeypatch):
    suite = SimpleNamespace(
        model="TrajBERT", task="Trajectory_Recovery", dataset="porto", city="Porto", metric_name="MAE",
        higher_is_better=False, cases=[SimpleNamespace(case_id=str(n), partition=SimpleNamespace(sha256="P"),
                                                       seed=n) for n in (10, 11)])
    suite.model_dump = lambda mode: {"model": suite.model, "dataset": suite.dataset}
    report = dict(protocol_sha256="runtime", suite_config_sha256=digest_json(suite.model_dump("json")),
                  suite_purpose="diagnosis", llm_model="offline", backend="mock", version="v1")
    path = workspace / "report.json"
    db = workspace / "memory.sqlite3"
    memory = tm.TrajectoryMemory(db, suite, report, 1)

    def extract(root, case, *args):
        return [dict(evaluation_id=report["evaluation_id"], scope=memory.task, suite_purpose="diagnosis", partition_sha256="P",
                     seed=int(case), stage="optimize_po", turn=1, tool="po", effective_changes=[],
                     augmentation=None, outcome="improved", gain=1)]

    monkeypatch.setattr(tm, "extract_run", extract)

    def record(index, scores, study="first", role="candidate"):
        report.update(evaluation_id=f"{study}-{index}-{role}", cases=[
            dict(case_id=str(seed), seed=seed, partition_sha256="P", status="done", run_id=str(seed),
                 baseline_validation=5, validation=score, training_failures=int(score is None))
            for seed, score in zip((10, 11), scores)])
        path.write_text(json.dumps(report))
        return memory.record(path, study, index, role, False)

    first = record(1, [4, 3])
    assert memory.groups(first)[0]["category"] == "Positive"
    mixed = record(2, [5, 3])
    assert memory.groups(mixed)[0]["category"] == "Contrastive"
    assert not memory.groups(mixed)[0]["history"]
    current = record(3, [5, 5])
    group = memory.groups(current)[0]
    assert group["category"] == "Negative"
    assert [(h["seed"], h["round_index"], h["accepted"]) for h in group["history"]] == [(10, 1, 0), (11, 2, 0)]
    assert len(group["pairs"]) == 2
    assert not memory.groups(first)[0]["history"]  # No future evidence.
    later = record(1, [None, 5], "second")
    assert memory.groups(later)[0]["category"] == "Incomplete"
    assert memory.groups(later)[0]["history"][0]["study"] == "first"
    assert tm.TrajectoryMemory(db, suite, report, 3).groups(later)[0]["history"] == []
    ref = record(4, [3, 3], role="reference")
    assert all(r["reward"] is None for r in memory.groups(ref)[0]["current"])
    cand = record(4, [1, 5])
    for evaluation in (ref, cand):
        paired = memory.groups(evaluation)[0]
        assert paired["category"] == "Paired"
        assert [c["policy_gain"] for c in paired["comparisons"]] == [2, -2]
        assert [r["reward"] for r in paired["current"]] == ([0, 1] if evaluation == ref else [1, 0])
    assert paired["current"][0]["relative_gain"] == pytest.approx(0.8)
    report["suite_purpose"] = "final_test"
    with pytest.raises(ValueError):
        record(4, [4, 4])
    report["suite_purpose"] = "diagnosis"
    suite.model = "TERI"
    report["suite_config_sha256"] = digest_json(suite.model_dump("json"))
    assert tm.TrajectoryMemory(db, suite, report, 1).groups(current) == []
    with pytest.raises(ValueError):
        record(5, [4, 4])


@pytest.mark.parametrize("sign", [-1, 1])
def test_best_gain(sign):
    rows = [dict(stage="po", turn=i, tool="po", effective_changes={"x": i}, augmentation=None,
                 outcome="improved", gain=g, validation=5 + sign*g) for i, g in enumerate([2, 1, 3])]
    steps = tm.compact_steps(rows, 5, sign)
    assert [s["best_gain"] for s in steps] == [2, -1, 1]
    assert tm.action_sequence(steps) == tm.action_sequence(rows)


def test_pair_labels():
    ref = dict(score=3, baseline=1, delta=1)
    assert tm.pair_labels(ref, dict(ref, score=5), True) == ((0, "loss"), (1, "win"))
    assert tm.pair_labels(ref, dict(ref, score=4), True) == ((None, "neutral"),) * 2
    assert tm.pair_labels(ref, dict(ref, score=5, baseline=4), True) == ((None, "unreliable"),) * 2


def test_diagnosis_fallback(monkeypatch, workspace):
    memory = SimpleNamespace(groups=lambda _: [{"category": "Negative"}], task={}, delta=1)
    monkeypatch.setattr(tm, "call_proposer_llm", lambda *a, **kw: "invalid")
    result = tm.diagnose_rollouts(memory, "run", "offline", None, {}, workspace, 1)
    assert result["status"] == "evidence_only"
    assert result["evidence"]["groups"][0]["category"] == "Negative"


def test_diagnosis_retries_truncation_and_normalizes_list(monkeypatch, workspace):
    budgets = []
    def respond(messages, **kwargs):
        budgets.append(kwargs["extra_body"]["max_tokens"])
        if len(budgets) == 1:
            return "Truncated response (finish_reason=length)."
        return json.dumps(dict(problem="p", observation="obs", hypothesis="h",
                               suggested_strategy=["compare", "then refine"], confidence="low",
                               supporting_cases=["I1"], counterexamples=[]))

    monkeypatch.setattr(tm, "call_proposer_llm", respond)
    monkeypatch.setattr(tm, "comparison_report", lambda _: ("report", {}, {"I1"}))
    memory = SimpleNamespace(groups=lambda _: [{}], task={}, delta=1)
    result = tm.diagnose_rollouts(memory, "run", "offline", None, {}, workspace, 1)
    assert budgets == [8192, 12288]
    assert result["diagnosis"]["suggested_strategy"] == "compare then refine"
    assert result["diagnosis_errors"] == ["Output truncated"]


def test_contrast_requires_same_parent_and_keeps_both_feedbacks():
    def row(index, parent, gain):
        outcome = "improved" if gain > 0 else "regressed"
        step = dict(stage="po", tool="try_parameters", turn=1, augmentation=None,
                    parent_config_sha256=parent, effective_changes=[{"parameter": "x", "after": 2}],
                    outcome=outcome, gain=gain, validation=2+gain,
                    inner_feedback={"gain": 1}, outer_feedback={"gain": gain}, feedback_consistent=gain > 0)
        return dict(id=index, role="initial", comparison="unpaired", steps=tm.compact_steps([step], 2, 1))

    rows = [row(1, "a", 1), row(2, "b", -1)]
    assert not tm.contrast_examples([dict(current=rows)])["opposite_outcomes_same_edit"]
    rows.append(row(3, "a", -1))
    examples = tm.contrast_examples([dict(current=rows)])
    assert examples["disagreement_count"] == 2
    positive, negative = examples["opposite_outcomes_same_edit"][0]
    assert positive["trajectory"] == "I1" and negative["trajectory"] == "I3"
    assert negative["inner"]["gain"] == 1 and negative["outer"]["gain"] == -1


def test_activation_observes_actual_context():
    from harness.schemas import OptimizerPolicy
    from traj_rsi.evolution import policy_activation

    parent = OptimizerPolicy(policy_version="v1")
    candidate = OptimizerPolicy(policy_version="v2", recent_trials_window=6, experience_top_k=4,
                                skip_repeated_po=True, po_parent_mode="best_overall")
    cases = [dict(case_id="case1", policy_contexts=[
        dict(stage_name="optimize_po", records=4, recent=4, available=1, injected=1)],
        tool_failures={"po_duplicate": 1},
        po_trials=[dict(exp_id="a"), dict(exp_id="b", parent_exp_id="a")])]
    observed = policy_activation(parent, candidate, cases)
    assert observed["recent_trials_window"]["events"] == 1
    assert observed["experience_top_k"]["events"] == 0
    assert "skip_repeated_po" not in observed
    assert observed["po_parent_mode"]["events"] == 1
