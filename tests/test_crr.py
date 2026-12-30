"""Complete search competition with fake training and scripted LLM replies."""
import json
from pathlib import Path

import numpy as np
import pytest

import legacy_cli as cli
from eval_harness import sequence
from harness.llm_provider import ToolCall, parse_text_call
from harness.profile import load_catalog
from harness.schemas import OptimizerPolicy, TaskSpec
from harness.sequence_backend import SequenceBackend
from harness.state import write_json
from traj_rsi import crr, workflow

GOOD = "Prefer the promising direction."
MAE = {0.0005: 0.10, 0.0003: 0.15, 0.0007: 0.30}


def test_round_exploration_uses_whole_policy_and_keeps_qualified_entries():
    from types import SimpleNamespace
    from traj_rsi.evolution import select_for_competition
    parent = OptimizerPolicy(policy_version="parent")
    audit = dict(candidates=[])
    def make(slot, issues, **changes):
        audit["candidates"].append(dict(slot=slot, patch_id=str(slot)))
        return SimpleNamespace(patch_id=str(slot), changes=parent.model_copy(update=changes),
                               feedback=dict(execution_review=dict(final=dict(issues=issues))))

    weak = ["support:probe"]
    a = make(1, weak, system_guidance="Try a change.")
    b = make(2, weak, system_guidance="Explore.",
             search_strategy=parent.search_strategy.model_copy(update=dict(improving="explore")),
             parameter_priority=parent.parameter_priority.model_copy(update=dict(default=("optimization",))))
    c = make(3, [], system_guidance="Keep scope.")
    state = dict(seed=7, fixed_parent_id="a", best_parent_id="a",
                 signals=dict(progress="improving", final=False, streak=0))
    assert select_for_competition(parent, [a, b, c], audit, [state], True) == [c, b]
    assert audit["qualified_count"] == 1 and audit["exploration_patch_id"] == "2"
    assert audit["candidates"][0]["status"] == "screened_out"
    assert select_for_competition(parent, [c], audit, [state], True) == [c]
    assert audit["exploration_patch_id"] is None


def test_text_call_without_arguments_wrapper():
    text = '{"tool": "try_parameters", "overrides": {"lr": 1}, "experience_ids": ["e"]}'
    assert parse_text_call('{"tool":"try_parameters","overrides":{},"reason":"test"}') == (
        "try_parameters", {"overrides": {}, "reason": "test"})
    assert parse_text_call(text) == ("try_parameters", {"overrides": {"lr": 1}, "experience_ids": ["e"]})
    assert parse_text_call('{"tool": "finish_stage", "experience_ids": ["e"]}') == ("finish_stage", {})


def test_acceptance_needs_new_seed_gain_and_consistent_paired_wins():
    def cohort(values, edit):
        return [dict(seed=i, status="done", validation=v, training_failures=0, partition_sha256="p",
                     baseline_weights_sha256="w", baseline_validation=1, run_dir="test",
                     po_trials=[dict(status="success", parent_config={}, effective_changes=[edit])])
                for i, v in enumerate(values)]

    refs = cohort([0, 0, 0], "a")
    recovered = cohort([1, 2, 3], "b")
    recovered[0]["training_failures"] = 1
    paired = crr.comparison(refs, recovered, 1)
    assert paired["complete"] and paired["pairs"][0]["candidate_training_failures"] == 1
    recovered[0]["validation"] = None
    assert not crr.comparison(refs, recovered, 1)["complete"]

    def judge(first, second, edit="b", sign=1):
        results = [crr.comparison(refs, list(reversed(cohort(v, edit))), sign) for v in (first, second)]
        return crr.verdict(*results)["passed"]

    # Never lost, but the condition was not reached on half of the seeds.
    assert judge([.10, 0, .13], [0, .15, 0])
    # Legacy verdict behavior is retained for non-policy CRR.
    assert judge([.011, 0, 0], [.038, .001, 0])
    # Policy promotion requires independent and joint gains to be material, stable, and multi-seed.
    def measured(values, *, changed=True):
        rows = cohort(values, "b")
        result = crr.comparison(refs, rows, 1)
        result["behavior_changed"] = changed
        result["standard_error"] = float(np.std(values, ddof=1) / np.sqrt(len(values)))
        return result
    assert crr.joint_verdict(measured([.03, .03, .03]), measured([.03, .03, .03]),
                             .01, True, True)["passed"]
    assert not crr.joint_verdict(measured([.03, .03, .03]), measured([.03, .03, .03]),
                                 .01, False, True)["passed"]
    assert not crr.joint_verdict(measured([.03, .03, .03]), measured([.03, -.01, 0]),
                                 .01, True, True)["passed"]
    assert not crr.joint_verdict(measured([.03, .03, .03], changed=False),
                                 measured([.03, .03, .03]), .01, True, True)["passed"]
    assert judge([1, 0, 0], [2, -1, 0])
    assert not judge([3, -1, -1], [2, 1, -1])  # 3 wins, 3 losses overall
    assert not judge([1, 1, 1], [3, -1, -1])  # positive mean, losing recheck
    assert judge([15, 12, 9], [10, 14, 8]) and judge([-15, -12, -9], [-10, -14, -8], sign=-1)
    # A gain in the competition must repeat on new seeds.
    assert not judge([15, 12, 9], [0, 0, 0]) and not judge([15, 12, 9], [1, 1, -3])
    assert not judge([1, 2, 3], [1, 2, 3], edit="a")
    assert not judge([1, 2, 3], [1, 2])
    trials = cohort([1, 1, 1], "b")
    trials[0]["baseline_weights_sha256"] = "other"
    good = crr.comparison(refs, cohort([1, 1, 1], "b"), 1)
    assert not crr.verdict(good, crr.comparison(refs, trials, 1))["passed"]


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Run the real workflow. R picks a poor rate, a policy with GOOD guidance picks a better one."""
    task = TaskSpec(model="TrajBERT", dataset="porto", city="Porto", mode="po", metric_name="MAE",
                    higher_is_better=False, task=load_catalog()["models"]["TrajBERT"]["task"])
    source = sequence.source_dir(tmp_path, task)
    source.mkdir(parents=True)
    np.savez(source / "TrajBERT_porto_train.npz", traj=np.zeros((100, 2, 4)))
    trained, proposals, diagnoses = [], [], []

    def train(self, exp_id, sessions, overrides):
        trained.append((self.config.seed, dict(overrides)))
        folder = self.state.root / "artifacts/experiments" / exp_id
        value = MAE.get(overrides.get("learning_rate"), 0.2)
        # Other parameters add small harmless differences so each turn can try something new.
        value += .001 * sum(k != "learning_rate" for k in overrides) + .0001 * (self.config.seed % 3)
        write_json(folder / "model.json", self.model_configuration(overrides))
        write_json(folder / "validation.json", {"MAE": value})
        write_json(folder / "split_info.json", {})
        (folder / "weights.pt").write_bytes(str(len(trained)).encode())
        files = dict(model_config="model.json", validation="validation.json",
                     split_info="split_info.json", weights="weights.pt")
        return {"MAE": value}, {}, {k: self.state.relative(folder / v) for k, v in files.items()}

    def score(harness, suite, case, source, *, skip_baseline=False):
        write_json(harness.state.root / "outer_metrics.json", {
            r.exp_id: r.validation for r in harness.state.records
            if r.status == "success" and not (skip_baseline and r.exp_id == "exp-001")})

    def complete(self, messages, tools, turn, timeout):
        if any(t["name"] == "submit_selection" for t in tools):
            return ToolCall("submit_selection", {"status": "runnable", "selection": task.model_dump()})
        context = json.loads(messages[-1]["content"])
        assert "reason" in next(t for t in tools if t["name"] == "try_parameters")["parameters"]["required"]
        if "excluded_edits" in context:
            tried = context["first_edit_results"]
            assert sum(len(row["gains"]) for row in tried) == (3 if context["branch"] == "explore_a" else 6)
            if context["branch"] == "explore_b":
                assert any(row["edit"] == {"learning_rate": .0003} for row in tried)
            if "retry" not in context:
                return ToolCall("try_parameters", {"overrides": context["excluded_edits"][-1]})
            rate = .0003 if context["branch"] == "explore_a" else .0005
            return ToolCall("try_parameters", {"overrides": {"learning_rate": rate}, "reason": context["branch"]})
        assert len(context["observations"]) == turn - 1
        if turn == 4 and context["observations"][0].get("reason") in ("explore_a", "explore_b"):
            assert [step["turn"] for step in context["observations"]] == [1, 2, 3]
            assert all(step["reason"] and step["validation"] for step in context["observations"])
        if context.get("po_decision", {}).get("rule_id") == "lower":
            return ToolCall("try_parameters", {"overrides": {"learning_rate": .0005}})
        rate = 0.0005 if GOOD in json.dumps(messages) else 0.0007
        extra = [{}, {"dropout": .2}, {"dropout": .15}, {"batch_size": 128}, {"weight_decay": .001}, {"dropout": .3}]
        return ToolCall("try_parameters", {"overrides": {"learning_rate": rate, **extra[turn - 1]},
                                          "reason": f"Test rate for stability on turn {turn}."})

    def diagnose(messages, **kwargs):
        diagnoses.append(messages[1]["content"])
        return json.dumps(dict(problem="p", observation="o", hypothesis="h", confidence="low",
                               supporting_cases=[], counterexamples=[], suggested_strategy="s"))

    replies = {}

    def propose(messages, **kwargs):
        payload = json.loads(messages[1]["content"])
        tasks = ("Repair a specific observed failure", "design a complete search strategy", "test an idea that differs")
        assert tasks[kwargs["context"]["slot"] - 1] in messages[0]["content"]
        proposals.append(payload)
        changes = replies["next"](payload, kwargs["context"])
        if isinstance(changes, str):
            return json.dumps({"decision": changes, "rationale": "none"})
        return json.dumps(dict(decision="PROPOSE", rationale="r", expected_effect="e", changes=changes,
                               target_behavior=dict(problem="compound loss", supporting_evidence="regressed trial",
                counterexamples="no matching success observed", preserve_behavior="retain single edits",
                causal_hypothesis="changes interact", trigger_condition="compound proposal",
                expected_behavior_change="reduce simultaneous changes", potential_risk="miss interactions"), failure_index=[99, 0]))

    monkeypatch.setattr(SequenceBackend, "train", train)
    monkeypatch.setattr(sequence, "score", score)
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)
    monkeypatch.setattr("traj_rsi.lessons.call_proposer_llm", lambda *a, **kw: '{"lessons":[]}')
    monkeypatch.setattr("traj_rsi.trajectory_memory.call_proposer_llm", diagnose)
    monkeypatch.setattr("traj_rsi.proposer.call_proposer_llm", propose)

    def run(next_reply, *extra, auto_final=False):
        replies["next"] = next_reply
        if next_reply is not None:
            # The scripted legacy proposer returns full policy patches.
            extra = ("--comparison", "legacy-crr", *extra)
        code = cli.main(["evolve", "--query", "TrajBERT Porto", "--llm-model", "offline", "--llm-base-url", "http://x",
                         "--data-root", str(tmp_path), "--output-dir", str(tmp_path / "out"),
                         "--memory-root", str(tmp_path / "memory"), *([] if auto_final else ["--no-final-test"]), *extra])
        study_path, = (tmp_path / "out").rglob("study.json")
        return code, study_path, json.loads(study_path.read_text(encoding="utf-8"))
    run.diagnoses = diagnoses
    run.trained, run.proposals, run.root = trained, proposals, tmp_path
    return run


def test_automatic_final_after_transient_baseline_failure(study, monkeypatch):
    original = SequenceBackend.train
    failures = []

    def transient(self, exp_id, sessions, overrides):
        if self.config.seed == 10 and not overrides and not failures:
            failures.append(exp_id)
            raise RuntimeError("transient training error")
        return original(self, exp_id, sessions, overrides)

    monkeypatch.setattr(SequenceBackend, "train", transient)
    np.savez(next(study.root.rglob("TrajBERT_porto_train.npz")).with_name("TrajBERT_porto_test.npz"),
             traj=np.zeros((10, 2, 4)))
    code, _, _ = study(lambda *_: "KEEP_POLICY", "--rounds", "1", auto_final=True)
    path = next(study.root.rglob("workflow.json"))
    manifest = json.loads(path.read_bytes())
    assert failures and code == 0 and manifest["completed"] and manifest["final_test_run"]
    summary = json.loads((path.parent / manifest["final_comparison"]).read_bytes())
    assert set(summary["scores"]) == set("ABCD")
    assert all(set(scores) == {"100", "101", "102"} for scores in summary["scores"].values())
    assert len(list(path.parent.rglob("failed_diagnosis-0-10.json"))) == 1


def test_v1_competition_then_writeback_and_final(study, monkeypatch):
    from types import SimpleNamespace
    from traj_rsi import final
    from harness.policy_registry import read_json

    def propose(messages, **kwargs):
        payload = json.loads(messages[1]["content"])
        if kwargs["context"].get("kind") == "policy_revision":
            return json.dumps(dict(decision="KEEP", reason="no applicable opportunity"))
        if "proposal" in payload:
            return json.dumps(dict(evidence_ids=[payload["replayable"][0]], counterexample_ids=[],
                                   execution_expectations=[dict(evidence_id=payload["replayable"][0], expected="untested")]))
        study.proposals.append(payload)
        examples = payload["config_examples"]
        assert "learning_rate" in examples["selected_by_inner"][0]["selected_parameters"]
        assert examples["best_observed"] == examples["selected_by_inner"][0]
        if kwargs["context"]["round"] > 1:
            assert examples["positive_edits"]
        steps = [step for card in payload["trajectories"] for step in card["decisions"]]
        assert all("reason" in step for step in steps)
        assert any(step["reason"] == f"Test rate for stability on turn {step['turn']}." for step in steps)
        space = payload["parameter_space"]
        assert "learning_rate" in space["tunable"]
        assert {"dividend": "hidden_size", "divisor": "num_attention_heads"} in space["divisibility"]
        assert "gated_long_term_memory" not in payload
        ctx = kwargs["context"]
        slot, attempt = ctx["slot"], ctx["attempt"]
        assert payload["role"] == ("repair", "success", "explore")[slot - 1]
        assert len(payload["other_candidates"]) <= slot - 1
        if slot != 1 and (ctx["round"] == 2 or attempt == 1):
            return json.dumps(dict(decision="KEEP_POLICY", rationale="no further evidence"))
        rule = dict(id="lower", priority=5, condition={"all": [dict(field="turn", operator="==", value=ctx["round"] + 1)]},
                    action=dict(category="optimization", max_changes=1))
        behavior = {k: "observed" for k in ("problem", "supporting_evidence", "counterexamples",
                    "preserve_behavior", "causal_hypothesis", "trigger_condition", "expected_behavior_change",
                    "potential_risk", "falsification")}
        changes = {"rules": [rule]} if attempt != 1 else {"system_guidance": "retrieve the best configuration"}
        if ctx["round"] == 2 and attempt > 1:
            # Withdraw the previous constraint. The mock has no supporting gains for a new turn-three edit.
            changes = {"rules": []}
        if slot == 2:
            changes = dict(parameter_priority={"initial": ["optimization"]},
                           search_strategy={"initial": "explore"}, parent_overrides={"improving": "best_overall"},
                           failure_recovery={"trigger_after": 2, "action": "switch_parameter"},
                           max_effective_changes={"initial": 2}, po_parent_mode="fixed_baseline",
                           system_guidance="Explore independent directions early.",
                           tool_description_hint="Explain the intended gain.")
        if slot == 3 and attempt == 3:
            changes = {"rules": [dict(rule, id="unused", condition={
                "all": [dict(field="same_category_streak", operator="==", value=3)]})]}
        cited = "fake" if slot == 1 and attempt == 2 else payload["trajectories"][0]["decisions"][0]["id"]
        return json.dumps(dict(decision="PROPOSE", rationale="r", expected_effect="gain",
                               target_behavior=behavior, changes=changes, evidence_ids=[cited],
                               execution_expectations=[dict(evidence_id=cited, expected="untested")],
                               counterexample_ids=[]))

    monkeypatch.setattr("traj_rsi.proposer.call_proposer_llm", propose)
    inner = cli.OpenAICompatibleProvider.complete
    def cite(self, messages, tools, turn, timeout):
        call = inner(self, messages, tools, turn, timeout)
        if call.name == "try_parameters" and call.arguments:
            # Supply a measured, improving single-parameter edit on each exploration seed.
            observations = json.loads(messages[-1]["content"]).get("observations", [])
            if turn == 2 and observations[0].get("reason") == "explore_a":
                call.arguments["overrides"] = {"learning_rate": .0005}
            items = json.loads(messages[-1]["content"]).get("retrieved_experience", {}).get("items", [])
            if items:
                call.arguments["experience_ids"] = [i["experience_id"] for i in items]
        return call
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", cite)
    code, path, summary = study(None, "--trajectory-policy", "--rounds", "2")
    assert code == 0 and not study.diagnoses
    first = read_json(path.parent / "policy_evidence_round_1.json")
    assert len(first["contrasts"]) == 6
    assert sum(d["assigned"] for c in first["trajectories"] for d in c["decisions"]) == 6
    assert first["trajectories"][0]["decisions"][0]["state"]["turn"] == 1
    decision, second = summary["rounds"]
    assert second["acceptance_status"] == "rejected"
    assert second["recheck_skipped"] and second["full_search"] == {}
    skipped = read_json(path.parent / "round-02-candidates.json")
    assert skipped["selected_patch_id"] is None and skipped["competition"]["winner"] is None
    assert second["experience_writeback"]["status"] == "written"
    audit = read_json(path.parent / "round-01-candidates.json")
    assert audit["valid_candidates"] == len(decision["competition"]) == 2
    assert audit["replay_states"] > 0
    assert any(d["replayable"] for c in first["trajectories"] for d in c["decisions"])
    repair, success, explore = audit["candidates"]
    feedback = audit["hypothesis_feedback"]
    assert [len(f["competition"]) for f in feedback] == [3, 3]
    assert [len(f["recheck"]) for f in feedback] == [3, 0]
    turn = feedback[0]["competition"][0]["observations"][1]
    assert turn["opportunity"] == ["lower"] and turn["fired"] == "lower" and turn["changed"]
    assert feedback[0]["competition_execution"]["rules"]["lower"]["fired"] == 3
    assert feedback[0]["recheck_execution"]["rules"]["lower"]["fired"] == 3
    assert "reference_idle" in explore["attempts"][-1]["execution_review"]["final"]["issues"]
    assert len(audit["replay_overlap"]) == 3
    assert any(len(p["replay_overlap"]) == 3 for p in study.proposals)
    previous = study.proposals[-1]["hypothesis_feedback"]
    assert previous[0]["hypothesis"]["causal_hypothesis"] == "observed"
    assert previous[0]["competition"][0]["events"][0]["id"] == turn["id"]
    assert previous[0]["recheck"][0]["gain"] == feedback[0]["recheck"][0]["gain"]
    attempts = repair["attempts"]
    assert "retrieval instructions" in attempts[0]["reason"]
    assert "requires decision" in success["attempts"][0]["reason"]
    assert "already exists" in explore["attempts"][1]["reason"]
    assert explore["attempts"][2]["rule_replay"]["changed_contexts"] == 0
    assert read_json(path.parent / "round-02-candidates.json")["valid_candidates"] == 1
    assert [a["status"] for a in attempts] == ["screened_out", "screened_out", "valid"]
    assert attempts[-1]["rule_replay"]["excluded_edits"] == 3
    assert decision["acceptance_status"] == "accepted"
    assert decision["experience_writeback"]["status"] == "written"
    assert any(c["role"] == "recheck_candidate" for c in study.proposals[-1]["trajectories"])
    reports = list((path.parent / "searches").rglob("report.json"))
    initial, pair = summary["memory_comparisons"]
    bootstrap = summary["initial_writeback"]
    assert bootstrap["source_runs"] == 9
    assert initial["catalog_size"] == bootstrap["admitted"] > 0
    assert initial["status"] == "paired" and initial["complete"]
    assert all(a["injections"] for a in initial["activity"])
    assert pair["status"] == "paired" and pair["complete"] and len(pair["pairs"]) == 3
    assert [p["seed"] for p in pair["pairs"]] == [1003, 1004, 1005]
    assert all(item["injections"] and item["cited_matches"] for item in pair["activity"])
    shown = study.proposals[-1]["memory_effect"]["pairs"]
    assert [(p["seed"], p["gain"]) for p in shown] == [(p["seed"], p["gain"]) for p in pair["pairs"]]
    assert all(p["cited_matches"] and p["normal"] != p["reference"] for p in shown)
    assert any(d["memory"]["injected"] for c in study.proposals[-1]["trajectories"]
               if c["role"] == "normal" for d in c["decisions"])
    assert sum(read_json(p)["role"] == "normal" for p in reports) == 2
    check = decision["full_search"]
    assert check["joint_validation"] and check["memory_frozen"] and check["memory_sha256"]
    assert check["recheck_mode"] == "frozen_memory"
    assert check["memory_paired_seeds"] == [2000, 2001, 2002]
    rechecks = {}
    for report in reports:
        data = read_json(report)
        role = data["role"]
        if role.startswith("recheck_"):
            rechecks.setdefault(report.parents[2], {})[role] = data["distilled_experiences_sha256"]
        elif role != "normal":
            assert data["distilled_experiences_sha256"] is None
        assert data["experience_retrieval"] == (role == "normal" or role.startswith("recheck_"))
        assert all(bool(c["retrieval_hits"]) == data["experience_retrieval"] for c in data["cases"])
    assert rechecks and check["memory_sha256"] in [r["recheck_reference"] for r in rechecks.values()]
    for roles in rechecks.values():
        assert roles["recheck_reference"] and roles["recheck_reference"] == roles["recheck_candidate"]
    folder = next((study.root / "out").rglob("workflow.json")).parent
    frozen = read_json(folder / "frozen_memory.json")["entries"]
    assert any(e["usage"].get("direction_reliability", 0) > 0.5 for e in frozen)
    assert any(e["usage"].get("joint_runs", 0) >= 3 and e["usage"]["joint_mean_gain"] == 0
               and "paired_reliability" not in e["usage"]
               for e in frozen)
    np.savez(next(study.root.rglob("TrajBERT_porto_train.npz")).with_name("TrajBERT_porto_test.npz"),
             traj=np.zeros((10, 2, 4)))
    calls = []
    run_suite = final.evaluate_suite
    def sealed(options, policy):
        assert options.trajectory_policy
        calls.append((options.experience_retrieval, options.distilled_experiences))
        report, root = run_suite(options, policy)
        assert all(bool(c["retrieval_hits"]) == options.experience_retrieval for c in report["cases"])
        return report, root
    monkeypatch.setattr(final, "evaluate_suite", sealed)
    result = final.evaluate(SimpleNamespace(workflow=folder / "workflow.json", data_root=study.root,
                                            llm_base_url="http://x"))
    assert set(result["scores"]) == set("ABCD")
    assert len(result["paired_memory_seeds"]) == 3
    assert calls == [(False, None)] * 2 + [(True, folder / "frozen_memory.json")] * 2


def test_initial_exploration(study):
    code, path, _ = study(lambda *_: "KEEP_POLICY", "--rounds", "1")
    assert code == 0
    diagnosis = json.loads((path.parent / "trajectory_diagnosis_round_1.json").read_text(encoding="utf8"))
    group, = diagnosis["evidence"]["groups"]
    rows = group["current"] + group["history"]
    assert len(rows) == 9
    assert len(diagnosis["summary"]["branches"]) == 3
    assert all(r["rank"] == {"initial": 3, "explore_a": 2, "explore_b": 1}[r["role"]] for r in rows)
    assert all("label" not in r and "decision_label" not in r["steps"][0] for r in rows)
    for role, rate in (("initial", .0007), ("explore_a", .0003), ("explore_b", .0005)):
        branch = [r for r in rows if r["role"] == role]
        assert sorted(r["seed"] for r in branch) == [10, 11, 12]
        for row in branch:
            assert len(row["steps"]) == 4
            for turn, step in enumerate(row["steps"], 1):
                expected = role if turn == 1 and role != "initial" else f"Test rate for stability on turn {turn}."
                assert step["reason"] == expected
                assert "inner_feedback" in step and "outer_feedback" in step
                assert f'"reason":"{expected}"' in study.diagnoses[0]
            assert row["steps"][0]["effective_changes"][0]["after"] == rate
            assert any(c["parameter"] == "dropout" for c in row["steps"][1]["effective_changes"])
    contrasts = study.proposals[0]["trajectory_diagnosis"]["summary"]["trajectory_contrasts"]
    assert {r["id"]: [s["reason"] for s in r["decisions"]] for r in contrasts} == {
        r["id"]: [s["reason"] for s in r["steps"]] for r in rows}
    assert all("reason" not in overrides for _, overrides in study.trained)
    assert sum(not overrides for _, overrides in study.trained) == 3


def test_rule_replay_and_complete_search(study, monkeypatch):
    monkeypatch.setattr(crr, "idle", lambda *_: False)
    rule = dict(id="lower", priority=5, condition={"all": [dict(field="turn", operator="==", value=1)]},
                action=dict(category="optimization", max_changes=1))
    code, path, summary = study(lambda p, c: {"rules": [rule]} if c["slot"] == 1 else "KEEP_POLICY",
                                "--rounds", "1")
    audit = json.loads((path.parent / "round-01-candidates.json").read_text(encoding="utf8"))
    assert "pilot" not in audit["candidates"][0]
    assert audit["candidates"][0]["competition"]["mean_gain"] > 0
    decision, = summary["rounds"]
    assert code == 0 and decision["acceptance_status"] == "accepted"
    assert decision["full_search"]["mean_gain"] > 0
    assert [p["seed"] for p in decision["full_search"]["pairs"]] == [2000, 2001, 2002]


def test_rejected_rollouts_reach_next_diagnosis(study, monkeypatch):
    original = crr.Comparer.cohort

    def reverse_scores(self, role, *args):
        if role == "recheck_reference":
            monkeypatch.setitem(MAE, .0007, .08)
        return original(self, role, *args)

    monkeypatch.setattr(crr.Comparer, "cohort", reverse_scores)
    code, path, summary = study(lambda p, c: {"system_guidance": GOOD}
                               if c["round"] == c["slot"] == 1 else "KEEP_POLICY", "--rounds", "2")
    assert code == 0 and summary["rounds"][0]["acceptance_status"] == "rejected"
    diagnosis = json.loads((path.parent / "trajectory_diagnosis_round_2.json").read_text(encoding="utf8"))
    candidates = [r for r in diagnosis["summary"]["trajectory_contrasts"] if r["role"] == "recheck_candidate"]
    assert diagnosis["summary"]["retrieval"]["selected"] == 15
    assert len(candidates) == 3
    assert all(r["paired_gain"] < 0 and r["rank"] == 2 and not r["accepted"] for r in candidates)
    record = summary["rounds"][0]["experience_writeback"]
    assert summary["rounds"][0]["evidence_run"]["source"] == "reference"
    assert record["source_runs"] == 9 + 12
    archive = json.loads(Path(record["path"]).with_suffix(".evidence.json").read_text(encoding="utf8"))
    roles = {e["role"] for rule in archive for e in rule["supporting_evidence"] + rule["counterexamples"]}
    assert {"candidate", "reference", "recheck_candidate", "recheck_reference"} <= roles


def test_failed_rounds_continue_until_a_better_policy_is_accepted(study):
    def reply(payload, context):
        if context["slot"] > 1:
            return "KEEP_POLICY"
        # Round 1 changes the prompt but no decision. Round 2 fixes the poor choice.
        return {"system_guidance": "Explain the choice."} if context["round"] == 1 else {"system_guidance": GOOD}

    code, path, summary = study(reply, "--rounds", "2")
    assert code == 0
    assert summary["comparison"] == "crr" and summary["stop_reason"] == "round_limit"
    first, second = (json.loads((path.parent / f"round-0{i}-candidates.json").read_text(encoding="utf-8")) for i in (1, 2))
    assert first["candidates"][0]["competition"]["mean_gain"] == 0
    assert second["candidates"][0]["competition"]["mean_gain"] > 0
    rejected, decision = summary["rounds"]
    assert rejected["acceptance_status"] == "rejected"
    assert decision["acceptance_status"] == "accepted"
    assert study.proposals[-1]["trajectory_diagnosis"]["summary"]["round_results"][0]["accepted"] is False
    manifest = json.loads(next(study.root.rglob("workflow.json")).read_text(encoding="utf-8"))
    assert manifest["completed"] and manifest["active_policy"] == decision["candidate_policy_version"]
    assert next((study.root / "memory").rglob("latest.json")).is_file()


def test_accepted_policy_supplies_the_states_of_the_next_round(study):
    def reply(payload, context):
        if context["slot"] > 1:
            return "KEEP_POLICY"
        return {"system_guidance": GOOD} if context["round"] == 1 else {"system_guidance": GOOD + " Be brief."}

    code, path, summary = study(reply, "--rounds", "2")
    assert code == 0 and summary["rounds"][0]["evidence_run"]["status"] == "done"
    diagnosis = json.loads((path.parent / "trajectory_diagnosis_round_2.json").read_text(encoding="utf8"))
    assert diagnosis["summary"]["retrieval"]["selected"] == 15
    assert summary["rounds"][0]["evidence_run"]["source"] == "recheck_candidate"
    assert summary["rounds"][1]["parent_policy_version"] == summary["rounds"][0]["candidate_policy_version"]


def test_stops_after_three_rounds_without_progress(study):
    code, _, summary = study(lambda payload, context: "KEEP_POLICY")
    assert code == 0 and summary["max_rounds"] == 3
    assert summary["stop_reason"] == "no_progress" and len(summary["candidate_audits"]) == crr.PATIENCE
    assert len(study.trained) == 21


def test_controls_check_the_comparison_without_evolving(study):
    controls = study.root / "controls.json"
    controls.write_text(json.dumps([
        {"name": "better", "expected": "accepted", "changes": {"system_guidance": GOOD}},
        {"name": "unchanged", "expected": "rejected", "changes": {}}]))
    code, path, summary = study(None, "--controls", str(controls))
    rows = json.loads((path.parent / "controls.json").read_text(encoding="utf-8"))
    assert code == 0 and summary["stop_reason"] == "controls_finished" and not study.proposals
    assert [r["matches"] for r in rows] == [True, True]
    assert "recheck" not in rows[1]["confirmation"] and not (study.root / "memory").exists()


def test_extra_evidence_uses_new_seeds(study):
    seen = []

    def reply(payload, context):
        seen.append(context["round"])
        return "COLLECT_EVIDENCE"

    code, path, summary = study(reply, "--rounds", "2")
    assert code == 0 and seen == [1, 1, 1, 2, 2, 2]
    suites = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.parent.glob("supplement_*_suite.json"))]
    assert [[c["seed"] for c in s["cases"]] for s in suites] == [[200, 201, 202], [203, 204, 205]]
    assert all({c["partition"]["sha256"] for c in s["cases"]} == {suites[0]["cases"][0]["partition"]["sha256"]}
               for s in suites)
    assert len({seed for seed, _ in study.trained}) == 9


@pytest.mark.parametrize("turns", [4, 6])
def test_round_budget_covers_every_candidate_and_the_recheck(turns):
    from types import SimpleNamespace as N
    comparer = object.__new__(crr.Comparer)
    comparer.used, comparer.sign, comparer.completed_rollouts = 0, 1, []
    comparer.suite = N(budget=N(stage_turns=turns))
    seen = set()

    def cohort(role, policy, first, distilled, *paired):
        comparer.used += crr.SEEDS * turns + (0 if first in seen else crr.SEEDS)
        seen.add(first)
        value = 1 if "candidate" in role else 0
        return [dict(seed=s, status="done", validation=value, training_failures=0, partition_sha256="p",
                     baseline_weights_sha256="w", baseline_validation=0, run_dir="r",
                     decisions=[dict(stage="optimize_po", turn=1)],
                     policy_contexts=[dict(stage_name="optimize_po", turn=1, signals=dict(progress="initial", final=False, streak=0),
                                           fixed_parent_id="exp-001", best_parent_id="exp-001", error=None, repeated=False)],
                     po_trials=[dict(step_id="optimize_po:1", status="success", parent_config={}, effective_changes=[role])])
                for s in range(first, first + 3)]

    comparer.cohort = cohort
    parent = OptimizerPolicy(policy_version="r")
    patches = [N(patch_id=str(i), changes=parent.model_copy(update=dict(policy_version=f"c{i}", system_guidance=str(i))))
               for i in range(3)]
    budget = crr.round_budget(turns, 3)
    assert comparer.compete(parent, patches, None, 1, budget)["accepted"]
    assert comparer.used == budget
    comparer.used = 0
    blocked = comparer.compete(parent, patches, None, 1, budget - 1)
    assert blocked["budget_spent"] and not blocked["accepted"] and comparer.used == 0


def test_a_rule_that_never_fires_is_rejected(study, monkeypatch):
    """The LLM may choose better parameters by chance. That gain must not publish an unused rule."""
    rule = dict(id="never", priority=5, action=dict(max_changes=1),
                condition={"all": [dict(field="same_category_streak", operator=">=", value=4)]})
    lucky, cohort, complete = [False], crr.Comparer.cohort, cli.OpenAICompatibleProvider.complete

    def run_cohort(self, role, *args):
        lucky[0] = "candidate" in role
        try:
            return cohort(self, role, *args)
        finally:
            lucky[0] = False

    def reply(self, messages, tools, turn, timeout):
        call = complete(self, messages, tools, turn, timeout)
        if lucky[0] and turn == 2:
            call.arguments["overrides"] = {"learning_rate": .0005}
        return call

    # The replay on recorded decisions would return this rule. Let it through to test the competition itself.
    monkeypatch.setattr(crr, "idle", lambda *_: False)
    monkeypatch.setattr(crr.Comparer, "cohort", run_cohort)
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", reply)
    code, _, summary = study(lambda p, c: {"rules": [rule]} if c["slot"] == 1 else "KEEP_POLICY",
                             "--rounds", "1", "--parallel", "1")
    decision, = summary["rounds"]
    # The candidate repeats the reference decisions, so there is nothing to win and no recheck to pay for.
    score = decision["competition"][decision["patch_id"]]
    assert code == 0 and [p["gain"] for p in score["pairs"]] == [0, 0, 0] and not decision["full_search"]
    assert decision["acceptance_status"] == "rejected"


def test_shared_prefix_goes_live_at_the_first_active_turn(tmp_path):
    from traj_rsi.crr import SharedPrefix
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(dict(
        event="decision", stage="optimize_po", turn=t, tool="try_parameters",
        arguments=dict(overrides=dict(lr=t)), reason=f"r{t}")) + "\n" for t in (1, 2, 3, 4)))
    parent = OptimizerPolicy(policy_version="r")
    rule = dict(id="late", priority=1, action=dict(max_changes=1),
                condition={"all": [dict(field="turn", operator="==", value=3)]})
    edited = OptimizerPolicy(policy_version="c", rules=[rule])

    def context(turn):
        return dict(signals=dict(progress="improving", final=False, streak=0), rule_state=dict(
            facts=dict(turn=turn), configs={"exp-001": dict(lr=.1), "exp-002": dict(lr=.1)}, previous="exp-001", last={},
            space=dict(lr=dict(type="number", choices=[.1, .01])), categories=dict(lr="optimization"), touched=[], successful=[]),
                    fixed_parent_id="exp-001", best_parent_id="exp-002", error=None, repeated=False)

    prefix = SharedPrefix(dict(run_dir=tmp_path), parent, edited)
    assert prefix.call(1, context(1)).arguments == dict(overrides=dict(lr=1), reason="r1")
    assert prefix.call(2, context(2)).arguments["reason"] == "r2"
    assert prefix.call(3, context(3)) is None
    # Decisions after the first intervention are the candidate's own, even when the rule is silent again.
    assert prefix.call(4, context(4)) is None
    guidance = parent.model_copy(update=dict(policy_version="g", system_guidance="Try more."))
    assert SharedPrefix(dict(run_dir=tmp_path), parent, guidance).call(1, context(1)) is None


def test_proposer_errors_name_the_missing_part_and_skip_weak_findings():
    from types import SimpleNamespace as N
    from traj_rsi.proposer import read_citation, supported_findings
    weak = N(diagnostic_id="w", module="po_proposal", observation_count=2, counterexample_count=10)
    tool = N(diagnostic_id="t", module="tool_interface", observation_count=2, counterexample_count=0)
    good = N(diagnostic_id="g", module="po_proposal", observation_count=3, counterexample_count=1)
    assert supported_findings([weak, tool, good]) == [good]
    assert read_citation({"diagnostic_id": "g"}, [good], []) == (good, None)
    assert read_citation({"failure_index": [7, 1]}, [good], [0, 0]) == (None, 1)
    assert read_citation({"failure_index": True}, [good], [0, 0]) == (None, None)


def test_comparison_mode_defaults():
    from types import SimpleNamespace as N
    task = TaskSpec(model="DeepMove", dataset="foursquare", city="NewYork", mode="joint", metric_name="Recall@5",
                    higher_is_better=True, task="Next_Location_Prediction")
    args = N(pilot=False, llm_model="offline", llm_tool_mode="auto", llm_extra_body={})
    suites = workflow.prepare_suites(args, task)
    assert workflow.comparison_mode(args, suites) == "full"
    args.comparison = "crr"
    with pytest.raises(ValueError, match="nested PO study"):
        workflow.comparison_mode(args, suites)


def test_parent_mode_is_not_active_while_the_baseline_is_best():
    from harness.schemas import OptimizerPolicy
    parent = OptimizerPolicy(policy_version="r")
    candidate = parent.model_copy(update={"policy_version": "c", "po_parent_mode": "fixed_baseline"})
    ctx = dict(signals=dict(progress="regressing", final=False, streak=1), error=None, repeated=False,
               fixed_parent_id="exp-001", best_parent_id="exp-001")
    assert not crr.triggered(parent, candidate, ctx)
    assert crr.triggered(parent, candidate, {**ctx, "best_parent_id": "exp-002"})
    guided = candidate.model_copy(update={"system_guidance": "Explore."})
    assert crr.triggered(parent, guided, ctx)


@pytest.mark.parametrize("parallel", ["1", "4"])
def test_parallel_training_gives_the_same_result(study, parallel):
    code, path, summary = study(lambda p, c: {"system_guidance": GOOD} if c["slot"] == 1 else "KEEP_POLICY",
                                "--rounds", "1", "--parallel", parallel)
    decision, = summary["rounds"]
    assert code == 0 and decision["acceptance_status"] == "accepted"
    assert decision["mean_validation_gain"] == pytest.approx(.1, abs=.005)
    # Nothing is trained twice, and the budget counts every training once.
    assert len({json.dumps(t, sort_keys=True) for t in study.trained}) == len(study.trained)
    assert summary["max_train_calls"] - summary["remaining_train_calls"] == len(study.trained) - 21


def test_trials_below_the_best_so_far_can_be_cited():
    from traj_rsi.proposer import extract_failure_snippets
    # Every trial beats the default configuration, so the old rule found nothing to cite.
    rows = [dict(suite_purpose="diagnosis", run_id="a", turn=n, baseline_validation=10.0, validation=v, gain=10 - v,
                 outcome="improved", scope={"higher_is_better": False}) for n, v in enumerate((6.0, 7.0, 5.0, 5.5), 1)]
    assert extract_failure_snippets(rows) == []
    found = extract_failure_snippets(rows, stalled=True)
    assert [(s["turn"], s["gain_over_best_so_far"]) for s in found] == [(2, -1.0), (4, -.5)]


def test_unconfirmed_candidate_is_remembered_and_weights_are_removed(study):
    def reply(payload, context):
        if context["round"] == 1 and context["slot"] < 3:
            return {"system_guidance": GOOD + " Be brief." * (context["slot"] - 1)}
        return "KEEP_POLICY"

    code, path, summary = study(reply, "--rounds", "2")
    assert code == 0 and summary["rounds"][0]["acceptance_status"] == "accepted"
    ledger = study.proposals[-1]["sim_evolution_ledger"]
    assert [e["observed_outcome"]["acceptance_status"] for e in ledger] == ["not_confirmed", "accepted"]
    assert ledger[0]["full_search"]["complete"]
    assert not list((study.root / "out").rglob("weights.pt"))

def test_all_three_compete_and_independent_rc_is_stored(study):
    def reply(payload, context):
        if context["round"] == 1:
            return {"system_guidance": ["Try a change.", GOOD, "Explore cautiously."][context["slot"] - 1]}
        return "KEEP_POLICY"

    code, path, summary = study(reply, "--rounds", "2")
    assert code == 0
    decision, = summary["rounds"]
    assert len(decision["competition"]) == 3
    assert decision["pooled"]["count"] == 6
    assert decision["pooled"]["mean_gain"] > 2 * decision["pooled"]["standard_error"]
    assert not decision["full_search"]["joint_validation"]
    assert decision["acceptance_status"] == "accepted"
    assert summary["max_evaluated_candidates_per_round"] == 3
    assert decision["train_calls"] <= 78
    assert all(not pair["same_search"]
               for pair in decision["full_search"]["pairs"])
    diagnosis = json.loads((path.parent / "trajectory_diagnosis_round_2.json").read_text(encoding="utf8"))
    info = diagnosis["summary"]
    assert info["retrieval"]["available"] == 30 and info["retrieval"]["selected"] == 21
    rows = info["trajectory_contrasts"]
    assert len({r["policy"] for r in rows if r["role"] == "candidate"}) == 3
    for seed in (2000, 2001, 2002):
        arms = {r["role"]: r for r in rows if r["seed"] == seed}
        assert set(arms) == {"recheck_reference", "recheck_candidate"}
        item = arms["recheck_candidate"]
        assert item["llm_seed"] == arms["recheck_reference"]["llm_seed"] == seed
        assert item["rank"] == 1 and item["same_search"] is False
        assert item["cr_gain"] == item["paired_gain"]
        assert "rr_noise" not in item
    result = info["round_results"][0]["rc_summary"]
    assert result["wins"] == 3 and result["behavior_changed"]
    assert result["mean_gain"] > result["standard_error"]


def test_truncated_proposal_retries_same_slot_with_complete_evidence(study):
    calls = []
    def reply(payload, context):
        calls.append(context)
        return "KEEP_POLICY"
    import traj_rsi.proposer as proposer
    previous = proposer.call_proposer_llm
    def truncate_once(messages, **kwargs):
        if not calls:
            calls.append(kwargs["context"])
            first.append(messages[1]["content"])
            return "Truncated response (finish_reason=length)."
        if kwargs["context"]["slot"] == 1:
            assert messages[1]["content"] == first[0]
            assert "Output limit reached" in messages[-1]["content"]
        return previous(messages, **kwargs)
    first = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(proposer, "call_proposer_llm", truncate_once)
        code, _, summary = study(reply, "--rounds", "1", "--proposer-input-target", "100",
                                 "--diagnosis-input-target", "100", "--proposer-max-tokens", "27000")
    assert code == 0 and summary["proposer_max_tokens"] == 27000
    assert calls[1]["retry_reason"] == "Output truncated" and calls[0]["slot"] == calls[1]["slot"]
    payload = study.proposals[0]["trajectory_diagnosis"]
    assert "evidence" not in payload
    diagnostics = json.loads(study.diagnoses[0])
    assert len(diagnostics["trajectory_contrasts"]) == 9
    for data in (diagnostics, payload["summary"]):
        columns = data["decision_columns"]
        assert {"reason", "effective_changes", "inner_feedback", "outer_feedback"} <= set(columns)
        assert sum(len(t["decisions"]) for t in data["trajectory_contrasts"]) == 36


def test_a_rule_that_never_fires_is_returned_before_training(study):
    def rule(gain, **action):
        return {"rules": [{"id": "r", "priority": 1,
                           "condition": {"all": [{"field": "gain_from_parent", "operator": "<", "value": gain}]},
                           "action": {"parent": "best_config", "max_changes": 3, **action}}]}

    calls = []

    def reply(payload, context):
        calls.append(payload)
        if context["slot"] > 1:
            return "KEEP_POLICY"
        # Never fires, then permits the recorded edits, then forbids them.
        return [rule(-10), rule(10), rule(10, parameter_selection="untried_parameters", max_changes=1)][len(calls) - 1]

    # The scripted agent cannot obey the last rule, so only the screening is checked here.
    _, path, _ = study(reply, "--rounds", "1")
    audit = json.loads((path.parent / "round-01-candidates.json").read_text(encoding="utf-8"))
    attempts = audit["candidates"][0]["attempts"]
    assert [a["status"] for a in attempts] == ["screened_out", "screened_out", "valid"]
    assert all("changes none" in a["reason"] for a in attempts[:2])
    states = calls[0]["latest_search_states"]
    assert [s["turn"] for s in states] == [1, 2, 3, 4] * 3 and all(s["edit"] for s in states)


def test_relaxing_a_rule_is_not_idle():
    def policy(name, cap):
        return OptimizerPolicy(policy_version=name, rules=[dict(
            id="first", priority=1, condition={"all": [dict(field="turn", operator="==", value=1)]},
            action=dict(max_changes=cap))])

    ctx = dict(signals=dict(progress="initial", final=False, streak=0), error=None, repeated=False,
               fixed_parent_id="exp-001", best_parent_id="exp-001",
               edit=dict(parent="exp-001", changes=[dict(parameter="lr", before=.1, after=.01)]),
               rule_state=dict(facts=dict(turn=1), configs={"exp-001": dict(lr=.1, width=8)}, previous=None, last={},
                               space=dict(lr=dict(type="float", choices=[.1, .01]), width=dict(type="int", choices=[8, 16])),
                               categories=dict(lr="optimization", width="capacity"), touched=[], successful=[]))
    free = OptimizerPolicy(policy_version="free")
    assert crr.idle(free, policy("one", 1), [ctx])
    assert not crr.idle(policy("one", 1), policy("two", 2), [ctx])
    assert not crr.idle(policy("one", 1), free, [ctx])


def test_retry_only_failed_exploration_seed(study, monkeypatch):
    import eval_harness.runner as runner
    original = runner.run_case
    seeds = []

    def fail_once(args, suite, case, *rest):
        row = original(args, suite, case, *rest)
        if getattr(args, "initial_branch", None) == "explore_a":
            seeds.append(case.seed)
            if case.seed == 11 and seeds.count(11) == 1:
                row["status"] = "failed"
        return row

    monkeypatch.setattr(runner, "run_case", fail_once)
    code, _, _ = study(lambda *_: "KEEP_POLICY", "--rounds", "1")
    assert code == 0 and sorted(seeds) == [10, 11, 11, 12]
    data = json.loads(next(study.root.rglob("initial_collection.json")).read_text(encoding="utf-8"))
    assert data["collected"] == 9


def test_one_failed_candidate_preserves_completed_reference(study, monkeypatch):
    original = SequenceBackend.train
    failed = []

    def train(self, exp_id, sessions, overrides):
        if self.config.seed == 10 and exp_id == "exp-003" and not failed:
            failed.append(exp_id)
            raise RuntimeError("one unstable candidate")
        return original(self, exp_id, sessions, overrides)

    monkeypatch.setattr(SequenceBackend, "train", train)
    code, _, _ = study(lambda *_: "KEEP_POLICY", "--rounds", "1")
    assert failed and code == 0
    report = json.loads(next(study.root.glob("out/*/workflows/*/diagnosis/*/report.json")).read_bytes())
    case = next(c for c in report["cases"] if c["seed"] == 10)
    assert case["training_failures"] == 1 and case["status"] == "done" and "retry_of" not in case
    assert case["po_trials"][-1]["status"] == "success"


def test_retry_is_bounded_and_never_repeats_sealed_scoring(tmp_path):
    from types import SimpleNamespace as N
    from eval_harness.runner import run_with_retry
    for sealed, expected in [(False, 2), (True, 1)]:
        calls = []
        def attempt():
            calls.append(1)
            return dict(status="failed", training_failures=1, physical_train_calls=1,
                        sealed_scoring_started=sealed)
        row = run_with_retry(N(backend="real"), N(case_id="case"), tmp_path, attempt)
        assert len(calls) == row["physical_train_calls"] == expected


@pytest.mark.parametrize("issue", ["target:0", "target:1", "target:2", "support:capacity"])
def test_unresolved_evidence_never_promotes(issue):
    from types import SimpleNamespace
    review = dict(issues=[issue], admission="qualified")
    patch = SimpleNamespace(feedback={"execution_review": {"final": review}})
    assert not crr.Comparer._promotion_eligible(patch)
    review["issues"] = ["memory_conflict"]
    assert crr.Comparer._promotion_eligible(patch)


@pytest.mark.parametrize("exposure", [0, 1, 2, 3])
def test_frozen_memory_needs_paired_exposure_and_qualified_winner(tmp_path, monkeypatch, exposure):
    from types import SimpleNamespace as NS
    catalog = tmp_path / "memory.json"
    catalog.write_text("[]")
    monkeypatch.setattr(crr, "read_gated", lambda path: ["distilled"])
    comparer = object.__new__(crr.Comparer)
    comparer.trajectory_policy = True
    comparer.options = NS(policy_min_gain=.01)
    comparer.completed_rollouts, comparer.used, comparer.sign = [], 0, 1
    comparer.suite = NS(budget=NS(stage_turns=2))
    snapshots = []
    def cohort(role, policy, first, distilled, *args):
        if role.startswith("recheck"):
            snapshots.append(distilled)
        return [dict(seed=first+i, status="done", training_failures=0, partition_sha256="p",
                     baseline_weights_sha256="w", baseline_validation=.4, run_dir="test",
                     validation={"base": .4, "qualified": .43, "exploration": .49}[policy],
                     po_trials=[dict(status="success", parent_config={}, effective_changes=[policy])],
                     policy_contexts=[dict(selected_ids=["m"] if policy == "base" or i < exposure else [])])
                for i in range(3)]
    comparer.cohort = cohort
    patches = [NS(patch_id=p, changes=p, feedback={"execution_review": {"final": dict(issues=[], admission=p)}})
               for p in ("exploration", "qualified")]
    patches[1].feedback["execution_review"]["final"]["issues"] = ["memory_conflict"]
    result = comparer.compete("base", patches, catalog, 1, 100)
    assert result["recheck"]["memory_conflict_risk"]
    assert result["winner"] == "qualified" and "exploration" in result["pending_validation"]
    assert result["accepted"] == result["recheck"]["joint_validation"] == (exposure >= 2)
    assert snapshots[0] == snapshots[1] != catalog
    assert len(result["recheck"]["memory_paired_seeds"]) == exposure
    snapshots.clear()
    for group in (patches[:1], patches):
        comparer.options.policy_min_gain = .05
        result = comparer.compete("base", group, catalog, 1, 100)
        assert not snapshots and result["winner"] is None and not result["accepted"]
        assert result["recheck_skipped"] and "exploration" in result["pending_validation"]


def test_single_seed_dominance_and_uncertainty_block_promotion():
    from statistics import mean, stdev
    def measured(values):
        return dict(complete=True, behavior_changed=True, errors=[], mean_gain=mean(values),
                    standard_error=stdev(values) / 3**.5, pairs=[dict(gain=g) for g in values])
    stable = measured([.03, .03, .03])
    for gains in ([.0001, .0001, .06], [0, -.004, .016], [0, .004, 0], [.02, .02, .10]):
        check = crr.joint_verdict(stable, measured(gains), .01, True, True)
        assert not check["passed"] and check["confirmation"]["ci95"][0] <= 0
    assert not crr.joint_verdict(stable, stable, .01, True, False)["passed"]


def test_mhsa_three_seed_screen_and_recheck():
    from statistics import mean, stdev
    def measured(gains):
        return dict(complete=True, behavior_changed=True, errors=[], mean_gain=mean(gains),
                    standard_error=stdev(gains) / 3**.5, pairs=[dict(gain=g) for g in gains])
    good = measured([.003, .006, .0105])
    check = crr.joint_verdict(good, good, crr.MHSA_MIN_GAIN, True, True, mhsa=True)
    assert check["passed"] and check["confirmation"]["ci95"][0] < 0
    assert not crr.joint_verdict(good, good, crr.MHSA_MIN_GAIN, True, True)["passed"]
    for values in ([.0001, .0001, .06], [-.004, 0, .028], [0, -.004, .016], [.003]*3):
        weak = measured(values)
        for a, b in [(weak, good), (good, weak)]:
            assert not crr.joint_verdict(a, b, crr.MHSA_MIN_GAIN, True, True, mhsa=True)["passed"]



@pytest.mark.parametrize("scenario", ["normal", "truncated", "budget"])
def test_v29_frozen_competition(study, monkeypatch, scenario):
    from harness.policy_registry import read_json
    from harness.schemas import MetaPolicy

    original = cli.OpenAICompatibleProvider.complete
    def complete(self, messages, tools, turn, timeout):
        call = original(self, messages, tools, turn, timeout)
        context = json.loads(messages[-1]["content"]) if call.name == "try_parameters" else {}
        decision = context.get("po_decision", {})
        assert "mode_reason" not in decision
        if turn == 4 and decision.get("search_mode") == "explore":
            return ToolCall("try_parameters", {"overrides": {"learning_rate": .0005}, "reason": "new rate"})
        return call

    stages = []
    frozen_by_round = {}
    retries = set()
    truncate = {("trajectory_diagnosis", None), ("outer_proposer", 0), ("outer_proposer", 3),
                ("strategy_critic", None), ("strategy_reflector", None)}

    def propose(messages, **kwargs):
        data = json.loads(messages[-1]["content"])
        context = kwargs["context"]
        kind = context["kind"]
        key = (kind, context.get("slot"))
        if scenario == "truncated" and context["round"] == 1 and key in truncate:
            if context["attempt"] == 1:
                assert not context.get("retry_reason")
                return "Truncated response (finish_reason=length)."
            assert context["retry_reason"] == "Output truncated"
            retries.add(key)
        else:
            assert not context.get("retry_reason")
        stages.append((context["round"], kind))
        if kind == "strategy_reflector":
            lessons = []
            assert len(data["candidates"]) == 3
            if scenario == "budget":
                assert any(record["outcome"] == "Pending" for record in data["candidates"])
                return "{}"
            assert len(data["contrasts"]) == 6
            assert data["contrasts"]["C1-C0"]["scope"] == "component"
            if context["round"] == 1:
                assert data["contrasts"]["C3-C0"]["scope"] == "combination"
            assert "search_trajectories" not in data
            for record in data["candidates"]:
                pairs = record["competition"]["pairs"]
                assert len(pairs) == 3
                assert all(p["candidate"] and p["reference"] for p in pairs.values())
                key = f"C{record['slot']}-C0"
                assert all(isinstance(p["candidate"][0], str) for p in pairs.values())
                lessons.append(dict(slot=record["slot"], hypothesis_status="inconclusive",
                                    analysis=[dict(contrast_id=key, scope=data["contrasts"][key]["scope"],
                                                   interpretation="compare to reference")],
                                    optional_adjustments=["max_verify_steps"], alternative_explanation="noise",
                                    memory_interaction="shared targets", expected_behavior_change="late search",
                                    evidence_ids=[next(iter(pairs))], observation="shared early behavior",
                                    inherit=["parent"], revise=["finish"], next_hypothesis="change final mode"))
            return json.dumps(dict(lessons=lessons))
        profile = data["memory_profile"]
        index = context["round"]
        assert profile["sha256"] == frozen_by_round.setdefault(index, profile["sha256"])
        assert profile["summary"]["admitted"] > 0
        assert (profile["summary"]["grade_changes"] is None) == (index == 1)
        assert len(data["strategy_memory"]) == (0 if index == 1 else 3)
        if context.get("slot") != 0:
            examples = profile["examples"]
            selection = context["memory_selection"]
            assert selection["available"] == profile["summary"]["admitted"]
            assert selection["selected"] == len(examples)
            assert selection["estimated_tokens"] <= selection["token_budget"] <= 10000
            assert selection["estimated_input"] <= selection["input_target"]
            if kind != "policy_revision":
                assert len(examples) > 6
            assert examples and all(e["action"] and e["conditions"] and e["strata"] for e in examples)
            ids = [e["experience_id"] for e in examples]
        if kind == "trajectory_diagnosis":
            if context["round"] == 2:
                assert len(data["strategy_memory"]) == 3
                assert data["strategy_memory"][2]["next_hypothesis"] == "change final mode"
                assert data["failure_diagnosis"]["rates"]["action_overlap"] is not None
            finding = dict(problem="stagnation", evidence_ids=[data["search_trajectories"][0]["id"]],
                           possible_cause="limited diversity", severity="medium")
            return json.dumps(dict(primary_problem="plateau", diagnosis=[finding],
                                   optimization_directions=["late exploration"]))
        assert data["strategy_diagnosis"]["primary_problem"] == "plateau"
        assert "min_confidence" not in data["current_policy"]
        if kind == "strategy_critic":
            assert all(set(c["proposal"]["memory_ids"]) <= set(ids) for c in data["candidates"])
            if context["round"] == 2:
                assert data["candidates"][1]["history_matches"]
            assert [r["operator"] for r in data["candidates"]] == ["mutation", "evidence", "innovation"]
            return json.dumps(dict(reviews=[
                dict(slot=i, assessment="revise" if i == 3 else "keep", issue="budget",
                     memory_ids=data["candidates"][i-1]["proposal"]["memory_ids"],
                     suggestion="reduce verification", evidence_ids=[data["search_trajectories"][0]["id"]])
                for i in (1, 2, 3)]))
        slot = context["slot"]
        if kind == "policy_revision":
            draft = data["draft"]
            if context["round"] == 2:
                draft["policy_rules"] = data["current_policy"]
            else:
                draft["policy_rules"]["max_verify_steps"] = 0
            return json.dumps(draft)
        if slot == 0:
            assert "search_trajectories" not in data
            return json.dumps({"hypotheses": ["late exploration", "baseline", "both"]})
        if kwargs["context"]["round"] == 2:
            assert data["evolution_history"][0]["accepted"]
            assert profile["summary"]["historical_modes"]["exploit"]["count"] > 0
            settings = MetaPolicy(parent="best" if slot == 1 else "baseline",
                                  finish="explore" if slot == 3 else "refine")
        else:
            settings = MetaPolicy(parent="baseline" if slot != 1 else "best",
                                  finish="explore" if slot != 2 else "refine")
        lesson_id = None
        if context["round"] == 2 and slot == 2:
            assert data["operator"] == "evidence"
            assert data["strategy_memory"][2]["analysis"][0]["scope"] == "combination"
            if context["attempt"] == 3:
                settings = MetaPolicy(parent="baseline", finish="refine", max_verify_steps=0)
            lesson_id = "unknown" if context["attempt"] == 1 else data["strategy_memory"][2]["lesson_id"]
        if context["round"] == 1 and slot == 1 and context["attempt"] == 1:
            settings = MetaPolicy(parent="baseline", finish="explore", stall_after=1)
        memory_id = ids[0]
        if index == 1 and slot == 2 and context["attempt"] == 1:
            memory_id = "not-in-snapshot"
        return json.dumps(dict(lesson_id=lesson_id, hypothesis=data["hypothesis"], target_problem="stagnation",
                               memory_ids=[memory_id],
                               evidence_ids=[data["search_trajectories"][0]["id"]], counterexample_ids=[],
                               policy_rules=settings.model_dump(), expected_effect="reduce error",
                               memory_interaction="verify", risk="regression"))

    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)
    monkeypatch.setattr("traj_rsi.proposer.call_proposer_llm", propose)
    np.savez(next(study.root.rglob("TrajBERT_porto_train.npz")).with_name("TrajBERT_porto_test.npz"),
             traj=np.zeros((10, 2, 4)))
    if scenario == "budget":
        cohort = crr.Comparer.cohort

        def overrun(self, role, *args, **kwargs):
            rows = cohort(self, role, *args, **kwargs)
            if role == "candidate":
                self.used += crr.round_budget(4, 3)
            return rows

        monkeypatch.setattr(crr.Comparer, "cohort", overrun)
    code, path, summary = study(None, "--v29.4", "--memory-token-budget", "10000", "--rounds", "2", auto_final=True)
    assert code == 0
    audit = read_json(path.parent / "round-01-candidates.json")
    assert audit["valid_candidates"] == 3
    result = audit["competition"]
    assert len(result["competition"]) == 3
    if scenario == "budget":
        assert result["budget_spent"] and result["recheck_skipped"] and not result["accepted"]
        assert result["promotion_outcome"] == "Pending"
        assert result["winner"] in result["pending_validation"]
        assert summary["rounds"][0]["acceptance_status"] == "pending"
        assert summary["stop_reason"] == "train_budget"
        assert (1, "strategy_reflector") in stages
        return
    if scenario == "truncated":
        assert retries == truncate
    assert result["accepted"]
    assert result["promotion_outcome"] == "Accepted-P"
    assert result["competition"][result["winner"]]["memory_delta"]["changes"]["discovered"] > 0
    assert any(s["memory_delta"]["changes"]["discovered"] == 0 for s in result["competition"].values())
    assert not list(path.parent.glob("shadow-*"))
    assert audit["trajectory_diagnosis"] == "validated"
    assert all(stage["memory_delta"]["reference"] for stage in result["competition"].values())
    assert all(stage["efficiency_gain"] is not None for stage in result["competition"].values())
    assert result["recheck"]["memory_sha256"] == audit["memory_comparison"]["memory_sha256"]
    assert summary["rounds"][0]["experience_writeback"]["status"] == "written"
    reports = [read_json(f) for f in (path.parent / "searches").rglob("report.json")]
    assert len(reports) == 10
    assert all(report["experience_retrieval"] for report in reports)
    for report in reports:
        if report["role"] not in ("candidate", "recheck_candidate"):
            continue
        for row in report["cases"]:
            trace = crr.read_jsonl(Path(row["run_dir"]) / "trace.jsonl")
            calls = [e for e in trace if e["event"] == "decision" and e["stage"] == "optimize_po"]
            first = row["policy_contexts"][0]["resolved"]
            assert first["mode_reason"]
            # The revised third candidate disables verification and diverges immediately.
            if first["search_mode"] == "explore":
                assert all(e["source"] != "shared_prefix" for e in calls)
            else:
                assert calls[0]["source"] == "shared_prefix"
            if report["role"] == "recheck_candidate":
                assert [e["source"] for e in calls[:3]] == ["shared_prefix"] * 3
                assert calls[3]["source"] != "shared_prefix"
    second = read_json(path.parent / "round-02-candidates.json")
    assert summary["strategy_version"] == "29.4"
    assert summary["memory_token_budget"] == 10000
    assert summary["reserved_train_calls_per_round"] == crr.round_budget(4, 3)
    assert "Mutation" in audit["candidates"][0]["attempts"][0]["error"]
    assert audit["candidates"][2]["revision"] == "validated"
    assert audit["candidates"][2]["patch"]["changes"]["meta_policy"]["max_verify_steps"] == 0
    assert second["candidates"][2]["revision"] == "kept_draft"
    memory = read_json(Path(summary["strategy_memory"]))["lessons"]
    assert len(memory) == 6
    assert "memory_ids" in audit["candidates"][1]["attempts"][0]["error"]
    assert frozen_by_round == {1: result["memory_sha256"], 2: second["competition"]["memory_sha256"]}
    for k, report in enumerate((audit, second)):
        c2 = report["candidates"][1]
        assert c2["operator"] == "evidence"
        assert c2["draft"]["evidence_ids"] and c2["memory_ids"]
        assert memory[3*k+1]["proposed_memory_ids"] == c2["memory_ids"]
        assert memory[3*k+1]["frozen_sha256"] == frozen_by_round[k+1]
    assert memory[0]["analysis"][0]["fields"] == ["finish"]
    assert memory[0]["analysis"][0]["evidence_strength"] == "consistent"
    assert memory[2]["analysis"][0]["scope"] == "combination"
    assert "Historical failure" in second["candidates"][1]["attempts"][1]["error"]
    assert memory[4]["rules"] != memory[1]["rules"]
    assert "lesson_id" in second["candidates"][1]["attempts"][0]["error"]
    assert all(set(note["citations"]) == set(note["evidence_ids"]) for note in memory)
    from traj_rsi import strategy_learning, task_memory
    pointer = next((study.root / "memory").rglob("latest.json"))
    checkpoint = pointer.parent / read_json(pointer)["checkpoint"]
    restored = study.root / "restored"
    task_memory.copy_state(checkpoint, restored, checkpoint / "gated.json")
    assert strategy_learning.recent(restored) == memory
    assert second["candidates"][1]["inherited_lesson"] == memory[2]["lesson_id"]
    inherited = second["candidates"][1]["patch"]["changes"]["meta_policy"]
    assert inherited["parent"] == memory[2]["rules"]["parent"]
    assert inherited["finish"] != memory[2]["rules"]["finish"]
    assert memory[2]["outcome"] == "runner_up"
    assert any(note["outcome"] == "Rejected" for note in memory[3:])
    for index in (1, 2):
        order = [k for r, k in stages if r == index]
        assert order[0] == "trajectory_diagnosis"
        assert order[-3:] == ["strategy_critic", "policy_revision", "strategy_reflector"]
        assert read_json(path.parent / f"strategy_reflection_round_{index}.json")["status"] == "validated"
    assert second["competition"]["recheck_skipped"]
    assert not second["competition"]["accepted"]
    assert second["competition"]["memory_sha256"] != result["memory_sha256"]
    for report in reports:
        seed = report["cases"][0]["seed"]
        expected = result if seed < 1003 or seed >= 2000 else second["competition"]
        assert report["distilled_experiences_sha256"] == expected["memory_sha256"]
    assert set(read_json(next(study.root.rglob("final/comparison.json")))["scores"]) == set("ABCD")


def test_v29_mode_selection_and_budget():
    from harness.meta_policy import memory_options, route
    from harness.schemas import MetaPolicy

    def item(name, grade, after):
        return dict(source="distilled", evidence_grade=grade, experience_id=name,
                    direction="positive", mean_support_gain=.02,
                    action=dict(changes=[dict(parameter="batch_size", before=32, after=after)]))

    policy = MetaPolicy()
    state = dict(turn=1, remaining=4, stagnation=0, verified=0, options=[])
    assert route(policy, state)["search_mode"] == "explore"
    a, b = item("a", "A", 8), item("b", "B", 64)
    state["options"] = memory_options([a])
    assert route(policy, state)["search_mode"] == "exploit"
    cautious = MetaPolicy(similar_A_action="verify", similar_B_action="explore")
    assert route(cautious, state)["search_mode"] == "verify"
    a["retrieval_match"] = {"class": "exact", "confidence_multiplier": .01}
    state["options"] = memory_options([a])
    assert route(cautious, state)["search_mode"] == "exploit"
    state["options"] = memory_options([b])
    assert route(cautious, state)["search_mode"] == "explore"
    b["retrieval_match"] = {"class": "exact"}
    state["options"] = memory_options([b])
    assert route(cautious, state)["search_mode"] == "verify"
    saved = OptimizerPolicy.model_validate({"policy_version": "old", "meta_policy": {"min_confidence": .7}})
    assert "min_confidence" not in saved.meta_policy.model_dump()
    assert route(policy, state)["target_memory_id"] == "b"
    assert route(policy, state)["search_mode"] == "verify"
    joint = item("joint", "A", 64)
    joint["action"]["changes"].append(dict(parameter="lr", before=.001, after=.002))
    assert not any(o["conflict"] for o in memory_options([a, joint]))
    state["options"] = memory_options([a, b])
    assert route(policy, state)["mode_reason"] == "conflict"
    assert route(policy, dict(state, verified=1))["search_mode"] == "explore"
    assert route(policy, dict(state, remaining=1))["mode_reason"] == "last_turn_refine"


@pytest.mark.parametrize(
    "scenario",
    ["one_win", "no_memory", "tamper", "noisy_recheck", "weak_pooled", "stage1_noisy",
     "efficiency", "memory_only", "regression", "pooled_regression"],
)
def test_v29_recheck_guards(tmp_path, scenario):
    from types import SimpleNamespace as NS

    catalog = tmp_path / "memory.json"
    catalog.write_text("{}")
    comparer = object.__new__(crr.Comparer)
    comparer.v29 = comparer.trajectory_policy = True
    comparer.options = NS(policy_min_gain=None)
    comparer.completed_rollouts, comparer.used, comparer.sign = [], 0, 1
    comparer.suite = NS(budget=NS(stage_turns=4))
    calls = []
    if scenario == "memory_only":
        comparer._shadow = lambda: dict(upgraded=int(calls[-1][1] == "p3"))

    def cohort(role, policy, first, distilled, *args):
        calls.append((role, policy, first))
        if scenario == "tamper" and role == "candidate":
            distilled.write_text("changed")
        gains = {"base": 0, "p1": .002, "p2": .003, "p3": .03}
        values = [gains[policy]] * 3
        if scenario == "stage1_noisy" and role == "candidate":
            values = [.03, -.01, -.01] if policy != "p3" else [.04, .01, -.03]
        elif scenario == "weak_pooled" and policy == "p3":
            # Stage t = 1.15 (> 1.0) on both cohorts, but pooled 6-pair t = 1.81 (<= 2.015).
            values = [.04, .02, -.01]
        elif scenario in ("efficiency", "memory_only", "regression", "pooled_regression"):
            values = [0] * 3
            if scenario == "regression" and role == "recheck_candidate":
                values = [-.04, .01, .01]
            elif scenario == "pooled_regression" and policy == "p3":
                values = [-.02, -.02, -.02] if role == "candidate" else [.01, .01, .01]
        early = scenario in ("efficiency", "regression", "pooled_regression") and policy == "p3"
        trials = [dict(status="success", parent_config={}, effective_changes=[policy], step_id=f"optimize_po:{t}",
                       outer_validation=.4 if early or t == 4 else .2) for t in range(1, 5)]
        if role == "recheck_candidate" and scenario == "one_win":
            values = [.03, 0, 0]
        elif role == "recheck_candidate" and scenario == "noisy_recheck":
            values = [.03, .01, -.02]
        return [dict(seed=first+i, status="done", training_failures=0, partition_sha256="p",
                     baseline_weights_sha256="w", baseline_validation=.2, run_dir="test",
                     validation=.4 + gain,
                     po_trials=trials,
                     policy_contexts=[dict(selected_ids=[] if scenario == "no_memory" else ["m"])])
                for i, gain in enumerate(values)]

    comparer.cohort = cohort
    patches = [NS(patch_id=name, changes=name) for name in ("p1", "p2", "p3")]
    if scenario == "tamper":
        with pytest.raises(ValueError, match="Frozen memory changed"):
            comparer.compete("base", patches, catalog, 1, 100)
        return
    result = comparer.compete("base", patches, catalog, 1, 100)
    if scenario == "memory_only":
        assert len(calls) == 4 and result["recheck_skipped"]
        assert result["promotion_outcome"] == "Pending-M" and not result["accepted"]
        assert result["pending_validation"] == ["p3"]
        return
    if scenario == "stage1_noisy":
        assert len(calls) == 4 and result["recheck_skipped"]
        assert result["promotion_outcome"] == "Rejected" and not result["accepted"]
        return
    assert calls[-2:] == [("recheck_reference", "base", 2000), ("recheck_candidate", "p3", 2000)]
    if scenario == "efficiency":
        assert result["accepted"] and result["promotion_outcome"] == "Accepted-E"
        assert result["recheck"]["pooled"]["efficiency_gain"] == pytest.approx(.15)
        return
    if scenario in ("regression", "pooled_regression"):
        assert not result["accepted"] and result["promotion_outcome"] == "Rejected"
        return
    assert not result["accepted"] and result["winner"] in result["pending_validation"]


def test_v29_diagnosis_invalid_references_fall_back_to_statistics(monkeypatch):
    from traj_rsi import co_evolution

    attempts = []
    def reply(messages, **kwargs):
        attempts.append(kwargs["context"]["attempt"])
        return json.dumps(dict(primary_problem="x", optimization_directions=["explore"],
                               diagnosis=[dict(problem="x", severity="low", evidence_ids=["T99.1"],
                                               possible_cause="x")]))

    monkeypatch.setattr(co_evolution.proposer, "call_proposer_llm", reply)
    data = dict(search_trajectories=[dict(id="T1.1")], failure_diagnosis=dict(stalled=1))
    report = co_evolution.diagnose(data, "offline", None, {}, None, 1)
    assert report["status"] == "statistics_only" and report["statistics"]["stalled"] == 1
    assert attempts == [1, 2, 3]


def test_v29_curve_keeps_budget_and_uses_outer_mae():
    from traj_rsi.v29_evaluation import search_curve

    trial = dict(status="success", step_id="optimize_po:2", validation=.01, outer_validation=.25)
    row = dict(baseline_validation=.4, po_trials=[trial, dict(status="train_failed")])
    assert search_curve(row, 4, -1) == [.4, .25, .25, .25]
    del trial["outer_validation"]
    assert search_curve(row, 4, -1) is None


def test_v29_rank_prioritizes_performance_then_efficiency_then_memory():
    from traj_rsi.v29_evaluation import rank

    def scores(p, e, m, se=.01, eff_se=.005):
        return dict(mean_gain=p, efficiency_gain=e, memory_delta=dict(gain=m),
                    standard_error=se, efficiency_standard_error=eff_se)
    results = dict(a=scores(.03, .01, 0), b=scores(.025, .03, 0), c=scores(.01, .1, 10, se=.005))
    assert rank(results, list(results)) == "b"
    results["a"] = scores(.03, .026, 1)
    assert rank(results, list(results)) == "a"
    # Zero standard error compares performance strictly, breaking exact ties by efficiency then memory.
    exact = dict(a=scores(.03, .01, 0, se=0, eff_se=0), b=scores(.025, .05, 5, se=0, eff_se=0))
    assert rank(exact, list(exact)) == "a"
    exact["b"] = scores(.03, .05, 0, se=0, eff_se=0)
    assert rank(exact, list(exact)) == "b"


def test_v29_rank_uses_seed_aligned_differences_for_both_objectives():
    from statistics import mean
    from traj_rsi.v29_evaluation import rank

    def result(perf, eff, memory):
        return dict(mean_gain=mean(perf), efficiency_gain=mean(eff), memory_delta=dict(gain=memory),
                    standard_error=.02, efficiency_standard_error=.02,
                    pairs=[dict(seed=i, gain=p, efficiency_gain=e) for i, (p, e) in enumerate(zip(perf, eff))])

    high, low = [.01, .04, .07], [.009, .039, .069]
    a = result(high, high, 0)
    b = result(low, [.2]*3, 1)
    b["pairs"].reverse()
    assert rank(dict(a=a, b=b), ["a", "b"]) == "a"
    assert rank(dict(a=a, b=result(high, low, 1)), ["a", "b"]) == "a"
    assert rank(dict(a=a, b=result(low[::-1], [.2]*3, 1)), ["a", "b"]) == "b"


def test_v29_same_objective_and_efficiency_performance_guard():
    from traj_rsi.v29_evaluation import decide, screen

    def stage(perf, eff):
        return dict(pairs=[dict(gain=p, efficiency_gain=e, reference_training_failures=0,
                                candidate_training_failures=0) for p, e in zip(perf, eff)],
                    errors=[], complete=True, behavior_changed=True, memory_delta={})

    flat, strong, noisy = [0]*3, [.01]*3, [.01, .01, -.009]
    first = stage(flat, strong)
    check = decide(first, stage([-.08, -.02, .101], strong))
    assert check["outcome"] == "Rejected" and check["recheck_nonlosses"] == 1
    check = decide(first, stage([-.01, 0, .01], strong))
    assert check["outcome"] == "Accepted-E" and check["recheck_nonlosses"] == 2
    assert "pooled_efficiency" in check["constant_positive_gains"]
    assert "pooled_performance" not in check["constant_positive_gains"]

    assert screen(stage(noisy, strong))[0] == "Efficiency"
    assert decide(stage(noisy, strong), stage(strong, flat))["outcome"] == "Pending"
    assert decide(stage(strong, noisy), stage(flat, strong))["outcome"] == "Pending"
    # Both objectives qualified initially, even though screen reports performance first.
    assert decide(stage(strong, strong), stage(flat, strong))["outcome"] == "Accepted-E"
    tiny = stage([1e-6]*3, flat)
    check = decide(tiny, tiny)
    assert check["outcome"] == "Accepted-P" and check["pooled"]["t_stat"] is None
    assert "pooled_performance" in check["constant_positive_gains"]


def test_v29_scale_free_gate_is_invariant_across_metric_scales():
    from statistics import mean, stdev
    from traj_rsi.v29_evaluation import decide, screen

    def stage(perf, eff, scale=1.0):
        pairs = [dict(seed=i, gain=g * scale, efficiency_gain=e * scale,
                      reference_training_failures=0, candidate_training_failures=0)
                 for i, (g, e) in enumerate(zip(perf, eff))]
        return dict(pairs=pairs, errors=[], complete=True, behavior_changed=True,
                    mean_gain=mean(p["gain"] for p in pairs),
                    standard_error=stdev(p["gain"] for p in pairs) / 3**.5,
                    efficiency_gain=mean(p["efficiency_gain"] for p in pairs),
                    memory_delta=dict(gain=0))

    # Passing performance candidate scaled by 0.001x and 1000x gives identical outcomes.
    for scale in (1e-3, 1.0, 1e3):
        first = stage([.02, .03, .01], [0, 0, 0], scale)
        second = stage([.025, .015, .005], [0, 0, 0], scale)
        assert screen(first) == ("Performance", [])
        verdict = decide(first, second)
        assert verdict["passed"] and verdict["outcome"] == "Accepted-P"

    # Efficiency-only candidate with non-negative final performance passes regardless of scale.
    for scale in (1e-3, 1.0, 1e3):
        first = stage([-.01, .02, .01], [.03, .02, .01], scale)
        second = stage([.01, -.01, 0.0], [.025, .015, .005], scale)
        assert screen(first)[0] == "Efficiency"
        verdict = decide(first, second)
        assert verdict["passed"] and verdict["outcome"] == "Accepted-E"

    # V29 protocol settings record the scale-free statistical gate with no delta threshold.
    cfg = crr.settings(v29=True)
    assert cfg["acceptance_gate"] == "scale_free_paired_t_or_noninferior_efficiency"
    assert "minimum_gain" not in cfg and "noninferiority_margin" not in cfg


def test_v291_advisor_rejects_cross_candidate_evidence_and_handles_outage(monkeypatch):
    from traj_rsi import strategy_learning as learning

    calls = []
    def reply(messages, **kwargs):
        calls.append(kwargs["context"]["attempt"])
        if len(calls) == 2:
            assert "slot 2" in json.loads(messages[1]["content"])["repair_feedback"]
        return json.dumps(dict(lessons=[
            dict(slot=i, evidence_ids=["S1.competition.1"], hypothesis_status="inconclusive",
                 observation="tie", inherit=["parent"], revise=["finish"], next_hypothesis="test finish")
            for i in (1, 2, 3)]))

    monkeypatch.setattr(learning.proposer, "call_proposer_llm", reply)
    result = learning._advice("strategy_reflector", "", learning.Reflection, {},
                              {i: {f"S{i}.competition.1"} for i in (1, 2, 3)}, "offline", None, {}, None, 1)
    assert result["status"] == "unavailable" and "lessons" not in result
    assert calls == [1, 2]

    def outage(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(learning.proposer, "call_proposer_llm", outage)
    result = learning.critique(dict(search_trajectories=[]), [], "offline", None, {}, None, 1)
    assert result == dict(status="unavailable", errors=["offline", "offline"])


def test_v295_workflow_with_incremental_proposals(study, monkeypatch):
    from harness.policy_registry import read_json
    original = cli.OpenAICompatibleProvider.complete

    def complete(self, messages, tools, turn, timeout):
        if messages[-1]["content"].startswith("Rejected before training:"):
            assert "Change at least one" in messages[-1]["content"]
            return ToolCall("try_parameters", {"overrides": {"weight_decay": .001, "learning_rate": .0005},
                                               "reason": "Try a fresh direction on retry."})
        return original(self, messages, tools, turn, timeout)

    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)

    def reply(messages, *, context, **kwargs):
        data = json.loads(messages[-1]["content"])
        kind = context["kind"]
        if kind == "strategy_reflector":
            assert "continuation" in data["controller_fields"]
            return "{}"
        if kind == "trajectory_diagnosis":
            assert "exploration_quota" in data["current_policy"]
            finding = dict(problem="repeat", evidence_ids=[data["search_trajectories"][0]["id"]],
                           possible_cause="priority", severity="medium")
            return json.dumps(dict(primary_problem="repeat", diagnosis=[finding], optimization_directions=["explore"]))
        if context.get("slot") == 0:
            return json.dumps(dict(hypotheses=["end", "earlier", "novel"]))
        evidence = [data["search_trajectories"][0]["id"]]
        memory = [data["memory_profile"]["examples"][0]["experience_id"]]
        if kind == "strategy_critic":
            return json.dumps(dict(reviews=[
                dict(slot=i, assessment="revise" if i == 1 else "keep", issue="repetition",
                     evidence_ids=evidence, suggestion="change finish", memory_ids=memory,
                     revise_fields=["finish"] if i == 1 else []) for i in range(1, 4)]))
        assert "edits" in data["output_schema"]["required"]
        edits = {1: dict(finish="explore"), 2: dict(exploration_quota=1), 3: dict(exploration_quota=2)}
        return json.dumps(dict(hypothesis="explore", target_problem="repeat", evidence_ids=evidence,
                               counterexample_ids=[], edits=edits[context["slot"]], expected_effect="improve",
                               memory_interaction="diversify", risk="noise", memory_ids=memory, lesson_id=None))

    monkeypatch.setattr("traj_rsi.proposer.call_proposer_llm", reply)
    code, path, summary = study(None, "--rounds", "1")
    assert code == 0 and summary["strategy_version"] == "29.5"
    assert summary["competition_completion"]["rate"] == 1
    metrics = summary["rounds"][0]["behavior_metrics"]["candidate_actions"]
    assert metrics["comparable_configs"] == 9
    assert metrics["decision_steps"] == 36
    assert metrics["control_counts"]["require_any"] > 0
    assert summary["rounds"][0]["acceptance_status"] == "accepted"
    assert summary["rounds"][0]["behavior_metrics"]["recheck_candidate_actions"]["decision_steps"] == 12
    audit = read_json(path.parent / "round-01-candidates.json")
    assert audit["valid_candidates"] == 3, audit["candidates"]
    assert audit["candidates"][0]["revision"] == "kept_draft"
    assert len(audit["competition"]["competition"]) == 3
    reports = [read_json(f) for f in (path.parent / "searches").rglob("report.json")]
    assert any(ctx["resolved"].get("require_any") for report in reports for row in report["cases"]
               for ctx in row["policy_contexts"])
