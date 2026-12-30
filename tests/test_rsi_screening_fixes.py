"""Candidate screening, DA regression diagnosis, edit cap and workflow early stop."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import legacy_cli as cli
from eval_harness.runner import DEFAULT_SUITE, evaluate_suite
from eval_harness.suite import Suite
from harness.diagnostic_context import DiagnosticReport
from harness.llm_provider import ToolCall
from harness.schemas import OptimizerPolicy, TaskSpec
from traj_rsi import workflow
from traj_rsi.__main__ import agent_report
from traj_rsi.diagnosis import identify_patterns
from traj_rsi.evolution import cycle, screen_round_candidates
from traj_rsi.proposer import propose_with_llm
from traj_rsi.strategy import AcceptanceCriteria

SCOPE = {"task": "Next_Location_Prediction", "dataset": "foursquare", "city": "NewYork",
         "model": "DeepMove", "metric": "Recall@5", "higher_is_better": True}


def finding(diagnostic_id, module, stage, partitions=2, counterexamples=0, count=4):
    return {"diagnostic_id": diagnostic_id, "scope": SCOPE, "stage": stage, "llm_model": "qwen3.5-9b",
            "module": module, "observation": "o", "hypothesis": "h", "suggestion": "s",
            "observation_count": count, "supporting_partitions": partitions,
            "counterexample_count": counterexamples,
            "evidence": [{"run_id": "r1", "step_id": f"{stage}:1", "exp_id": "exp-002", "parent_exp_id": "exp-001"}]}


def setup():
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf-8"))
    report = DiagnosticReport.model_validate({"schema_version": 1, "findings": [
        finding("multi_parameter_regression-x", "po_proposal", "optimize_po"),
        finding("da_operator_regression-y", "da_selection", "optimize_da", count=6),
    ]})
    return suite, report, OptimizerPolicy(policy_version="po-v1"), AcceptanceCriteria(min_mean_net_validation_gain=0.01)


def reply(changes, diagnostic_id=None):
    return json.dumps({"rationale": "r", "expected_effect": "e", "changes": changes, "diagnostic_id": diagnostic_id})


def test_uncited_patch_carries_no_support_and_ranks_below_cited():
    suite, report, parent, criteria = setup()
    uncited = propose_with_llm(report, suite, parent, criteria,
                               llm_callable=lambda m, a: reply({"max_effective_changes": 1}))
    assert uncited.diagnostic is None
    cited = propose_with_llm(report, suite, parent, criteria, round_candidates=[uncited],
                             llm_callable=lambda m, a: reply({"max_effective_changes": 2, "tool_description_hint": "Compare prior trials."},
                                                             "multi_parameter_regression-x"))
    assert cited.diagnostic.diagnostic_id == "multi_parameter_regression-x"
    records = [{"patch_id": uncited.patch_id}, {"patch_id": cited.patch_id}]
    assert screen_round_candidates(parent, [uncited, cited], records) is cited
    assert records[0]["priority"][0] == 0 and records[1]["rank"] == 1


def test_citation_must_touch_related_fields_and_edit_count_is_capped():
    suite, report, parent, criteria = setup()
    replies = [
        reply({"max_effective_changes": 1}, "da_operator_regression-y"),
        reply({"max_effective_changes": 3, "po_parent_mode": "fixed_baseline", "system_guidance": "Prefer small edits."}),
        reply({"da_guidance": "Avoid Ti-crop on short sessions."}, "da_operator_regression-y"),
    ]
    seen = []

    def llm(messages, attempt):
        seen.append(messages[-1]["content"])
        return replies[attempt]

    patch = propose_with_llm(report, suite, parent, criteria, llm_callable=llm, max_retries=2, max_policy_edits=2)
    assert "concerns module `da_selection`" in seen[1]
    assert "at most 2 are allowed" in seen[2]
    assert json.loads(seen[0])["max_changed_fields"] == 2
    assert patch.diagnostic.module == "da_selection"



def test_proposer_states_metric_direction_for_lower_is_better_metrics():
    suite, report, parent, criteria = setup()
    suite = suite.model_copy(update={"mode": "po", "metric_name": "MAE", "higher_is_better": False})
    seen = []

    def llm(messages, attempt):
        seen.append(messages)
        return reply({"max_effective_changes": 1})

    propose_with_llm(report, suite, parent, criteria, llm_callable=llm)
    system, user = seen[0][0]["content"], json.loads(seen[0][1]["content"])
    assert "a validation below the baseline is an improvement" in system
    assert "positive means better" in system
    assert user["objective"].startswith("PO only. Minimize MAE (lower is better; positive gains mean lower MAE).")

def da_row(run, partition, operator, outcome):
    return {"run_id": run, "case_id": partition, "scope": SCOPE, "stage": "optimize_da",
            "step_id": "optimize_da:1", "snapshot_id": "s", "exp_id": "exp-002", "parent_exp_id": "exp-001",
            "partition_sha256": partition, "seed": 0, "tool": "try_augmentation", "outcome": outcome,
            "validation": 0.2, "parent_validation": 0.3, "gain": -0.1, "experiment_log": None,
            "effective_changes": [], "repeats_step_id": None, "training_started": True,
            "augmentation": {"operator": operator}, "protocol_sha256": "p", "llm_model": "qwen", "version": "H0"}


def test_da_operator_regressions_become_per_operator_findings():
    rows = [da_row("r1", "a", "Ti-crop", "regressed"), da_row("r2", "b", "Ti-crop", "regressed"),
            da_row("r3", "b", "Ti-crop", "improved"),
            da_row("r4", "a", "Ti-insert", "improved"), da_row("r5", "b", "Ti-insert", "regressed")]
    patterns = [p for p in identify_patterns(rows) if p["rule"] == "da_operator_regression"]
    assert [p["subject"] for p in patterns] == ["Ti-crop"]
    assert patterns[0]["status"] == "recurring" and len(patterns[0]["counterexamples"]) == 1
    assert "`Ti-crop`" in patterns[0]["suggestion"]
    rows += [da_row("r6", "a", "Ti-mask", "regressed"), da_row("r7", "b", "Ti-mask", "regressed")]
    hints = agent_report(identify_patterns(rows)).findings
    ids = [h.diagnostic_id for h in hints if h.module == "da_selection"]
    assert len(ids) == 2 and len(set(ids)) == 2


def test_workflow_early_stop_after_completed_rounds_counts_as_success(legacy_catalog, monkeypatch):
    task = TaskSpec(task="Next_Location_Prediction", dataset="foursquare", city="NewYork",
                    model="DeepMove", mode="joint", metric_name="Recall@5", higher_is_better=True)

    def complete(self, messages, tools, turn, timeout):
        return ToolCall("submit_selection", {"status": "runnable", "selection": task.model_dump()})

    def evaluate(args, policy):
        args.backend = "mock"
        return evaluate_suite(args, policy)

    def propose(messages, **kwargs):
        slot = len(json.loads(messages[1]["content"]).get("other_candidates_in_this_round", []))
        changes = [{"skip_repeated_da": True}, {"max_effective_changes": 3}, {"include_previous_overrides": True},
                   {"po_parent_mode": "fixed_baseline"}, {"max_effective_changes": 1}][slot]
        return reply(changes)

    def stopped_cycle(config):
        # Run one of three requested rounds, then report the loop's normal early stop.
        config.rounds = 1
        study, summary = cycle(config)
        summary["stop_reason"] = "consecutive_rejections"
        return study, summary

    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)
    monkeypatch.setattr(workflow, "evaluate_suite", evaluate)
    monkeypatch.setattr("traj_rsi.evolution.evaluate_suite", evaluate)
    monkeypatch.setattr("traj_rsi.proposer.call_proposer_llm", propose)
    monkeypatch.setattr(workflow, "cycle", stopped_cycle)
    with TemporaryDirectory() as directory:
        assert cli.main(["evolve", "--shared-evolve", "--query", "joint NYC", "--llm-model", "offline", "--pilot",
                         "--data-root", directory, "--output-dir", directory, "--rounds", "3",
                         "--memory-root", directory]) == 0
        manifest = json.loads(next(Path(directory).rglob("workflow.json")).read_bytes())
        assert manifest["completed"] and manifest["rounds"] == 1
        assert next(Path(directory).rglob("gated.json")).is_file()


def test_selection_rows_are_rejected_as_evolution_evidence(monkeypatch):
    import pytest
    from traj_rsi import evolution
    monkeypatch.setattr(evolution, "report_runs", lambda reports, runs: [{"suite_purpose": "policy_selection"}])
    with pytest.raises(ValueError, match="diagnosis suite"):
        evolution.evidence_rows([Path("x")])
    assert evolution.evidence_rows([]) == []


def test_pilot_front_excludes_failed_and_dominated_candidates(monkeypatch):
    from types import SimpleNamespace
    from eval_harness.suite import digest_json
    from traj_rsi import evolution

    original = Suite.model_validate_json(DEFAULT_SUITE.with_name("foursquare_nyc_joint76_diagnosis.json").read_text())
    suite = evolution.pilot_suite(original, 1)
    assert suite.budget.epochs == 1 and len(suite.cases) == 2
    gains = {"weak": [0, .01], "specialist": [.1, 0], "balanced": [.06, .06], "failed": [.9, .9]}

    def run(args, output, suite, policies, distilled, directory, name):
        key, = policies
        rows = [dict(case_id=c.case_id, validation=.1 + g, baseline_validation=.1,
                     train_attempts=2, status="done", training_failures=int(key == "failed"))
                for c, g in zip(suite.cases, gains[key])]
        return [({"suite_purpose": "diagnosis", "suite_config_sha256": digest_json(suite.model_dump(mode="json")),
                  "cases": rows}, directory / key)]

    monkeypatch.setattr(evolution, "run_block", run)
    patches = [SimpleNamespace(patch_id=k, changes=k) for k in gains]
    audit = {"candidates": [{"patch_id": key} for key in gains]}
    winner = evolution.measured_screen(None, Path("unused"), suite, patches, None, audit, 1)
    assert winner.patch_id == "balanced"
    assert audit["pareto_front"] == ["balanced", "specialist"]
    assert audit["pilot_train_calls"] == 16
    class Reference(str):
        policy_version = "ref"
    gains["ref"] = [.1, .1]
    control = {"candidates": [{"patch_id": p.patch_id} for p in patches]}
    assert evolution.measured_screen(None, Path("unused"), suite, patches, None, control, 1, Reference("ref")) is None
    assert control["screen_result"] == "no_pilot_improvement"
    assert control["pilot_train_calls"] == 20
    assert audit["candidates"][-1]["status"] == "screened_out"


def test_training_timeout_is_counted_once_in_reliability():
    from types import SimpleNamespace
    from eval_harness.report import collect_case
    from traj_rsi.strategy import reliability_totals

    case = SimpleNamespace(case_id="sample", seed=10, partition=SimpleNamespace(sha256="part"))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "ledger.jsonl").write_text('{"exp_id":"train1","status":"timeout","stage":"baseline","duration_seconds":1}')
        events = [
            {"event": "tool_end", "ok": False, "error_type": "timeout", "exp_id": "train1"},
            {"event": "tool_end", "ok": False, "error_type": "timeout"},
        ]
        (root / "trace.jsonl").write_text("\n".join(json.dumps(event) for event in events))
        row = collect_case(root, case, SimpleNamespace(metric_name="MAE"), 1, error="timeout")
    assert row["tool_failures"] == {"timeout": 2}
    assert reliability_totals([row]) == {"training_failures": 1}

def test_po_guards_are_fixed_even_for_legacy_policies():
    from traj_rsi.proposer import EVOLVABLE_FIELDS, MODULE_FIELDS
    suite, report, parent, criteria = setup()
    for key in ("skip_repeated_po", "avoid_noop_po", "include_parent_config"):
        assert getattr(parent, key) is True
        legacy = OptimizerPolicy.model_validate({**parent.model_dump(), key: False})
        assert getattr(legacy, key) is True
        assert key not in EVOLVABLE_FIELDS
        assert all(key not in fields for fields in MODULE_FIELDS.values())
        for value in (True, False):
            def invalid(messages, attempt):
                assert key not in messages[0]["content"]
                return reply({key: value, "tool_description_hint": "Compare prior trials."})
            assert propose_with_llm(report, suite, parent, criteria, llm_callable=invalid) is None


def test_default_allows_three_edits():
    suite, report, parent, criteria = setup()
    def propose(messages, attempt):
        assert json.loads(messages[1]["content"])["max_changed_fields"] is None
        return reply({"max_effective_changes": 3, "po_parent_mode": "fixed_baseline", "system_guidance": "Prefer small edits."})
    patch = propose_with_llm(report, suite, parent, criteria, llm_callable=propose)
    assert len(patch.feedback["policy_diff"]) == 3


def test_same_diagnosis_distinct_interventions():
    suite, report, parent, criteria = setup()
    diagnostic = report.findings[0].diagnostic_id
    first = propose_with_llm(report, suite, parent, criteria,
                             llm_callable=lambda *_: reply({"max_effective_changes": 2}, diagnostic))

    def propose(messages, attempt):
        payload = json.loads(messages[1]["content"])
        assert payload["other_candidates_in_this_round"][0]["diagnostic_id"] == diagnostic
        assert "may support multiple solutions" in payload["diversity_requirement"]
        return reply({"po_parent_mode": "fixed_baseline"} if attempt else {"max_effective_changes": 2}, diagnostic)

    other = propose_with_llm(report, suite, parent, criteria, round_candidates=[first], llm_callable=propose)
    assert other.diagnostic == first.diagnostic and other.patch_id != first.patch_id


def test_targeted_contract():
    suite, report, parent, criteria = setup()
    for action in ("KEEP_POLICY", "COLLECT_EVIDENCE"):
        assert propose_with_llm(report, suite, parent, criteria, targeted=True,
            llm_callable=lambda *_: json.dumps(dict(decision=action, rationale="weak evidence"))) == action
    raw = dict(decision="PROPOSE", target_behavior="avoid compound regression",
               changes={"max_effective_changes": 1}, rationale="regression", expected_effect="less loss")
    assert propose_with_llm(report, suite, parent, criteria, targeted=True,
        llm_callable=lambda *_: json.dumps(raw), max_retries=0) is None
    raw["diagnostic_id"] = report.findings[0].diagnostic_id
    assert propose_with_llm(report, suite, parent, criteria, targeted=True,
        llm_callable=lambda *_: json.dumps(raw), max_retries=0) is None
    raw["target_behavior"] = dict(problem="compound loss", supporting_evidence="regressed trial",
                counterexamples="no matching success observed", preserve_behavior="retain single edits",
                causal_hypothesis="changes interact", trigger_condition="compound proposal",
                expected_behavior_change="reduce simultaneous changes", potential_risk="miss interactions")
    assert propose_with_llm(report, suite, parent, criteria, targeted=True,
        llm_callable=lambda *_: json.dumps(raw)).diagnostic == report.findings[0]


def test_supplement_then_abstain(legacy_catalog, monkeypatch, tmp_path):
    task = TaskSpec(task="Next_Location_Prediction", dataset="foursquare", city="NewYork",
                    model="DeepMove", mode="joint", metric_name="Recall@5", higher_is_better=True)
    purposes = []
    def evaluate(args, policy):
        args.backend = "mock"
        purposes.append(json.loads(args.suite.read_text())["purpose"])
        return evaluate_suite(args, policy)
    actions = iter(["COLLECT_EVIDENCE", "KEEP_POLICY"])
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", lambda *a, **kw:
                        ToolCall("submit_selection", {"status": "runnable", "selection": task.model_dump()}))
    monkeypatch.setattr(workflow, "evaluate_suite", evaluate)
    monkeypatch.setattr("traj_rsi.evolution.evaluate_suite", evaluate)
    monkeypatch.setattr("traj_rsi.trajectory_memory.call_proposer_llm", lambda *a, **kw: "{}")
    monkeypatch.setattr("traj_rsi.proposer.call_proposer_llm", lambda *a, **kw:
                        json.dumps(dict(decision=next(actions), rationale="weak evidence")))
    assert cli.main(["evolve", "--query", "joint NYC", "--llm-model", "offline", "--pilot",
                     "--data-root", str(tmp_path), "--output-dir", str(tmp_path), "--rounds", "2",
                     "--memory-root", str(tmp_path / "memory")]) == 0
    assert next((tmp_path / "memory").rglob("gated.evidence.json")).is_file()
    manifest = json.loads(next(tmp_path.rglob("workflow.json")).read_text(encoding="utf8"))
    assert purposes == ["diagnosis", "diagnosis"]
    assert manifest["completed"] and manifest["stop_reason"] == "keep_policy"
    assert manifest["initial_policy"] == manifest["active_policy"]
