"""Same-state comparison with fake training and scripted LLM replies."""
import json
from pathlib import Path

import numpy as np
import pytest

import cli
from eval_harness import sequence
from harness.llm_provider import ToolCall, parse_text_call
from harness.profile import load_catalog
from harness.schemas import TaskSpec
from harness.sequence_backend import SequenceBackend
from harness.state import write_json
from traj_rsi import crr, workflow

GOOD = "Prefer the promising direction."
MAE = {0.0005: 0.10, 0.0003: 0.15, 0.0007: 0.30}


def test_text_call_without_arguments_wrapper():
    text = '{"tool": "try_parameters", "overrides": {"lr": 1}, "experience_ids": ["e"]}'
    assert parse_text_call(text) == ("try_parameters", {"overrides": {"lr": 1}, "experience_ids": ["e"]})
    assert parse_text_call('{"tool": "finish_stage", "experience_ids": ["e"]}') == ("finish_stage", {})


def state(gain, seeds=None, r=(0, 0, 0), c=None):
    return dict(gain=gain, seed_gains=seeds or [gain] * 3, r_values=list(r), c_values=list(c or [gain] * 3))


def test_verdict_needs_enough_states_and_a_gain_beyond_noise():
    assert crr.verdict([state(.03), state(.02), state(.025)])["accepted"]
    assert not crr.verdict([state(.03), state(.02)])["accepted"]
    assert not crr.verdict([state(.30), state(-.10), state(-.10)])["accepted"]
    assert not crr.verdict([state(-.03), state(-.02), state(-.02)])["accepted"]
    # One seed carries the gain.
    lucky = [state(.02, [.08, -.01, -.01]) for _ in range(3)]
    result = crr.verdict(lucky)
    assert not result["accepted"] and result["noise"]["seeds"] > .02
    # C answers inconsistently, so the CC noise hides the gain.
    unstable = crr.verdict([state(.02, c=[.3, -.12, -.12]) for _ in range(3)])
    assert not unstable["accepted"] and unstable["noise"]["cc"] > unstable["noise"]["rr"] == 0


def test_spread_covers_both_ends():
    assert crr.spread(range(10), 4) == [0, 3, 6, 9]
    assert crr.spread([1, 2], 4) == [1, 2]


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Run the real workflow. R picks a poor rate, a policy with GOOD guidance picks a better one."""
    task = TaskSpec(model="TrajBERT", dataset="porto", city="Porto", mode="po", metric_name="MAE",
                    higher_is_better=False, task=load_catalog()["models"]["TrajBERT"]["task"])
    source = sequence.source_dir(tmp_path, task)
    source.mkdir(parents=True)
    np.savez(source / "TrajBERT_porto_train.npz", traj=np.zeros((100, 2, 4)))
    trained, proposals = [], []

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
        rate = 0.0005 if GOOD in json.dumps(messages) else 0.0007
        extra = [{}, {"dropout": .2}, {"dropout": .25}, {"batch_size": 128}, {"weight_decay": .001}, {"dropout": .3}]
        return ToolCall("try_parameters", {"overrides": {"learning_rate": rate, **extra[turn - 1]}})

    def diagnose(messages, **kwargs):
        return json.dumps(dict(problem="p", observation="o", hypothesis="h", confidence="low",
                               supporting_cases=[], counterexamples=[], suggested_strategy="s"))

    replies = {}

    def propose(messages, **kwargs):
        payload = json.loads(messages[1]["content"])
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
    monkeypatch.setattr("traj_rsi.trajectory_memory.call_proposer_llm", diagnose)
    monkeypatch.setattr("traj_rsi.proposer.call_proposer_llm", propose)

    def run(next_reply, *extra):
        replies["next"] = next_reply
        code = cli.main(["evolve", "--query", "TrajBERT Porto", "--llm-model", "offline", "--llm-base-url", "http://x",
                         "--data-root", str(tmp_path), "--output-dir", str(tmp_path / "out"),
                         "--memory-root", str(tmp_path / "memory"), *extra])
        study_path, = (tmp_path / "out").rglob("study.json")
        return code, study_path, json.loads(study_path.read_text(encoding="utf-8"))
    run.trained, run.proposals, run.root = trained, proposals, tmp_path
    return run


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
    assert first["candidates"][0]["pilot"]["status"] == "same_decisions" and first["pilot_train_calls"] == 0
    assert second["candidates"][0]["pilot"]["mean_gain"] > 0
    decision, = summary["rounds"]
    assert decision["acceptance_status"] == "accepted", decision["reasons"]
    assert decision["noise"]["mean_gain"] > decision["noise"]["error"]
    # The failed idea reaches the next proposal with its state-level result.
    ledger = study.proposals[-1]["sim_evolution_ledger"]
    assert ledger[0]["state_comparisons"][0]["gain"] == 0
    result = json.loads(Path(decision["decision_path"]).with_name("state_comparison.json").read_text(encoding="utf-8"))
    assert len(result["states"]) >= crr.MIN_DIFFERENT
    assert all(s["seed"] >= 40 and s["seeds"][1:] == [30, 31] for s in result["states"])
    # Each configuration is trained once per seed.
    assert len({json.dumps(t, sort_keys=True) for t in study.trained}) == len(study.trained)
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
    audit = json.loads((path.parent / "round-02-candidates.json").read_text(encoding="utf-8"))
    pilot = audit["candidates"][0]["pilot"]
    assert pilot["status"] == "same_decisions"
    assert all(a["overrides"]["learning_rate"] == .0005 for s in pilot["states"] for a in s["R"])


def test_stops_after_three_rounds_without_progress(study):
    code, _, summary = study(lambda payload, context: "KEEP_POLICY")
    assert code == 0 and summary["max_rounds"] == 6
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
    assert rows[1]["confirmation"]["same"] > 0 and not (study.root / "memory").exists()


def scored(monkeypatch, scores, incumbent="inc"):
    """A Comparer that reads outer scores from a table instead of training."""
    from types import SimpleNamespace as N
    comparer = object.__new__(crr.Comparer)
    comparer.sign = 1
    comparer.score = lambda key, seed: (0.0, scores[key][seed])
    comparer.incumbent = lambda state: {}
    comparer.describe = lambda state, left, right, gain, **extra: dict(gain=gain, **extra)
    comparer.incumbent = lambda state: incumbent
    return comparer, N


def answers(*keys):
    return [dict(key=k) for k in keys]


def test_gain_compares_the_chosen_configurations_directly(monkeypatch):
    # Both trials are below the incumbent. The better one still counts.
    comparer, _ = scored(monkeypatch, {"inc": [.5, .5], "bad": [.3, .3], "fair": [.4, .45]})
    row = comparer.measure({}, answers("bad"), answers("fair"), (0, 1))
    assert row["gain"] == pytest.approx(.125) and row["seed_gains"] == pytest.approx([.1, .15])
    assert row["capped"] == 0


def test_stopping_can_lose_but_not_win(monkeypatch):
    comparer, _ = scored(monkeypatch, {"inc": [.5, .5], "bad": [.3, .3], "good": [.6, .7]})
    quitting = comparer.measure({}, answers("bad", "bad", "bad"), answers("inc", "inc", "inc"), (0, 1))
    assert quitting["gain"] == 0 and quitting["capped"] == 3
    missed = comparer.measure({}, answers("good"), answers("inc"), (0, 1))
    assert missed["gain"] == pytest.approx(-.15) and missed["capped"] == 0
    # R stopped, so C is judged against the incumbent it could have kept.
    tried = comparer.measure({}, answers("inc"), answers("bad"), (0, 1))
    assert tried["gain"] == pytest.approx(-.2)


def test_extra_evidence_uses_new_seeds(study):
    seen = []

    def reply(payload, context):
        seen.append(context["round"])
        return "COLLECT_EVIDENCE"

    code, path, summary = study(reply, "--rounds", "2")
    assert code == 0 and seen == [1, 2]
    suites = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.parent.glob("supplement_*_suite.json"))]
    assert [[c["seed"] for c in s["cases"]] for s in suites] == [[200, 201, 202], [203, 204, 205]]
    assert all({c["partition"]["sha256"] for c in s["cases"]} == {suites[0]["cases"][0]["partition"]["sha256"]}
               for s in suites)
    assert len({seed for seed, _ in study.trained}) == 9


def test_round_budget_blocks_acceptance(study, monkeypatch):
    monkeypatch.setattr(crr, "ROUND_BUDGET", 24)
    code, _, summary = study(lambda p, c: {"system_guidance": GOOD} if c["slot"] == 1 else "KEEP_POLICY",
                             "--rounds", "1")
    decision, = summary["rounds"]
    assert code == 0 and decision["budget_spent"] and decision["acceptance_status"] == "rejected"
    assert decision["train_calls"] <= 24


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
    candidate = parent.model_copy(update={"policy_version": "c", "po_parent_mode": "best_overall"})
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
    assert decision["mean_validation_gain"] == pytest.approx(.2, abs=.005)
    # Nothing is trained twice, and the budget counts every training once.
    assert len({json.dumps(t, sort_keys=True) for t in study.trained}) == len(study.trained)
    assert summary["max_rounds"] * crr.ROUND_BUDGET - summary["remaining_train_calls"] == len(study.trained) - 21


def test_prefetch_stays_within_the_budget():
    from threading import Lock
    from types import SimpleNamespace as N
    comparer = object.__new__(crr.Comparer)
    comparer.options, comparer.scores, comparer.lock = N(parallel=4), {}, Lock()
    comparer.limit, comparer.round_used = 5, 0
    trained = []

    def score(key, seed):
        if key and ((), seed) not in comparer.scores:
            raise AssertionError("baseline missing")
        trained.append((key, seed))
        comparer.scores[key, seed] = (0, 0)
    comparer.score = score
    comparer.prefetch([("a", 1), ("b", 1), ("a", 1), ("a", 2), ("b", 2)])
    assert sorted(trained, key=str) == sorted([((), 1), ("a", 1), ("b", 1), ((), 2), ("a", 2)], key=str)


def test_trials_below_the_best_so_far_can_be_cited():
    from traj_rsi.proposer import extract_failure_snippets
    # Every trial beats the default configuration, so the old rule found nothing to cite.
    rows = [dict(suite_purpose="diagnosis", run_id="a", turn=n, baseline_validation=10.0, validation=v, gain=10 - v,
                 outcome="improved", scope={"higher_is_better": False}) for n, v in enumerate((6.0, 7.0, 5.0, 5.5), 1)]
    assert extract_failure_snippets(rows) == []
    found = extract_failure_snippets(rows, stalled=True)
    assert [(s["turn"], s["gain_over_best_so_far"]) for s in found] == [(2, -1.0), (4, -.5)]


def test_pilot_needs_two_differing_states_before_training(monkeypatch):
    from types import SimpleNamespace as N
    comparer = object.__new__(crr.Comparer)
    comparer.options, comparer.source, comparer.delta = N(parallel=2), None, .01
    comparer.states = lambda *a, **k: [dict(case=N(case_id=f"c{i}", seed=i), turn=1, signals={}) for i in range(4)]
    comparer.incumbent = lambda state: ()
    key = lambda lr: (("lr", lr),)
    comparer.reference_answers = lambda state, parent: [dict(key=key(1), tool="t", invalid=None)] * 3
    comparer.ask = lambda state, policy, count: [
        dict(key=key(2 if state["case"].seed == 3 else 1), tool="t", invalid=None)] * 3
    comparer.score = lambda *a: pytest.fail("nothing may be trained")
    result = comparer.pilot(None, N(changes=None))
    assert result["status"] == "few_differences" and len(result["states"]) == 4
    assert [s["gain"] for s in crr.feedback_states(result["states"])].count(None) == 1


def test_unconfirmed_candidate_is_remembered_and_weights_are_removed(study):
    def reply(payload, context):
        if context["round"] == 1 and context["slot"] < 3:
            return {"system_guidance": GOOD + " Be brief." * (context["slot"] - 1)}
        return "KEEP_POLICY"

    code, path, summary = study(reply, "--rounds", "2")
    assert code == 0 and summary["rounds"][0]["acceptance_status"] == "accepted"
    ledger = study.proposals[-1]["sim_evolution_ledger"]
    assert [e["observed_outcome"]["acceptance_status"] for e in ledger] == ["not_confirmed", "accepted"]
    assert ledger[0]["state_comparisons"]
    assert not list((study.root / "out").rglob("weights.pt"))
