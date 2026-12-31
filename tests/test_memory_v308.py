"""Offline V30.8 tests for 2x2 interaction discovery, pooled variance, conditional recall and bugfixes."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from eval_harness.suite import digest_json
from harness.experience import ExperienceMemory, Stage
from harness.llm_provider import ToolCall
from harness.token_budget import TokenBudget
from traj_rsi import interactions
from traj_rsi.distill import distill
from traj_rsi.final import memory_rates
from traj_rsi.memory_proposer import diagnose
from traj_rsi.memory_selector import decide, prescreen, round_tests, verify
from traj_rsi.memory_workflow import update
from traj_rsi.trajectory_memory import TrajectoryMemory
from traj_rsi.writeback import gate, read_gated
from test_memory_v30 import observations, proposal


def history(higher=True):
    rows = observations()[:2]
    rows[0]["role"] = "initial"
    rows[1]["parent_config"] = {"width": 32, "lr": .002}
    rows[1]["parent_config_sha256"] = digest_json(rows[1]["parent_config"])
    rows[1].update(gain=-.03, outcome="regressed")
    for row in rows:
        row["scope"]["higher_is_better"] = higher
    return rows


class Provider:
    limits = TokenBudget()

    def complete(self, messages, tools, **kwargs):
        data = json.loads(messages[-1]["content"])
        requests = [proposal(card) for card in data["cards"][:3]]
        args = dict(proposals=requests)
        if data.get("interactions"):
            card = data["interactions"][0]
            direction = "increase" if card["arms"][0]["lr"] == .002 else "decrease"
            args["interaction"] = dict(id=card["id"], direction=direction, reason="gain changes with lr")
        return ToolCall(tools[0]["name"], args)


@pytest.mark.parametrize("higher", [True, False])
def test_interaction_workflow_and_dedup(tmp_path, higher):
    rows = history(higher)
    # Add a third distinct ordinary candidate so prescreen fills the remaining slot without colliding with contrasts.
    extra = dict(observations()[2], parent_config={"width": 32, "lr": .001},
                 parent_config_sha256=digest_json({"width": 32, "lr": .001}),
                 effective_changes=[dict(parameter="width", before=32, after=96)], gain=.04, outcome="improved")
    extra["scope"]["higher_is_better"] = higher
    rows.append(extra)
    archive = SimpleNamespace(experience_rows=lambda: rows, experience_usage=lambda **kw: {},
                              suite=SimpleNamespace(llm_model="test", higher_is_better=higher),
                              task=rows[0]["scope"])
    calls = set()

    class Probe:
        space = {"space": {"width": {}, "lr": {}}}
        legal = staticmethod(lambda config: True)

        def __call__(self, config, seed):
            key = (config["width"], config["lr"], seed)
            assert key not in calls
            calls.add(key)
            if config["width"] == 96:
                gain = .04
            elif config["width"] == 64:
                gain = .05 if config["lr"] == .001 else -.03
            else:
                gain = 0.
            return (1 if higher else -1) * gain

    def run(index, previous, provider):
        return update(archive, previous, tmp_path / str(index), index, Probe(), {10, 11, 12}, provider, {10, 11, 12})

    state, count, slots = run(1, {}, Provider())
    # Ordinary slot skips pairs already covered by the 2x2 interaction and selects width=96 instead.
    assert slots == 3 and count == len(calls) == 15
    props = json.loads((tmp_path / "1/proposals.json").read_text())
    assert any(item["reason"] == "covered_by_interaction" for item in props["prescreen"])
    trial, = state["interaction_trials"].values()
    assert trial["status"] == "confirmed" and trial["prediction_matched"] is True
    # Base anchor prefers initial default config lr=0.001, producing -0, -1 and symmetric -sym rules.
    assert len(trial["rules"]) == 3
    assert not any(e.usage.get("interaction_id") for e in read_gated(tmp_path / "1/distilled.json"))

    store = ExperienceMemory()
    store.import_distilled(tmp_path / "1/evolved.json")
    memory = SimpleNamespace(**archive.task, stage=Stage.OPTIMIZE_PO, metric_name="score",
                             problem_type="continue", parent_augmentation=None, turn=1,
                             consecutive_non_improvements=0, last_error_type=None, repeated_action=False,
                             attempts=[], last_action=None)
    for rate, expected in [(.001, "positive"), (.002, "negative"), (.003, None)]:
        hits = store.retrieve(memory, triggers=[], parent_config={"width": 32, "lr": rate})
        conditional = [e for e in hits if e.usage.get("interaction_id")]
        assert [e.prompt_item()["direction"] for e in conditional] == ([expected] if expected else [])
        if expected:
            assert conditional[0].prompt_item()["retrieval_match"]["mode"] == "interaction"
    # Symmetric relay rule fires at base+A (width=64, lr=0.001), warning against moving lr to 0.002.
    sym_hits = [e for e in store.retrieve(memory, triggers=[], parent_config={"width": 64, "lr": .001})
                if e.usage.get("interaction_id")]
    assert len(sym_hits) == 1 and sym_hits[0].prompt_item()["direction"] == "negative"
    assert sym_hits[0].action["changes"][0]["parameter"] == "lr"

    calls.clear()
    assert run(1, {}, None)[0] == state  # checkpoint replay without an LLM
    later, _, slots = run(2, state, Provider())
    assert later["interaction_trials"] == state["interaction_trials"]
    assert not json.loads((tmp_path / "2/proposals.json").read_text())["interaction"]


def test_shared_parent_joint_and_additive_rules():
    # Synergistic XOR-style pair: A alone (+0.01), B alone (-0.02), A+B together (+0.08).
    rows = observations()[:2]
    rows[1]["effective_changes"] = [dict(parameter="lr", before=.001, after=.0005)]
    exact = distill(rows)
    card, = interactions.candidates(exact, {}, lambda c: True, {"width", "lr"})
    assert card["kind"] == "shared_parent"
    card["prediction"] = "increase"

    def score_synergy(config, seed):
        w, lr = config["width"], config["lr"]
        if w == 64 and lr == .0005:
            return .08
        if w == 64:
            return .01
        if lr == .0005:
            return -.02
        return 0.

    plans = interactions.paired_plans(card)
    results, calls = verify(plans, [3000, 3001, 3002], score_synergy, True, set())
    assert calls == 12
    report = interactions.evaluate(card, results, exact[0], 1)
    assert report["status"] == "confirmed"
    ids = {r["experience_id"] for r in report["rules"]}
    assert f"{card['id']}-joint" in ids and f"{card['id']}-sym" in ids and f"{card['id']}-1" in ids
    # Joint rule is immediately retrievable from base (width=32, lr=0.001) in a single turn.
    store = ExperienceMemory()
    store.distilled = interactions.active_rules({card["id"]: report}, exact, [])
    memory = SimpleNamespace(**exact[0].scope.model_dump(), stage=Stage.OPTIMIZE_PO, metric_name="score",
                             problem_type="continue", parent_augmentation=None, turn=1,
                             consecutive_non_improvements=0, last_error_type=None, repeated_action=False,
                             attempts=[], last_action=None)
    base_hits = store.retrieve(memory, triggers=[], parent_config={"width": 32, "lr": .001})
    joint = next(e for e in base_hits if e.usage.get("interaction_joint"))
    assert len(joint.action["changes"]) == 2
    assert joint.prompt_item()["retrieval_match"]["mode"] == "interaction"

    # Purely additive stacking (delta == 0): A=+0.03, B=+0.02, A+B=+0.05 still emits joint rule.
    def score_additive(config, seed):
        return (.03 if config["width"] == 64 else 0.) + (.02 if config["lr"] == .0005 else 0.)

    results_add, _ = verify(plans, [3003, 3004, 3005], score_additive, True, set())
    report_add = interactions.evaluate(card, results_add, exact[0], 1)
    assert report_add["status"] == "confirmed_additive"
    assert any(r["experience_id"] == f"{card['id']}-joint" for r in report_add["rules"])


@pytest.mark.parametrize("higher", [True, False])
@pytest.mark.parametrize("strong", ["A", "B"])
def test_joint_requires_both_increments(higher, strong):
    rows = observations()[:2]
    for row in rows:
        row["scope"]["higher_is_better"] = higher
    rows[1]["effective_changes"] = [dict(parameter="lr", before=.001, after=.002)]
    exact = distill(rows)
    card, = interactions.candidates(exact, {}, lambda c: True, {"width", "lr"})
    card["prediction"] = "increase"
    base = card["arms"][0]
    weak = "B" if strong == "A" else "A"

    def score(config, seed):
        gain = .1 if config[card[strong]] != base[card[strong]] else 0.
        if config[card[weak]] != base[card[weak]]:
            gain += [-.003, -.002, .008][seed - 3000]
        return .5 + (gain if higher else -gain)

    results, calls = verify(interactions.paired_plans(card), [3000, 3001, 3002], score, higher, set())
    assert calls == 12
    report = interactions.evaluate(card, results, exact[0], 1)
    assert report["status"] == "local_only"
    assert not report["joint_increments"]["AB-" + strong]["passed"]
    assert report["joint_increments"]["AB-" + weak]["passed"]
    assert len(report["rules"]) == 2
    for rule in report["rules"]:
        assert rule["usage"]["interaction_local_only"]
        assert "interaction_condition" not in rule["usage"]
        change, = rule["action"]["changes"]
        assert change["parameter"] == card[strong]


def test_same_edit_recovers_only_measured_parents():
    rows = history()
    rows[1].update(gain=.03, outcome="improved")
    exact = distill(rows)
    card, = interactions.candidates(exact, {}, lambda c: True, {"width", "lr"})
    card["prediction"] = "decrease"
    plans = interactions.paired_plans(card)
    results, calls = verify(plans, [3000, 3001, 3002],
                            lambda c, s: .05 + .001 * (s - 3001) if c["width"] == 64 else 0.,
                            True, set())
    assert calls == 12
    report = interactions.evaluate(card, results, exact[0], 1)
    assert report["status"] == "local_only" and report["effect"] == 0
    store = ExperienceMemory()
    store.distilled = interactions.active_rules({card["id"]: report}, exact, [])
    memory = SimpleNamespace(**exact[0].scope.model_dump(), stage=Stage.OPTIMIZE_PO, metric_name="score",
                             problem_type="continue", parent_augmentation=None, turn=1,
                             consecutive_non_improvements=0, last_error_type=None, repeated_action=False,
                             attempts=[], last_action=None)
    for rate, expected in [(.001, 1), (.002, 1), (.003, 0)]:
        hits = store.retrieve(memory, triggers=[], parent_config={"width": 32, "lr": rate})
        assert len(hits) == expected


def test_conditional_generalization_beats_unconditioned_reference():
    parent_pos = {"width": 32, "lr": .001, "batch": 64}
    parent_neg = {"width": 32, "lr": .002, "batch": 64}
    rows = observations()[:2]
    rows[0].update(parent_config=parent_pos, parent_config_sha256=digest_json(parent_pos), gain=.05, outcome="improved")
    rows[1].update(parent_config=parent_neg, parent_config_sha256=digest_json(parent_neg), gain=-.03, outcome="regressed")
    # Give positive rule >=2 seeds so ordinary B-grade reference rule exists for lr=0.001.
    rows.append(dict(rows[0], seed=12, run_id="12"))
    exact = distill(rows)
    gate(exact, llm_model="test")
    live, _, _ = decide([e.model_copy(deep=True) for e in exact], {}, [], {}, 0., 1)

    card, = interactions.candidates(exact, {}, lambda c: True, {"width", "lr", "batch"}, default_config=parent_pos)
    assert card["arms"][0] == parent_pos and card["opposite_sign"] and card["moderator_diff_count"] == 1
    card["prediction"] = "decrease"
    plans = interactions.paired_plans(card)
    results, _ = verify(plans, [3000, 3001, 3002],
                        lambda c, s: (.05 if c["lr"] == .001 else -.03) if c["width"] == 64 else 0., True, set())
    report = interactions.evaluate(card, results, exact[0], 1)
    active = interactions.active_rules({card["id"]: report}, exact, live)

    store = ExperienceMemory()
    store.distilled = live + active
    memory = SimpleNamespace(**exact[0].scope.model_dump(), stage=Stage.OPTIMIZE_PO, metric_name="score",
                             problem_type="continue", parent_augmentation=None, turn=1,
                             consecutive_non_improvements=0, last_error_type=None, repeated_action=False,
                             attempts=[], last_action=None)
    # Unrelated batch=128 changed, moderator lr=0.002 matches: conditional warning beats lr=0.001 reference!
    hits = store.retrieve(memory, triggers=[], parent_config={"width": 32, "lr": .002, "batch": 128})
    assert len(hits) == 1
    item = hits[0].prompt_item()
    assert item["direction"] == "negative"
    assert item["retrieval_match"]["mode"] == "conditional"
    assert item["retrieval_match"]["condition"] == {"lr": .002}
    # When moderator lr=0.003 does not match any verified condition, conditional rules do not fire.
    unmatched = [e for e in store.retrieve(memory, triggers=[], parent_config={"width": 32, "lr": .003, "batch": 128})
                 if e.usage.get("interaction_id")]
    assert not unmatched


def test_reversed_prediction_and_known_vs_new_conflicts():
    rows = history()
    # Pre-existing noisy negative observation at lr=0.001 (run 99) before verification.
    noisy = dict(rows[0], seed=15, run_id="99", step_id="optimize_po:2", gain=-.005, outcome="regressed")
    rows.append(noisy)
    exact = distill(rows)
    card, = interactions.candidates(exact, {}, lambda c: True, {"width", "lr"},
                                    default_config={"width": 32, "lr": .001})
    # Deliberately predict the WRONG direction.
    card["prediction"] = "increase"
    plans = interactions.paired_plans(card)
    results, _ = verify(plans, [3000, 3001, 3002],
                        lambda c, s: (.05 if c["lr"] == .001 else -.03) if c["width"] == 64 else 0., True, set())
    existing_obs = [f"{e.run_id}/{e.step_id}" for item in exact
                    for e in item.supporting_evidence + item.counterexamples]
    report = interactions.evaluate(card, results, exact[0], 1, existing_obs=existing_obs)
    # Reversed prediction still keeps empirically significant rules and flags prediction_matched=False.
    assert report["status"] == "confirmed" and report["prediction_matched"] is False
    # Pre-existing noisy observation in known_obs does NOT kill the freshly verified rule.
    active = interactions.active_rules({card["id"]: report}, exact, [])
    assert len(active) == len(report["rules"]) == 3

    # A NEW post-verification conflicting search observation DOES withhold the affected rule.
    new_conflict = dict(rows[0], seed=1001, run_id="round2-run", step_id="optimize_po:1", gain=-.04, outcome="regressed")
    exact_after = distill(rows + [new_conflict])
    active_after = interactions.active_rules({card["id"]: report}, exact_after, [])
    assert len(active_after) == 2
    assert not any(e.experience_id == f"{card['id']}-0" for e in active_after)


def test_pooled_variance_isolation_and_shared_round_tests():
    # Outlier variance in c must NOT inflate pooled variance for clean peers a and b.
    clean_a = [dict(seed=i, gain=g) for i, g in enumerate((.01, .02, .03))]
    clean_b = [dict(seed=i, gain=g) for i, g in enumerate((.02, .03, .04))]
    noisy_c = [dict(seed=i, gain=g) for i, g in enumerate((-.20, .0, .20))]
    tests = round_tests({"a": clean_a, "b": clean_b, "c": noisy_c})
    assert tests["c"]["isolated"] and tests["c"]["test_df"] == 2
    assert not tests["a"]["isolated"] and tests["a"]["test_df"] == 4
    assert tests["a"]["pooled_variance"] == pytest.approx(round_tests({"a": clean_a, "b": clean_b})["a"]["pooled_variance"])
    # Clean peers a and b retain df=4 (t=2.776) instead of being polluted by noisy_c.
    assert tests["a"]["threshold"] < .018


def test_positive_suspended_rescue_survives_next_round(tmp_path):
    rows = observations()
    entries = distill(rows)
    gate(entries, llm_model="test")
    entry, = entries
    entry.usage["positive_suspended"] = True
    entry.usage["conflicting_seeds"] = 3
    cards = diagnose(entries, rows, {}, lambda c: True)
    assert cards[0]["conflict"] and "review_conflict" in cards[0]["options"]
    plans, _ = prescreen([proposal(cards[0])], cards, entries, lambda c: True)
    results, _ = verify(plans, [3000, 3001, 3002], lambda c, s: c["width"] * .001, True, set())
    live1, state1, audit1 = decide(entries, {}, plans, results, 0., 1)
    assert len(live1) == 1 and live1[0].evidence_grade == "B" and audit1[0]["reason"] == "local_confirmed"

    # Next round: SQLite recomputes positive_suspended=True with same conflicting_seeds=3.
    entries2 = distill(rows)
    gate(entries2, llm_model="test")
    entries2[0].usage["positive_suspended"] = True
    entries2[0].usage["conflicting_seeds"] = 3
    assert not diagnose(entries2, rows, state1, lambda c: True, prioritize=True, noise=.001)
    live2, state2, _ = decide(entries2, state1, [], {}, 0., 2)
    assert len(live2) == 1 and live2[0].evidence_grade == "B"
    assert not live2[0].usage.get("positive_suspended")

    # If a NEW conflicting seed arrives (4 > 3), suspension re-engages and drops to C.
    entries3 = distill(rows)
    gate(entries3, llm_model="test")
    entries3[0].usage["positive_suspended"] = True
    entries3[0].usage["conflicting_seeds"] = 4
    live3, _, _ = decide(entries3, state2, [], {}, 0., 3)
    assert not live3

    # Also verify natural recovery works with V30.8 role="normal" in TrajectoryMemory.
    memory = TrajectoryMemory.__new__(TrajectoryMemory)
    memory.path, memory.scope = tmp_path / "memory.db", "study"
    item = SimpleNamespace(experience_id="m", supporting_evidence=[SimpleNamespace(
        validation_gain=.1, run_id="old", seed=9, partition_sha256="p")], counterexamples=[], usage={})
    with sqlite3.connect(memory.path) as db:
        db.execute("CREATE TABLE trajectories(scope,run,steps,partition,seed,role,paired_gain)")
        for seed in (1, 2, 3):
            links = [dict(experience_id="m", agent_cited=True, action_matches=True,
                          experience_type="positive", feedback="adopted_regressed")]
            steps = [dict(stage="optimize_po", turn=1, gain=-.1, experience_feedback=links)]
            db.execute("INSERT INTO trajectories VALUES (?,?,?,?,?,?,?)",
                       ("study", str(seed), json.dumps(steps), "p", seed, "normal", None))
        db.commit()
        assert memory.experience_usage(update_reliability=True, catalog=[item])["m"]["positive_suspended"]
        for seed in (4, 5):
            db.execute("INSERT INTO trajectories VALUES (?,?,?,?,?,?,?)",
                       ("study", str(seed), "[]", "p", seed, "normal", None))
            item.supporting_evidence.append(SimpleNamespace(
                run_id=str(seed), validation_gain=.2, seed=seed, partition_sha256="p"))
        db.commit()
        assert not memory.experience_usage(update_reliability=True, catalog=[item])["m"]["positive_suspended"]


def test_cross_run_legal_controls_and_memory_rates():
    rows = history()
    tunable = {"lr", "width"}
    exact = distill(rows)
    assert not interactions.candidates(exact, {}, lambda c: c["lr"] == .001, tunable)
    assert not interactions.candidates(exact, {}, lambda c: True, {"width"})
    rows[1]["run_id"] = rows[0]["run_id"]
    assert not interactions.candidates(distill(rows), {}, lambda c: True, tunable)
    rows = observations()[:2]
    rows[1]["effective_changes"] = [dict(parameter="lr", before=.001, after=.002)]
    card, = interactions.candidates(distill(rows), {}, lambda c: True, tunable)
    assert card["kind"] == "shared_parent"
    assert card["arms"][3] == {"width": 64, "lr": .002}
    assert not interactions.candidates(distill(rows), {card["id"]}, lambda c: True, tunable)
    invalid = dict(id="invented", reason="test", direction="increase")
    assert interactions.select_interaction(dict(interaction=invalid, interactions=[card]), [card]) is None
    results = {plan["id"]: [dict(seed=i, gain=.1) for i in range(3)]
               for plan in interactions.paired_plans(card)}
    recovered = interactions.evaluate(card, results, distill(rows)[0], 1)
    assert recovered["status"] == "local_only"
    assert len(recovered["rules"]) == 2
    assert all(rule["usage"]["interaction_local_only"] for rule in recovered["rules"])

    # Verify final.memory_rates separately tracks interaction and conditional modes.
    cases = [dict(experience_steps=[dict(
        injected=["i1", "c1"],
        memory_modes=["interaction", "conditional"],
        links=[
            dict(memory_mode="interaction", agent_cited=True, action_matches=True, validation_gain=.04),
            dict(memory_mode="conditional", agent_cited=True, action_matches=True, validation_gain=-.01),
        ],
    )])]
    rates = memory_rates(cases)
    assert rates["interaction"]["hits"] == 1 and rates["interaction"]["win_rate"] == 1.0
    assert rates["conditional"]["hits"] == 1 and rates["conditional"]["win_rate"] == 0.0


def test_noisy_contrasts_rank_after_clear_ones():
    tunable = {"width": {}, "lr": {}, "drop": {}}
    base = dict(width=32, lr=.001, drop=.1)
    rows = []
    # A tiny opposite-sign contrast on width and a clear same-sign contrast on drop.
    for i, (parent, name, after, gain) in enumerate([
            (base, "width", 64, .004), ({**base, "lr": .002}, "width", 64, -.004),
            (base, "drop", .3, .20), ({**base, "lr": .002}, "drop", .3, .05)]):
        row = dict(history()[0], run_id=f"r{i}", seed=10 + i, exp_id=f"e{i}", parent_config=parent,
                   parent_config_sha256=digest_json(parent), gain=gain,
                   outcome="improved" if gain > 0 else "regressed",
                   effective_changes=[dict(parameter=name, before=parent[name], after=after)])
        rows.append(row)
    entries = distill(rows, keep_ties=True)
    legal = lambda config: True
    before = interactions.candidates(entries, {}, legal, tunable)
    after = interactions.candidates(entries, {}, legal, tunable, noise=.01)
    assert before[0]["opposite_sign"] and before[0]["contrast"] < .02
    assert after[0]["contrast"] > .04 and {c["id"] for c in before} == {c["id"] for c in after}
    flags = [c["contrast"] <= (.04 if c["kind"] == "same_edit" else .02 * 2 ** .5) for c in after]
    assert flags == sorted(flags)


def test_single_ordinary_slot_follows_llm_rank():
    entries = distill(observations(), keep_ties=True)
    for entry in entries:
        entry.usage = {}
    cards = diagnose(entries, observations(), {}, lambda c: True)
    requests = [proposal(card) for card in cards]
    for order in (requests, requests[::-1]):
        plans, audit = prescreen(order, cards, entries, lambda c: True, limit=1)
        first = next(a["id"] for a in audit if a["status"] != "rejected")
        assert [p["id"] for p in plans] == [first]
