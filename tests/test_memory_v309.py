"""Frozen diagnostics and offline 30.8 catalog replay."""
from types import SimpleNamespace
import pytest

from eval_harness.suite import Suite, digest_json, digest_file
from harness.experience import ExperienceMemory, Stage
from harness.policy_registry import read_json
from harness.state import write_json
from traj_rsi import frozen_rounds as fr
from traj_rsi.distill import distill
from test_memory_v30 import observations


@pytest.mark.parametrize("last, conflict", [(-.004, False), (-.01, False), (-.04, True)])
def test_noise_votes_keep_raw_gains(last, conflict):
    from traj_rsi.writeback import gate
    from traj_rsi.memory_proposer import diagnose
    rows = observations()
    rows[-1].update(gain=last, outcome="regressed")
    entry, = distill(rows, keep_ties=True, noise=.01)
    live, _ = gate([entry], llm_model="test", noise=.01)
    assert bool(live) != conflict
    assert bool(entry.counterexamples) == conflict
    assert sorted(e.validation_gain for e in entry.supporting_evidence + entry.counterexamples) == [last, .05, .05]
    assert entry.support_statistics()["mean_support_gain"] == pytest.approx(.05 if conflict else (.1+last)/3)
    cards = diagnose([entry], rows, {}, lambda config: True, noise=.01, prioritize=True)
    assert any(c["conflict"] for c in cards) == conflict
    if live:
        assert entry.prompt_item()["direction"] == "positive"
        assert entry.evidence_grade == "B"


def test_noise_does_not_create_support():
    from traj_rsi.writeback import gate
    rows = observations()
    rows[1].update(gain=.004)
    rows[2].update(gain=-.004, outcome="regressed")
    rule, = distill(rows, keep_ties=True, noise=.01)
    assert not gate([rule], llm_model="test", noise=.01)[0]
    assert distill(rows, keep_ties=True, noise=None)[0].counterexamples


def test_calibration_uses_prefix_best_and_early_stop():
    from traj_rsi.mhsa_calibration import checkpoints
    info = dict(history=[{"Acc@5": i/100} for i in range(24)],
                validation_steps=list(range(1, 25)), elapsed_seconds_by_check=list(range(1, 25)),
                early_stopped=True)
    first, middle, last = checkpoints(info)
    assert first["best_epoch"] == 20 and not first["early_stopped"]
    assert middle["optimizer_steps"] == last["epochs_run"] == 24 and last["early_stopped"]


def test_ranking_and_cross_state_prompt():
    rows = observations()
    entry, = distill(rows)
    entry.evidence_grade = "B"
    weak = entry.model_copy(deep=True)
    weak.experience_id += "-interaction"
    weak.usage.update(interaction_id="i", direction_reliability=.01)
    weak.action["changes"][0]["after"] = 96
    store = ExperienceMemory()
    store.distilled = [weak, entry]
    memory = SimpleNamespace(**entry.scope.model_dump(), metric_name="score",
        stage=Stage.OPTIMIZE_PO, problem_type="continue", parent_augmentation=None,
        turn=1, consecutive_non_improvements=0, last_error_type=None,
        repeated_action=False, attempts=[], last_action=None)
    hits = store.retrieve(memory, triggers=[], parent_config=rows[0]["parent_config"])
    assert hits[0].experience_id == entry.experience_id
    current = {"width": 32, "lr": .002}
    item = store.retrieve(memory, triggers=[], parent_config=current)[0].prompt_item()
    assert item["action_specificity"] == "concrete"
    assert item.get("applicability_type") != "exact"
    match = item["retrieval_match"]
    assert match["state_match"] == "cross_state" and match["evidence_scope"] == "reference_only"
    assert match["parent_diff"] == {"lr": {"observed": .001, "current": .002}}


def test_replay_four_rounds(tmp_path, monkeypatch):
    root = tmp_path / "1231"
    args = SimpleNamespace(reuse_rounds=root, eval_search_turns=1, check_rounds=False,
        output_dir=tmp_path / "output", data_root=tmp_path, llm_base_url="mock", gpu_id=None, parallel=1)
    for i in range(4):
        folder = root / "MHSA" / "rounds" / f"round-{i:02d}"
        suite = Suite(suite_id="MHSA-diagnosis-v2", purpose="diagnosis", mode="po",
            task="z", dataset="x", city="y", model="MHSA", metric_name="score",
            higher_is_better=True, data_sha256="a"*64, llm_model="test", llm_tool_mode="auto",
            llm_extra_body={}, screen_turns=4,
            budget=dict(epochs=20, early_stopping_patience=5, stage_turns=4, threads=4, timeout_seconds=None, total_seconds=None),
            cases=[dict(case_id="search", seed=10+i,
                        partition=dict(user_ids=[1], sha256=digest_json([1])))])
        write_json(folder / "suite.json", suite.model_dump(mode="json"))
        write_json(folder / "budget.json", dict(round=i))
        for name in ("distilled", "evolved"):
            write_json(folder / (name+".json"), dict(schema_version=1, status="gated_online", entries=[]))
    before = {p: digest_file(p) for p in root.rglob("*.json")}
    calls = []

    def fake_run(options, policy):
        frozen = Suite.model_validate(read_json(options.suite))
        assert frozen.purpose == "diagnosis" and frozen.screen_turns == frozen.budget.stage_turns == 1
        assert frozen.training_protocol() == suite.training_protocol()
        calls.append(options.distilled_experiences)
        assert options.experience_retrieval == (calls[-1] is not None)
        return dict(cases=[dict(seed=c.seed, status="done", validation_metrics={"score": .5},
            validation=.5, retrieval_hits=0, po_trials=[{}], physical_train_calls=2)
            for c in frozen.cases]), options.output_dir

    monkeypatch.setattr(fr, "evaluate_suite", fake_run)
    assert fr.replay(args) == 0
    assert len(calls) == 9 and calls.count(None) == 1
    assert {p: digest_file(p) for p in root.rglob("*.json")} == before
    curve, = args.output_dir.rglob("curve.json")
    assert len(read_json(curve)["rounds"]) == 4
    args.resume = curve.parents[1]
    assert fr.replay(args) == 0 and len(calls) == 9
    write_json(folder / "budget.json", dict(round=8))
    with pytest.raises(ValueError, match="Inconsistent"):
        fr.replay(args)
    assert len(calls) == 9


def test_parent_matched_evidence_scope_and_interaction_local_mode():
    from traj_rsi.final import memory_rates

    rows = observations()
    entry, = distill(rows, pool_states=True)
    entry.evidence_grade = "B"
    # Simulate real MHSA working memory with training_steps/capacity_level set while pooled entry omitted them.
    memory = SimpleNamespace(**entry.scope.model_dump(), metric_name="score",
        stage=Stage.OPTIMIZE_PO, problem_type="continue", parent_augmentation=None,
        turn=1, consecutive_non_improvements=0, last_error_type=None,
        repeated_action=False, attempts=[], last_action=None,
        epochs=20, protocol_sha256=entry.conditions.get("protocol_sha256"),
        training_steps=180, capacity_level="small", training_progress="improving")
    store = ExperienceMemory()
    store.distilled = [entry]
    matched = store.retrieve(memory, triggers=[], parent_config=rows[0]["parent_config"])[0].prompt_item()["retrieval_match"]
    assert matched["parent_diff"] == {}
    assert matched["state_match"] == "parent_matched"
    assert matched["evidence_scope"] == "matched"

    # Verified Grade A cross-config parent also gets evidence_scope="matched".
    other = {"width": 32, "lr": .005}
    entry.evidence_grade = "A"
    entry.usage.update(validated_parents=[rows[0]["parent_config"], other],
                       scope_hint=dict(hypothesis="wider helps", excluded=[]))
    verified = store.retrieve(memory, triggers=[], parent_config=other)[0].prompt_item()["retrieval_match"]
    assert verified["state_match"] == "verified_parent"
    assert verified["evidence_scope"] == "matched"

    # Local-only recovered interaction rule uses mode="interaction_local", tracked separately by memory_rates.
    local_inter = entry.model_copy(deep=True)
    local_inter.evidence_grade = "B"
    local_inter.usage = dict(validated_parents=[rows[0]["parent_config"]],
                             interaction_id="i1", interaction_local_only=True)
    store.distilled = [local_inter]
    rm = store.retrieve(memory, triggers=[], parent_config=rows[0]["parent_config"])[0].prompt_item()["retrieval_match"]
    assert rm["mode"] == "interaction_local" and rm["evidence_scope"] == "matched"
    rates = memory_rates([dict(experience_steps=[dict(
        injected=["l1"], memory_modes=["interaction_local"],
        links=[dict(memory_mode="interaction_local", agent_cited=True, action_matches=True, validation_gain=.03)],
    )])])
    assert rates["interaction_local"]["hits"] == 1 and rates["interaction_local"]["win_rate"] == 1.0


def test_frozen_rounds_shares_baseline_pool_across_arms(tmp_path, monkeypatch):
    from harness.splits import digest

    root = tmp_path / "src"
    folder = root / "round-00"
    suite = Suite(suite_id="MHSA-diagnosis-v2", purpose="diagnosis", mode="po",
        task="z", dataset="x", city="y", model="MHSA", metric_name="score",
        higher_is_better=True, data_sha256="a"*64, llm_model="test", llm_tool_mode="auto",
        llm_extra_body={}, screen_turns=4,
        budget=dict(epochs=20, early_stopping_patience=5, stage_turns=4, threads=4, timeout_seconds=None, total_seconds=None),
        cases=[dict(case_id="search", seed=10, partition=dict(user_ids=[1], sha256=digest_json([1])))])
    write_json(folder / "suite.json", suite.model_dump(mode="json"))
    for name in ("distilled", "evolved"):
        write_json(folder / (name + ".json"), dict(schema_version=1, status="gated_online", entries=[]))
    args = SimpleNamespace(eval_search_turns=1, data_root=tmp_path, llm_base_url="mock", gpu_id=None, parallel=1)
    output = tmp_path / "out"
    seen_pools = []

    def fake_eval(opts, policy):
        assert opts.baseline_pool.share_po is False
        assert opts.baseline_root == output / "frozen_eval"
        seen_pools.append(opts.baseline_pool)
        # Simulate arm A saving baseline checkpoint artifacts for seed 20000.
        if opts.distilled_experiences is None:
            run_dir = opts.output_dir / "eval-a"
            artifact = run_dir / "weights.pt"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"ok")
            write_json(opts.output_dir / "checkpoint.json", dict(evaluation="eval-a"))
            for s in fr.SEEDS:
                write_json(run_dir / f"seed-{s}.json", dict(
                    row=dict(case_id=f"frozen-{s}", seed=s),
                    baseline=dict(signature=["MHSA", "x", "d", {}, None, 4], root=str(run_dir),
                                  validation={"score": .4}, files={"weights": ["weights.pt", digest(artifact)]},
                                  outer={"score": .4})))
        return dict(cases=[dict(seed=s, status="done", validation_metrics={"score": .5},
            validation=.5, retrieval_hits=0, po_trials=[{}], physical_train_calls=1)
            for s in fr.SEEDS]), opts.output_dir

    monkeypatch.setattr(fr, "evaluate_suite", fake_eval)
    fr.evaluate_round(args, suite, folder, output, 0)
    # Same BaselinePool instance shared across A, B, C within round 0.
    assert len(seen_pools) == 3 and seen_pools[0] is seen_pools[1] is seen_pools[2]
    # Fresh call in round 1 restores A's verified baselines into the new pool.
    restored = fr._shared_baseline_pool(output / "frozen_eval", fr.diagnostic_suite(suite, 1))
    assert len(restored.entries) == 3 and restored.share_po is False


def test_material_conflict_filtering_and_interaction_ranking():
    from traj_rsi import interactions
    from traj_rsi.memory_proposer import diagnose

    # Sub-noise pseudo-conflict (-0.004 vs +0.040 under noise=0.01) should be skipped under prioritize=True.
    rows = observations()[:2]
    rows[1].update(gain=-.004, outcome="regressed")
    entries = distill(rows, keep_ties=True)
    for e in entries:
        e.evidence_grade = "C"
    assert not diagnose(entries, rows, {}, lambda c: True, noise=.01, prioritize=True)
    # Genuine conflict (-0.05 vs +0.05 under noise=0.01) still qualifies for review_conflict.
    rows[1].update(gain=-.05, outcome="regressed")
    entries2 = distill(rows, keep_ties=True)
    for e in entries2:
        e.evidence_grade = "C"
    cards = diagnose(entries2, rows, {}, lambda c: True, noise=.01, prioritize=True)
    assert len(cards) == 1 and "review_conflict" in cards[0]["options"]

    # Interaction candidates demote already-tested parameter pairs and low-baseline starts.
    tunable = {"width": {}, "lr": {}, "drop": {}}
    low_base = {"width": 32, "lr": .0003, "drop": .1}
    high_base = {"width": 64, "lr": .002, "drop": .1}
    all_rows = []
    # Pair (width, lr) at low_base (0.37) vs Pair (drop, lr) at high_base (0.56), best=0.59.
    specs = [
        ("r1", 10, low_base, "width", 64, .18, .55),
        ("r2", 11, low_base, "lr", .002, .19, .56),
        ("r3", 12, high_base, "drop", .3, .03, .59),
        ("r4", 13, high_base, "lr", .001, .025, .585),
    ]
    for rid, seed, parent, param, after, gain, val in specs:
        child = {**parent, param: after}
        all_rows.append(dict(observations()[0], run_id=rid, seed=seed, exp_id=rid,
                             parent_config=parent, parent_config_sha256=digest_json(parent),
                             trial_config=child, validation=val, gain=gain, outcome="improved",
                             effective_changes=[dict(parameter=param, before=parent[param], after=after)]))
    exact = distill(all_rows, keep_ties=True)
    # Without tried, high_base (drop, lr) ranks ahead of low_base (width, lr) despite smaller raw contrast.
    ranked = interactions.candidates(exact, {}, lambda c: True, tunable, noise=.005, rows=all_rows)
    assert {ranked[0]["A"], ranked[0]["B"]} == {"drop", "lr"}
    assert ranked[0]["base_score"] == pytest.approx(.56) and ranked[0]["best_score"] == pytest.approx(.59)
    # Once (drop, lr) is marked tested in tried, untested (width, lr) moves ahead.
    ranked2 = interactions.candidates(exact, {"t1": {"pair": ["drop", "lr"]}}, lambda c: True,
                                      tunable, noise=.005, rows=all_rows)
    assert {ranked2[0]["A"], ranked2[0]["B"]} == {"width", "lr"}


def test_noise_tied_observations_consistent_downstream(tmp_path):
    from traj_rsi import interactions
    from traj_rsi.lessons import general_rules
    from traj_rsi.memory_proposer import diagnose
    from traj_rsi.trajectory_memory import TrajectoryMemory
    from traj_rsi.writeback import gate

    # 1. Peer with [+0.05, +0.05, -0.004(tied)] must NOT block extend_scope as adverse,
    #    and a negative warning [-0.05, -0.05, +0.004(tied)] must NOT get extend_scope or rank as positive.
    other = {"width": 32, "lr": .005}
    base_rows = observations()
    peer_rows = [dict(r, run_id=f"p{i}", seed=20 + i, parent_config=other, parent_config_sha256=digest_json(other))
                 for i, r in enumerate(observations())]
    peer_rows[-1].update(gain=-.004, outcome="regressed")
    warn_rows = [dict(r, run_id=f"w{i}", seed=30 + i, gain=-.05, outcome="regressed",
                      effective_changes=[dict(parameter="width", before=32, after=16)])
                 for i, r in enumerate(observations())]
    warn_rows[-1].update(gain=.004, outcome="improved")
    entries = distill(base_rows + peer_rows + warn_rows, keep_ties=True, noise=.01)
    gate(entries, llm_model="test", noise=.01)
    by_key = {(e.conditions["parent_config"]["lr"], e.action["changes"][0]["after"]): e for e in entries}
    base_entry = by_key[(.001, 64)]
    warn_entry = by_key[(.001, 16)]
    cards = {c["id"]: c for c in diagnose(entries, base_rows + peer_rows + warn_rows, {}, lambda c: True, noise=.01)}
    assert "extend_scope" in cards[base_entry.experience_id]["options"]
    assert other in cards[base_entry.experience_id]["targets"].values()
    assert "extend_scope" not in cards[warn_entry.experience_id]["options"]
    assert cards[warn_entry.experience_id]["warning_only"] is True

    # 2. Retrieval relevance must not classify a negative warning with a +0.004 noise tie as positive.
    store = ExperienceMemory()
    store.distilled = [warn_entry, base_entry]
    memory = SimpleNamespace(**base_entry.scope.model_dump(), metric_name="score",
        stage=Stage.OPTIMIZE_PO, problem_type="continue", parent_augmentation=None,
        turn=1, consecutive_non_improvements=0, last_error_type=None,
        repeated_action=False, attempts=[], last_action=None)
    hits = store.retrieve(memory, triggers=[], parent_config=base_rows[0]["parent_config"])
    assert hits[0].experience_id == base_entry.experience_id

    # 3. Interaction active_rules must not be killed or excluded by a post-verification noise tie (-0.004).
    inter_rule = interactions._make_rule(
        "inter-1", base_rows[0]["parent_config"], {"width": 64, "lr": .001},
        base_entry.action["changes"],
        [dict(seed=s, parent=.4, child=.5, gain=.1) for s in (3000, 3001, 3002)],
        base_entry, 1, "verified interaction", dict(interaction_id="i1", interaction_condition={"lr": .001}))
    trials = {"i1": dict(known_obs=[], rules=[inter_rule])}
    tie_obs_row = dict(base_rows[0], run_id="post-tie", seed=99, gain=-.004, outcome="regressed")
    exact_with_tie = distill(base_rows + [tie_obs_row] + peer_rows, keep_ties=True, noise=.01)
    active = interactions.active_rules(trials, exact_with_tie, [])
    assert len(active) == 1 and active[0].experience_id == "inter-1"
    assert digest_json(other) not in active[0].usage["interaction_exclusions"]
    # Real contrary observation (-0.05) still withholds the interaction rule.
    real_neg_row = dict(base_rows[0], run_id="post-neg", seed=100, gain=-.05, outcome="regressed")
    exact_with_neg = distill(base_rows + [real_neg_row], keep_ties=True, noise=.01)
    assert not interactions.active_rules(trials, exact_with_neg, [])

    # 4. Positive rule with a -0.004 noise tie must still trigger positive_suspended on repeated online losses,
    #    and a noise-tied +0.004 fresh observation must not clear suspension.
    import json, sqlite3
    peer_entry = by_key[(.005, 64)]
    tm = TrajectoryMemory.__new__(TrajectoryMemory)
    tm.path, tm.scope = tmp_path / "traj.sqlite3", "study"
    with sqlite3.connect(tm.path) as db:
        db.execute("CREATE TABLE trajectories(scope,run,steps,partition,seed,role,paired_gain)")
        for seed in (40, 41, 42):
            links = [dict(experience_id=peer_entry.experience_id, agent_cited=True, action_matches=True,
                          experience_type="positive", feedback="adopted_regressed")]
            steps = [dict(stage="optimize_po", turn=1, gain=-.05, experience_feedback=links)]
            db.execute("INSERT INTO trajectories VALUES (?,?,?,?,?,?,?)",
                       ("study", f"run-{seed}", json.dumps(steps), "one", seed, "normal", None))
        for seed in (50, 51):
            db.execute("INSERT INTO trajectories VALUES (?,?,?,?,?,?,?)",
                       ("study", f"fresh-{seed}", json.dumps([]), "one", seed, "normal", None))
        db.commit()
    usage = tm.experience_usage(update_reliability=True, catalog=[peer_entry])
    assert usage[peer_entry.experience_id]["positive_suspended"] is True
    # Adding two fresh noise-tied (+0.004) observations must NOT rescue suspension.
    fresh_ties = [peer_entry.supporting_evidence[-1].model_copy(
        update=dict(run_id=f"fresh-{seed}", seed=seed, validation_gain=.004, outcome="tied"))
        for seed in (50, 51)]
    peer_with_ties = peer_entry.model_copy(
        update=dict(supporting_evidence=peer_entry.supporting_evidence + fresh_ties))
    assert tm.experience_usage(update_reliability=True, catalog=[peer_with_ties])[
        peer_entry.experience_id]["positive_suspended"] is True

    with sqlite3.connect(tm.path) as db:
        for seed, gain in zip((40, 41, 42), (-.004, .004, -.01)):
            steps = [dict(stage="optimize_po", turn=1, gain=gain, experience_feedback=links)]
            db.execute("UPDATE trajectories SET steps=?, paired_gain=? WHERE seed=?",
                       (json.dumps(steps), gain, seed))
    counts = tm.experience_usage(update_reliability=True, catalog=[peer_entry], noise=.01)[peer_entry.experience_id]
    assert counts["neutral_seeds"] == counts["paired_ties"] == 3
    assert counts["conflicting_seeds"] == counts["confirmed_seeds"] == 0
    assert not counts.get("positive_suspended")

    # 5. general_rules must not count a noise-tied parent as independent cross-parent support.
    one_tie_peer = [dict(peer_rows[-1], run_id="only-tie", seed=55)]
    partial = distill(base_rows[:2] + one_tie_peer, keep_ties=True, noise=.01)
    assert not list(general_rules(partial))


def test_pydantic_2x_serialization_matches_without_exclude_if(tmp_path):
    import json
    from harness.schemas import OptimizerPolicy, RunConfig

    suite = Suite(suite_id="MHSA-diagnosis-v2", purpose="diagnosis", mode="po",
        task="z", dataset="x", city="y", model="MHSA", metric_name="score",
        higher_is_better=True, data_sha256="a"*64, llm_model="test", llm_tool_mode="auto",
        llm_extra_body={},
        budget=dict(epochs=20, early_stopping_patience=5, stage_turns=4,
                    threads=4, timeout_seconds=None, total_seconds=None),
        cases=[dict(case_id="c0", seed=10, partition=dict(user_ids=[1], sha256=digest_json([1])))])
    dumped = suite.model_dump(mode="json")
    assert "screen_turns" not in dumped
    assert set(dumped["budget"]) == {"epochs", "early_stopping_patience", "stage_turns",
                                     "timeout_seconds", "total_seconds", "threads"}
    assert dumped["budget"]["timeout_seconds"] is None
    assert suite.budget.model_dump(include={"epochs", "early_stopping_patience", "fixed_optimizer_updates",
                                            "sample_users", "sample_sequences", "threads"}) == {
        "epochs": 20, "early_stopping_patience": 5, "threads": 4}
    assert suite.model_dump_json() == json.dumps(dumped, separators=(",", ":")) or json.loads(suite.model_dump_json()) == dumped
    assert "recent_trials_window" not in OptimizerPolicy(policy_version="H0").model_dump(mode="json")
    assert OptimizerPolicy(policy_version="H0", recent_trials_window=3).model_dump(mode="json")["recent_trials_window"] == 3
    rc = RunConfig(python=tmp_path / "py", formatted_input=tmp_path / "a.csv", runs_dir=tmp_path / "runs")
    rc_dumped = rc.model_dump(mode="json")
    for key in ("calibration", "early_stopping_patience", "fixed_optimizer_updates", "sequence_outer_validation"):
        assert key not in rc_dumped
    rc_on = RunConfig(python=tmp_path / "py", formatted_input=tmp_path / "a.csv", runs_dir=tmp_path / "runs",
                      calibration=True, early_stopping_patience=5, fixed_optimizer_updates=10, sequence_outer_validation=True)
    rc_on_dumped = rc_on.model_dump(mode="json")
    assert rc_on_dumped["calibration"] is True and rc_on_dumped["sequence_outer_validation"] is True
    assert rc_on_dumped["early_stopping_patience"] == 5 and rc_on_dumped["fixed_optimizer_updates"] == 10
