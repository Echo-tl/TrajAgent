"""V30 scope, budget, and end-to-end three-arm workflow."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import cli
from eval_harness import sequence
from eval_harness.suite import digest_json
from harness.llm_provider import ToolCall
from harness.sequence_backend import SequenceBackend
from harness.state import write_json
from traj_rsi.distill import distill
from traj_rsi.memory_proposer import diagnose
from traj_rsi.memory_selector import verify, decide, prescreen
from traj_rsi.writeback import gate


def proposal(card):
    op = "extend_scope" if "extend_scope" in card["options"] else next(iter(card["options"]))
    return dict(id=card["id"], operation=op, target=card["options"][op][0],
                evidence=list(card["evidence"]), reason="positive historical validation",
                expected_effect="improve on fresh seeds")


def propose(entries, rows, previous, legal):
    cards = diagnose(entries, rows, previous, legal)
    return prescreen([proposal(c) for c in cards], cards, entries, legal)[0]


def observations():
    parent = {"width": 32, "lr": .001}
    return [dict(suite_purpose="diagnosis", scope=dict(model="MHSA", dataset="x", city="y", task="z",
        metric="score", higher_is_better=True), stage="optimize_po", seed=seed, partition_sha256="one",
        step_id="optimize_po:1", run_id=str(seed), exp_id="exp-002", parent_exp_id="exp-001",
        llm_model="test", single_outer=True, parent_config=parent, parent_config_sha256=digest_json(parent),
        outcome="improved", gain=.05, effective_changes=[dict(parameter="width", before=32, after=64)])
        for seed in (10, 11, 12)]


def test_cross_parent_upgrade_and_revoke():
    rows = observations()
    entries = distill(rows)
    gate(entries, llm_model="test")
    entry, = entries
    local = propose(entries, rows, {}, lambda p: True)
    assert local[0]["operation"] == "replicate"
    score = lambda config, seed: config["width"] / 100
    results, n = verify(local, (3000, 3001, 3002), score, True, {10, 11, 12})
    live, old, _ = decide(entries, {}, local, results, 0, 1)
    assert n == 6 and live[0].evidence_grade == "B"
    other = {"width": 32, "lr": .005}
    rows[0]["trial_config"] = other
    cross = propose(entries, rows, old, lambda p: True)
    assert cross[0]["parent"] == other
    results, _ = verify(cross, (3003, 3004, 3005), score, True, set())
    live, state, _ = decide(entries, old, cross, results, 0, 2)
    assert live[0].evidence_grade == "A" and other in live[0].usage["validated_parents"]
    from harness.experience import ExperienceMemory
    catalog = ExperienceMemory()
    catalog.distilled = live
    memory = SimpleNamespace(**entry.scope.model_dump(), metric_name=entry.scope.metric,
        stage=entry.stage, parent_augmentation=entry.conditions.get("parent_augmentation"),
        problem_type="continue", last_error_type="po_duplicate", attempts=[], last_action=None)
    def lookup(lr, width=32):
        return catalog.retrieve(memory, parent_config={"width":width, "lr":lr})
    assert lookup(.005)[0].prompt_item()["retrieval_match"]["mode"] == "verified"
    hint = lookup(.007)[0].prompt_item()["retrieval_match"]
    assert hint["mode"] == "advisory" and other in hint["verified_configs"]
    assert hint["hypothesis"] == cross[0]["request"]["reason"]
    assert not lookup(.007, 64)
    for i, gains in enumerate(([.001,.002,.02], [-.01,.01,0], [-.001,-.002,-.02]), 3):
        pairs = {entry.experience_id: [dict(seed=i*100+j, gain=g) for j,g in enumerate(gains)]}
        live, state, audit = decide(entries, state, cross, pairs, 0, i)
        assert audit[0]["verdict"] == "deferred"
        assert state[entry.experience_id]["reason"] == "insufficient_evidence"
        assert live[0].evidence_grade == "A" and other in live[0].usage["validated_parents"]
        assert lookup(.007)[0].prompt_item()["retrieval_match"]["hypothesis"] == hint["hypothesis"]
        live, state, _ = decide(entries, state, [], {}, 0, i+1)
        assert live[0].evidence_grade == "A"
    loss = {entry.experience_id: [dict(seed=800+j, gain=-.01) for j in range(3)]}
    _, reduced, _ = decide(entries, state, cross, loss, 0, 8)
    assert reduced[entry.experience_id]["grade"] == "B"
    assert other not in reduced[entry.experience_id]["parents"]
    entry.usage["conflicting_seeds"] = 1
    live, state, _ = decide(entries, state, [], {}, 0, 3)
    assert not lookup(.007)
    assert live[0].evidence_grade == "B" and other not in live[0].usage["validated_parents"]
    entry.usage["positive_suspended"] = True
    assert not decide(entries, state, [], {}, 0, 4)[0]


def test_probe_budget_reserved_seeds_and_mae():
    plans = [dict(id=str(i), parent={"x": 5}, child={"x": i}) for i in range(3)]
    score = lambda c, s: c["x"]
    seeds = [3000, 3001, 3002]
    pairs, calls = verify(plans[:2], seeds, score, False, {100})
    assert calls == 9 and pairs["0"][0]["gain"] == 5
    plans[1]["parent"] = {"x": 6}
    assert verify(plans[:2], seeds, score, False, set())[1] == 12
    plans[2]["parent"] = {"x": 7}
    assert verify(plans, seeds, score, False, set())[1] == 18
    with pytest.raises(ValueError):
        verify(plans + [dict(plans[0], id="fourth")], seeds, score, False, set())
    with pytest.raises(ValueError):
        verify(plans[:1], seeds, score, False, {3000})
    with pytest.raises(ValueError):
        propose([], [{"suite_purpose":"final_test"}], {}, lambda x: True)


def test_negative_replication_warns_locally_and_conflicting_scope_is_not_promoted():
    rows = observations()
    entries = distill(rows)
    gate(entries, llm_model="test")
    plans = propose(entries, rows, {}, lambda p: True)
    bad, _ = verify(plans, (3000, 3001, 3002), lambda c, s: -c["width"], True, set())
    live, state, audit = decide(entries, {}, plans, bad, 0, 1)
    assert audit[0]["reason"] == "warning_confirmed"
    assert live[0].usage["scope_restricted"]
    assert live[0].prompt_item()["direction"] == "negative"
    assert live[0].prompt_item()["mean_support_gain"] == -32
    entries = distill(rows)
    gate(entries, llm_model="test")
    retained = decide(entries, state, [], {}, 0, 2)[0]
    assert retained[0].prompt_item()["direction"] == "negative"
    entries = distill(rows)
    gate(entries, llm_model="test")
    rows[0]["trial_config"] = {"width":32, "lr": .004}
    plans = propose(entries, rows, {}, lambda p: True)
    bad, _ = verify(plans, (3003, 3004, 3005), lambda c, s: -c["width"], True, set())
    live, _, _ = decide(entries, {}, plans, bad, 0, 1)
    assert live[0].evidence_grade == "B"
    assert live[0].usage["validated_parents"] == [rows[0]["parent_config"]]


def test_new_evidence_on_certified_parent_is_credited():
    from harness.experience import credit_matches
    links = [dict(agent_cited=True, action_matches=True, expected_parent="old",
                  validated_parent_hashes=["old", "new"])]
    credit_matches(links, "new")
    assert links[0]["credited"]
    credit_matches(links, "unrelated")
    assert not links[0]["credited"]


def test_proposer_respects_limit_and_deduplicates_edits():
    rows = observations()
    entries = distill(rows)
    gate(entries, llm_model="test")
    for width in (64, 96, 128):
        e = entries[0].model_copy(deep=True)
        e.experience_id += str(width)
        e.action["changes"][0]["after"] = width
        entries.append(e)
    plans = propose(entries, rows, {}, lambda p: True)
    assert len(plans) == len({p["edit"] for p in plans}) == 3


@pytest.mark.parametrize("turns,match", [(1, False), (4, False), (4, True)])
def test_three_arms(tmp_path, monkeypatch, turns, match):
    root = sequence.source_dir(tmp_path, SimpleNamespace(model="TrajBERT", dataset="porto"))
    root.mkdir(parents=True)
    for split in ("train", "test"):
        np.savez(root / f"TrajBERT_porto_{split}.npz", traj=np.zeros((100, 2, 4)))

    physical_calls = []
    def train(self, exp_id, sessions, overrides):
        physical_calls.append(self.state.root)
        folder = self.state.root / "artifacts/experiments" / exp_id
        config = self.model_configuration(overrides)
        metric = {"MAE": 1. if config["learning_rate"] == .0007 else 2.}
        write_json(folder / "model.json", config)
        write_json(folder / "validation.json", metric)
        write_json(folder / "split_info.json", {})
        (folder / "weights.pt").write_bytes(b"test")
        return metric, {}, {k: self.state.relative(folder / v) for k, v in
             dict(model_config="model.json", validation="validation.json",
                  split_info="split_info.json", weights="weights.pt").items()}

    def score(harness, suite, case, source, **kwargs):
        write_json(harness.state.root / "outer_metrics.json",
                   {r.exp_id: r.validation for r in harness.state.records})

    branch_index = 0
    def complete(self, messages, tools, turn, timeout):
        nonlocal branch_index
        assert self.limits.inner_memory_tokens == (5000 if match else 8192)
        assert self.thinking and self.limits.inner_max_tokens == 32768
        assert self.limits.proposer_max_tokens == 32768
        if tools[0]["name"] == "plan_experiments":
            context = json.loads(messages[-1]["content"])
            assert context["count"] == turns + 1
            i = context["next_index"]
            assert i == len(context["completed"]) == turn - 1
            assert tools[0]["parameters"]["properties"]["experiments"]["maxItems"] == 1
            if i:
                assert context["completed"][-1]["scores"] == [2., 2., 2.]
                assert context["completed"][-1]["gains"] == ([0., 0., 0.] if i > 1 else [])
            configs = [dict(learning_rate=.00011 + .0001*(i-1)) if i else {}]
            return ToolCall("plan_experiments", dict(reflection="test unused rates", experiments=[
                dict(parent=0, overrides=edit, hypothesis="test learning rate") for edit in configs]))
        if turns == 4:
            context = json.loads(messages[-1]["content"])
            if "excluded_edits" in context:
                branch_index += 1
                rate = .00002 * branch_index
            elif turn == 1:
                rate = .0007
            else:
                rate = .0008 + (.000001 * (branch_index * 4 + turn))
            return ToolCall("try_parameters", {"overrides":{"learning_rate":rate}, "reason":"test"})
        return ToolCall("try_parameters", {"overrides":{"learning_rate":.0007}, "reason":"test"})

    monkeypatch.setattr(SequenceBackend, "train", train)
    monkeypatch.setattr(sequence, "score", score)
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)
    arguments = ["evolve","--model","TrajBERT","--dataset","porto","--llm-model","offline",
                     "--llm-base-url","http://localhost:9999/v1","--data-root",str(tmp_path),
                     "--rounds","2","--search-turns",str(turns),"--output-dir",str(tmp_path / "out")]
    if match:
        arguments.extend(["--match-training-budget","--memory-token-budget","5000"])
    if turns == 4:
        import eval_harness.runner as runner
        original = runner.run_case
        seen = []
        def interrupted(args, suite, case, *rest):
            if getattr(args, "initial_branch", None) == "explore_a":
                seen.append(case.seed)
                if len(seen) == 2:
                    raise RuntimeError("simulated interruption")
            return original(args, suite, case, *rest)
        monkeypatch.setattr(runner, "run_case", interrupted)
        assert cli.main(arguments) != 0
        study, = (tmp_path / "out/memory-v30.10").iterdir()
        arguments.extend(["--resume", str(study)])
    assert cli.main(arguments) == 0
    if turns == 4:
        assert seen.count(10) == 1
    workflow, = tmp_path.rglob("workflow.json")
    manifest = json.loads(workflow.read_bytes())
    assert manifest["comparison"] == "memory-v30.10"
    protocol = json.loads((workflow.parent / "protocol.json").read_bytes())
    assert "max_cards" not in protocol
    assert protocol["planner"] == "sequential"
    assert protocol["initial_branches"] == 3 and protocol["round_branches"] == 1
    assert protocol["match_training_budget"] is match
    assert protocol["memory_token_budget"] == (5000 if match else 8192)
    for target in ("round-01/B", "frozen_eval/round-01/B", "final/C"):
        budgets = {json.loads(line)["token_budget"]
                   for trace in (workflow.parent / target).rglob("trace.jsonl")
                   for line in trace.read_text(encoding="utf8").splitlines()
                   if '"estimated_tokens"' in line and '"experience_retrieval"' in line}
        assert budgets == {protocol["memory_token_budget"]}
    root = workflow.parent
    load = lambda path: json.loads((root / path).read_bytes())
    assert load("round-00/distilled.json") == load("round-00/evolved.json")
    assert len(load("round-00/branches.json")) == 3
    assert manifest["budgets"][0]["shared_train_calls"] == 3+9*turns
    for idx in (1, 2):
        record = manifest["budgets"][idx]
        assert record["B_train_calls"] == (6+6*turns if match else 3+3*turns)
        assert record["C_train_calls"] == 6+6*turns
        assert record["C_planned_calls"] == 3*(turns+1)
        paths = [p.relative_to(root / f"round-{idx:02d}") for p in physical_calls
                 if p.is_relative_to(root / f"round-{idx:02d}")]
        assert len(paths) == record["total_train_calls"]
        assert sum(p.parts[0] == "B" for p in paths) == record["B_train_calls"]
        assert sum(p.parts[0] in ("C", "probes") for p in paths) == record["C_train_calls"]
        folder = f"round-{idx:02d}"
        assert load(folder+"/distilled.json")["status"] == "basic_online"
        assert load(folder+"/distilled_gated.json")["status"] == "gated_online"
        assert load(folder+"/evolved.json")["status"] == "gated_online"
        assert len(load(folder+"/experiments.json")["rows"]) == 3*turns
        if idx == 2:
            pairs = load(folder+"/selection.json")["pairs"]
            assert len(pairs) == turns
            for measured in pairs.values():
                assert {p["seed"] for p in measured} == {3006, 3007, 3008}
        assert ("ordinary_extra" in load(folder+"/B/branches.json")) is match
        assert len(load(folder+"/B/branches.json")) == (2 if match else 1)
        assert len(load(folder+"/proposals.json")["completed"]) == turns+1
        assert list(load(folder+"/C/branches.json")) == ["search"]
    import sqlite3
    from contextlib import closing
    def runs(arm, shared):
        with closing(sqlite3.connect(root / (arm+".sqlite3"))) as db:
            return {r for r,i in db.execute("SELECT run,round_index FROM trajectories") if (i==0)==shared}
    assert runs("B", True) == runs("C", True)
    assert runs("B", False).isdisjoint(runs("C", False))
    # A previous checkpoint claiming a shortfall must not exempt a mismatched budget.
    from traj_rsi import memory_workflow
    from eval_harness.suite import Suite
    read_original = memory_workflow.read_json
    def mismatched(path):
        data = read_original(path)
        if path == root / "round-01/budget.json":
            if match:
                data.update(budget_shortfall=1, C_train_calls=data["B_train_calls"] - 1)
            else:
                data["C_planned_calls"] -= 1
        return data
    with monkeypatch.context() as patch:
        patch.setattr(memory_workflow, "read_json", mismatched)
        with pytest.raises(ValueError, match="Unequal training calls" if match else "Unexpected C planning budget"):
            memory_workflow.run_study(SimpleNamespace(pilot=True, match_training_budget=match), Suite.model_validate(load("evolve_suite.json")),
                                      Suite.model_validate(load("final_suite.json")), root, 1, None)
    assert manifest["final_test_run"]
    summary = json.loads((workflow.parent / "final/comparison.json").read_bytes())
    assert set(summary["paired_gains"]) == {"B_vs_A", "BG_vs_A", "C_vs_A", "BG_vs_B", "C_vs_B", "C_vs_BG"}
    assert set(summary["arms"]) == {"A", "B", "BG", "C"} and not summary["reused_arms"]
    for arm in summary["arms"].values():
        curve = arm["search_curve"]
        assert len(curve["by_seed"]) == 3
        assert {f"Best@{k}" for k in range(1, 5)} <= set(curve["stats"])
    frozen = json.loads((workflow.parent / "frozen_eval/curve.json").read_bytes())
    assert frozen["turns"] == 1 and len(frozen["rounds"]) == 3
    assert frozen["seeds"] == [20000, 20001, 20002]
    assert [r["reused_A"] for r in frozen["rounds"]] == [False, True, True]
    assert len(list((workflow.parent / "frozen_eval").rglob("report.json"))) == 7
    assert protocol["suites"][0]["budget"]["stage_turns"] == turns
    assert summary["paired_memory_seeds"] == [100, 101, 102]
    assert len(list((workflow.parent / "final").glob("*/*/report.json"))) == 4


def test_basic_keeps_mixed_ties_and_single_observations(tmp_path):
    from harness.experience import ExperienceMemory
    from traj_rsi.autonomous import basic
    from traj_rsi.writeback import read_gated

    rows = observations()
    rows[1].update(outcome="regressed", gain=-.004)
    rows[2].update(outcome="tied", gain=0.)
    other = observations()[0]
    other["effective_changes"][0]["after"] = 128
    path = tmp_path / "basic.json"
    basic([*rows, other], path, 1)
    with pytest.raises(ValueError):
        read_gated(path)
    memory = ExperienceMemory()
    memory.import_distilled(path)
    mixed, single = sorted(memory.distilled, key=lambda e: -len(e.counterexamples))
    assert mixed.prompt_item()["direction"] == "mixed"
    assert mixed.usage["observed_outcomes"] == dict(improved=1, tied=1, regressed=1)
    assert len(single.supporting_evidence) == 1
    assert single.evidence_grade is None
    rows[0]["suite_purpose"] = "final_test"
    with pytest.raises(ValueError):
        basic(rows, path, 2)


def test_outer_retry_and_checkpoint(tmp_path):
    from traj_rsi.autonomous import plan, validate
    from harness.profile import parameter_schema

    model = {"parameters": {"width": dict(type="int", ge=1, le=128)}}
    probe = SimpleNamespace(model=model, legal=lambda cfg: True)
    history = [dict(id="old", edit=dict(changes=[dict(parameter="width", before=32, after=64)]))]
    payload = dict(count=2, next_index=1, completed=[dict(config={"width":32})], default={"width": 32}, history=history)
    calls = []

    def complete(messages, tools, turn, timeout):
        calls.append(turn)
        return ToolCall("plan_experiments", dict(reflection="check transfer", experiments=[
            dict(parent=0, overrides=dict(width=32 if len(calls)==1 else 64),
                 source_id="old", hypothesis="double width")]))
    provider = SimpleNamespace(complete=complete, limits=SimpleNamespace(proposer_input_target=8000))
    args, configs = plan(provider, probe, tmp_path, payload)
    assert configs == {"width": 64}
    assert plan(provider, probe, tmp_path, payload) == (args, configs)
    assert len(calls) == 2
    with pytest.raises(ValueError, match="evidence changed"):
        plan(provider, probe, tmp_path, dict(payload, count=3))
    for width in (0, 48, 129):
        args["experiments"][0]["overrides"]["width"] = width
        with pytest.raises(ValueError):
            validate(args, parameter_schema(model), probe, payload["default"], 1, history, payload["completed"])


def _mock_archive(rows):
    from eval_harness.suite import Suite
    suite = Suite(suite_id="MHSA-diagnosis-v2", purpose="diagnosis", mode="po",
        task="z", dataset="x", city="y", model="MHSA", metric_name="score",
        higher_is_better=True, data_sha256="a"*64, llm_model="test", llm_tool_mode="auto",
        llm_extra_body={},
        budget=dict(epochs=80, early_stopping_patience=5, stage_turns=4,
                    threads=4, timeout_seconds=None, total_seconds=None),
        cases=[dict(case_id="c0", seed=10, partition=dict(user_ids=[1], sha256=digest_json([1])))])
    return SimpleNamespace(
        suite=suite, task=rows[0]["scope"], single_outer=True,
        experience_rows=lambda: list(rows),
        experience_usage=lambda **kw: {},
    )


def test_autonomous_gating_prevents_bypass_and_pools_variance(tmp_path):
    from traj_rsi import autonomous

    default = {"width": 32, "lr": .001}
    p_sha = digest_json([1])
    # Baseline rows create noise ~= 0.02 (default across 3 seeds: 0.48, 0.50, 0.52)
    # and one provisional 1-seed rule (width=64) that starts at Grade C.
    base_rows = []
    for seed, val in ((10, .48), (11, .50), (12, .52)):
        base_rows.append(dict(
            suite_purpose="diagnosis", role="initial", scope=dict(model="MHSA", dataset="x", city="y",
                task="z", metric="score", higher_is_better=True), stage="optimize_po", seed=seed,
            partition_sha256=p_sha, step_id="optimize_po:1", run_id=f"r0-{seed}", exp_id="exp-002",
            parent_exp_id="exp-001", llm_model="test", single_outer=True, parent_config=default,
            parent_config_sha256=digest_json(default), trial_config=default, config_sha256=digest_json(default),
            validation=val, outcome="tied", gain=0., effective_changes=[]))
    # One-seed Grade C rule: width 32 -> 64 (+0.05)
    base_rows.append(dict(base_rows[0], step_id="optimize_po:2", run_id="r0-single",
                          trial_config={"width": 64, "lr": .001},
                          config_sha256=digest_json({"width": 64, "lr": .001}),
                          validation=.53, outcome="improved", gain=.05,
                          effective_changes=[dict(parameter="width", before=32, after=64)]))
    archive = _mock_archive(base_rows)
    # Use the same identity fields as the production archive and fresh probes.
    for row in base_rows:
        row.update(protocol_sha256=archive.suite.training_protocol(), epochs=archive.suite.budget.epochs)
    base_rows[-1]["effective_changes"][0].update(present_before=True, present_after=True)
    model_spec = {"parameters": {
        "width": dict(type="int", choices=[16, 32, 64, 96, 128]),
        "lr": dict(type="float", ge=.0001, le=.01),
    }}
    # 5 configs on 3 fresh seeds (budget=15), with realistic per-config seed scatter (~0.02):
    # 0: default (control): 0.48, 0.50, 0.52 (sd=0.02)
    # 1: repeat width=64 (existing Grade C): gains +0.00, +0.015, +0.030 (mean +0.015, sd=0.015 -> < threshold -> MUST stay Grade C!)
    # 2: brand-new width=96: gains -0.003, +0.012, +0.027 (mean +0.012, sd=0.015 -> < threshold -> MUST stay Grade C!)
    # 3: brand-new width=128: gains +0.020, +0.050, +0.080 (mean +0.050, sd=0.030; FAILS isolated df=2: 4.303*0.0173=0.0745,
    #    PASSES pooled df=8: var=0.0009 <= 4*peer_mean, threshold ~0.030 < 0.050!)
    # 4: brand-new lr=0.002: gains +0.080, +0.100, +0.120 (mean +0.100, sd=0.020 -> strong discovery -> MUST enter Grade B!)
    scores = {
        (32, .001): {3003: .48, 3004: .50, 3005: .52},
        (64, .001): {3003: .480, 3004: .515, 3005: .550},
        (96, .001): {3003: .477, 3004: .512, 3005: .547},
        (128, .001): {3003: .500, 3004: .550, 3005: .600},
        (32, .002): {3003: .560, 3004: .600, 3005: .640},
    }
    class DummyProbe:
        model = model_spec
        space = {"space": model_spec["parameters"]}
        def legal(self, cfg): return True
        def __call__(self, cfg, seed): return scores[(cfg["width"], cfg["lr"])][seed]

    seen_payload = {}
    def complete(messages, tools, turn, timeout):
        seen_payload.update(json.loads(messages[-1]["content"]))
        return ToolCall("plan_experiments", dict(reflection="test pooling and gating", experiments=[
            dict(parent=0, overrides={}, hypothesis="control"),
            dict(parent=0, overrides=dict(width=64), hypothesis="repeat provisional 64"),
            dict(parent=0, overrides=dict(width=96), hypothesis="try weak 96"),
            dict(parent=0, overrides=dict(width=128), hypothesis="try strong 128"),
            dict(parent=0, overrides=dict(lr=.002), hypothesis="try lr 0.002"),
        ][turn-1:turn]))
    provider = SimpleNamespace(complete=complete, limits=SimpleNamespace(proposer_input_target=32000))
    r1 = tmp_path / "r1"
    r1.mkdir()
    used = autonomous.evolve(archive, [], {}, DummyProbe(), provider, r1, 1, [3003, 3004, 3005], 15)
    assert used == 15
    # Context in Round 1 must expose gate_grade and noise even when prior={}.
    assert seen_payload["noise"] == pytest.approx(.02)
    assert seen_payload["history"][0]["gate_grade"] == "C"
    # Pooled variance across all 4 contrasts gives df=8 (not df=2).
    sel1 = json.loads((r1 / "selection.json").read_bytes())
    assert set(sel1["pairs"]) == {seen_payload["history"][0]["id"]}
    assert any(d.get("test") and d["test"]["test_df"] == 8 for d in sel1["decisions"])

    evolved_cat = json.loads((r1 / "evolved.json").read_bytes())
    evolved = evolved_cat["entries"]
    admitted_edits = {(e["action"]["changes"][0]["parameter"], e["action"]["changes"][0]["after"])
                      for e in evolved if e["action"].get("changes")}
    assert ("width", 64) not in admitted_edits   # repeat failed noise threshold -> not smuggled in!
    assert ("width", 96) not in admitted_edits   # new discovery failed noise threshold -> not smuggled in!
    assert ("width", 128) in admitted_edits      # passed thanks to pooled df=8 variance!
    assert ("lr", .002) in admitted_edits        # strong new discovery admitted!
    # A first panel is one observation set, even when a weak reference is published.
    from harness.experience import DistilledExperience
    refs_by_edit = {(r["action"]["changes"][0]["parameter"], r["action"]["changes"][0]["after"]): r
                    for r in evolved_cat.get("references", []) if r["action"].get("changes")}
    assert ("width", 96) in refs_by_edit
    weak = DistilledExperience.model_validate(refs_by_edit[("width", 96)])
    strong = DistilledExperience.model_validate(next(e for e in evolved
        if e["action"].get("changes") and e["action"]["changes"][0]["after"] == 128))
    assert weak.prompt_item()["observed_mean_gain"] == pytest.approx(.012)
    assert strong.prompt_item()["mean_support_gain"] == pytest.approx(.05)
    for item in (weak, strong):
        prompt = item.prompt_item()
        assert prompt["evidence_kind"] == "discovery"
        assert "local_review" not in item.usage and "discovery" in item.usage
        assert "historical_mean_gain" not in prompt and "review_mean_gain" not in prompt
        assert "probe_mean_gain" not in prompt["usage"]
    # An old snapshot stored the exact same three seeds as a review.
    legacy = weak.model_copy(deep=True)
    legacy.usage["local_review"] = legacy.usage.pop("discovery")
    legacy.rule = "Local replication inconclusive."
    assert legacy.prompt_item() == weak.prompt_item()

    # Round 2 refresh_only (simulating budget shortfall < 2): unconfirmed width=96 must STILL stay blocked!
    state1 = json.loads((r1 / "selection.json").read_bytes())["state"]
    exp1_rows = json.loads((r1 / "experiments.json").read_bytes())["rows"]
    r2 = tmp_path / "r2"
    r2.mkdir()
    assert autonomous.refresh_only(archive, exp1_rows, state1, r2, 2) == 0
    evolved2 = json.loads((r2 / "evolved.json").read_bytes())["entries"]
    admitted2 = {(e["action"]["changes"][0]["parameter"], e["action"]["changes"][0]["after"])
                 for e in evolved2 if e["action"].get("changes")}
    assert ("width", 64) not in admitted2
    assert ("width", 96) not in admitted2
    assert ("width", 128) in admitted2 and ("lr", .002) in admitted2
    cat2 = json.loads((r2 / "evolved.json").read_bytes())
    for raw in cat2["entries"] + cat2["references"]:
        if raw["experience_id"] in (weak.experience_id, strong.experience_id):
            assert DistilledExperience.model_validate(raw).prompt_item()["evidence_kind"] == "discovery"

    # Identical gain values on NEW seeds are genuinely independent repeats.
    for table in scores.values():
        table.update({s + 6: value for s, value in table.items()})
    state2 = json.loads((r2 / "selection.json").read_bytes())["state"]
    r3 = tmp_path / "r3"
    autonomous.evolve(archive, exp1_rows, state2, DummyProbe(), provider, r3, 3, [3009,3010,3011], 15)
    prev = next(e["previous"] for e in seen_payload["history"] if e["id"] == weak.experience_id)
    assert prev["evidence_kind"] == "discovery" and "probe_mean_gain" not in prev
    assert prev["discovery_seeds"] == [3003,3004,3005]
    cat3 = json.loads((r3 / "evolved.json").read_bytes())
    repeated = next(e for e in cat3["references"] if e["experience_id"] == weak.experience_id)
    prompt = DistilledExperience.model_validate(repeated).prompt_item()
    assert prompt["evidence_kind"] == "replication"
    assert prompt["historical_mean_gain"] == pytest.approx(.012)
    assert prompt["review_mean_gain"] == pytest.approx(.012)
    state3 = json.loads((r3 / "selection.json").read_bytes())["state"]
    ctx = autonomous.context(archive, base_rows + [r for r in exp1_rows if not r.get("verification_only")],
                             DummyProbe(), 4, 5, state3)
    prev = next(e["previous"] for e in ctx["history"] if e["id"] == weak.experience_id)
    assert prev["evidence_kind"] == "replication"
    assert prev["review_seeds"] == [3009,3010,3011]


def test_autonomous_factorial_quartet_detection(tmp_path):
    from traj_rsi import autonomous

    default = {"width": 32, "lr": .001}
    p_sha = digest_json([1])
    base_rows = [dict(
        suite_purpose="diagnosis", role="initial", scope=dict(model="MHSA", dataset="x", city="y",
            task="z", metric="score", higher_is_better=True), stage="optimize_po", seed=10,
        partition_sha256=p_sha, step_id="optimize_po:1", run_id="r0-10", exp_id="exp-002",
        parent_exp_id="exp-001", llm_model="test", single_outer=True, parent_config=default,
        parent_config_sha256=digest_json(default), trial_config={"width": 16, "lr": .001},
        config_sha256=digest_json({"width": 16, "lr": .001}), validation=.45, outcome="regressed",
        gain=-.05, effective_changes=[dict(parameter="width", before=32, after=16)])]
    archive = _mock_archive(base_rows)
    model_spec = {"parameters": {
        "width": dict(type="int", choices=[16, 32, 64]),
        "lr": dict(type="float", ge=.0001, le=.01),
    }}
    # Positive synergy: base=0.50, A(width=64)=0.54, B(lr=0.002)=0.53, AB=0.66 -> interaction = +0.09!
    scores = {
        (32, .001): {3003: .50, 3004: .501, 3005: .499},
        (64, .001): {3003: .54, 3004: .542, 3005: .538},
        (32, .002): {3003: .53, 3004: .531, 3005: .529},
        (64, .002): {3003: .66, 3004: .662, 3005: .658},
    }
    class DummyProbe:
        model = model_spec
        space = {"space": model_spec["parameters"]}
        def legal(self, cfg): return True
        def __call__(self, cfg, seed): return scores[(cfg["width"], cfg["lr"])][seed]

    calls = []
    def complete(messages, tools, turn, timeout):
        done = json.loads(messages[-1]["content"])["completed"]
        calls.append(turn)
        assert len(done) == turn - 1
        if turn == 1:
            edit = {}
        elif turn == 2:
            edit = dict(width=64) if done[0]["mean_score"] < .6 else dict(width=16)
        elif turn == 3:
            assert done[1]["mean_gain"] == pytest.approx(.04)
            if calls == [1, 2, 3]:
                raise RuntimeError("planner interrupted")
            edit = dict(lr=.002)
        else:
            # Only combine the two moves after both return positive measured gains.
            assert all(r["mean_gain"] > 0 for r in done[1:])
            edit = dict(width=done[1]["config"]["width"], lr=done[2]["config"]["lr"])
        return ToolCall("plan_experiments", dict(reflection="2x2 factorial", experiments=[
            dict(parent=0, overrides=edit, hypothesis="adaptive trial")]))
    provider = SimpleNamespace(complete=complete, limits=SimpleNamespace(proposer_input_target=32000))
    folder = tmp_path / "fac"
    folder.mkdir()
    with pytest.raises(RuntimeError, match="planner interrupted"):
        autonomous.evolve(archive, [], {}, DummyProbe(), provider, folder, 1, [3003, 3004, 3005], 12)
    autonomous.evolve(archive, [], {}, DummyProbe(), provider, folder, 1, [3003, 3004, 3005], 12)
    assert calls == [1, 2, 3, 3, 4]
    sel = json.loads((folder / "selection.json").read_bytes())
    assert len(sel["interaction_ids"]) == 1
    evolved = json.loads((folder / "evolved.json").read_bytes())["entries"]
    joint_rules = [e for e in evolved if e.get("usage", {}).get("interaction_joint")]
    assert len(joint_rules) == 1
    assert {c["parameter"] for c in joint_rules[0]["action"]["changes"]} == {"width", "lr"}
    # Repeat on fresh seeds. A reversal must replace, not silently retain, the joint rule.
    other = tmp_path / "repeat"
    rows = json.loads((folder / "experiments.json").read_bytes())["rows"]
    for key, table in scores.items():
        table.update({seed+3: value - (.2 if key == (64, .002) else 0)
                      for seed, value in table.items()})
    autonomous.evolve(archive, rows, sel["state"], DummyProbe(), provider, other, 2,
                      [3006, 3007, 3008], 12)
    history = json.loads((other / "planner/step-00.json").read_bytes())["shown"]["interaction_history"]
    assert history[0]["joint_confirmed"] and history[0]["effect"] == pytest.approx(.09)
    updated = json.loads((other / "selection.json").read_bytes())
    trial = updated["state"]["interaction_trials"][history[0]["id"]]
    assert trial["round"] == 2 and trial["effect"] < 0 and trial["previous"][0]["joint_confirmed"]
    assert not any(r["usage"].get("interaction_joint") for r in trial["rules"])


def test_basic_mixed_majority_direction_and_dedup_retrieval(tmp_path):
    from harness.experience import ExperienceMemory, Stage
    from traj_rsi.autonomous import basic

    # 9 regressions (-0.05) and 1 improvement (+0.02) on single_outer=True:
    # primary direction must be regressed (mean_support_gain=-0.05, mean_all_gain<0), NOT +0.02!
    rows = []
    for i in range(9):
        rows.append(dict(observations()[0], run_id=f"neg-{i}", seed=10 + i, gain=-.05, outcome="regressed"))
    rows.append(dict(observations()[0], run_id="pos-0", seed=99, gain=.02, outcome="improved"))
    # Duplicate edit from a different parent with fewer observations, plus a higher-count edit from default.
    other = {"width": 32, "lr": .005}
    rows.append(dict(observations()[0], run_id="other-0", seed=50, parent_config=other,
                     parent_config_sha256=digest_json(other), gain=.03, outcome="improved"))
    path = tmp_path / "basic.json"
    basic(rows, path, 1)
    memory = ExperienceMemory()
    memory.import_distilled(path)
    default_entry = next(e for e in memory.distilled if e.conditions["parent_config"]["lr"] == .001)
    item = default_entry.prompt_item()
    assert item["direction"] == "mixed"
    assert item["mean_support_gain"] == pytest.approx(-.05)
    assert item["mean_all_gain"] == pytest.approx((-0.05 * 9 + 0.02) / 10)
    # Basic retrieval deduplicates the identical edit across parents, keeping the exact-parent match.
    wm = SimpleNamespace(**default_entry.scope.model_dump(), metric_name="score",
        stage=Stage.OPTIMIZE_PO, problem_type="continue", parent_augmentation=None,
        turn=1, consecutive_non_improvements=0, last_error_type=None,
        repeated_action=False, attempts=[], last_action=None)
    hits = memory.retrieve(wm, triggers=[], parent_config=rows[0]["parent_config"])
    assert len(hits) == 1 and hits[0].experience_id == default_entry.experience_id


def test_inconclusive_local_review_is_not_a_positive_recommendation(tmp_path):
    from harness.experience import ExperienceMemory
    from traj_rsi.autonomous import weak_references
    from traj_rsi.writeback import write_gated
    rows = [dict(r, gain=.012) for r in observations()]
    entries = distill(rows)
    gate(entries, llm_model="test", noise=.005)
    plans = propose(entries, rows, {}, lambda p: True)
    eid = entries[0].experience_id
    pairs = {eid: [dict(seed=100+i, gain=g) for i,g in enumerate([-.03, -.01, .01])]}
    live, state, _ = decide(entries, {}, plans, pairs, .005, 1)
    assert not live
    refs = weak_references(entries, live, "test", state)
    path = tmp_path / "catalog.json"
    write_gated(path, live, [], {}, [], references=refs)
    memory = ExperienceMemory()
    memory.import_distilled(path)
    e = entries[0]
    wm = SimpleNamespace(**e.scope.model_dump(), metric_name="score", stage=e.stage,
        parent_augmentation=None, problem_type="continue", last_error_type="po_duplicate",
        attempts=[], last_action=None)
    hit, = memory.retrieve(wm, parent_config=rows[0]["parent_config"])
    item = hit.prompt_item()
    assert item["direction"] == "unknown" and item["mean_support_gain"] is None
    assert item["historical_mean_gain"] == pytest.approx(.012)
    assert item["review_mean_gain"] == pytest.approx(-.010)
    assert item["retrieval_match"]["mode"] == "weak_reference"
    assert not memory.retrieve(wm, parent_config=dict(width=32, lr=.005))


def test_weak_backfill_capped_and_ranked_after_admitted(tmp_path):
    from harness.experience import ExperienceMemory
    from traj_rsi.autonomous import gated_from_rows
    rows = observations()
    for width in range(65, 72):
        rows.append(dict(rows[0], run_id=str(width),
                         effective_changes=[dict(parameter="width", before=32, after=width)]))
    path = tmp_path / "bg.json"
    gated_from_rows(rows, "test", path, 1)
    memory = ExperienceMemory()
    memory.import_distilled(path)
    e = memory.distilled[0]
    wm = SimpleNamespace(**e.scope.model_dump(), metric_name="score", stage=e.stage,
        parent_augmentation=None, problem_type="continue", last_error_type="po_duplicate",
        attempts=[], last_action=None)
    hits = memory.retrieve(wm, parent_config=rows[0]["parent_config"])
    assert hits[0].evidence_grade == "B"
    assert sum(bool(h.usage.get("weak_reference")) for h in hits) == 4
    assert all(h.prompt_item()["confidence"] == "low" for h in hits[-4:])
