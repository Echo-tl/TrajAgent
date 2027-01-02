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

    final_scores = []
    def score(harness, suite, case, source, **kwargs):
        if suite.purpose == "final_test":
            final_scores.append((harness.state.root.parents[3].name, case.seed))
            if match and len(final_scores) == 8:
                raise RuntimeError("Interrupted after selecting the validation winners")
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
            i = context["next_index"]
            assert context["count"] == turns + 1 + int(turns == 1 and i > 0)
            assert i == len(context["completed"]) == turn - 1
            assert tools[0]["parameters"]["properties"]["experiments"]["maxItems"] == 1
            if i:
                assert context["completed"][-1]["scores"] == [2., 2., 2.]
                assert context["completed"][-1]["gains"] == ([0., 0., 0.] if i > 1 else [])
            configs = [dict(learning_rate=.00011 + .0001*(i-1)) if i else {}]
            return ToolCall("plan_experiments", dict(reflection="test unused rates", experiments=[
                dict(purpose="explore" if turns == 1 else "review", parent=0, overrides=edit, hypothesis="test learning rate",
                     expected_gain=.01, budget_assessment="exploratory") for edit in configs]))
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
                     "--no-cognition", "--no-reflection", "--no-active-planning", "--no-training-algorithms",
                     "--llm-base-url","http://localhost:9999/v1","--data-root",str(tmp_path),
                     "--rounds","2","--search-turns",str(turns),"--output-dir",str(tmp_path / "out")]
    if match:
        arguments.extend(["--match-training-budget","--memory-token-budget","5000","--review-pause-rounds","3"])
    if turns == 1:
        from traj_rsi.memory_probe import Probe
        run_probe = Probe.__call__
        def interrupt_after_checkpoint(self, config, seed):
            run_probe(self, config, seed)
            raise RuntimeError("Interrupted after one outer training")
        with monkeypatch.context() as patch:
            patch.setattr(Probe, "__call__", interrupt_after_checkpoint)
            assert cli.main(arguments) != 0
        study, = (tmp_path / "out/memory-v30.10").iterdir()
        assert len(list((study / "round-01/probes").glob("*/*.json"))) == 1
        arguments.extend(["--resume", str(study)])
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
    if match:
        assert cli.main(arguments) != 0
        assert (study / "final/A/completed.json").exists()
        assert (study / "final/B/completed.json").exists()
        assert not (study / "final/BG/completed.json").exists()
        trained = len(physical_calls)
        assert cli.main(arguments) == 0
        assert len(physical_calls) - trained == 15  # only C still needs training
        assert len(final_scores) == 13 and final_scores.count(("BG", 101)) == 2
        assert len(set(final_scores)) == 12
        assert cli.main(arguments) != 0  # completed sealed evaluations remain closed
    else:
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
    assert protocol["review_pause_rounds"] == (3 if match else 2)
    assert protocol["memory_token_budget"] == (5000 if match else 8192)
    for target in ("round-01/B", "frozen_eval/round-01/B", "final/C"):
        budgets = {json.loads(line)["token_budget"]
                   for trace in (workflow.parent / target).rglob("trace.jsonl")
                   for line in trace.read_text(encoding="utf8").splitlines()
                   if '"estimated_tokens"' in line and '"experience_retrieval"' in line}
        assert budgets == {protocol["memory_token_budget"]}
    root = workflow.parent
    load = lambda path: json.loads((root / path).read_bytes())
    assert load("round-01/planning_hints.json")["review_pause_rounds"] == protocol["review_pause_rounds"]
    assert load("round-00/distilled_gated.json") == load("round-00/evolved.json")
    assert len(load("round-00/branches.json")) == 3
    assert manifest["budgets"][0]["shared_train_calls"] == 3+9*turns
    for idx in (1, 2):
        record = manifest["budgets"][idx]
        assert record["B_train_calls"] == (6 if match else 3) * (1 + turns)
        assert (root / f"round-{idx:02d}/B/ordinary_extra").exists() is match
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
        experiments = load(folder+"/experiments.json")
        children = turns + int(turns == 1)
        assert record["C_reused_scores"] == (3 if turns == 1 else 0)
        assert record["C_explore_calls"] == (6 if turns == 1 else 0)
        assert record["C_review_calls"] == (0 if turns == 1 else 15)
        assert len(experiments["automatic_contrasts"]) == children*(children-1)//2
        assert len(experiments["rows"]) == 3*(children + len(experiments["automatic_contrasts"]))
        if idx == 2:
            pairs = load(folder+"/selection.json")["pairs"]
            assert len(pairs) == (0 if turns == 1 else turns)
            for measured in pairs.values():
                assert {p["seed"] for p in measured} == {3006, 3007, 3008}
        assert set(load(folder+"/B/branches.json")) == ({"search", "ordinary_extra"} if match else {"search"})
        assert len(load(folder+"/proposals.json")["completed"]) == children+1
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


def test_planning_budget_is_an_estimate_for_the_actual_panel():
    from traj_rsi.autonomous import planning_budget
    budget = planning_budget([3, 3, 3, 1], 1, .014, .02)
    assert budget["remaining_train_calls"] == 7
    assert budget["comparison_seeds"] == 3
    assert budget["estimated_abs_gain_B"] == pytest.approx(.02 / np.sqrt(3))
    assert budget["estimated_abs_gain_A"] == pytest.approx(4.30265273 * .02 / np.sqrt(3))
    guarded = planning_budget([3, 3], 1, .02, .003)
    assert guarded["estimated_abs_gain_A"] == pytest.approx(budget["estimated_abs_gain_A"])
    partial = planning_budget([3, 3, 1], 2, .014, None)
    assert partial["estimated_abs_gain_A"] is partial["estimated_abs_gain_B"] is None
    assert planning_budget([3, 3], 0, None, None)["sd_source"] == "unknown"


def test_automatic_contrasts_match_seeds_not_score_order():
    from traj_rsi.autonomous import automatic_contrasts
    completed = [
        dict(index=0, parent=0, config=dict(width=256, lr=.0006), seeds=[1, 2, 3], scores=[.5]*3),
        dict(index=1, parent=0, config=dict(width=32, lr=.0003), seeds=[1, 2, 3], scores=[.4, .5, .3]),
        dict(index=2, parent=0, config=dict(width=32, lr=.001), seeds=[3, 1, 2], scores=[.532, .488, .596]),
        dict(index=3, parent=0, config=dict(width=32, lr=.002), seeds=[1, 2], scores=[.1, .2]),
    ]
    pair, = automatic_contrasts(completed, True)
    assert (pair["parent"], pair["child"], pair["parameter"]) == (1, 2, "lr")
    assert pair["gains"] == pytest.approx([.232, .088, .096])
    reverse, = automatic_contrasts(completed, False)
    assert reverse["mean_gain"] == pytest.approx(-.416 / 3)
    completed[2]["parent"] = 1
    assert automatic_contrasts(completed, True) == []


@pytest.mark.parametrize("gains,expected", [
    ([.04, .05, .06], "A"),
    ([.088, .096, .232], "B"),
    ([-.1, -.044, .064], "C"),
])
def test_contrast_source_does_not_change_grades_or_seed_counts(gains, expected):
    from traj_rsi.writeback import paired_gate
    rows = [dict(r, gain=g, outcome="improved" if g > 0 else "regressed")
            for r, g in zip(observations(), gains)]
    sources = dict(inner=dict(contrast_source="inner"), outer=dict(role="automatic_contrast"),
                   direct=dict(role="autonomous"))
    for names in (["inner"], ["outer"], ["direct"], list(sources)):
        entry, = distill([dict(r, **sources[name]) for name in names for r in rows])
        paired_gate([entry], llm_model="test", noise=.01)
        stats = entry.usage["paired_gate"]
        assert entry.evidence_grade == expected
        assert stats["sources"] == sorted(names)
        assert stats["n"] == 3
        assert stats["mean_gain"] == pytest.approx(np.mean(gains))


def test_outer_inherits_selected_parent():
    from traj_rsi.autonomous import validate
    from harness.profile import parameter_schema

    model = {"parameters": {"width": dict(type="int"), "heads": dict(type="int"), "lr": dict(type="float")}}
    probe = SimpleNamespace(model=model, legal=lambda cfg: True)
    default = dict(width=32, heads=8, lr=.0003)

    def resolve(parent, edit, completed):
        args = dict(reflection="test", experiments=[dict(parent=parent, overrides=edit, hypothesis="test")])
        return validate(args, parameter_schema(model), probe, default, 1, completed=completed)[-1]

    control = resolve(0, dict(width=256, heads=4), [])
    assert control == dict(width=256, heads=4, lr=.0003)
    done = [dict(config=control)]
    trial = resolve(0, dict(heads=8), done)
    assert trial == dict(width=256, heads=8, lr=.0003)
    done.append(dict(config=trial))
    assert resolve(1, dict(lr=.001), done) == dict(width=256, heads=8, lr=.001)
    assert resolve(0, dict(lr=.001), done) == dict(width=256, heads=4, lr=.001)
    with pytest.raises(ValueError, match="duplicate"):
        resolve(1, dict(heads=4), done)


def test_outer_empty_responses_and_invalid_plans_have_bounded_retries(tmp_path):
    from traj_rsi.autonomous import plan
    model = {"parameters": {"width": dict(type="int", ge=1, le=128)}}
    probe = SimpleNamespace(model=model, legal=lambda cfg: True)
    payload = dict(count=1, next_index=0, completed=[], default={"width": 32}, history=[])
    good = ToolCall("plan_experiments", dict(reflection="check", experiments=[
        dict(parent=0, overrides={}, hypothesis="control")]))
    empty = ToolCall("plan_experiments", {}, exchange=dict(
        request=dict(messages=[dict(content="Bearer secret")], extra_body=dict(api_key="hidden")),
        response=dict(content="", reasoning_content="hidden")))
    replies = iter([ToolCall("", None), empty, ToolCall("", None, finish_reason="length"),
                    ToolCall("plan_experiments", {"reflection":"bad"}), good])
    provider = SimpleNamespace(complete=lambda *a, **kw: next(replies),
                               limits=SimpleNamespace(proposer_input_target=8000))
    assert plan(provider, probe, tmp_path, payload)[1] == {"width":32}
    log = (tmp_path / "llm_calls.jsonl").read_text(encoding="utf8")
    assert "secret" not in log and "hidden" not in log
    assert [json.loads(s)["failure"] for s in log.splitlines()] == [
        "empty_reply", "empty_arguments", "truncated", "invalid_proposal", None]
    replies = iter([empty] * 5)
    with pytest.raises(ValueError, match="Invalid outer plan"):
        plan(provider, probe, tmp_path / "bad", payload)
    assert not (tmp_path / "bad/planner/step-00.json").exists()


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
                 source_id="old", hypothesis="double width", expected_gain=.05, budget_assessment="large effect")]))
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


def test_search_cache_boundaries_and_review_budget():
    from traj_rsi import outer_budget
    archive = _mock_archive(observations())
    row = dict(observations()[0], role="normal", round_index=1, seed=1003, validation=.55,
               partition_sha256=digest_json([1]), protocol_sha256=archive.suite.training_protocol(),
               trial_config=dict(width=64, lr=.001))
    excluded = [dict(row, **change) for change in (
        dict(seed=3003), dict(round_index=0), dict(role="initial"), dict(suite_purpose="final_test"),
        dict(scope={}), dict(partition_sha256="other"), dict(protocol_sha256="other"),
        dict(augmentation={"name": "new"}))]
    assert not outer_budget.search_scores(archive, excluded, 1, [1003])
    cache = outer_budget.search_scores(archive, [row], 1, [1003])
    pools = dict(explore=[1003,1004,1005], review=[3003,3004,3005])
    assert "review" not in outer_budget.options(pools, [], 3)
    choices = outer_budget.options(pools, [], 4)
    assert choices["review"]["seeds"] == [3003, 3004]
    item = dict(purpose="explore", parent=0)
    selected, hits = outer_budget.allocation(item, dict(width=64, lr=.002), [], choices, 4, cache)
    assert selected == pools["explore"] and not hits
    with pytest.raises(ValueError, match="parent"):
        outer_budget.allocation(dict(purpose="review", parent=1), row["trial_config"], [], choices, 4, cache)


@pytest.mark.parametrize("budget", [1, 13])
@pytest.mark.parametrize("active", [False, True])
def test_outer_reuse_partial_and_fresh_pair(tmp_path, budget, active):
    from traj_rsi import autonomous
    default = observations()[0]["parent_config"]
    rows = [dict(observations()[0], role="initial", round_index=0, trial_config=dict(default, width=64),
                 config_sha256=digest_json(dict(default, width=64)), validation=.55)]
    archive = _mock_archive(rows)
    search, review = [1003, 1004, 1005], [3003, 3004, 3005]
    for width, seeds in [(64, search), (96, search[1:])]:
        for seed in seeds:
            config = dict(default, width=width)
            rows.append(dict(rows[0], role="normal", round_index=1, seed=seed, run_id=f"{width}-{seed}",
                             trial_config=config, config_sha256=digest_json(config),
                             effective_changes=[dict(parameter="width", before=32, after=width,
                                                     present_before=True, present_after=True)]))
    for row in rows:
        row.update(protocol_sha256=archive.suite.training_protocol(), partition_sha256=digest_json([1]), epochs=80)
    calls = []
    class DummyProbe:
        model = {"parameters": {"width": dict(type="int", ge=1, le=512),
                                "lr": dict(type="float", ge=.0001, le=.01)}}
        space = {"space": model["parameters"]}
        def legal(self, cfg): return True
        def __call__(self, cfg, seed):
            calls.append((cfg["width"], seed))
            return (.6 if seed in review else .5) + (.05 if cfg["width"] != 32 else 0)

    schedule = [("explore", 0, {}), ("explore", 0, dict(width=96)), ("explore", 0, dict(width=128)),
                ("review", 3, {}), ("review", 3, dict(width=64)), ("explore", 0, dict(width=256))]
    if active:
        schedule = [("explore", 0, {}), ("explore", 0, dict(width=128))]
        if budget == 13:
            schedule += [("review", 2, {}), ("review", 2, dict(width=128))]
            schedule += [("explore", 0, dict(width=w)) for w in range(130, 136)]
    def complete(messages, tools, turn, timeout):
        payload = json.loads(messages[-1]["content"])
        purpose, parent, overrides = schedule[turn-1]
        assert parent in payload["seed_options"][purpose]["parents"]
        return ToolCall("plan_experiments", dict(reflection="paired test", experiments=[
            dict(purpose=purpose, parent=parent, overrides=overrides, hypothesis="check width",
                 expected_gain=.05, budget_assessment="test")]))
    provider = SimpleNamespace(complete=complete, limits=SimpleNamespace(proposer_input_target=48000))
    assert autonomous.evolve(archive, [], {}, DummyProbe(), provider, tmp_path, 1, review, budget,
                             search_seeds=search, active=active) == budget
    completed = json.loads((tmp_path / "proposals.json").read_bytes())["completed"]
    exp = json.loads((tmp_path / "experiments.json").read_bytes())
    if active:
        assert len(calls) == len(set(calls)) == budget
        assert len(completed[1]["gains"]) == 1
        assert exp["review_calls"] == (6 if budget == 13 else 0)
        if budget == 13:
            assert len(completed[3]["gains"]) == 3
        return
    assert exp["reused"] == 5 and calls[0] == (96, 1003)
    assert len(calls) == len(set(calls)) == budget
    assert completed[1]["gains"] == pytest.approx([.05]*3)
    assert [r["seed"] for r in exp["rows"] if r["exp_id"] == "1"] == [1003]
    assert all(completed[p["parent"]]["purpose"] == completed[p["child"]]["purpose"]
               for p in exp["automatic_contrasts"])
    if budget == 13:
        assert exp["explore_calls"] == 7 and exp["review_calls"] == 6
        assert calls[4:10] == [(w, s) for w in (32, 64) for s in review]
        assert completed[4]["gains"] == pytest.approx([.05]*3)
        selection = json.loads((tmp_path / "selection.json").read_bytes())
        pairs, = selection["pairs"].values()
        assert [p["seed"] for p in pairs] == review


def test_outer_hints_match_conditions_rounds_and_seeds():
    from traj_rsi.autonomous import context

    rows = []
    def add(width, heads, seed, rnd, gain, partition="one"):
        parent = dict(width=width, heads=heads)
        trial = dict(width=256, heads=heads)
        rows.append(dict(observations()[0], role="initial", run_id=f"run-{len(rows)}",
                         seed=seed, round_index=rnd, partition_sha256=partition,
                         parent_config=parent, parent_config_sha256=digest_json(parent),
                         trial_config=trial, config_sha256=digest_json(trial),
                         effective_changes=[dict(parameter="width", before=width, after=256)],
                         validation=.5 + gain, gain=gain, outcome="improved" if gain > 0 else "regressed"))

    for seed, gain in enumerate([.01, .02, .015]):
        add(128, 4, seed, 0, gain)
    for seed, gain in enumerate([-.04, -.03, -.05], 3):
        add(128, 4, seed, 1, gain)
    add(128, 4, 3, 1, -.04)  # repeated seed
    add(128, 8, 3, 1, .04)
    add(128, 2, 3, 1, .06, "other")  # same seed, different split
    add(64, 4, 6, 0, .04)
    add(64, 4, 7, 0, .03)
    probe = SimpleNamespace(space={"space": {"width": {"choices": [64, 128, 192, 256]},
                                             "heads": {"choices": [2, 4, 8, 16]}}},
                            legal=lambda cfg: cfg["heads"] != 16)
    payload = context(_mock_archive(rows), rows, probe, 1, 5, {}, panel_size=3)
    hints = payload["planning_hints"]
    assert any(h["grade"] == "B" and h["n"] == 2 for h in hints["promising"])
    assert any(h["grade"] == "C" for h in hints["promising"])
    conflict, = hints["recent_conflicts"]
    assert conflict["prior_n"] == conflict["recent_n"] == 3
    assert conflict["prior_mean"] == pytest.approx(.015)
    assert conflict["recent_mean"] == pytest.approx(-.04)
    interaction, = hints["possible_interactions"]
    assert interaction["moderator"] == "heads" and interaction["matched_n"] == 1
    assert abs(interaction["difference"]) == pytest.approx(.08)
    assert interaction["example_seeds"] == [3]
    assert hints["coverage_gaps"]
    for gap in hints["coverage_gaps"]:
        tested = {v for v, _ in gap["tested_seed_counts"]}
        assert tested.isdisjoint(gap["untried_examples"])
        assert 16 not in gap["untried_examples"]


def test_review_advice_distinguishes_discovery_fresh_probes_and_noise():
    from traj_rsi.planning_hints import review_advice
    from traj_rsi.writeback import paired_gate

    def panel(rnd, gains, role="autonomous", first_seed=None):
        start = rnd * 10 if first_seed is None else first_seed
        return [dict(observations()[0], role=role, seed=start+i, round_index=rnd,
                     run_id=f"{role}-{rnd}-{start+i}", gain=g, outcome="improved" if g>0 else "regressed")
                for i, g in enumerate(gains)]

    def check(rows, pause_rounds=2):
        entry, = distill(rows, keep_ties=True, pool_states=True, noise=.01058)
        paired_gate([entry], llm_model="test", noise=.01058)
        before = entry.model_dump()
        info = review_advice([entry], rows, .01058, 3, pause_rounds)[entry.experience_id]
        assert before == entry.model_dump()
        return info

    found = panel(0, [.11, .10, .12], "initial")
    assert check(found)["status"] == "review"  # A without an independent direct panel
    reused = panel(1, [.11, .10, .12], first_seed=0)
    automatic = panel(2, [.10, .12, .09], "automatic_contrast")
    assert check(found + reused + automatic)["review_rounds"] == 0
    assert check(found + panel(1, [.11]))["review_rounds"] == 0
    verified = found + panel(1, [.096, .084, .224])
    assert check(verified)["status"] == "reuse"
    contrary = panel(2, [-.08, -.08, -.09])
    assert check(found + contrary)["status"] == "review"
    assert check(verified + contrary)["status"] == "pause"

    lr = panel(1, [.004, .052, .020]) + panel(2, [0., .004, .008])
    assert check(lr)["review_rounds"] == 1 and check(lr)["status"] == "review"
    lr += panel(3, [0., -.004, -.016])
    advice = check(lr)
    assert advice["review_rounds"] == 2 and advice["status"] == "pause"
    assert advice["pooled_reviews"]["n"] == 6
    assert advice["pooled_reviews"]["mean_gain"] == pytest.approx(-.008/6)
    assert check(lr, 3)["status"] != "pause"
    assert check(panel(1, [0., 0., 0.]))["status"] == "low_priority"


def test_planner_can_ignore_hints_and_preserve_history_under_budget(tmp_path, monkeypatch):
    from traj_rsi import autonomous

    model = {"parameters": {"width": dict(type="int", ge=1, le=128)}}
    probe = SimpleNamespace(model=model, legal=lambda cfg: True)
    hints = dict(promising=[dict(edit={"width": v}) for v in (64, 80, 96, 112, 128)],
                 recent_conflicts=[], possible_interactions=[], coverage_gaps=[])
    payload = dict(next_index=0, completed=[], default={"width": 32},
                   history=[{"id": "old"}], planning_hints=hints)
    monkeypatch.setattr(autonomous, "estimate", lambda messages, tools:
                        len(json.loads(messages[1]["content"])["planning_hints"]["promising"]))

    def complete(messages, tools, turn, timeout):
        shown = json.loads(messages[1]["content"])
        assert shown["history"] == payload["history"]
        assert len(shown["planning_hints"]["promising"]) == 1
        return ToolCall("plan_experiments", dict(reflection="unlisted control", experiments=[
            dict(parent=0, overrides={"width": 48}, hypothesis="alternative baseline")]))

    provider = SimpleNamespace(complete=complete, limits=SimpleNamespace(proposer_input_target=1))
    _, cfg = autonomous.plan(provider, probe, tmp_path, payload)
    assert cfg == {"width": 48}
    assert len(hints["promising"]) == 5


@pytest.mark.parametrize("gains,grade", [
    ([.1], "C"),
    ([.01, .01], "B"),
    ([.001, .001, .001], "C"),
    ([-.1, -.044, .064], "C"),
    ([-.04, -.05, -.06], "A"),
    ([.064, .112, .26], "B"),
    ([.1, .1, .1], "A"),
])
def test_paired_gate_thresholds(gains, grade):
    from traj_rsi.writeback import paired_gate
    rows = [dict(row, gain=g) for row, g in zip(observations(), gains)]
    entry, = distill(rows, keep_ties=True, noise=.01378)
    live, rejected = paired_gate([entry], llm_model="test", noise=.01378)
    assert entry.evidence_grade == grade
    assert bool(live) == (grade != "C")
    assert bool(rejected) == (grade == "C")
    if live:
        assert entry.prompt_item()["direction"] == ("positive" if sum(gains) > 0 else "negative")


def test_paired_gate_mixed_effect_and_duplicates():
    from traj_rsi.writeback import paired_gate
    gains = [.008, .024, .020, .044, .008, .004, .024, .024, .020, .012, .032, .040,
             -.040, -.012, -.028, -.004, -.004]
    rows = [dict(observations()[0], seed=i, run_id=str(i), gain=g) for i, g in enumerate(gains)]
    rows.append(dict(rows[-1], run_id="duplicate"))
    entry, = distill(rows, keep_ties=True, noise=.01378)
    assert entry.counterexamples
    live, rejected = paired_gate([entry], llm_model="test", noise=.01378)
    assert live and not rejected
    prompt = entry.prompt_item()
    assert prompt["evidence_grade"] == "B" and prompt["direction"] == "positive"
    assert prompt["independent_count"] == 17
    assert prompt["mean_all_gain"] == pytest.approx(.010117647)
    assert "mean_support_gain" not in prompt
    assert entry.usage["paired_gate"]["p_value"] == pytest.approx(.083906088)


def test_reverse_comparison_requires_matching_endpoints_protocol_and_partition():
    from traj_rsi.planning_hints import review_advice
    from traj_rsi.writeback import paired_gate

    def measured(start, end, seed, gain, lr=.001, partition="one", protocol="main"):
        parent, trial = dict(width=start, lr=lr), dict(width=end, lr=lr)
        return dict(observations()[0], seed=seed, run_id=f"{start}-{seed}", parent_config=parent,
                    parent_config_sha256=digest_json(parent), trial_config=trial, config_sha256=digest_json(trial),
                    partition_sha256=partition, protocol_sha256=protocol, validation=.6, gain=gain,
                    inner_feedback={"gain": gain/2}, outcome="improved" if gain > 0 else "regressed",
                    effective_changes=[dict(parameter="width", before=start, after=end)])

    forward = [measured(128, 256, i, g) for i, g in enumerate(
        [.024, .020, .044, .008, .004, -.004, -.012, -.028])]
    assert len(distill(forward, pool_states=True)) == 1
    reverse = [measured(256, 128, i, g) for i, g in enumerate([-.056, -.032, -.040], 8)]
    for row in forward:
        row.update(round_index=0, role="initial")
    for row in reverse:
        row.update(round_index=1, role="autonomous")
    extra = [measured(256, 128, 0, -.024), measured(256, 128, 11, -.5, lr=.002),
             measured(256, 128, 12, -.5, protocol="other")]
    entries = distill(forward + reverse + extra, keep_ties=True, pool_states=True, noise=.01058)
    paired_gate(entries, llm_model="test", noise=.01058)
    both = [e for e in entries if e.usage["paired_gate"]["n"] == 11]
    assert len(both) == 2
    reviews = review_advice(both, forward + reverse + extra, .01058, 3)
    for e in both:
        sign = 1 if e.conditions["parent_config"]["width"] == 128 else -1
        assert e.evidence_grade == "B"
        review = reviews[e.experience_id]
        assert review["status"] == "review" and review["review_rounds"] == 1
        assert review["pooled_reviews"]["mean_gain"] == pytest.approx(sign * .128 / 3)
        assert len(e.supporting_evidence + e.counterexamples) == 11
        assert e.usage["paired_gate"]["mean_gain"] == pytest.approx(sign * .184 / 11)
        assert all(o.inner_gain == o.validation_gain / 2 for o in e.supporting_evidence + e.counterexamples)
    separate = distill(forward + [measured(256, 128, 11, -.5, partition="two")], pool_states=True)
    assert sorted(len(e.supporting_evidence + e.counterexamples) for e in separate) == [1, 8]


def test_grade_a_noise_guard_preserves_p_and_reports_inner_conflict():
    from traj_rsi.writeback import paired_gate
    rows = [dict(observations()[0], seed=i, gain=g, inner_feedback={"gain": -.004})
            for i, g in enumerate([.012, .012, .008, .008, .004])]
    entry, = distill(rows, keep_ties=True, pool_states=True, noise=.01058)
    paired_gate([entry], llm_model="test", noise=.01058)
    assert entry.evidence_grade == "B"
    stats = entry.usage["paired_gate"]
    assert stats["p_value"] == pytest.approx(.00418107, abs=1e-7)
    assert stats["noise_guard_score"] > .05
    assert entry.prompt_item()["usage"]["inner_outer_conflict"]["inner_mean_gain"] == pytest.approx(-.004)
    assert "opposite" in entry.rule


def test_retest_reversal_keeps_all_seeds_and_marks_reused_seeds_once():
    from traj_rsi.autonomous import _gated_exact
    from traj_rsi.writeback import paired_gate
    rows = [dict(observations()[0], round_index=rnd, seed=seed, run_id=f"{rnd}-{seed}", gain=g)
            for rnd, seed, g in [(1, 1, .025), (1, 2, .025), (2, 2, .025), (2, 3, -.007)]]
    entry, = _gated_exact(rows, .01)
    paired_gate([entry], llm_model="test", noise=.01)
    assert entry.usage["retest_reversal"] == dict(latest_round=2, prior_mean=.025, prior_n=2,
                                                   recent_mean=-.007, recent_n=1)
    assert entry.usage["paired_gate"]["mean_gain"] == pytest.approx(.043 / 3)


def test_local_pending_observation_replaces_transferred_recommendation(tmp_path):
    from harness.experience import ExperienceMemory
    from traj_rsi.autonomous import gated_from_rows
    parent = observations()[0]["parent_config"]
    other = dict(parent, lr=.002)
    rows = [dict(row, gain=0., outcome="tied") for row in observations()]
    rows.extend(dict(row, parent_config=other, parent_config_sha256=digest_json(other))
                for row in observations())
    path = tmp_path / "bg.json"
    gated_from_rows(rows, "test", path, 1)
    memory = ExperienceMemory()
    memory.import_distilled(path)
    e = memory.distilled[0]
    wm = SimpleNamespace(**e.scope.model_dump(), metric_name="score", stage=e.stage,
        parent_augmentation=None, problem_type="continue", last_error_type="po_duplicate",
        attempts=[], last_action=None)
    local, = memory.retrieve(wm, parent_config=parent)
    note = local.prompt_item()
    assert note["direction"] == "unknown" and note["evidence_grade"] == "C"
    assert note["observed_mean_gain"] == 0 and note["independent_count"] == 3
    assert not memory.retrieve(wm, parent_config=parent, tested=[dict(parent, width=64)])
    positive, = memory.retrieve(wm, parent_config=other)
    assert positive.evidence_grade == "A" and positive.prompt_item()["direction"] == "positive"
    assert not any(x.evidence_grade == "C" for x in memory.retrieve(wm, parent_config=dict(parent, lr=.003)))


def test_shared_gate_regrades_discoveries_and_replications(tmp_path):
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
        row.update(round_index=0, protocol_sha256=archive.suite.training_protocol(), epochs=archive.suite.budget.epochs)
    base_rows[-1]["effective_changes"][0].update(present_before=True, present_after=True)
    model_spec = {"parameters": {
        "width": dict(type="int", choices=[16, 32, 64, 96, 128]),
        "lr": dict(type="float", ge=.0001, le=.01),
    }}
    # 5 configs on 3 fresh seeds (budget=15), with realistic per-config seed scatter (~0.02):
    # 0: default (control): 0.48, 0.50, 0.52 (sd=0.02)
    # 64 is a repeat, 96 a weak new edit, 128 a tentative edit, .002 a strong new edit.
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
        item = [
            dict(parent=0, overrides={}, hypothesis="control"),
            dict(parent=0, overrides=dict(width=64), hypothesis="repeat provisional 64"),
            dict(parent=0, overrides=dict(width=96), hypothesis="try weak 96"),
            dict(parent=0, overrides=dict(width=128), hypothesis="try strong 128"),
            dict(parent=0, overrides=dict(lr=.002), hypothesis="try lr 0.002"),
        ][turn-1]
        if turn > 1:
            item.update(expected_gain=.01, budget_assessment="below noise, exploratory")
        return ToolCall("plan_experiments", dict(reflection="test pooling and gating", experiments=[dict(item, purpose="review")]))
    provider = SimpleNamespace(complete=complete, limits=SimpleNamespace(proposer_input_target=32000))
    r1 = tmp_path / "r1"
    r1.mkdir()
    used = autonomous.evolve(archive, [], {}, DummyProbe(), provider, r1, 1, [3003, 3004, 3005], 15)
    assert used == 15
    # Context in Round 1 must expose gate_grade and noise even when prior={}.
    assert seen_payload["noise"] == pytest.approx(.02)
    snapshot = json.loads((r1 / "planning_hints.json").read_bytes())
    assert snapshot["promising"] == seen_payload["planning_hints"]["promising"]
    assert snapshot["promising"][0]["grade"] == "C"
    assert seen_payload["budget"]["remaining_train_calls"] == 3
    assert seen_payload["budget"]["estimated_abs_gain_B"] == pytest.approx(.02 / np.sqrt(3))
    assert seen_payload["completed"][1]["expected_gain"] == .01
    comparisons = json.loads((r1 / "experiments.json").read_bytes())["automatic_contrasts"]
    assert {(x["parent"], x["child"]) for x in comparisons} == {(1, 2), (1, 3), (2, 3)}
    assert seen_payload["history"][0]["gate_grade"] == "C"
    assert seen_payload["history"][0]["review"]["review_rounds"] == 0
    sel1 = json.loads((r1 / "selection.json").read_bytes())
    eid = seen_payload["history"][0]["id"]
    assert set(sel1["pairs"]) == {eid}
    assert sel1["state"][eid]["last_panel"]["operation"] == "replication"
    assert sel1["state"][eid]["review"]["review_rounds"] == 1
    exp1_rows = json.loads((r1 / "experiments.json").read_bytes())["rows"]
    assert all(not row.get("verification_only") for row in exp1_rows)
    # A replay with the identical evidence must produce exactly the same grades.
    autonomous.gated_from_rows(base_rows + exp1_rows, "test", r1 / "common.json", 1)
    def grades(path):
        cat = json.loads(path.read_bytes())
        notes = cat["references"]
        assert all(e["evidence_grade"] == "C" and e["usage"]["local_observation"]
                   and e["usage"]["paired_gate"]["n"] >= 3 for e in notes)
        assert {e["experience_id"] for e in notes} <= {e["experience_id"] for e in cat["rejected"]}
        return {e["experience_id"]: e["evidence_grade"] for e in cat["entries"] + cat["rejected"]}
    expected = grades(r1 / "common.json")
    assert grades(r1 / "evolved.json") == expected
    catalog = json.loads((r1 / "evolved.json").read_bytes())
    exact = {e["action"]["changes"][0]["after"]: e for e in catalog["entries"]
             if e["action"].get("changes") and e["conditions"]["parent_config"] == default}
    assert {k: e["evidence_grade"] for k, e in exact.items()} == {64: "B", 128: "B", .002: "A"}
    assert exact[64]["usage"]["paired_gate"]["n"] == 4
    assert exact[128]["usage"]["paired_gate"]["n"] == 3
    assert exact[128]["usage"]["paired_gate"]["mean_gain"] == pytest.approx(.05)
    weak, = [e for e in json.loads((r1 / "pending.json").read_bytes())["entries"]
             if e["conditions"].get("parent_config") == default and e["action"].get("changes")]
    assert weak["action"]["changes"][0]["after"] == 96
    assert weak["usage"]["paired_gate"]["mean_gain"] == pytest.approx(.012)
    assert expected[weak["experience_id"]] == "C"
    assert any(e["experience_id"] == weak["experience_id"] for e in catalog["references"])
    assert catalog["references"] == json.loads((r1 / "common.json").read_bytes())["references"]

    r2 = tmp_path / "r2"
    r2.mkdir()
    # A stale selector veto cannot overrule current measurements.
    sel1["state"][eid].update(grade="C", source_reversed=True)
    assert autonomous.refresh_only(archive, exp1_rows, sel1["state"], r2, 2) == 0
    assert grades(r2 / "evolved.json") == expected

    # Equal gains on fresh seeds are independent evidence.
    for table in scores.values():
        table.update({s + 6: value for s, value in table.items()})
    state2 = json.loads((r2 / "selection.json").read_bytes())["state"]
    r3 = tmp_path / "r3"
    autonomous.evolve(archive, exp1_rows, state2, DummyProbe(), provider, r3, 3, [3009,3010,3011], 15)
    prev = next(e for e in seen_payload["history"] if e["id"] == weak["experience_id"])
    assert prev["gate_grade"] == "C"
    assert prev["review"]["review_rounds"] == 0  # discovery, not a repeat
    assert prev["previous"]["last_panel"]["operation"] == "discovery"
    state3 = json.loads((r3 / "selection.json").read_bytes())["state"]
    assert state3[weak["experience_id"]]["test"]["n"] == 6
    assert state3[eid]["test"]["n"] == 7
    assert state3[weak["experience_id"]]["last_panel"]["operation"] == "replication"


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
            dict(purpose="review", parent=0, overrides=edit, hypothesis="adaptive trial", expected_gain=.03, budget_assessment="test synergy")]))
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
    # The prompt must include all ten seeds, even when only one has the opposite sign.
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
    assert "mean_support_gain" not in item
    assert item["independent_count"] == 10
    assert item["standard_error"] == pytest.approx(.007)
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


def test_shared_gate_keeps_pending_edits_out_of_retrieval(tmp_path):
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
    assert hits[0].evidence_grade == "A"
    assert not any(h.usage.get("weak_reference") for h in hits)
    assert len(json.loads(path.read_bytes())["rejected"]) == 7
