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


def test_negative_replication_suspends_and_conflicting_scope_is_not_promoted():
    rows = observations()
    entries = distill(rows)
    gate(entries, llm_model="test")
    plans = propose(entries, rows, {}, lambda p: True)
    bad, _ = verify(plans, (3000, 3001, 3002), lambda c, s: -c["width"], True, set())
    live, state, audit = decide(entries, {}, plans, bad, 0, 1)
    assert not live and audit[0]["reason"] == "source_reversed"
    gate(entries, llm_model="test")
    assert not decide(entries, state, [], {}, 0, 2)[0]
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


@pytest.mark.parametrize("turns", [1, 4])
def test_three_arms(tmp_path, monkeypatch, turns):
    root = sequence.source_dir(tmp_path, SimpleNamespace(model="TrajBERT", dataset="porto"))
    root.mkdir(parents=True)
    for split in ("train", "test"):
        np.savez(root / f"TrajBERT_porto_{split}.npz", traj=np.zeros((100, 2, 4)))

    def train(self, exp_id, sessions, overrides):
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
        assert self.thinking and self.limits.inner_max_tokens == 32768
        assert self.limits.proposer_max_tokens == 32768
        if tools[0]["name"] == "submit_memory_edits":
            cards = json.loads(messages[-1]["content"])["cards"]
            return ToolCall("submit_memory_edits", {"proposals":[proposal(cards[0])]})
        if turns == 4:
            context = json.loads(messages[-1]["content"])
            if "excluded_edits" in context:
                branch_index += 1
                rate = .0001 * branch_index
            elif turn == 1:
                rate = .0007
            else:
                rate = .0008 + (.00001 * (branch_index * 4 + turn))
            return ToolCall("try_parameters", {"overrides":{"learning_rate":rate}, "reason":"test"})
        return ToolCall("try_parameters", {"overrides":{"learning_rate":.0007}, "reason":"test"})

    monkeypatch.setattr(SequenceBackend, "train", train)
    monkeypatch.setattr(sequence, "score", score)
    monkeypatch.setattr(cli.OpenAICompatibleProvider, "complete", complete)
    arguments = ["evolve","--model","TrajBERT","--dataset","porto","--llm-model","offline",
                     "--llm-base-url","http://localhost:9999/v1","--data-root",str(tmp_path),
                     "--rounds","2","--search-turns",str(turns),"--output-dir",str(tmp_path / "out")]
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
        study, = (tmp_path / "out/memory-v30.9").iterdir()
        arguments.extend(["--resume", str(study)])
    assert cli.main(arguments) == 0
    if turns == 4:
        assert seen.count(10) == 1
    workflow, = tmp_path.rglob("workflow.json")
    manifest = json.loads(workflow.read_bytes())
    assert manifest["comparison"] == "memory-v30.9"
    protocol = json.loads((workflow.parent / "protocol.json").read_bytes())
    assert "max_cards" not in protocol
    assert (protocol["proposer_input_target"], protocol["max_proposals"], protocol["max_probes"]) == (48000, 6, 3)
    assert [r["search_train_calls"] for r in manifest["budgets"]] == [3+9*turns, 3+6*turns, 3+6*turns]
    for idx, expected in enumerate([3, 2, 2]):
        branches = json.loads((workflow.parent / f"round-{idx:02d}/branches.json").read_bytes())
        assert len(branches) == expected
        assert len({json.dumps(b["first_edits"][0]) for b in branches.values()}) == expected
        assert all(b["reused_baselines"] == 3 for name,b in branches.items() if name != "search")
        assert all(b["plan"]["source"] == ("llm" if turns == 4 else "fallback")
                   for name,b in branches.items() if name != "search")
    status = json.loads((workflow.parent / "round-01/proposals.json").read_bytes())["reflection"]["status"]
    assert status == ("no_candidates" if turns == 4 else "proposed")
    assert manifest["final_test_run"] and manifest["budgets"][1]["verification_train_calls"] == (0 if turns == 4 else 6)
    summary = json.loads((workflow.parent / "final/comparison.json").read_bytes())
    assert set(summary["paired_gains"]) == {"B_vs_A","C_vs_A","C_vs_B"}
    assert set(summary["arms"]) == {"A","B","C"} and not summary["reused_arms"]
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
    assert len(list((workflow.parent / "final").glob("*/*/report.json"))) == 3
