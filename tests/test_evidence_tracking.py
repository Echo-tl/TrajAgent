from traj_rsi.cognition import matches_action
from traj_rsi.outer_budget import discovery_agenda


def test_exact_action_only():
    change = dict(parameter="x", before=1, after=2)
    event = dict(parent_config={"x": 1}, parent_changes=[change])
    rule = dict(kind="strategy", evidence_ids=["a"])
    cards = {"a": dict(parent={"x": 1}, action=dict(changes=[change]))}
    assert matches_action(event, rule, cards)
    assert not matches_action(dict(event, parent_config={"x": 3}), rule, cards)
    assert not matches_action(event, dict(rule, kind="avoid"), cards)


def test_matched_panel():
    def row(x, y, seed=1):
        return dict(seed=seed, suite_purpose="diagnosis", gain=.1, validation=.5,
                    parent_config=dict(x=0, y=0), trial_config=dict(x=x, y=y),
                    effective_changes=[dict(parameter=k) for k, v in dict(x=x, y=y).items() if v])
    rows = [row(1, 1), row(1, 0), row(0, 1, 2)]
    assert discovery_agenda(rows, ["x", "y"], {})["joint_only"]
    rows.append(row(0, 1))
    assert not discovery_agenda(rows, ["x", "y"], {})["untested_pairs"]


def test_only_used_lr(capsys):
    import pytest
    torch = pytest.importorskip("torch")
    from harness.training_actions import schedule
    p = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.SGD([p], lr=.1)
    step = schedule(dict(ao_schedule="step", epochs=3), opt)
    p.grad = torch.ones_like(p)
    opt.step()
    step()
    assert '"changes": 0' in capsys.readouterr().out
    opt.step()
    assert '"changes": 1' in capsys.readouterr().out


def test_generalized_requires_same_axes_and_direction():
    from traj_rsi.cognition import generalized_action
    change = dict(parameter="x", before=1, after=2)
    rule = dict(kind="strategy", evidence_ids=["a"])
    cards = {"a": dict(parent={"x": 1}, action=dict(changes=[change]))}
    event = dict(parent_config={"x": 1}, parent_changes=[change])
    assert not generalized_action(event, rule, cards)
    cross = dict(event, parent_config={"x": 1, "y": 3})
    assert generalized_action(cross, rule, cards)
    assert generalized_action(dict(cross, parent_changes=[dict(change, after=4)]), rule, cards)
    assert not generalized_action(dict(cross, parent_changes=[dict(change, after=0)]), rule, cards)
    assert not generalized_action(dict(cross, parent_changes=[change, dict(change, parameter="z")]), rule, cards)
    assert not generalized_action(cross, dict(rule, kind="avoid"), cards)
    assert not generalized_action(cross, rule, {"a": dict(cards["a"], grade="C")})
    cards["a"]["action"] = dict(directions=[dict(parameter="x", direction="increase")])
    assert generalized_action(cross, rule, cards)
    switch = dict(parameter="ao_schedule", before="constant", after="cosine")
    cards["a"]["action"] = dict(changes=[switch])
    assert generalized_action(dict(cross, parent_changes=[switch]), rule, cards)
    assert not generalized_action(dict(cross, parent_changes=[dict(switch, after="step")]), rule, cards)


def test_generalized_feedback_separate_from_exact(tmp_path):
    import json
    from traj_rsi.cognition import feedback
    from harness.state import write_json
    root = tmp_path / "C/search"
    write_json(root / "checkpoint.json", dict(evaluation="ev"))
    write_json(root / "ev/report.json", dict(cases=[dict(case_id="one", run_id="run", status="done")]))
    trace = root / "ev/cases/one/run/trace.jsonl"
    trace.parent.mkdir(parents=True)
    change = dict(parameter="x", before=1, after=2)
    rule = dict(kind="strategy", id="r", evidence_ids=["a"])
    cards = {"a": dict(parent={"x": 1}, action=dict(changes=[change]))}
    events = [dict(event="reflection_outcome", reflection=dict(rule_ids=["r", "r"]),
                   actual_gain=g, forecast_error=g-.1, parent_config={"x": 1, **p}, parent_changes=[dict(change, after=a)])
              for g,p,a in [(.2,{},2),(-.5,{"y": 1},3),(.9,{},0)]]
    trace.write_text("".join(json.dumps(e)+"\n" for e in events), encoding="utf8")
    stats = feedback(tmp_path, dict(rules=[rule]), cards)["r"]
    assert stats["exact_matches"] == stats["generalized_matches"] == stats["unmatched_citations"] == 1
    assert stats["citations"] == 3 and stats["mean_parent_gain"] == .2
    assert stats["generalized_mean_gain"] == -.5


def test_factorial_replication_requires_identical_design_and_formal_test():
    from traj_rsi.autonomous import _detect_factorials
    def panel(seed, protocol="p", size=1):
        return [dict(seed=seed, protocol_sha256=protocol, suite_purpose="diagnosis",
                     parent_config=dict(x=0, y=0), trial_config=dict(x=x, y=y),
                     gain=.1, validation=.6, effective_changes=[])
                for x,y in [(0,1),(size,0),(size,1)]]
    rows = panel(1) + panel(2) + panel(2) + panel(3,"other") + panel(3,size=2)
    def agenda(trials=None):
        return discovery_agenda(rows, ["x","y"], {}, trials)
    assert agenda()["explored_only"] == [("x","y")]
    assert not agenda()["replicated_pairs"]
    rows.extend(panel(3))
    assert agenda()["replicated_pairs"] == [("x","y")]
    assert agenda()["needs_verification"] and not agenda()["tested_pairs"]
    configs = [rows[0]["parent_config"]] + [row["trial_config"] for row in rows[:3]]
    card = _detect_factorials(configs, [[1.,2.,3.]]*4, [1,2,3], True)[0][0]
    report = dict(delta=[dict(seed=i) for i in (1,2,3)], test=dict(threshold=.1), effect=.01)
    trials = {card["id"]: report}
    assert agenda(trials)["tested_pairs"] and not agenda(trials)["significant_pairs"]
    report["effect"] = -.2
    assert agenda(trials)["significant_pairs"] == [("x","y")]
