from traj_rsi.cognition import lifecycle
from traj_rsi.distill import distill, identical_schedule


def test_feature_defaults(tmp_path):
    from argparse import Namespace
    from traj_rsi.memory_workflow import resolve_features
    for model in ("MHSA", "S2TUL", "TrajBERT", "CACSR", "GETNext", "DutyTTE"):
        args = Namespace()
        resolve_features(args, model)
        assert args.cognition and args.reflection and args.active_planning
        assert args.training_algorithms == (model != "DutyTTE")
    (tmp_path / "protocol.json").write_text('{"reflection": true, "suites": [{}]}')
    args = Namespace(resume=tmp_path)
    resolve_features(args, "MHSA")
    assert args.reflection and not (args.cognition or args.active_planning or args.training_algorithms)


def test_planner_stop_and_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from traj_rsi import autonomous
    monkeypatch.setattr(autonomous, "parameter_schema", lambda _: NS(model_json_schema=lambda: {}))
    monkeypatch.setattr(autonomous, "_planner_log", lambda *args: {})
    calls = []
    def complete(*args, **kwargs):
        calls.append(1)
        return NS(name="plan_experiments", arguments=dict(experiments=[], reflection="no gap"),
                  exchange={}, finish_reason="stop")
    provider = NS(complete=complete, limits=NS(proposer_input_target=100000))
    probe = NS(model=None)
    payload = dict(next_index=2, allow_stop=True, can_stop=True)
    for _ in range(2):
        assert autonomous.plan(provider, probe, tmp_path, payload)[1] is None
    assert len(calls) == 1


def test_conflicting_support():
    old = dict(id="x", kind="strategy", bottleneck="capacity", when="small",
               grades=["B"], evidence_ids=["a"])
    new = dict(old, grades=["A"])
    events = lifecycle([old], [new], {"a": dict(n=3, gain=.05)}, {"a": dict(n=6, gain=.01)})
    assert events[0]["status"] == "revised"


def test_identical_rates(tmp_path):
    import json
    from types import SimpleNamespace
    from harness.context import training_summary

    usage = dict(history=[dict(update=1, rates=[.01])], updates=10)
    row = dict(suite_purpose="diagnosis", effective_changes=[dict(parameter="ao_schedule")],
               parent_training=dict(lr_usage=usage), trial_training=dict(lr_usage=usage))
    assert distill([row]) == []
    assert not identical_schedule(dict(row, trial_training={}))
    assert not identical_schedule(dict(row, trial_training=dict(lr_usage=dict(usage, updates=11))))

    # End-to-end via training_summary (which strips verbose history and keeps history_sha256).
    for name, schedule, hist, changes in (
        ("a", "plateau", [dict(update=1, rates=[.01])], 0),
        ("b", "constant", [dict(update=1, rates=[.01])], 0),
        ("c", "step", [dict(update=1, rates=[.01]), dict(update=5, rates=[.005])], 1),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(lr_usage=dict(
            schedule=schedule, updates=10, changes=changes,
            first_rates=[.01], last_rates=hist[-1]["rates"], history=hist))), encoding="utf8")
    sum_a = training_summary(tmp_path, SimpleNamespace(artifacts={"split_info": "a.json"}), "Acc@5")
    sum_b = training_summary(tmp_path, SimpleNamespace(artifacts={"split_info": "b.json"}), "Acc@5")
    sum_c = training_summary(tmp_path, SimpleNamespace(artifacts={"split_info": "c.json"}), "Acc@5")
    assert "history_sha256" in sum_a["lr_usage"]
    same_row = dict(suite_purpose="diagnosis", effective_changes=[dict(parameter="ao_schedule")],
                    parent_training=dict(lr_usage=sum_a["lr_usage"]),
                    trial_training=dict(lr_usage=sum_b["lr_usage"]))
    diff_row = dict(same_row, trial_training=dict(lr_usage=sum_c["lr_usage"]))
    assert identical_schedule(same_row)
    assert distill([same_row]) == []
    assert not identical_schedule(diff_row)


def test_foursquare_nyc_models_default_city():
    from harness.profile import load_catalog
    from harness.selection import catalog_selection

    catalog = load_catalog()
    for model in ("MHSA", "GETNext", "S2TUL", "CACSR", "VOLUNTEER"):
        res = catalog_selection(catalog, model=model, dataset="foursquare", mode="po")
        assert res.selection.city == "NewYork"


def test_balance_ema_is_local_and_detached():
    import pytest
    torch = pytest.importorskip("torch")
    from harness.training_actions import multitask
    cfg = dict(ao_balance="adaptive")
    loss = torch.tensor(1., requires_grad=True)
    state = {}
    total = multitask(cfg, loss, loss, loss, 10., ema=state)
    first = state["time"]
    assert 1 < first < 10 and not first.requires_grad
    total.backward()
    multitask(cfg, loss, loss, loss, 10., ema=state)
    assert state["time"] < first
