"""Memory must describe what a new edit did, and offer it where it applies."""
from types import SimpleNamespace

import pytest

from eval_harness.suite import digest_json
from harness.experience import DistilledExperience, ExperienceMemory
from traj_rsi.distill import distill
from traj_rsi.trajectory_memory import incremental_steps

BASE = dict(hidden_size=32, lr=.001, weight_decay=.0001)
SCOPE = dict(task="t", dataset="d", city="c", model="m", metric="Acc@5", higher_is_better=True)


def search(*trials, base=.6, sign=1):
    """Trials restate all their edits because every parent is the fixed baseline."""
    steps = []
    for i, (edits, score) in enumerate(trials, 2):
        steps.append(dict(stage="optimize_po", turn=i - 1, exp_id=f"exp-{i}", parent_exp_id="exp-1",
                          effective_changes=[dict(parameter=k, before=BASE[k], after=v) for k, v in edits.items()],
                          parent_config_sha256=digest_json(BASE), config_sha256=digest_json({**BASE, **edits}),
                          validation=score, gain=sign * (score - base)))
    return steps


def test_harmful_addition_is_a_loss_even_when_it_beats_the_baseline():
    steps = search(({"lr": .01}, .84), ({"lr": .01, "weight_decay": .001}, .80))
    row, = incremental_steps(steps, 1)
    assert row["parent_exp_id"] == "exp-2" and row["gain"] == pytest.approx(-.04)
    assert [(c["parameter"], c["before"], c["after"]) for c in row["effective_changes"]] == [("weight_decay", .0001, .001)]
    assert row["parent_config_sha256"] == digest_json({**BASE, "lr": .01})
    row, = incremental_steps(search(({"lr": .01}, 100), ({"lr": .01, "weight_decay": .001}, 104), base=120, sign=-1), -1)
    assert row["gain"] == pytest.approx(-4)


def test_edits_on_the_best_configuration_also_record_the_whole_recipe():
    steps = search(({"lr": .01}, .84), ({"weight_decay": .001}, .80))
    steps[1].update(parent_exp_id="exp-2", parent_config_sha256=steps[0]["config_sha256"], gain=-.04)
    row, = incremental_steps(steps, 1)
    assert row["parent_exp_id"] == "exp-1" and row["gain"] == pytest.approx(.2)
    assert {c["parameter"]: c["after"] for c in row["effective_changes"]} == {"lr": .01, "weight_decay": .001}


@pytest.mark.parametrize("first, second", [(.83, .82), (.82, .83)])
def test_every_single_parameter_contrast_is_kept(first, second):
    """The better of two equally close configurations must not hide what the edit did to the other one."""
    steps = search(({"lr": .01}, first), ({"lr": .01, "hidden_size": 64}, second),
                   ({"lr": .01, "hidden_size": 128}, .825))
    rows = {r["parent_exp_id"]: r["gain"] for r in incremental_steps(steps, 1) if r["exp_id"] == "exp-4"}
    assert rows == {"exp-2": pytest.approx(.825 - first), "exp-3": pytest.approx(.825 - second)}


def catalog():
    rows = []
    for seed in (1, 2, 3):
        steps = search(({"hidden_size": 64}, .7), ({"hidden_size": 64, "lr": .01}, .84),
                       ({"hidden_size": 64, "lr": .01, "weight_decay": .001}, .80 + seed / 1000))
        for step in [*steps, *incremental_steps(steps, 1)]:
            rows.append(dict(step, scope=SCOPE, suite_purpose="diagnosis", run_id=f"r{seed}", seed=seed,
                             step_id=f"optimize_po:{step['turn']}", partition_sha256="p", single_outer=True, epochs=1,
                             llm_model="m", protocol_sha256="x",
                             outcome="improved" if step["gain"] > 0 else "regressed"))
    return distill(rows)


def retrieve(best, tested=()):
    memory = ExperienceMemory()
    memory.distilled = catalog()
    state = SimpleNamespace(stage="optimize_po", problem_type="stage_entry", parent_augmentation=None, last_error_type=None,
                            turn=1, turns_remaining=3, gain_from_parent=None, gain_from_best=None, repeated_action=False,
                            consecutive_non_improvements=0, metric_name="Acc@5", **{k: v for k, v in SCOPE.items() if k != "metric"})
    items = memory.retrieve(state, triggers=("initial",), mode="best_config_first", parent_config=BASE,
                            best_config={**BASE, **best}, tested=[BASE, {**BASE, **best}, *tested])
    return [({c["parameter"]: c["after"] for c in e.action["changes"]}, e.prompt_item()["direction"]) for e in items]


def test_memory_offers_the_best_joint_edit_first_and_then_warns():
    assert retrieve({})[0] == ({"hidden_size": 64, "lr": .01}, "positive")
    assert retrieve({"hidden_size": 64})[0] == ({"lr": .01}, "positive")
    # The large baseline gains no longer apply here. Only the loss of the next edit does.
    assert retrieve({"hidden_size": 64, "lr": .01}) == [({"weight_decay": .001}, "negative")]
    assert retrieve({"hidden_size": 64, "lr": .01},
                    [{**BASE, "hidden_size": 64, "lr": .01, "weight_decay": .001}]) == []
