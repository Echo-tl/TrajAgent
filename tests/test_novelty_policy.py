import pytest
from traj_rsi.outer_budget import active_options, check_novelty, novelty_policy


def test_reverse_repeat_and_first_confirmation():
    rows = [dict(parent_config={"x": 1}, trial_config={"x": 2}, seed=s,
                 gain=.1, suite_purpose="diagnosis", role="autonomous") for s in range(3)]
    parent = [{"config": {"x": 2}}]
    item = dict(parent=0, purpose="explore")
    with pytest.raises(ValueError, match="screened"):
        check_novelty(novelty_policy(rows, 10), parent, item, {"x": 1}, [1])
    item["purpose"] = "review"
    assert not check_novelty(novelty_policy(rows[:1], 10), parent, item, {"x": 1}, [4, 5, 6])
    with pytest.raises(ValueError, match="cap"):
        check_novelty(novelty_policy(rows, 10), parent, item, {"x": 1}, [4, 5, 6])
    assert check_novelty(novelty_policy(rows, 15), parent, item, {"x": 1}, [4, 5, 6])


def test_reserve_screening_calls():
    choices = dict(explore={}, review=dict(control=True, seeds=[1, 2, 3]))
    done = [dict(index=1, parent=0, purpose="explore", train_calls=1)]
    policy = novelty_policy([], 10)
    assert "review" not in active_options(choices, done, 7, policy)
    assert "review" in active_options(choices, done, 8, policy)
