import pytest

from eval_harness.runner import DEFAULT_SUITE
from eval_harness.suite import Suite, digest_json
from harness.schemas import OptimizerPolicy
from traj_rsi.calibration import estimate_noise, seed_block
from traj_rsi.strategy import AcceptanceCriteria, adaptive_verdict


def criteria():
    return AcceptanceCriteria.model_validate_json(
        DEFAULT_SUITE.with_name("criteria_joint76_adaptive.json").read_text())


@pytest.mark.parametrize("noise,gain,confirmed,saved,status", [
    (.004, .007732, False, False, "accepted"),
    (.009, .007732, False, False, "reevaluate"),
    (.009, .007732, True, False, "rejected"),
    (.004, .004, False, False, "reevaluate"),
    (0, .007732, False, False, "reevaluate"),
    (0, .007732, True, False, "accepted"),
    (.004, 0, False, True, "reevaluate"),
    (.004, 0, True, True, "accepted"),
    (.004, -.001, True, True, "rejected"),
    (None, .007732, False, False, "rejected"),
])
def test_adaptive_verdict(noise, gain, confirmed, saved, status):
    config = criteria().model_copy(update={"noise_threshold": noise})
    result = dict(cases=[{}, {}], positive_case_fraction=.5 if gain > 0 else 0, mean_validation_gain=gain)
    assert adaptive_verdict(result, config, [0, 2*gain], 10, 8 if saved else 10, confirmed)[0] == status


def test_seed_blocks_and_calibration(monkeypatch):
    base = Suite.model_validate_json(DEFAULT_SUITE.with_name("foursquare_nyc_joint76_selection.json").read_text())
    c = criteria()
    aa = seed_block(base, c, "calibration")
    confirm = seed_block(base, c, "confirmation")
    assert len(aa.cases) == 10 and len(confirm.cases) == 4
    assert len({r.seed for suite in (base, aa, confirm) for r in suite.cases}) == 10
    with pytest.raises(ValueError):
        seed_block(base.model_copy(update={"purpose": "final_test"}), c, "calibration")
    policy = OptimizerPolicy(policy_version="parent")

    def report(name, scale):
        return dict(evaluation_id=name, policy=policy.model_dump(mode="json"),
                    suite_config_sha256=digest_json(aa.model_dump(mode="json")), suite_purpose=aa.purpose,
                    cases=[dict(case_id=r.case_id, seed=r.seed, partition_sha256=r.partition.sha256,
                                run_id=name+str(i), baseline_validation=.5, training_failures=0,
                                validation=.6 + scale*i, train_attempts=3, test=999)
                           for i, r in enumerate(aa.cases)])

    def compare(a, b, kind, include_test):
        assert not include_test
        return {"excluded": []}

    monkeypatch.setattr("traj_rsi.calibration.compare", compare)
    left, right = report("a", 0), report("b", .001)
    measured = estimate_noise(aa, c, policy, left, right, base)
    assert measured["noise_threshold"] == pytest.approx(.0055)
    assert measured["confirmation_noise_threshold"] <= measured["noise_threshold"]
    assert len(measured["absolute_net_deltas"]) == 2000
    assert measured["independent_seed_count"] == 5
    with pytest.raises(ValueError):
        estimate_noise(aa, c, policy, left, left)
    right["cases"][0]["baseline_validation"] = .7
    with pytest.raises(ValueError):
        estimate_noise(aa, c, policy, left, right)


def test_noise_cancels_opposite_cohort_drifts_and_uses_pooled_band():
    from traj_rsi.calibration import aggregate_samples
    base = Suite.model_validate_json(DEFAULT_SUITE.with_name("foursquare_nyc_joint76_selection.json").read_text())
    a, b = sorted({c.partition.sha256 for c in base.cases})
    assert set(aggregate_samples({1: {a: .02, b: -.02}, 2: {a: -.01, b: .01}}, base)) == {0}
    config = criteria().model_copy(update={"noise_threshold": .01, "confirmation_noise_threshold": .002})
    result = dict(cases=[{}, {}], positive_case_fraction=1, mean_validation_gain=.005)
    assert adaptive_verdict(result, config, [.005, .005], 10, 10, False)[0] == "reevaluate"
    assert adaptive_verdict(result, config, [.005, .005], 10, 10, True)[0] == "accepted"
