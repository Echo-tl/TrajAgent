"""Compare V30.7/old-V30.8 vs upgraded V30.8 pooled tests on 100k Monte Carlo trials."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from eval_harness.suite import digest_json
from traj_rsi import interactions
from traj_rsi.distill import distill
from traj_rsi.memory_selector import CRITICAL, round_tests


def _pooled_threshold(var):
    """Exact numpy equivalent of upgraded round_tests (self-isolate >4x, exclude from pool >16x) for m=3."""
    peer_mean = (var.sum(axis=-1, keepdims=True) - var) / 2.0
    isolated = var > 4.0 * peer_mean
    excluded = var > 16.0 * peer_mean
    keep = ~excluded
    pooled_count = keep.sum(axis=-1, keepdims=True)
    pooled = np.where(pooled_count > 0, (var * keep).sum(axis=-1, keepdims=True) / np.maximum(pooled_count, 1),
                      var.mean(axis=-1, keepdims=True))
    df = np.where(isolated, 2, 2 * pooled_count)
    crit = np.where(df == 6, CRITICAL[6], np.where(df == 4, CRITICAL[4], CRITICAL[2]))
    used_var = np.where(isolated, var, pooled)
    return crit * np.sqrt(used_var / 3.0), isolated, pooled, pooled_count


def simulate():
    n = 100000
    rng = np.random.default_rng(308)
    output = {}

    # 1. Ordinary 3-probe round: unequal variance outlier isolation (fixed pooled vs V30.7).
    z3 = rng.normal(size=(n, 3, 3))
    for name, effect, scale in [
        ("ordinary_null", np.array([0., 0., 0.]), np.array([1., 1., 1.])),
        ("ordinary_unequal_null", np.array([0., 0., 0.]), np.array([1., 1., 4.])),
        ("ordinary_unequal_power_1sd", np.array([1., 1., 0.]), np.array([1., 1., 4.])),
    ]:
        x = z3 * scale[None, :, None] + effect[None, :, None]
        avg = x.mean(axis=-1)
        var = x.var(axis=-1, ddof=1)
        # V30.7 (polluted pooled)
        v307_pooled = var.mean(axis=-1, keepdims=True)
        v307_iso = var > 4.0 * ((var.sum(axis=-1, keepdims=True) - var) / 2.0)
        v307_lim = np.where(v307_iso, CRITICAL[2] * np.sqrt(var / 3.0), CRITICAL[6] * np.sqrt(v307_pooled / 3.0))
        # V30.8 (clean non-isolated pooled)
        v308_lim, _, _, _ = _pooled_threshold(var)
        for j in range(10):
            probes = {k: [dict(seed=s, gain=float(g)) for s, g in enumerate(x[j, k])] for k in range(3)}
            np.testing.assert_allclose([v["threshold"] for v in round_tests(probes).values()], v308_lim[j])
        output[name] = {
            "v307_clean_peers_either": float((np.abs(avg[:, :2]) > v307_lim[:, :2]).mean()),
            "v308_clean_peers_either": float((np.abs(avg[:, :2]) > v308_lim[:, :2]).mean()),
            "v307_outlier_either": float((np.abs(avg[:, 2]) > v307_lim[:, 2]).mean()),
            "v308_outlier_either": float((np.abs(avg[:, 2]) > v308_lim[:, 2]).mean()),
        }

    # 2. Interaction round: 1 ordinary pair + 2x2 factorial (4 arms on 3 seeds).
    # Each arm noise ~ N(0, 1) so each single pair difference has variance 2, delta has variance 4.
    arms_z = rng.normal(size=(n, 4, 3))
    ord_z = rng.normal(scale=np.sqrt(2.0), size=(n, 3))
    seed_z = rng.normal(size=(n, 1, 3))
    # Build fixture for spot-checking production interactions.evaluate().
    parent = {"width": 32, "lr": .001}
    sample_rows = [dict(suite_purpose="diagnosis", scope=dict(model="MHSA", dataset="x", city="y", task="z",
        metric="score", higher_is_better=True), stage="optimize_po", seed=10, partition_sha256="p",
        step_id="optimize_po:1", run_id="10", exp_id="e2", parent_exp_id="e1", llm_model="test",
        single_outer=True, parent_config=parent, parent_config_sha256=digest_json(parent),
        outcome="improved", gain=.05, effective_changes=[dict(parameter="width", before=32, after=64)])]
    source_entry = distill(sample_rows)[0]
    card = dict(id="interaction-sim", kind="shared_parent", A="width", B="lr", prediction="increase",
                arms=[parent, {"width": 64, "lr": .001}, {"width": 32, "lr": .002}, {"width": 64, "lr": .002}])

    for name, mean_arms, add_seed, ord_scale in [
        ("interaction_null", [0., 0., 0., 0.], False, 1.0),
        ("interaction_shared_seed_null", [0., 0., 0., 0.], True, 1.0),
        ("interaction_unequal_ord_null", [0., 0., 0., 0.], False, 4.0),
        ("interaction_delta_1sd", [0., 0., 0., 2.0], False, 1.0),       # delta = 2.0 = 1.0 * sd(delta)
        ("interaction_delta_2sd", [0., 0., 0., 4.0], False, 1.0),       # delta = 4.0 = 2.0 * sd(delta)
        ("interaction_additive_2sd", [0., 1.4, 1.4, 2.8], False, 1.0),  # joint = 2.8 ≈ 2 * sd(pair), delta = 0
    ]:
        y = arms_z + np.array(mean_arms)[None, :, None]
        if add_seed:
            y = y + seed_z
        ord_g = ord_z * ord_scale
        left_g = y[:, 1] - y[:, 0]
        right_g = y[:, 3] - y[:, 2]
        delta_g = right_g - left_g
        joint_g = y[:, 3] - y[:, 0]

        pairs3 = np.stack([ord_g, left_g, right_g], axis=1)
        var3 = pairs3.var(axis=-1, ddof=1)
        lim3, iso3, pooled, non_iso_count = _pooled_threshold(var3)

        # Delta test (old isolated df=2 vs upgraded pooled df=6 with var_scale=2.0)
        d_var = delta_g.var(axis=-1, ddof=1)
        old_d_lim = CRITICAL[2] * np.sqrt(d_var / 3.0)
        edge_iso = iso3[:, 1] | iso3[:, 2]
        pooled_flat = pooled[:, 0]
        df_flat = 2 * non_iso_count[:, 0]
        d_iso = edge_iso | (df_flat <= 2) | (d_var > 4.0 * 2.0 * pooled_flat)
        d_df = np.where(d_iso, 2, df_flat)
        d_crit = np.where(d_df == 6, CRITICAL[6], np.where(d_df == 4, CRITICAL[4], CRITICAL[2]))
        new_d_lim = d_crit * np.sqrt(np.where(d_iso, d_var, 2.0 * pooled_flat) / 3.0)

        # Joint test (new pooled df=6)
        j_var = joint_g.var(axis=-1, ddof=1)
        j_iso = edge_iso | (df_flat <= 2) | (j_var > 4.0 * pooled_flat)
        j_df = np.where(j_iso, 2, df_flat)
        j_crit = np.where(j_df == 6, CRITICAL[6], np.where(j_df == 4, CRITICAL[4], CRITICAL[2]))
        new_j_lim = j_crit * np.sqrt(np.where(j_iso, j_var, pooled_flat) / 3.0)

        # Old single ordinary test (df=2) vs new pooled ordinary test (df=6)
        old_ord_lim = CRITICAL[2] * np.sqrt(var3[:, 0] / 3.0)

        for j in range(5):
            res = {
                "ord": [dict(seed=s, gain=float(ord_g[j, s])) for s in range(3)],
                "interaction-sim-0": [dict(seed=s, parent=float(y[j, 0, s]), child=float(y[j, 1, s]),
                                           gain=float(left_g[j, s])) for s in range(3)],
                "interaction-sim-1": [dict(seed=s, parent=float(y[j, 2, s]), child=float(y[j, 3, s]),
                                           gain=float(right_g[j, s])) for s in range(3)],
            }
            st = round_tests(res)
            rep = interactions.evaluate(card, res, source_entry, 1, shared_tests=st)
            np.testing.assert_allclose(st["ord"]["threshold"], lim3[j, 0])
            np.testing.assert_allclose(rep["test"]["threshold"], new_d_lim[j])

        output[name] = {
            "delta_old_df2_either": float((np.abs(delta_g.mean(axis=-1)) > old_d_lim).mean()),
            "delta_new_pooled_either": float((np.abs(delta_g.mean(axis=-1)) > new_d_lim).mean()),
            "ord_old_df2_either": float((np.abs(ord_g.mean(axis=-1)) > old_ord_lim).mean()),
            "ord_new_pooled_either": float((np.abs(ord_g.mean(axis=-1)) > lim3[:, 0]).mean()),
            "joint_new_pooled_pos": float((joint_g.mean(axis=-1) > new_j_lim).mean()),
        }

    for k, v in output.items():
        print(k, {m: round(val, 5) for m, val in v.items()})
    return dict(seed=308, runs=n, scenarios=output)


if __name__ == "__main__":
    Path("simulation308.json").write_text(json.dumps(simulate(), indent=2))
