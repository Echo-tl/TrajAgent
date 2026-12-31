"""Replay four-arm decisions on matched random draws, including the A-only null."""
import json
from collections import Counter

import numpy as np

from eval_harness.suite import digest_json
from traj_rsi.distill import distill
from traj_rsi.interactions import evaluate
from traj_rsi.memory_selector import round_tests


def simulate(n=3000, seed=308):
    base = {"x": 0, "y": 0}
    scope = dict(model="sim", dataset="sim", city="sim", task="sim", metric="score", higher_is_better=True)
    row = dict(suite_purpose="diagnosis", scope=scope, stage="optimize_po", seed=10,
               partition_sha256="partition", step_id="optimize_po:1", run_id="run",
               exp_id="exp-002", parent_exp_id="exp-001", single_outer=True,
               parent_config=base, parent_config_sha256=digest_json(base), gain=.05, outcome="improved",
               effective_changes=[dict(parameter="x", before=0, after=1)])
    source, = distill([row])
    card = dict(id="sim", kind="shared_parent", A="x", B="y", prediction="increase",
                arms=[base, dict(x=1, y=0), dict(x=0, y=1), dict(x=1, y=1)])
    noise = np.random.default_rng(seed).normal(size=(n, 3, 6)) * .01
    scenarios = dict(only_a=[.55, .50, .55], only_b=[.50, .55, .55], null=[.50, .50, .50],
                     additive=[.53, .52, .55], synergy=[.51, .51, .58])
    output = {}
    for name, (a, b, ab) in scenarios.items():
        counts = Counter(joint=0, confirmed_additive=0, any_rule=0)
        for scores in noise + [.50, a, b, ab, .50, .50]:
            results = {}
            for key, offset in (("sim-0", 0), ("sim-1", 2), ("ordinary", 4)):
                results[key] = [dict(seed=i, parent=float(x), child=float(y), gain=float(y - x))
                                for i, (x, y) in enumerate(scores[:, offset:offset + 2])]
            report = evaluate(card, results, source, 1, shared_tests=round_tests(results))
            counts["joint"] += any(r["usage"].get("interaction_joint") for r in report["rules"])
            counts["confirmed_additive"] += report["status"] == "confirmed_additive"
            counts["any_rule"] += bool(report["rules"])
        output[name] = dict(counts)
    return dict(n=n, seed=seed, sigma=.01, baseline=.50, means_a_b_ab=scenarios, counts=output)


if __name__ == "__main__":
    print(json.dumps([simulate(), simulate(seed=1308)], indent=2))
