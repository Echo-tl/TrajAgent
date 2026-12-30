"""Seeded, independent Gaussian null stress test. No historical effect estimates."""
import json
from pathlib import Path
import numpy as np
from traj_rsi.memory_selector import paired_threshold

def simulate():
    n = 100000
    rng = np.random.default_rng(306)
    old, new = np.zeros(n, bool), np.zeros(n, bool)
    for index in range(1,4):
        gains = rng.normal(size=(n,3,3))
        se = gains.std(axis=2, ddof=1)/np.sqrt(3)
        avg = gains.mean(axis=2)
        unanimous = gains.min(axis=2)>0
        critical = paired_threshold([-1,0,1],0,index,3)*np.sqrt(3)
        old |= (unanimous & (avg>se)).any(axis=1)
        new |= (unanimous & (avg>critical*se)).any(axis=1)
    return dict(trials=n, seed=306, noise_floor=0, rounds=3, probes=3,
                null="iid N(0,1)", any_false_positive_305=float(old.mean()),
                any_false_positive_306=float(new.mean()))

if __name__=="__main__":
    result=simulate()
    print(result)
    Path("null306.json").write_text(json.dumps(result,indent=2))
