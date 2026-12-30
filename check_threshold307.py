"""Compare V30.6 and V30.7 on identical paired differences, including the original seed-306 null."""
import json
from pathlib import Path
import numpy as np
from traj_rsi.memory_selector import CRITICAL, round_tests

def simulate():
    n = 100000
    rng = np.random.default_rng(306)
    # Preserve the round-major draw order of check_null306.
    z = rng.normal(size=(3,n,3,3))
    output = {}
    for scenario, effect, errors in [
        ("null", 0, z), ("small", .5, z), ("medium", 1, z), ("large", 2, z),
        ("harmful", -1, z), ("unequal_null", 0, z*np.array([1,1,4])[None,None,:,None]),
        ("shared_parent_null",0,(z+np.random.default_rng(307).normal(size=(3,n,1,3)))/np.sqrt(2))]:
        x = errors + effect
        avg = x.mean(axis=-1)
        var = x.var(axis=-1,ddof=1)
        alpha = .05 / np.array([6,18,36])[:,None,None]
        old = np.sqrt(2)*(1-alpha)/np.sqrt(alpha*(2-alpha))*np.sqrt(var/3)
        pooled = var.mean(axis=2,keepdims=True)
        isolated = var > 4*((var.sum(axis=2,keepdims=True)-var)/2)
        limit = np.where(isolated,CRITICAL[2]*np.sqrt(var/3),CRITICAL[6]*np.sqrt(pooled/3))
        for i in range(3):
            for j in range(5):
                probes = {k:[dict(seed=s,gain=g) for s,g in enumerate(group)] for k,group in enumerate(x[i,j])}
                np.testing.assert_allclose([v["threshold"] for v in round_tests(probes).values()],limit[i,j])
        row = {}
        for version, pos, neg in [
            ("306",(avg>old)&(x.min(axis=-1)>0),(avg < -old)&(x.max(axis=-1)<0)),
            ("307",avg>limit,avg < -limit)]:
            row[version] = dict(positive=float(pos.mean()),negative=float(neg.mean()),
                either=float((pos|neg).mean()),any_positive=float(pos.any(axis=(0,2)).mean()),
                any_direction=float((pos|neg).any(axis=(0,2)).mean()),
                by_round=pos.mean(axis=(1,2)).tolist())
        output[scenario]=row
        print(scenario,[(v,round(r["positive"],5),round(r["negative"],5),round(r["either"],5),round(r["any_direction"],5)) for v,r in row.items()])
    return dict(seed=306, runs=n, rounds=3, probes=3, seeds=3, noise_floor=0, scenarios=output)

if __name__ == "__main__":
    Path("simulation307.json").write_text(json.dumps(simulate(),indent=2))
