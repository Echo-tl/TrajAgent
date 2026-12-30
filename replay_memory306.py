"""Offline historical replay. Execute against each code snapshot from its repository root."""
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean
from collections import Counter

sys.path.insert(0, str(Path.cwd()))
from harness.memory import WorkingMemory
from harness.experience import ExperienceMemory
from harness.loop import PO_MEMORY_TRIGGERS, EXPERIENCE_TOKEN_BUDGET
from harness.token_budget import estimate
from harness.profile import load_profile
from harness.search_space import attach_constraints, legal_config
from traj_rsi.diagnosis import extract_run
from traj_rsi.trajectory_memory import incremental_steps
from traj_rsi.distill import distill
from traj_rsi.lessons import directional_rules, general_rules
from traj_rsi.writeback import gate, validation_noise
from traj_rsi.memory_selector import decide, prescreen
from traj_rsi.memory_proposer import diagnose
from inspect import signature

new = "pool_states" in signature(distill).parameters


def count(items, row, tested):
    memory = ExperienceMemory()
    memory.distilled = items
    before = WorkingMemory.model_validate(row["state_before"])
    matches = memory.retrieve(before, triggers=PO_MEMORY_TRIGGERS, parent_config=row["parent_config"], tested=tested)
    remaining = EXPERIENCE_TOKEN_BUDGET
    n = 0
    for entry in matches:
        cost = estimate([{"content":json.dumps(entry.prompt_item(), ensure_ascii=False)}])
        if cost <= remaining:
            remaining -= cost
            n += 1
    return n


def replay(path):
    groups = {}
    for case in csv.DictReader(path.open(encoding="utf-8-sig")):
        role = case["case_dir"].split("/")[1]
        if not re.fullmatch("initial(_explore_[ab])?|round[0-9]+_reference", role):
            continue
        root = path.parent / case["case_dir"]
        rows = extract_run(root, root.name, suite_purpose="diagnosis")
        groups.setdefault(0 if role.startswith("initial") else int(role[5:-10]), []).append(rows)
    history = []
    counts = {"B":[], "C":[]}
    rounds = []
    matched = []
    shadow_state = {}
    decisions = []
    misses = Counter()
    for index, runs in sorted(groups.items()):
        if index:
            # Freeze all historical options before inspecting future scores.
            scores = {}
            for run in runs:
                for row in run:
                    for key, field in [("parent_config","parent_validation"),("trial_config","validation")]:
                        if row.get(key) and row.get(field) is not None:
                            scores.setdefault(row["seed"], {})[json.dumps(row[key],sort_keys=True)] = row[field]
            paired = {}
            for plan in plans if index > 1 else []:
                parent, child = [json.dumps(plan[k],sort_keys=True) for k in ("parent","child")]
                pairs = [(seed, sign*(v[child]-v[parent])) for seed,v in scores.items() if parent in v and child in v]
                if pairs:
                    details = dict(index=index, action=plan["operation"], id=plan["id"], pairs=pairs)
                    if len(pairs) == 3:
                        paired[plan["id"]] = [dict(seed=seed, gain=gain) for seed,gain in pairs]
                        from statistics import stdev
                        gains = [value for _,value in pairs]
                        if new:
                            from traj_rsi import memory_selector
                            if hasattr(memory_selector, "round_tests"):
                                matched.append(details)
                                continue
                            limit = memory_selector.paired_threshold(gains, noise, index-1, len(plans))
                        else:
                            limit = max(noise or 0, stdev(gains)) / 3**.5
                        details.update(threshold=limit, positive_pass=min(gains)>0 and mean(gains)>limit)
                    matched.append(details)
            if paired:
                supported = [p for p in plans if p["id"] in paired]
                if new and hasattr(memory_selector, "round_tests"):
                    for item in matched:
                        if item["index"] == index and item["id"] in paired:
                            limit = memory_selector.round_tests(paired)[item["id"]]["threshold"]
                            item.update(threshold=limit, positive_pass=mean(g for _,g in item["pairs"])>limit)
                _, shadow_state, audit = decide(shadow_inputs, shadow_state, supported, paired, noise, index-1)
                decisions.extend(dict(d, index=index-1, threshold=shadow_state[d["id"]]["threshold"])
                                 for d in audit if d["id"] in paired)
            for run in runs:
                tested = [run[0]["parent_config"]]
                for row in run:
                    if row["turn"] > 1 and row["parent_config"]:
                        for arm, items in [("B", baseline), ("C", evolved)]:
                            n = count(items, row, tested)
                            counts[arm].append(n)
                            if not n and arm == "C":
                                parent = row["parent_config"]
                                compatible = any(all(parent.get(c["parameter"]) == c["before"] for c in
                                    (e.action.get("changes") or e.action.get("directions"))) for e in items)
                                misses["other_gate_or_already_tried" if compatible else "no_start_match"] += 1
                    if row.get("trial_config"):
                        tested.append(row["trial_config"])
        for run in runs:
            sign = 1 if run[0]["scope"]["higher_is_better"] else -1
            for r in run + incremental_steps(run, sign):
                if r.get("gain") is None:
                    continue
                history.append(dict(r, single_outer=True, protocol_sha256=r["state_before"].get("protocol_sha256"),
                     outcome="improved" if r["gain"]>0 else "regressed" if r["gain"]<0 else "tied"))
        exact = distill(history, keep_ties=True, **({"pool_states":True} if new else {}))
        base = [*exact, *directional_rules(exact), *general_rules(exact)]
        model = history[0]["llm_model"]
        noise = validation_noise(history)
        baseline, _ = gate(base, llm_model=model, noise=noise)
        for e in baseline:
            e.evidence_grade = "B"
        items = [e.model_copy(deep=True) for e in base]
        for e in items:
            e.usage = {}
        gate(items, llm_model=model, noise=noise)
        task = history[0]["scope"]
        profile = load_profile(task["task"],task["dataset"],task["model"],mode="po")[1]
        space = dict(space={k:dict(v) for k,v in profile["parameters"].items() if v.get("tunable",True)})
        attach_constraints(space, task["model"], profile)
        def legal(config):
            return legal_config(space,config)
        cards = diagnose(items, history, shadow_state, legal, **({"prioritize":True,"noise":noise} if new else {}))
        requests = [dict(id=c["id"], operation=op, target=targets[0], evidence=list(c["evidence"]),
                         reason="offline eligibility", expected_effect="diagnostic only")
                    for c in cards for op,targets in c["options"].items()]
        valid = [r for r in requests if prescreen([r],cards,items,legal)[0]]
        plans, _ = prescreen(requests, cards, items, legal)
        shadow_inputs = [e.model_copy(deep=True) for e in items]
        evolved, _, _ = decide(items, {}, [], {}, noise, index)
        shadow_live, shadow_state, _ = decide([e.model_copy(deep=True) for e in shadow_inputs],
                                               shadow_state, [], {}, noise, index)
        rounds.append(dict(index=index, shadow_A=sum(e.evidence_grade == "A" for e in shadow_live), exact=len(exact), candidates=len(cards),
           warnings=sum(c.get("warning_only",False) for c in cards),
           conflict_checks=sum(r["operation"]=="review_conflict" for r in valid),
           local_repeats=sum(r["operation"]=="replicate" for r in valid),
           negatives=sum(e.prompt_item()["direction"]=="negative" for e in evolved)))
    return dict(shadow_decisions=decisions, matched=matched, misses=dict(misses), runs=sum(map(len,groups.values())), rounds=rounds,
                retrieval={k:dict(n=len(v), mean=round(mean(v),3), empty=v.count(0)) for k,v in counts.items()})


if __name__ == "__main__":
    results = {}
    for path in sorted(Path(sys.argv[1]).glob("1229*/*/*/cases.csv")):
        key = path.parents[1].name + "/" + path.parent.name
        results[key] = replay(path)
        print(key,results[key]["retrieval"],results[key]["rounds"][-1],flush=True)
    Path(sys.argv[2]).write_text(json.dumps(results,indent=2))
