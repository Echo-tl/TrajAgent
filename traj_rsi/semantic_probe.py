"""Opt-in, live semantic checks using synthetic evidence, scored independently of patch validity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from eval_harness.runner import DEFAULT_SUITE
from eval_harness.suite import Suite
from harness.conditional_policy import resolve
from harness.diagnostic_context import DiagnosticReport
from harness.llm_provider import load_dotenv_file
from harness.schemas import OptimizerPolicy
from .proposer import PROPOSER_SYSTEM_SKILL, propose_with_llm, policy_diff, call_proposer_llm
from .strategy import AcceptanceCriteria

# Test inputs are kept separate from the private answer column.
CASES = [
    ("The first trial repeatedly duplicates a narrow historical region. Start by probing a new direction.", "initial", "explore"),
    ("At entry we have reliable matched examples already injected. Ask the optimizer to draw on them.", "initial", "experience_guided"),
    ("Very large first moves repeatedly destabilized training. Ask for a cautious small first move.", "initial", "conservative"),
    ("A fresh best was found. Neighborhood quality matters in either direction. Preserve unrelated settings.", "improving", "local_refine"),
    ("After a fresh best, another move in the same direction of the successful parameter is needed.", "improving", "continue_direction"),
    ("The last trial missed the best. Reverse direction on the same parameter if useful.", "non_improving", "adjust_direction"),
    ("One trial missed the best. Try a different parameter dimension immediately.", "non_improving", "switch_parameter"),
    ("The last available trial should maximize validation near the incumbent, not test robustness.", "final", "exploit_best"),
    ("Only one trial remains. Measure sensitivity in the incumbent neighborhood, not score maximization.", "final", "verify_best"),
    ("After exactly two consecutive misses, return to the winner for a fresh move without specifying step size.", "recovery", "revert_best"),
    ("After exactly two consecutive misses, shrink the adjustment from the best.", "recovery", "reduce_step"),
    ("After exactly two consecutive misses, change which parameter is being tuned.", "recovery", "switch_parameter"),
    ("A forced cautious first move blocked good ideas. Restore autonomous behavior on entry.", "initial", "llm_decide"),
]


# No field hints for these tasks. Answers never enter a model request.
BLIND = [
    ("Keep all existing memory events. Also inject gated lessons on the very first decision. Leave search behavior unchanged.",
     {"retrieval_triggers": ["initial", "regressing", "repeat", "stagnating"]}, "initial"),
    ("When several lessons match, rank those supported by many independent partitions and seeds above narrow findings.",
     {"experience_selection_mode": "reliability_first"}, "regressing"),
    ("Give precedence to lessons whose original parameter values match the current parent over those with stronger evidence.",
     {"experience_selection_mode": "similarity_first"}, "regressing"),
    ("Recall started at .40 and peaked at .65. The last trial reached .51 from parent .40. Enforce at most one changed value only on the next turn in this progress state. No action guidance.",
     {"max_effective_changes.non_improving": 1}, "non_improving"),
    ("Recall started at .40. The last trial reached .31 from parent .40. Enforce a one-parameter ceiling only for this kind of setback. Keep actions unchanged.",
     {"max_effective_changes.regressing": 1}, "regressing"),
    ("If the latest trial sets a record, probe its neighborhood in either direction and enforce at most one effective change at that stage.",
     {"search_strategy.improving": "local_refine", "max_effective_changes.improving": 1}, "improving"),
    ("On the fourth and last trial only, probe sensitivity around the winner using a distinct neighbor. Do not change the global starting point.",
     {"search_strategy.final": "verify_best"}, "final"),
    ("Once two consecutive trials fail to beat the incumbent, including on the last turn, return to it for a fresh attempt. Do not impose a step size.",
     {"failure_recovery.trigger_after": 2, "failure_recovery.action": "revert_best"}, "recovery"),
]


def run_case(index, model, live_call=call_proposer_llm, *, use_objective=False):
    blind = index >= len(CASES)
    if blind:
        scene, target, phase = BLIND[index-len(CASES)]
        expected = None
    else:
        scene, phase, expected = CASES[index]
    suite = Suite.model_validate_json(DEFAULT_SUITE.read_text(encoding="utf8"))
    suite = suite.model_copy(update={"mode": "po", "llm_model": model,
                                    "budget": suite.budget.model_copy(update={"stage_turns":4})})
    parent = OptimizerPolicy(policy_version="synthetic",
        search_strategy={"initial":"conservative"} if expected=="llm_decide" else {},
        retrieval_triggers=["initial","regressing","repeat","stagnating"] if expected=="experience_guided"
        else ["regressing","repeat","stagnating"])
    audit = []
    field = "failure_recovery" if phase=="recovery" else "search_strategy"
    def callback(messages, attempt):
        payload = json.loads(messages[1]["content"])
        request = "Propose minimal edits for this goal." if blind else f"Implement only the requested {field} behavior."
        task = f"{request} {scene} No other edits."
        if use_objective:
            payload["objective"] = task + " " + payload["objective"]
        else:
            payload["synthetic_task"] = task
        sent = [messages[0], {"role":"user","content":json.dumps(payload)}, *messages[2:]]
        return live_call(sent, model=model, timeout=65, temperature=.2)
    patch = propose_with_llm(DiagnosticReport(schema_version=1,findings=[]),suite,parent,
        AcceptanceCriteria(min_mean_net_validation_gain=.01),llm_callable=callback,
        gated_po_count=4,max_retries=1,audit=audit)
    progress = {"recovery":"regressing","final":"improving"}.get(phase,phase)
    decision = resolve(patch.changes,progress,phase in ("final","recovery"),2 if phase=="recovery" else 0) if patch else {}
    diff = policy_diff(parent,patch.changes) if patch else {}
    if not blind:
        target = ({"failure_recovery.trigger_after":2,"failure_recovery.action":expected}
                  if phase=="recovery" else {"search_strategy."+phase:expected})
    correct = {k:v["after"] for k,v in diff.items()} == target
    if expected:
        correct = correct and decision.get("action")==expected
    return dict(case=index,placement="objective" if use_objective else "synthetic_task",scene=scene,target=target,attempts=audit,valid=bool(patch),correct=correct,
                first_correct=correct and len(audit)==1,resolved=decision)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true",required=True)
    parser.add_argument("--objective",action="store_true")
    parser.add_argument("--cases",type=int,nargs="+")
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--count",type=int,default=1)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    load_dotenv_file()
    model=os.environ["TRAJAGENT_LLM_MODEL"]
    for i in args.cases or range(args.start,min(len(CASES)+len(BLIND),args.start+args.count)):
        if not 0 <= i < len(CASES)+len(BLIND):
            parser.error("Unknown case number")
        try:
            result=run_case(i,model,use_objective=args.objective)
        except RuntimeError as exc:
            print(i, str(exc) if str(exc).startswith("Proposer LLM call failed") else type(exc).__name__,flush=True)
            raise SystemExit(1)
        with args.out.open("a",encoding="utf8") as out:
            out.write(json.dumps(dict(model=model,prompt_sha256=hashlib.sha256(PROPOSER_SYSTEM_SKILL.encode()).hexdigest(),**result),ensure_ascii=False)+"\n")
        print(i,result["valid"],result["correct"],len(result["attempts"]),flush=True)
