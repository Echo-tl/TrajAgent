"""Prompt-only projections. Persist the original trajectory records unchanged."""
import json


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def prompt_summary(summary):
    result = dict(summary)
    # These examples are pointers into the detailed paths, not additional trials.
    if "contrast_examples" in result:
        examples = dict(result["contrast_examples"])
        def pointer(step):
            return [step["trajectory"], step["turn"]]
        examples["feedback_disagreements"] = [pointer(s) for s in examples["feedback_disagreements"]]
        examples["opposite_outcomes_same_edit"] = [
            [pointer(s) for s in pair] for pair in examples["opposite_outcomes_same_edit"]]
        examples["pointer_fields"] = ["case", "turn"]
        result["contrast_examples"] = examples
    if result.get("all_branch_statistics") == result.get("branches"):
        result.pop("branches", None)
    return result


def pack_decisions(summary):
    """Lossless column-oriented encoding for unusually large sets of decisions."""
    paths = summary.get("trajectory_contrasts", [])
    columns = list(dict.fromkeys(k for path in paths for step in path["decisions"] for k in step))
    return dict(summary, decision_columns=columns, trajectory_contrasts=[
        dict(path, decisions=[[step.get(k) for k in columns] for step in path["decisions"]])
        for path in paths])


def link_trials(evidence, paths):
    # Never match by seed alone: multiple policies can share both seed and partition.
    by_run = {path["run_id"]: path for path in paths if path.get("run_id")}
    for item in evidence:
        path = by_run.get(item.get("run_id"))
        if not path:
            continue
        keys = {(step["stage"], step["turn"]) for step in path["decisions"]}
        item["see_case"] = path["case"]
        item["trials"] = [t for t in item["trials"] if (t["stage"], t["turn"]) not in keys]
