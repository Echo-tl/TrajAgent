"""Run bounded PO policy evolution using the existing evaluation harness."""

import argparse
import os
from math import isfinite
from statistics import mean
from pathlib import Path
from contextlib import closing
from copy import copy
from functools import partial
from tempfile import TemporaryDirectory
import sqlite3
from uuid import uuid4

from eval_harness.report import read_jsonl, save_comparison
from harness.shared_baseline import BaselinePool
from eval_harness.runner import DEFAULT_SUITE, evaluate_suite
from eval_harness.suite import Suite, digest_json
from harness.diagnostic_context import DiagnosticReport
from harness.policy_registry import active_policy, read_json, registry_transaction
from harness.schemas import OptimizerPolicy
from harness.state import write_json
from harness.conditional_policy import resolve

from .__main__ import agent_report
from . import crr
from .diagnosis import identify_patterns, report_runs
from .distill import distill
from harness.token_budget import TokenBudget, outer_usage
from .proposer import DEFAULT_MAX_POLICY_EDITS, append_sim_entry, normalize_edits, policy_diff, propose_with_llm, proposer_memory, read_sim_ledger
from .strategy import Gate, PolicyPatch, check_suite_roles, count_repeated_trials, propose, select
from .trajectory_memory import TrajectoryMemory, behavior_metrics, diagnose_rollouts
from .writeback import gate, merge, read_gated, write_gated


DEFAULT_CANDIDATES_PER_ROUND = 3


def conditional_hit(field, parent, candidate, ctx):
    if not ctx.get("signals"):
        return False
    actual = ctx["resolved"]
    prior = resolve(parent, **ctx["signals"])
    if field.startswith("parameter_priority."):
        groups = ctx.get("parameter_groups", {})
        old = [key for key in prior["parameter_priority"] if groups.get(key)]
        new = ctx.get("prioritized_categories", [])
        return (field.split(".")[1] in (prior["priority_key"], actual["priority_key"])
                and old != new)
    if field.startswith("parent_overrides."):
        return (field.split(".")[1] in (prior.get("parent_key"), actual.get("parent_key"))
                and prior["parent_mode"] != actual["parent_mode"]
                and ctx.get("fixed_parent_id") != ctx.get("best_parent_id"))
    if field.startswith("search_strategy."):
        return field in (prior["source"], actual["source"]) and prior["action"] != actual["action"]
    if field.startswith("failure_recovery."):
        return "failure_recovery" in (prior["source"], actual["source"]) and prior["action"] != actual["action"]
    if field.startswith("max_effective_changes."):
        return (field.split(".")[1] in (prior["limit_key"], actual["limit_key"])
                and actual["limit"] != prior["limit"])
    return False


def policy_activation(parent, candidate, cases):
    """Measure mechanism exposure on the observed path, never infer causal impact."""
    result = {}
    for field, diff in policy_diff(parent, candidate).items():
        old, new = diff["before"], diff["after"]
        hits = []
        adherence = []
        kind = "context_changed"
        for case in cases:
            contexts = case.get("policy_contexts", [])
            po = [c for c in contexts if c["stage_name"] == "optimize_po"]
            failures = case.get("tool_failures", {})
            if field == "include_previous_overrides":
                count = sum(c["stage_name"] == "optimize_da" and c["turn"] > 1 for c in contexts) if not candidate.skip_repeated_da else 0
            elif field == "meta_policy":
                from harness.meta_policy import route
                if hasattr(candidate.meta_policy, "continuation"):
                    from .co_evolution import signature
                    kind = "executable_action_or_route_changed"
                    count = sum(signature(parent.meta_policy, [c["meta_state"]]) !=
                                signature(candidate.meta_policy, [c["meta_state"]]) for c in po if c.get("meta_state"))
                else:
                    kind = "search_mode_or_parent_changed"
                    count = sum(parent.meta_policy.parent != candidate.meta_policy.parent or
                                route(parent.meta_policy, c["meta_state"]) != route(candidate.meta_policy, c["meta_state"])
                                for c in po if c.get("meta_state"))
            elif field == "rules":
                kind = "rule_changed"
                previous = candidate.model_copy(update={"rules": parent.rules})
                count = sum(crr.triggered(previous, candidate, ctx) for ctx in po)
            elif field == "po_parent_mode":
                kind = "parent_switched"
                trials = case.get("po_trials", [])
                trial_ids = {t["exp_id"] for t in trials if t.get("exp_id")}
                count = sum(t.get("parent_exp_id") in trial_ids for t in trials)
            elif field.startswith("parameter_priority."):
                kind = "priority_prompt_changed"
                active_turns = {c.get("turn") for c in po if conditional_hit(field, parent, candidate, c)}
                count = len(active_turns)
                adherence.extend(row for row in case.get("parameter_priority_feedback", [])
                                 if row.get("turn") in active_turns and row.get("prioritized_categories"))
            elif "." in field:
                kind = "decision_changed"
                count = sum(conditional_hit(field, parent, candidate, c) for c in po)
            elif field in ("system_guidance", "tool_description_hint"):
                kind = "prompt_exposure"
                count = len(contexts if field == "system_guidance" else po)
            else:
                kind, count = "unmeasured", 0
            if count:
                hits.append((case["case_id"], count))
        result[field] = dict(evidence=kind, events=sum(n for _, n in hits),
                             cases=[case_id for case_id, _ in hits])
        if field.startswith("parameter_priority."):
            result[field].update(evaluated_actions=len(adherence),
                                 top_category_used=sum(bool(row["top_category_used"]) for row in adherence))
    return result


def audit_activation(decision, parent, candidate, cases):
    decision["policy_activation"] = policy_activation(parent, candidate, cases)
    # Avoid publishing an untested conditional mechanism on a lucky validation fluctuation.
    for field, stats in decision["policy_activation"].items():
        if (field.startswith(("parent_overrides.", "parameter_priority.", "search_strategy.", "failure_recovery.", "max_effective_changes."))
                or field == "rules") and not stats["events"]:
            decision["acceptance_status"] = "rejected"
            decision["reasons"] = [r for r in decision["reasons"] if not r.startswith("All predeclared")]
            decision["reasons"].append(f"{field}: no observed decision or memory injection change.")


def commit_decision(registry, patch, decision):
    with registry_transaction(registry) as state:
        active = OptimizerPolicy.model_validate(state["current"])
        if active.policy_version != patch.parent_policy_version:
            decision["acceptance_status"] = "rejected"
            decision["reasons"] = ["The active policy changed during evaluation."]
            if "promotion_outcome" in decision:
                decision["promotion_outcome"] = "Rejected"
        accepted = decision["acceptance_status"] == "accepted"
        current = patch.changes if accepted else active
        decision.update(active_policy_version=current.policy_version,
                        retained_policy_version=None if accepted else active.policy_version)
        if accepted:
            state["backend"] = decision.get("backend")
            state["release"] = {
                "policy": current.model_dump(mode="json"), "previous": active.model_dump(mode="json"),
                "release_id": decision.get("candidate_evaluation_id"), "backend": decision.get("backend"),
                "monitoring": decision.get("monitoring"),
            }
        state["current"] = current.model_dump(mode="json")
        state["decisions"].append(decision)
    return current


def run_block(args, base, suite, policies, distilled, output, name):
    isolated = getattr(args, "trajectory_policy", False)
    path = base / f"{name}_suite.json"
    write_json(path, suite.model_dump(mode="json"))
    results = []
    for policy in policies:
        options = argparse.Namespace(
            suite=path, backend=args.backend, mock_fault=None, version=policy.policy_version,
            gpu_id=getattr(args, "gpu_id", None), data_root=args.data_root,
            llm_base_url=args.llm_base_url, llm_model=None, experience_retrieval=args.experience_retrieval and not isolated,
            compare_to=None, distilled_experiences=None if isolated else distilled, save_weights=False,
            comparison_kind="po_policy", output_dir=output, baseline_pool=getattr(args, "baseline_pool", None),
            parallel=getattr(args, "parallel", None))
        results.append(evaluate_suite(options, policy))
    return results


def save_suite_paths(root, suites):
    """Write separate role files unless explicitly replaying a shared suite."""
    paths = {}
    for role, suite in zip(("diagnosis", "selection", "final"), suites):
        if role == "selection" and suites[0] == suites[1]:
            paths[role] = paths["diagnosis"]
            continue
        name = "evolve" if role == "diagnosis" and suites[0] == suites[1] else role
        paths[role] = root / f"{name}_suite.json"
        write_json(paths[role], suite.model_dump(mode="json"))
    return paths


def evaluate_round(args, registry, study_id, index, parent, patch, suites, monitoring, distilled=None):
    round_id = uuid4().hex
    root = registry / "rounds" / round_id
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "patch.json", patch.model_dump(mode="json"))
    write_json(root / "parent_policy.json", parent.model_dump(mode="json"))
    write_json(root / "candidate_policy.json", patch.changes.model_dump(mode="json"))
    suite_paths = save_suite_paths(root, suites)
    if monitoring:
        write_json(root / "monitoring_suite.json", monitoring.model_dump(mode="json"))

    common = dict(suite=suite_paths["selection"], backend=args.backend, mock_fault=None,
                  gpu_id=getattr(args, "gpu_id", None),
                  data_root=args.data_root, llm_base_url=args.llm_base_url, llm_model=None,
                  experience_retrieval=args.experience_retrieval, compare_to=None,
                  distilled_experiences=distilled, save_weights=getattr(args, "save_weights", False),
                  comparison_kind="po_policy", output_dir=root / "evaluations", baseline_pool=BaselinePool())
    reference, reference_dir = evaluate_suite(argparse.Namespace(**common, version=parent.policy_version), parent)
    candidate, candidate_dir = evaluate_suite(
        argparse.Namespace(**common, version=patch.changes.policy_version), patch.changes)
    decision = select(patch, reference, candidate, shared_evolve=suites[0] == suites[1])
    audit_activation(decision, parent, patch.changes, candidate["cases"])
    case_rows = reference["cases"] + candidate["cases"]
    decision.update(round_id=round_id, study_id=study_id, round_index=index, backend=args.backend,
                    policy_rule=patch.rule, selection_suite_sha256=patch.selection_suite_sha256,
                    train_calls=sum(case["train_attempts"] for case in case_rows),
                    any_case_completed=any(case["completed"] for case in case_rows),
                    reference_report=reference_dir.relative_to(root).as_posix() + "/report.json",
                    candidate_report=candidate_dir.relative_to(root).as_posix() + "/report.json")
    try:
        save_comparison(reference_dir / "report.json", candidate, root, "po_policy")
    except ValueError as error:
        decision["comparison_error"] = str(error)
    decision["repeated_po_trials"] = {
        "reference": sum(count_repeated_trials(row) for row in reference["cases"]),
        "candidate": sum(count_repeated_trials(row) for row in candidate["cases"]),
    }
    if monitoring:
        decision["monitoring"] = {
            "suite_sha256": digest_json(monitoring.model_dump(mode="json")),
            "max_mean_validation_drop": args.rollback_drop,
            "max_case_validation_drop": getattr(args, "rollback_case_drop", 0.05),
            "higher_is_better": monitoring.higher_is_better,
            "experience_retrieval": args.experience_retrieval,
        }
    if getattr(args, "fork_audit", False) and all(row["status"] == "done" for row in case_rows):
        from .fork_audit import audit
        result = audit(argparse.Namespace(**common), suites[1], reference, parent, patch.changes, root)
        decision["fork_audit"] = result["summary"]
        decision["train_calls"] += result["summary"]["logical_trials"]
    current = commit_decision(registry, patch, decision)
    write_json(root / "decision.json", decision)
    write_json(root / "retained_policy.json", current.model_dump(mode="json"))
    return root, decision


def select_for_competition(parent, candidates, audit, states, higher_is_better):
    """Keep qualified proposals and at most one under-supported proposal per round."""
    from .crr import triggered
    from .policy_replay import allows, resolve_at, signature

    records = {r["patch_id"]: r for r in audit["candidates"] if "patch_id" in r}
    pool = []
    strong = []
    excluded = {"policy_version", "parent_policy_version", "patch_id", "system_guidance",
                "tool_description_hint", "rules"}
    for patch in candidates:
        record = records[patch.patch_id]
        final = patch.feedback["execution_review"]["final"]
        # Memory conflicts and insufficient replay support are never promotable via the exploration slot.
        record["memory_conflict_risk"] = "memory_conflict" in final.get("issues", [])
        if crr.promotable_review(final):
            final["admission"] = "qualified"
            record["admission"] = "qualified"
            strong.append(patch)
            continue
        policy = patch.changes
        seeds = set()
        lost = 0
        for ctx in states:
            if (ctx.get("seed") is None or ctx.get("retrieval_enabled") or ctx.get("rule_state", {}).get("assigned")
                    or not triggered(parent, policy, ctx)):
                continue
            seeds.add(ctx["seed"])
            edit = ctx.get("edit")
            delta = edit.get("validation_delta") if edit else None
            if delta is None or delta * (1 if higher_is_better else -1) <= 0:
                continue
            data = ctx["rule_state"]
            edit = dict(edit, cited=ctx.get("cited", []))
            if (allows(signature(resolve_at(parent, ctx), ctx), edit, data)
                    and not allows(signature(resolve_at(policy, ctx), ctx), edit, data)):
                lost += 1
        fields = sorted(k for k in type(policy).model_fields if k not in excluded
                        and getattr(policy, k) != getattr(parent, k))
        record["exploration_score"] = dict(covered_seeds=sorted(seeds), excluded_improvements=lost,
                                           structured_fields=fields)
        pool.append(((len(seeds), -lost, len(fields), -record["slot"]), patch))

    pool.sort(key=lambda item: item[0], reverse=True)
    for rank, (_, patch) in enumerate(pool, 1):
        record = records[patch.patch_id]
        record["exploration_rank"] = rank
        if rank == 1:
            record["admission"] = "exploration"
            patch.feedback["execution_review"]["final"]["admission"] = "exploration"
            record["validation_status"] = "pending_validation"
        else:
            record.update(status="screened_out", reason="Another proposal ranked higher for the exploration slot.")
    audit["exploration_patch_id"] = pool[0][1].patch_id if pool else None
    audit["qualified_count"] = len(strong)
    if pool:
        strong.append(pool[0][1])
    return strong


def competition_round(comparer, registry, study_id, index, parent, candidates, suite, distilled, audit, remaining,
                      prepared_reference=None):
    start = comparer.used
    result = comparer.compete(parent, candidates, distilled, index, remaining,
                              **({"prepared_reference": prepared_reference} if prepared_reference else {}))
    audit["competition"] = result
    audit["train_calls"] = comparer.used - start
    records = {r["patch_id"]: r for r in audit["candidates"] if "patch_id" in r}
    winner = result["winner"] or result.get("diagnostic_leader")
    for candidate in candidates:
        key = candidate.patch_id
        score = result["competition"].get(key)
        if score is None:
            continue
        # A runner-up may be proposed again. An idea that did not beat the reference may not.
        status = ("selected" if key == result["winner"] else "invalid" if not score["complete"]
                  else "not_confirmed" if score["mean_gain"] > 0 else "not_improved")
        if key in result.get("pending_validation", []) and "promotion_outcome" in result:
            status = "pending"
        records[key].update(status=status, competition=score)
        if key != winner:
            append_sim_entry(registry, candidate, dict(
                study_id=study_id, round_index=index, acceptance_status=status,
                reasons=score["errors"] or result.get("promotion_screen", {}).get(key, {}).get("reasons") or [
                    "Another policy ranked first in complete searches." if status == "not_confirmed"
                    else "No mean gain over the reference."],
                mean_validation_gain=score["mean_gain"], full_search=score,
                cases=[dict(validation_gain=p["gain"]) for p in score["pairs"]]), suite)
    if not winner:
        return None
    patch = next(c for c in candidates if c.patch_id == winner)
    round_id = uuid4().hex
    root = registry / "rounds" / round_id
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "patch.json", patch.model_dump(mode="json"))
    write_json(root / "parent_policy.json", parent.model_dump(mode="json"))
    write_json(root / "candidate_policy.json", patch.changes.model_dump(mode="json"))
    write_json(root / "competition.json", result)
    check = result.get("recheck", {})
    status = "accepted" if result["accepted"] else "rejected"
    if result.get("promotion_outcome", "").startswith("Pending"):
        status = "pending"
    decision = dict(comparison="crr", round_id=round_id, study_id=study_id, round_index=index,
                    backend="real", patch_id=winner, policy_rule=patch.rule,
                    selection_suite_sha256=patch.selection_suite_sha256,
                    candidate_policy_version=patch.changes.policy_version, parent_policy_version=parent.policy_version,
                    candidate_evaluation_id=round_id, acceptance_status=status,
                    reasons=result["reasons"], mean_validation_gain=check.get("mean_gain"),
                    competition=result["competition"], full_search=check, budget_spent=result["budget_spent"],
                    **({"promotion_outcome": result["promotion_outcome"]} if "promotion_outcome" in result else {}),
                    pending_validation=result.get("pending_validation", []),
                    recheck_skipped=result.get("recheck_skipped", False),
                    promotion_screen=result.get("promotion_screen", {}),
                    pooled=check.get("pooled"),
                    cases=[dict(case_id=str(p["seed"]), validation_gain=p["gain"]) for p in check.get("pairs", [])],
                    any_case_completed=True, train_calls=audit["train_calls"])
    if check:
        cases = comparer.completed_rollouts[-1][2]["cases"]
        decision["policy_activation"] = policy_activation(parent, patch.changes, cases)
    current = commit_decision(registry, patch, decision)
    write_json(root / "decision.json", decision)
    write_json(root / "retained_policy.json", current.model_dump(mode="json"))
    append_sim_entry(registry, patch, decision, suite)
    return patch, root, decision


def run_controls(comparer, controls, parent, criteria, suite, distilled, output, remaining):
    """Check that the comparison accepts a known better policy and rejects an unchanged one."""
    rows = []
    for index, control in enumerate(controls, 1):
        start = comparer.used
        changes = OptimizerPolicy.model_validate({
            **parent.model_dump(), **normalize_edits(parent, control["changes"]),
            "policy_version": "control-" + control["name"], "parent_policy_version": parent.policy_version,
            "patch_id": "control-" + control["name"]})
        patch = PolicyPatch(patch_id="control-" + control["name"], parent_policy_version=parent.policy_version,
                            reason="Control policy.", changes=changes, expected_effect=control["expected"],
                            validation_criteria=criteria, rule="llm_proposal", parent_policy=parent,
                            selection_suite_sha256=digest_json(suite.model_dump(mode="json")))
        result = comparer.compete(parent, [patch], distilled, index, remaining - start)
        actual = "accepted" if result["accepted"] else "rejected"
        rows.append(dict(name=control["name"], expected=control["expected"], actual=actual,
                         matches=actual == control["expected"], train_calls=comparer.used - start,
                         confirmation=result))
        write_json(output / "controls.json", rows)
        print(f"Control {control['name']}: expected {control['expected']}, got {actual}. {result['reasons']}", flush=True)
    return rows


def prior_feedback(registry):
    path = registry / "registry.json"
    if not path.is_file():
        return []
    history = []
    for item in read_json(path)["decisions"]:
        if item.get("any_case_completed") is False:
            continue
        if "selection_suite_sha256" not in item:
            round_id = item.get("round_id")
            old_patch = registry / "rounds" / round_id / "patch.json" if round_id else None
            if old_patch is None or not old_patch.is_file():
                continue
            item = {**item, "selection_suite_sha256": read_json(old_patch)["selection_suite_sha256"],
                    "policy_rule": "single_change"}
        history.append({key: item.get(key) for key in (
            "round_id", "patch_id", "parent_policy_version", "policy_rule",
            "selection_suite_sha256", "acceptance_status")})
    return history


def evidence_rows(directories):
    """Read diagnosis evidence, including accepted evaluations on a shared evolve set."""
    reports = [directory / "report.json" for directory in directories]
    rows = report_runs(reports, []) if reports else []
    if any(row["suite_purpose"] != "diagnosis" for row in rows):
        raise ValueError("Evolution evidence must come from the diagnosis suite.")
    return rows


def evidence_cost(suite):
    return len(suite.cases) * (1 + (2 if suite.mode == "joint" else 1) * suite.budget.stage_turns)


def refresh_diagnosis(initial, rows, output, index):
    """Merge newly recurring findings after the initial ones so earlier patch choices stay reproducible."""
    fresh = agent_report(identify_patterns(rows)) if rows else DiagnosticReport(schema_version=1, findings=[])
    known = {finding.diagnostic_id for finding in initial.findings}
    added = [finding for finding in fresh.findings if finding.diagnostic_id not in known]
    merged = DiagnosticReport(schema_version=1, findings=[*initial.findings, *added])
    path = output / f"diagnosis_round_{index}.json"
    write_json(path, merged.model_dump(mode="json"))
    return merged, {"status": "refreshed", "path": str(path), "decisions": len(rows),
                    "new_finding_ids": [finding.diagnostic_id for finding in added],
                    "total_findings": len(merged.findings)}


def write_back(initial, rows, args, llm_model, output, index, trajectories=None, synthesis=None):
    """Distill this study's diagnosis runs, gate them, and merge with the initial gated catalog."""
    min_gain = getattr(args, "writeback_min_gain", None)
    adaptive = min_gain is None
    if min_gain is not None and min_gain < 0:
        min_gain = None
    config = {"llm_model": llm_model, "allowed_quality": args.writeback_quality, "min_mean_abs_gain": min_gain}
    config["adaptive"] = adaptive
    rows = list(trajectories.experience_rows() if trajectories is not None else rows)
    # Rebuild pooled directions from the complete exact-action archive on every write.
    exact = [e for e in initial if "directions" not in e.action]
    combined = merge(exact, distill(rows, keep_ties=trajectories is not None))
    if trajectories is not None:
        from .lessons import directional_rules, general_rules
        derived = [*directional_rules(combined), *general_rules(combined)]
        if getattr(args, "v295", False):
            from .lessons import pooled_actions
            pooled, warnings = pooled_actions(combined, llm_model)
            config["action_warnings"] = warnings
            derived.extend(pooled)
        combined.extend(derived)
        usage = trajectories.experience_usage(update_reliability=getattr(args, "trajectory_policy", False),
                                               catalog=combined)
        for entry in combined:
            entry.usage = usage.get(entry.experience_id, {})
    from .writeback import validation_noise
    noise = validation_noise(rows)
    config["same_config_noise"] = noise
    if synthesis:
        from .lessons import summarize
        model, endpoint, options = synthesis
        config["synthesis"] = summarize(combined, model, endpoint, options, output, index)
    accepted, rejected = gate(combined, llm_model=llm_model, noise=noise,
                              allowed_quality=args.writeback_quality, min_mean_abs_gain=min_gain, adaptive=adaptive)
    config["grade_counts"] = {grade: sum(e.evidence_grade == grade for e in combined)
                              for grade in ("A", "B", "C")}
    path = output / f"online_experiences_round_{index}.json"
    write_json(path.with_suffix(".evidence.json"),
               [rule.model_dump(mode="json") for rule in combined])
    write_gated(path, accepted, rejected, config, [f"study through round {index}"])
    return path, {"status": "written", "source_runs": len({r["run_id"] for r in rows}), "path": str(path), "admitted": len(accepted),
                  "rejected": len(rejected), "catalog_size": len(accepted)}


def shadow_memory(rollout, *, trajectories, args, initial, study, index, output, frozen):
    """Re-run the real gate on an isolated copy with exactly one additional arm."""
    shadow = copy(trajectories)
    with TemporaryDirectory(dir=output, prefix="shadow-") as folder:
        shadow.path = Path(folder) / "memory.db"
        with closing(sqlite3.connect(trajectories.path)) as source, closing(sqlite3.connect(shadow.path)) as target:
            source.backup(target)
        shadow.record_rollouts([rollout], study, index, None, False, [])
        # No language synthesis during scoring. It runs once on the real combined write-back.
        path, _ = write_back(initial, [], args, trajectories.suite.llm_model, Path(folder), index, shadow)
        entries = read_json(path.with_suffix(".evidence.json"))
    previous = {entry.experience_id: entry for entry in frozen}
    counts = dict(verified=0, upgraded=0, discovered=0, contradicted=0, resolved=0)
    for item in entries:
        key = item["experience_id"]
        old = previous.get(key)
        usage = item["usage"]
        grade = item["evidence_grade"]
        if old:
            counts["verified"] += max(0, usage.get("verification_count", 0) - old.usage.get("verification_count", 0))
            counts["upgraded"] += int(old.evidence_grade == "B" and grade == "A")
            counts["contradicted"] += int(grade == "C" and bool(item["counterexamples"]))
            counts["resolved"] += int(old.usage.get("positive_suspended", False)
                                      and not usage.get("positive_suspended") and grade in ("A", "B"))
        elif grade in ("A", "B") and item["action"].get("changes"):
            counts["discovered"] += 1
    return counts


def screen_round_candidates(parent, candidates, records):
    """Rank validated patches using diagnosis evidence before allocating any training."""
    if not candidates:
        return None
    by_id = {record["patch_id"]: record for record in records if "patch_id" in record}
    for patch in candidates:
        # patch.diagnostic is set only when the proposal cited a finding.
        finding = patch.diagnostic if patch.diagnostic and patch.diagnostic.evidence else None
        by_id[patch.patch_id]["priority"] = [
            finding.supporting_partitions if finding else 0,
            -finding.counterexample_count if finding else 0,
            finding.observation_count if finding else 0,
            -len(policy_diff(parent, patch.changes)),
        ]
    ranked = sorted(candidates, key=lambda patch: by_id[patch.patch_id]["priority"], reverse=True)
    for rank, patch in enumerate(ranked, 1):
        by_id[patch.patch_id].update(
            rank=rank, status="selected" if rank == 1 else "screened_out",
            reason=None if rank == 1 else "Ranked below the sole training slot by cited diagnostic support, "
            "counterexamples, observation count, edit size, and proposal order.",
        )
    return ranked[0]


def pilot_suite(diagnosis, index):
    """Use two independent screen seeds on the diagnosis cohort for nested studies."""
    if diagnosis.purpose != "diagnosis":
        raise ValueError("Pilot screening requires diagnosis data.")
    cases = diagnosis.cases
    updates = {"epochs": 1}
    if diagnosis.model == "MulT-TTE":
        from eval_harness.porto import protocol, tier_for
        updates = protocol()[tier_for(diagnosis)]["screen"]
        updates["epochs"] = min(updates["epochs"], diagnosis.budget.epochs)
    if diagnosis.model in ("TrajBERT", "TrajGPT", "DSTPP", "GETNext", "S2TUL", "TrajCL", "MHSA", "STHR", "MM-STGED", "MobilityGPT", "VOLUNTEER", "CACSR", "MMTEC"):
        # Use the calibrated model budget, retaining early stopping and explicit smaller caps.
        budget = diagnosis.budget
        from harness.budgets import budget_for
        plan = budget_for(diagnosis.model, diagnosis.dataset)
        updates = dict(epochs=min(plan.screen_epochs, budget.epochs),
                       stage_turns=min(plan.screen_turns, budget.stage_turns))
        from harness.cohorts import USERS, user_budget
        if diagnosis.model in USERS or diagnosis.model == "VOLUNTEER":
            count = budget.sample_users or (1000 if diagnosis.model == "VOLUNTEER" else user_budget(diagnosis.dataset))
            updates["sample_users"] = max(1, count // 4)
        if plan.screen_samples is not None:
            updates["sample_sequences"] = min(plan.screen_samples, budget.sample_sequences or plan.screen_samples)
    elif diagnosis.model != "MulT-TTE":
        updates = {**updates, "early_stopping_patience": None}
    if diagnosis.screen_turns is not None:
        updates["stage_turns"] = diagnosis.screen_turns
    elif "stage_turns" in updates:
        updates["stage_turns"] = min(updates["stage_turns"], diagnosis.budget.stage_turns)
    if (diagnosis.model in ("TrajBERT", "TrajGPT", "MulT-TTE", "DSTPP", "GETNext", "S2TUL", "TrajCL", "MHSA", "STHR", "MM-STGED", "MobilityGPT", "VOLUNTEER", "CACSR", "MMTEC")
            and len({c.partition.sha256 for c in cases}) == 1):
        return diagnosis.model_copy(update={
            "cases": [cases[0].model_copy(update={"seed": seed, "case_id": f"screen-0-{seed}"})
                      for seed in (20, 21)],
            "budget": diagnosis.budget.model_copy(update=updates),
        })
    if len({c.partition.sha256 for c in cases}) == 4:
        groups = {}
        for case in cases:
            groups.setdefault(case.partition.sha256, []).append(case)
        cohorts = list(groups.values())
        pairs = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))
        pair = pairs[(index - 1) % len(pairs)]
        return diagnosis.model_copy(update={
            "cases": [cohorts[i][((index - 1) // 2) % len(cohorts[i])] for i in pair],
            "budget": diagnosis.budget.model_copy(update=updates),
        })
    offset = (index - 1) % len(cases)
    unique = {}
    for case in cases[offset:] + cases[:offset]:
        unique.setdefault(case.partition.sha256, case)
    return diagnosis.model_copy(update={
        "cases": list(unique.values())[:2],
        "budget": diagnosis.budget.model_copy(update=updates),
    })


def pareto_front(scores):
    return {key for key, values in scores.items() if not any(
        all(x >= y for x, y in zip(other, values)) and any(x > y for x, y in zip(other, values))
        for other in scores.values())}


def measured_screen(args, output, suite, candidates, distilled, audit, index, parent=None):
    audit["screen_budget"] = suite.budget.model_dump(mode="json")
    records = {r["patch_id"]: r for r in audit["candidates"] if "patch_id" in r}
    scores = {}
    used = 0
    if args is not None:
        args = argparse.Namespace(**{**vars(args), "baseline_pool": BaselinePool()})
    runs = [(p.patch_id, p.changes) for p in candidates]
    if parent is not None:
        records["reference"] = audit["reference"] = {"policy": parent.policy_version}
        runs.insert(0, ("reference", parent))
    for key, policy in runs:
        record = records[key]
        ((report, directory),) = run_block(
            args, output, suite, (policy,), distilled, output / "pilots", f"pilot_{index}")
        calls = sum(c["train_attempts"] for c in report["cases"])
        used += calls
        record.update(pilot_report=str(directory / "report.json"), pilot_train_calls=calls,
                      pilot_search_cost=calls + sum(bool(c.get("baseline_reused")) for c in report["cases"]),
                      status="screened_out", reason="Incomplete or invalid diagnosis pilot.")
        rows = {c["case_id"]: c for c in report["cases"]}
        if (report["suite_purpose"] != "diagnosis" or
                report["suite_config_sha256"] != digest_json(suite.model_dump(mode="json")) or
                len(rows) != len(report["cases"]) or set(rows) != {c.case_id for c in suite.cases} or
                any(c["status"] != "done" or
                    (c["training_failures"] and not any(t["status"] == "success"
                                                       for t in c.get("po_trials", []))) or
                    any(v is None or not isfinite(v) for v in (c["validation"], c["baseline_validation"]))
                    for c in rows.values())):
            continue
        sign = 1 if suite.higher_is_better else -1
        gains = [sign * (rows[c.case_id]["validation"] - rows[c.case_id]["baseline_validation"])
                 for c in suite.cases]
        scores[key] = gains
        record.update(pilot_gains=gains, reason="Dominated on diagnosis cases.")
    if parent is not None:
        ref = scores.pop("reference", None)
        if ref is None:
            audit.update(pilot_train_calls=used, screen_result="invalid_reference")
            return None
        records["reference"].update(status="reference", reason=None)
        for key, gains in scores.items():
            scores[key] = [v - r for v, r in zip(gains, ref)]
            records[key]["net_vs_reference"] = scores[key]
        if scores and max(map(mean, scores.values())) <= 0:
            audit["screen_result"] = "no_pilot_improvement"
            for key in scores:
                records[key]["reason"] = "No positive mean gain over Reference."
            scores.clear()
    front = pareto_front(scores)
    audit.update(pilot_train_calls=used, pareto_front=sorted(front),
                 pilot_cases=[c.case_id for c in suite.cases])

    def priority(key):
        return (key in front, mean(scores[key]), min(scores[key]), -records[key]["pilot_search_cost"])

    ranked = sorted(scores, key=priority, reverse=True)
    for rank, key in enumerate(ranked, 1):
        records[key].update(rank=rank, on_front=key in front)
        if key in front:
            records[key]["reason"] = "Lower priority by mean gain, worst gain, training cost or slot."
    if not ranked:
        return None
    records[ranked[0]].update(status="selected", reason=None)
    return next(p for p in candidates if p.patch_id == ranked[0])


def cycle(args):
    suites = [Suite.model_validate_json(path.read_text(encoding="utf-8"))
              for path in (args.diagnosis_suite, args.selection_suite, args.final_suite)]
    monitor = Suite.model_validate_json(args.monitoring_suite.read_text(encoding="utf-8")) if args.monitoring_suite else None
    check_suite_roles(*suites, monitor)
    selection = suites[1]
    if suites[0].purpose is None and args.diagnosis_suite.resolve() == DEFAULT_SUITE.resolve():
        suites[0] = suites[0].model_copy(update={"purpose": "diagnosis"})
    pilot_base = selection.model_copy(update={"cases": suites[0].cases, "purpose": suites[0].purpose,
                                              "suite_id": suites[0].suite_id + "-screen"})
    report = DiagnosticReport.model_validate_json(args.diagnosis_report.read_text(encoding="utf-8"))
    stage_count = 2 if selection.mode == "joint" else 1
    per_round = 2 * len(selection.cases) * (1 + stage_count * selection.budget.stage_turns)
    refresh = getattr(args, "refresh_diagnosis", True)
    auto_writeback = getattr(args, "auto_writeback", False)
    proposer_arg = getattr(args, "proposer", "auto")
    proposer_mode = ("llm" if args.backend == "real" else "rule") if proposer_arg == "auto" else proposer_arg
    collect_evidence = refresh or auto_writeback or proposer_mode == "llm"
    shared_evolve = suites[0] == selection
    per_evidence = evidence_cost(suites[0]) if collect_evidence and not shared_evolve else 0
    registry = args.output_dir.resolve() / args.backend
    study_id = uuid4().hex
    output = registry / "studies" / study_id
    output.mkdir(parents=True, exist_ok=False)
    use_feedback = getattr(args, "feedback", True)
    distilled = getattr(args, "distilled_experiences", None)
    candidate_count = getattr(args, "candidates_per_round", None)
    if candidate_count is None:
        candidate_count = DEFAULT_CANDIDATES_PER_ROUND if args.backend == "real" and proposer_mode == "llm" else 1
    if candidate_count > 1 and proposer_mode != "llm":
        raise ValueError("Multiple candidates per round require the LLM proposer.")
    targeted = getattr(args, "targeted", args.backend == "real" and proposer_mode == "llm")
    pilot_budget = (candidate_count + int(targeted)) * evidence_cost(pilot_suite(pilot_base, 1)) if candidate_count > 1 else 0
    if getattr(args, "fork_audit", False):
        from eval_harness.sequence import nested_validation
        if (args.backend != "real" or selection.mode != "po" or selection.purpose not in ("diagnosis", "policy_selection")
                or not (selection.model == "MulT-TTE" or nested_validation(selection))):
            raise ValueError("--fork-audit requires a real nested PO validation suite.")
        per_round += 2 * len(selection.cases) * selection.budget.stage_turns
    comparison = getattr(args, "comparison", "full")
    v29 = getattr(args, "v29", False)
    v1 = getattr(args, "trajectory_policy", False)
    if v29:
        candidate_count = 3
    elif v1:
        from .policy_evidence import ROLES
        candidate_count = len(ROLES)
    if v1 and (comparison != "crr" or proposer_mode != "llm" or not use_feedback):
        raise ValueError("Trajectory policy learning requires CRR and LLM feedback.")
    if comparison == "crr":
        from eval_harness.sequence import nested_validation
        if (args.backend != "real" or selection.mode != "po" or not shared_evolve or not targeted
                or not (selection.model == "MulT-TTE" or nested_validation(selection))
                or getattr(args, "initial_evaluation", None) is None or getattr(args, "baseline_pool", None) is None):
            raise ValueError("Full-search competition requires a real nested PO study with its diagnosis evaluation.")
        args.rounds = min(args.rounds, crr.MAX_ROUNDS)
        turns = selection.budget.stage_turns
        pilot_budget, per_round = 0, crr.round_budget(turns, candidate_count)
        if not v29:
            per_round += crr.competition_cost(turns, 0)
    per_round += pilot_budget
    limit = args.max_train_calls if args.max_train_calls is not None else args.rounds * (per_round + per_evidence)
    max_edits = getattr(args, "max_policy_edits", DEFAULT_MAX_POLICY_EDITS)
    proposer_model = getattr(args, "proposer_model", None) or selection.llm_model
    proposer_base_url = getattr(args, "proposer_base_url", None) or args.llm_base_url
    if (distilled is not None or auto_writeback) and not args.experience_retrieval:
        raise ValueError("Experience write-back requires --experience-retrieval.")
    initial_report = report
    initial_experiences = read_gated(distilled) if distilled is not None else []
    archive = getattr(args, "evidence_archive", None)
    if archive and archive.is_file():
        from harness.experience import DistilledExperience
        # Offline evidence is re-gated at write-back and never passed directly to the optimizer.
        initial_experiences = merge(initial_experiences, (
            DistilledExperience.model_validate(raw).require_diagnosis() for raw in read_json(archive)))
    sibling_traces = args.diagnosis_report.with_name("trajectories.jsonl")
    initial_trace_rows = [
        row for row in (read_jsonl(sibling_traces) if sibling_traces.is_file() else [])
        if row.get("suite_purpose") == "diagnosis"
    ]
    criteria = getattr(args, "resolved_criteria", None)
    if criteria is None and not v29:
        # Diagnosis traces contain multiple decisions for each case.
        by_case = {row["case_id"]: row for row in initial_trace_rows}
        criteria = Gate.for_model(selection.model).resolve(
            by_case.get(case.case_id, {}) for case in suites[0].cases
        )
    if v1 and not v29 and selection.model == "MHSA":
        criteria = criteria.model_copy(update={"min_mean_net_validation_gain": crr.MHSA_MIN_GAIN})
    trajectories = None
    initial_path = getattr(args, "initial_evaluation", None)
    if (shared_evolve or targeted) and initial_path is None and initial_trace_rows:
        # Standalone cycles can also reuse a diagnosis exported from a single evaluation.
        roots = {Path(r["run_dir"]).parents[2] for r in initial_trace_rows if r.get("run_dir")}
        if len(roots) == 1:
            report_path = roots.pop() / "report.json"
            if report_path.is_file():
                initial_path = report_path
    if initial_path:
        trajectories = TrajectoryMemory(registry / "trajectories.sqlite3", suites[0],
                                        read_json(initial_path))
        trajectories.config_evidence = v1
        active_evaluation = trajectories.record(initial_path, study_id, 0, "initial")
        for branch_path in getattr(args, "initial_branches", ()):
            trajectories.record(branch_path, study_id, 0, read_json(branch_path)["initial_branch"])
    comparer = None
    if comparison == "crr":
        comparer = crr.Comparer(argparse.Namespace(
            trajectory_policy=v1, v29=v29,
            policy_min_gain=None if v29 else criteria.min_mean_net_validation_gain,
            backend=args.backend, gpu_id=getattr(args, "gpu_id", None), data_root=args.data_root,
            llm_base_url=args.llm_base_url, experience_retrieval=args.experience_retrieval,
            baseline_pool=args.baseline_pool, parallel=getattr(args, "parallel", None)), selection, output / "searches", read_json(initial_path))
    limits = TokenBudget.from_options(selection.llm_extra_body)
    synthesis = None
    options = None
    if comparer and proposer_mode == "llm" and args.backend == "real":
        options = selection.llm_extra_body if proposer_model == selection.llm_model else {"token_budget": limits.model_dump()}
        synthesis = (proposer_model, proposer_base_url, options)
    latest_trace_rows = list(initial_trace_rows)
    recent_failures = None
    evidence_dirs = []
    rejection_history = []
    summary = {"targeted": targeted, "study_id": study_id, "backend": args.backend, "max_rounds": args.rounds,
               "proposer_mode": proposer_mode, "proposer_model": proposer_model if proposer_mode == "llm" else None,
               "token_budget": limits.model_dump(),
               "proposer_max_tokens": limits.proposer_max_tokens if proposer_mode == "llm" else None,
               "use_feedback": use_feedback, "refresh_diagnosis": refresh, "auto_writeback": auto_writeback,
               "initial_distilled_experiences": str(distilled) if distilled is not None else None,
               "max_train_calls": limit, "reserved_train_calls_per_round": per_round,
               "evidence_source": "accepted_evolve_report" if shared_evolve else "diagnosis_suite",
               "evidence_train_calls_per_accepted_round": per_evidence,
               "max_consecutive_rejections": args.max_consecutive_rejections, "remaining_train_calls": limit,
               "stop_reason": "interrupted", "rounds": [], "candidate_audits": [],
               "candidates_per_round": candidate_count, "max_evaluated_candidates_per_round": candidate_count if comparer else 1,
               "max_policy_edits": max_edits, "pilot_budget_per_round": pilot_budget, "comparison": comparison,
               **({"competition_settings": crr.settings(comparer.options.policy_min_gain, mhsa=v1 and not v29 and selection.model == "MHSA", v29=v29)} if comparer else {})}
    rejections = stalls = 0
    if v1:
        summary.update(trajectory_policy="v29" if v29 else "v1", search_retrieval=v29, normal_retrieval=True,
                       policy_config_evidence=trajectories.config_evidence, memory_comparisons=[])
        if auto_writeback and not getattr(args, "controls", None):
            # Build M0 from the diagnosis and its exploration branches before the first search.
            distilled, summary["initial_writeback"] = write_back(
                initial_experiences, initial_trace_rows, args, selection.llm_model, output, 0, trajectories, synthesis)
    if v29:
        from .frozen_evidence import grade_map, DEFAULT_MEMORY_TOKENS
        previous_grades = grade_map(initial_experiences) if initial_experiences else None
        summary.update(strategy_version="29.5" if getattr(args, "v295", False) else "29.4",
                       memory_token_budget=getattr(args, "memory_token_budget", None) or DEFAULT_MEMORY_TOKENS,
                       strategy_memory=str(registry / "strategy_memory.json"))
    round_results = []
    last_feedback = []
    write_json(output / "study.json", summary)
    if comparer and getattr(args, "controls", None):
        run_controls(comparer, args.controls, active_policy(registry), criteria, selection, distilled, output, limit)
        summary.update(stop_reason="controls_finished", remaining_train_calls=limit - comparer.used,
                       active_policy_version=active_policy(registry).policy_version)
        write_json(output / "study.json", summary)
        return output, summary
    def evidence_key(policy, catalog):
        if v1:
            return policy.policy_version
        items = [entry.prompt_item() for entry in read_gated(catalog)] if catalog else []
        return digest_json([policy.policy_version, items])

    searched_key = evidence_key(active_policy(registry), distilled) if comparer else None

    def observe(policy, index, audit, first):
        """Refresh the evidence with searches of the kept policy and the current memory."""
        nonlocal latest_trace_rows, recent_failures, report, active_evaluation, searched_key
        done, used = comparer.observe(policy, distilled, index, first)
        summary["remaining_train_calls"] -= used
        _, directory, evaluation = comparer.completed_rollouts[0]
        audit.update(observation_train_calls=used, observation=str(directory / "report.json"))
        if not done:
            return False
        trajectories.record_rollouts(comparer.completed_rollouts, study_id, index, None, False, [])
        active_evaluation, searched_key = evaluation["evaluation_id"], current_key
        evidence_dirs.append(directory)
        rows = evidence_rows(evidence_dirs)
        latest_trace_rows, recent_failures = [*rows, *initial_trace_rows], evidence_rows([directory])
        if refresh:
            report, audit["refresh"] = refresh_diagnosis(initial_report, rows, output, index)
        return True

    for index in range(1, args.rounds + 1):
        if comparer and stalls >= crr.PATIENCE:
            summary["stop_reason"] = "no_progress"
            break
        if summary["remaining_train_calls"] < (selection.budget.stage_turns + 1 if comparer else per_round):
            summary["stop_reason"] = "train_budget"
            break
        parent = active_policy(registry)
        history = prior_feedback(registry) if use_feedback else ()
        audit_path = output / f"round-{index:02d}-candidates.json"
        audit = {"round_index": index, "parent_policy_version": parent.policy_version,
                 "requested_candidates": candidate_count, "candidates": []}
        summary["candidate_audits"].append(audit_path.name)
        write_json(output / "study.json", summary)
        prepared_reference = None
        if v29:
            if summary["remaining_train_calls"] < per_round:
                summary["stop_reason"] = "train_budget"
                break
            frozen = comparer._freeze_memory(distilled)
            catalog = read_gated(frozen)
            comparer.shadow_memory = partial(shadow_memory, trajectories=trajectories, args=args,
                                             initial=initial_experiences, study=study_id, index=index,
                                             output=output, frozen=catalog)
            pair = dict(status="frozen", train_calls=0, catalog_size=len(catalog),
                        memory_sha256=crr.digest_file(frozen))
            audit["memory_comparison"] = pair
            summary["memory_comparisons"].append(pair)
        elif v1:
            catalog = read_gated(distilled) if distilled else []
            pair = dict(round_index=index, policy=parent.policy_version, catalog_size=len(catalog),
                        status="empty_memory", mean_gain=None, train_calls=0)
            if catalog or index > 1:
                if summary["remaining_train_calls"] < per_round:
                    summary["stop_reason"] = "train_budget"
                    break
                first = crr.ROLLOUT_SEED + (index - 1) * crr.SEEDS
                pair.update(comparer.memory_pair(parent, first, distilled))
                if not catalog and pair["complete"]:
                    pair.update(status="empty_memory", mean_gain=None)
                summary["remaining_train_calls"] -= pair["train_calls"]
            summary["memory_comparisons"].append(pair)
            audit["memory_comparison"] = pair
            write_json(output / f"memory_comparison_round_{index}.json", pair)
            write_json(audit_path, audit)
            if pair.get("complete") is False:
                summary["stop_reason"] = "evaluation_failed"
                break
            if pair.get("complete"):
                normal, prepared_reference = comparer.completed_rollouts
                trajectories.record_rollouts(comparer.completed_rollouts, study_id, index, None, False,
                                             pair["pairs"] if pair["status"] == "paired" else [])
                active_evaluation = prepared_reference[2]["evaluation_id"]
                audit.update(observation=str(normal[1] / "report.json"), observation_train_calls=pair["train_calls"])
                evidence_dirs.extend([normal[1], prepared_reference[1]])
                latest_trace_rows = [*evidence_rows(evidence_dirs), *initial_trace_rows]
            # Update from the just-observed behavior before the proposer sees the evidence.
            # The paired experiment used the immutable prior. Full synthesis still runs once, at round end.
            if auto_writeback:
                preview, audit["execution_writeback"] = write_back(
                    initial_experiences, latest_trace_rows, args, selection.llm_model,
                    output / "execution", index, trajectories)
                catalog = read_gated(preview)
        elif comparer and collect_evidence:
            current_key = evidence_key(parent, distilled)
            if current_key != searched_key and summary["remaining_train_calls"] >= per_round:
                if not observe(parent, index, audit, crr.PREVIEW_SEED):
                    summary["stop_reason"] = "evaluation_failed"
                    write_json(audit_path, audit)
                    break
        audit["max_policy_edits"] = max_edits
        candidates = []
        memory = None
        if selection.model == "MulT-TTE" and use_feedback and not v1:
            from .porto_learning import study_memory
            memory = study_memory(latest_trace_rows, rejection_history)
            audit["study_memory"] = memory
            write_json(output / f"study_memory_round_{index}.json", memory)
        if proposer_mode == "llm":
            diagnosis = None
            policy_evidence = None
            if v29:
                from . import co_evolution, strategy_learning
                from .policy_evidence import parameter_space
                payload, replay = co_evolution.evidence(
                    selection, parent, trajectories.groups(active_evaluation), catalog,
                    read_json(frozen)["gate"]["grade_counts"], round_results, parameter_space(selection.model),
                    previous_grades)
                previous_grades = grade_map(catalog)
                if getattr(args, "v295", False):
                    payload["memory_profile"]["summary"]["action_warnings"] = [
                        {k: row[k] for k in ("kind", "changes", "seeds", "zero_rate", "mean_abs_gain")}
                        for row in read_json(frozen)["gate"].get("action_warnings", [])[:8]]
                payload["memory_profile"]["token_budget"] = summary["memory_token_budget"]
                payload["memory_profile"]["sha256"] = pair["memory_sha256"]
                audit["memory_summary"] = payload["memory_profile"]["summary"]
                strategy_archive = strategy_learning.history(registry)
                payload["strategy_memory"] = strategy_archive[-9:]
                diagnosis = co_evolution.diagnose(payload, proposer_model, proposer_base_url, options,
                                                  output / "llm_calls.jsonl", index)
                write_json(output / f"strategy_diagnosis_round_{index}.json", diagnosis)
                audit["trajectory_diagnosis"] = diagnosis["status"]
                payload["strategy_diagnosis"] = diagnosis
                write_json(output / f"policy_evidence_round_{index}.json", payload)
                candidates = co_evolution.propose(payload, replay, parent, selection, criteria, proposer_model,
                                                  proposer_base_url, options, output / "llm_calls.jsonl", index, audit, strategy_archive)
                if "critic" in audit:
                    write_json(output / f"strategy_critic_round_{index}.json", audit["critic"])
                if crr.digest_file(frozen) != pair["memory_sha256"]:
                    raise ValueError("Frozen memory changed during proposal.")
                if len(candidates) != 3:
                    audit["incomplete_candidates"] = len(candidates)
                    candidates = []
            elif v1:
                from .policy_evidence import build_evidence
                from .proposer import model_parameter_groups
                groups = trajectories.groups(active_evaluation)
                history_states = trajectories.replay_states(groups, index)
                policy_evidence = build_evidence(groups,
                                                 model_parameter_groups(selection.model), selection.higher_is_better)
                from .policy_evidence import concrete_evidence, memory_pairs, parameter_space
                policy_evidence["parameter_space"] = parameter_space(selection.model)
                policy_evidence["config_examples"] = concrete_evidence(catalog, groups, selection.higher_is_better)
                policy_evidence["memory_effect"] = {k: pair[k] for k in ("status", "mean_gain", "catalog_size")}
                policy_evidence["memory_effect"]["pairs"] = memory_pairs(groups, index, catalog)
                from .policy_feedback import compact_feedback
                policy_evidence["hypothesis_feedback"] = compact_feedback(last_feedback)
                write_json(output / f"policy_evidence_round_{index}.json", policy_evidence)
                audit["trajectory_diagnosis"] = "with_configs"
            elif trajectories and use_feedback:
                stage = None
                if comparer:
                    previous = next((r["acceptance_status"] for r in summary["rounds"]
                                     if r["round_index"] == index - 1), "initial" if index == 1 else "no_decision")
                    stage = dict(previous=previous, results=list(round_results))
                diagnosis = diagnose_rollouts(
                    trajectories, active_evaluation, proposer_model, proposer_base_url,
                    selection.llm_extra_body if proposer_model == selection.llm_model else {
                        "token_budget": limits.model_dump()}, output, index, stage=stage)
                audit["trajectory_diagnosis"] = diagnosis["status"]
                if comparer:
                    audit["retrieval"] = diagnosis.get("summary", {}).get("retrieval", {})
                write_json(output / f"trajectory_diagnosis_round_{index}.json", diagnosis)
            sim_ledger = read_sim_ledger(registry) if use_feedback else ()
            if targeted and not shared_evolve:
                history = ()
                sim_ledger = [{**e, "observed_outcome": {"acceptance_status":
                               e.get("observed_outcome", {}).get("acceptance_status")}} for e in sim_ledger]
            gated_memory = None if v1 else proposer_memory(read_gated(distilled) if distilled else (), selection)
            audit["gated_long_term_memory"] = gated_memory
            states = crr.search_states(evidence_dirs[-1] if evidence_dirs else Path(initial_path).parent) if comparer else ()
            if v1:
                audit["replay_states"] = len(replay if v29 else history_states)
            legacy_slots = () if v29 else range(1, candidate_count + 1)
            for slot in legacy_slots:
                record = {"slot": slot, "status": "proposing", "attempts": []}
                if v1:
                    record["role"] = tuple(ROLES)[slot - 1]
                    policy_evidence["replay_overlap"] = audit.get("replay_overlap", [])
                audit["candidates"].append(record)
                try:
                    proposal = propose_with_llm(
                        report, selection, parent, criteria, history,
                        policy_evidence=policy_evidence,
                        sim_ledger=sim_ledger, trace_rows=latest_trace_rows, study_memory=memory,
                        failure_rows=recent_failures, search_states=states,
                        replay_states=history_states if v1 else None,
                        trajectory_diagnosis=diagnosis, gated_memory=gated_memory,
                        targeted=targeted, full_turns=comparer is not None, inherited_task=getattr(args, "inherited_task", False),
                        proposer_model=proposer_model, proposer_base_url=proposer_base_url,
                        round_candidates=candidates, audit=record["attempts"],
                        max_policy_edits=max_edits, llm_log=output / "llm_calls.jsonl",
                        llm_context={"round": index, "slot": slot},
                    )
                finally:
                    summary["outer_token_usage"] = outer_usage(output / "llm_calls.jsonl")
                    write_json(output / "study.json", summary)
                    write_json(audit_path, audit)
                if isinstance(proposal, str):
                    record.update(status=proposal)
                    if comparer:
                        continue
                    audit["action"] = proposal
                    break
                if proposal is None:
                    record.update(status="screened_out", reason="Pre-flight validation exhausted proposal retries.")
                    continue
                record.update(patch_id=proposal.patch_id, patch=proposal.model_dump(mode="json"))
                candidates.append(proposal)
                if v1:
                    from .policy_feedback import replay_overlap
                    audit["replay_overlap"] = replay_overlap(parent, candidates, states)
            if v1 and not v29 and candidates:
                candidates = select_for_competition(parent, candidates, audit, states, selection.higher_is_better)
                audit["replay_overlap"] = replay_overlap(parent, candidates, states)
            if comparer and not candidates:
                abstained = {c["status"] for c in audit["candidates"]} & {"COLLECT_EVIDENCE", "KEEP_POLICY"}
                if abstained:
                    audit["action"] = min(abstained)
        else:
            proposal = propose(report, selection, parent, criteria, history)
            if proposal is not None:
                candidates.append(proposal)
                audit["candidates"].append({"slot": 1, "patch_id": proposal.patch_id,
                                            "patch": proposal.model_dump(mode="json")})
        if comparer and not candidates and audit.get("action") != "COLLECT_EVIDENCE":
            stalls += 1
            if v29:
                audit.update(valid_candidates=audit.get("incomplete_candidates", 0), selected_patch_id=None)
                write_json(audit_path, audit)
                summary["outer_token_usage"] = outer_usage(output / "llm_calls.jsonl")
                if not summary["rounds"]:
                    summary["experience_writeback"] = dict(summary["initial_writeback"], round_index=0)
                continue
            if ("observation" in audit or v1) and auto_writeback:
                distilled, summary["experience_writeback"] = write_back(
                    initial_experiences, latest_trace_rows, args, selection.llm_model, output, index, trajectories, synthesis)
                summary["experience_writeback"]["round_index"] = index
            audit.update(valid_candidates=0, selected_patch_id=None)
            write_json(audit_path, audit)
            continue
        if audit.get("action") and not candidates:
            summary["stop_reason"] = "keep_policy"
            if audit["action"] == "COLLECT_EVIDENCE":
                if summary["remaining_train_calls"] < evidence_cost(suites[0]):
                    summary["stop_reason"] = "train_budget"
                else:
                    extra_suite = crr.evidence_suite(suites[0], index) if comparer else suites[0]
                    ((extra, directory),) = run_block(args, output, extra_suite, (parent,), distilled,
                                                      output / "evidence", f"supplement_{index}")
                    used = sum(c["train_attempts"] for c in extra["cases"])
                    summary["remaining_train_calls"] -= used
                    audit.update(supplement=str(directory / "report.json"), train_calls=used)
                    summary["stop_reason"] = "evaluation_failed"
                    if extra["cases"] and all(c["status"] == "done" for c in extra["cases"]):
                        evidence_dirs.append(directory)
                        rows = evidence_rows(evidence_dirs)
                        latest_trace_rows = [*rows, *initial_trace_rows]
                        report, audit["refresh"] = refresh_diagnosis(initial_report, rows, output, index)
                        if trajectories:
                            active_evaluation = trajectories.record(
                                directory / "report.json", study_id, index, "supplement", suite=extra_suite)
                        summary["stop_reason"] = "evidence_collected"
                        if comparer:
                            stalls += 1
                        if index < args.rounds:
                            write_json(audit_path, audit)
                            continue
            write_json(audit_path, audit)
            break
        if not comparer and candidate_count > 1 and not candidates:
            audit.update(valid_candidates=len(candidates), selected_patch_id=None)
            write_json(audit_path, audit)
            summary["stop_reason"] = "insufficient_distinct_candidates"
            break
        if comparer:
            tested = competition_round(comparer, registry, study_id, index, parent, candidates, selection,
                                       frozen if v29 else distilled, audit, summary["remaining_train_calls"], prepared_reference)
            patch = tested[0] if tested else None
            winner = patch.changes.policy_version if patch and audit["competition"]["winner"] else None
            accepted = bool(tested and tested[2]["acceptance_status"] == "accepted")
            recheck = audit["competition"].get("recheck", {})
            trajectories.record_rollouts(comparer.completed_rollouts[1:] if prepared_reference else comparer.completed_rollouts,
                                         study_id, index, winner, accepted,
                                         recheck.get("pairs", []))
            if v29:
                if tested:
                    audit["reflection"] = strategy_learning.reflect(
                        registry, output, study_id, index, trajectories.groups(active_evaluation), parent,
                        candidates, audit, tested[2], proposer_model, proposer_base_url, options, output / "llm_calls.jsonl")
                audit["hypothesis_feedback"] = [
                    dict(hypothesis=c.reason, policy=c.changes.policy_version,
                         pending=c.patch_id in audit["competition"].get("pending_validation", []),
                         screening=audit["competition"].get("promotion_screen", {}).get(c.patch_id, {}).get("outcome"),
                         competition=audit["competition"]["competition"].get(c.patch_id, {}).get("mean_gain"),
                         recheck=recheck.get("mean_gain") if c.changes.policy_version == winner else None)
                    for c in candidates]
            elif v1:
                from .policy_feedback import hypothesis_feedback
                last_feedback = hypothesis_feedback(trajectories.groups(active_evaluation), index, parent,
                                                    candidates, audit["competition"])
                audit["hypothesis_feedback"] = last_feedback
            round_results.append(dict(round_index=index, winner=winner, accepted=accepted,
                                      hypotheses=audit.get("hypothesis_feedback", []) if v29 else [],
                                      promotion_outcome=audit["competition"].get("promotion_outcome"),
                                      competition={c.changes.policy_version: {
                                          k: v for k, v in audit["competition"]["competition"].get(c.patch_id, {}).items()
                                          if k in ("mean_gain", "standard_error", "wins", "changed_seeds", "efficiency_gain", "memory_delta")}
                                          for c in candidates},
                                      policies={c.changes.policy_version: policy_diff(parent, c.changes) for c in candidates},
                                      reasons=tested[2]["reasons"] if tested else audit["competition"]["reasons"],
                                      rc_summary={k: v for k, v in recheck.items() if k != "pairs"},
                                      recheck=[{k: v for k, v in pair.items() if not k.endswith("_run")}
                                               for pair in recheck.get("pairs", [])]))
        elif pilot_budget:
            patch = measured_screen(args, output, pilot_suite(pilot_base, index), candidates, distilled, audit, index, parent if targeted else None)
            summary["remaining_train_calls"] -= audit["pilot_train_calls"]
        else:
            patch = screen_round_candidates(parent, candidates, audit["candidates"])
        audit.update(valid_candidates=len(candidates), selected_patch_id=(audit["competition"]["winner"] if comparer
                                                                     else patch.patch_id if patch else None))
        write_json(audit_path, audit)
        if patch is None and comparer:
            summary["remaining_train_calls"] -= audit["train_calls"]
            summary["stop_reason"] = "train_budget" if audit["competition"]["budget_spent"] else "evaluation_failed"
            break
        if patch is None:
            summary["stop_reason"] = "evaluation_failed" if pilot_budget else "no_new_candidate"
            if audit.get("screen_result") == "no_pilot_improvement":
                summary["stop_reason"] = "no_pilot_improvement"
            break
        if comparer:
            _, root, decision = tested
        else:
            root, decision = evaluate_round(args, registry, study_id, index, parent, patch, suites, monitor, distilled)
        if trajectories and shared_evolve and not comparer:
            accepted = decision["acceptance_status"] == "accepted"
            reference_id = trajectories.record(root / decision["reference_report"], study_id, index, "reference")
            candidate_id = trajectories.record(root / decision["candidate_report"], study_id, index,
                                               "candidate", accepted)
            active_evaluation = candidate_id if accepted else reference_id
        audit["evaluation"] = {
            "patch_id": patch.patch_id, "acceptance_status": decision["acceptance_status"],
            "reasons": decision["reasons"], "train_calls": decision["train_calls"],
            "decision_path": str(root / "decision.json"),
        }
        write_json(audit_path, audit)
        if not comparer:
            append_sim_entry(registry, patch, decision, selection)
        if decision["acceptance_status"] == "rejected":
            rejection_history.append(dict(round_index=index, patch_id=patch.patch_id,
                                          changes=policy_diff(parent, patch.changes), status="rejected"))
        print(f"Round {index} {decision['acceptance_status']}: {root / 'decision.json'}", flush=True)
        summary["remaining_train_calls"] -= decision["train_calls"]
        entry = {**decision, "decision_path": str(root / "decision.json"),
                 "remaining_train_calls": summary["remaining_train_calls"],
                 "distilled_experiences": str(distilled) if distilled is not None else None}
        if v1:
            if v29:
                entry["reflection"] = audit["reflection"]
            entry["memory_comparison"] = pair
            entry["total_train_calls"] = decision["train_calls"] + pair["train_calls"]
        if trajectories:
            groups = trajectories.groups(active_evaluation)
            if comparer:
                # Keep per-round metrics separate from the cumulative evidence used by the LLM.
                for group in groups:
                    ids = {r["id"] for r in group["current"] + group["history"] if r["round_index"] == index}
                    group["comparisons"] = [p for p in group["comparisons"] if p["candidate"] in ids]
                write_json(root / "trajectory_evaluation.json", dict(trajectories=[
                    r for group in groups for r in group["current"] + group["history"] if r["round_index"] == index]))
            entry["behavior_metrics"] = behavior_metrics(groups)
        if collect_evidence:
            try:
                if comparer:
                    if decision["acceptance_status"] == "accepted":
                        _, evidence_dir, evidence = comparer.completed_rollouts[-1]
                        evidence_dirs.append(evidence_dir)
                        active_evaluation = evidence["evaluation_id"]
                        entry["evidence_run"] = dict(status="done", source="recheck_candidate",
                                                     train_calls=0, report=str(evidence_dir / "report.json"))
                    else:
                        for role, directory, evaluation in comparer.completed_rollouts:
                            if (role == "reference" and evaluation["cases"]
                                    and all(c["status"] == "done" for c in evaluation["cases"])):
                                if directory not in evidence_dirs:
                                    evidence_dirs.append(directory)
                                active_evaluation = evaluation["evaluation_id"]
                                entry["evidence_run"] = dict(status="done", source=role, train_calls=0,
                                                             report=str(directory / "report.json"))
                                break
                elif shared_evolve:
                    if decision["acceptance_status"] == "accepted":
                        candidate_report = root / decision["candidate_report"]
                        evidence_dirs.append(candidate_report.parent)
                        entry["reused_evidence_report"] = str(candidate_report)
                elif decision["acceptance_status"] == "accepted" and summary["remaining_train_calls"] < per_evidence:
                    entry["evidence_run"] = {"status": "skipped_train_budget"}
                elif decision["acceptance_status"] == "accepted":
                    current = active_policy(registry)
                    ((evidence, evidence_dir),) = run_block(
                        args, output, suites[0], (current,), distilled, output / "evidence", f"evidence_round_{index:02d}")
                    used = sum(case["train_attempts"] for case in evidence["cases"])
                    summary["remaining_train_calls"] -= used
                    entry["remaining_train_calls"] = summary["remaining_train_calls"]
                    if not evidence["cases"] or any(c["status"] != "done" for c in evidence["cases"]):
                        raise ValueError("Incomplete diagnosis rerun.")
                    evidence_dirs.append(evidence_dir)
                    if trajectories:
                        active_evaluation = trajectories.record(evidence_dir / "report.json", study_id, index, "diagnosis")
                    entry["evidence_run"] = {"status": "done", "policy_version": current.policy_version,
                                             "train_calls": used,
                                             "report": str(evidence_dir / "report.json")}
                rows = evidence_rows(evidence_dirs)
                if comparer and evidence_dirs:
                    recent_failures = evidence_rows(evidence_dirs[-1:])
                    searched_key = evidence_key(active_policy(registry), distilled)
            except (OSError, ValueError, KeyError, TypeError) as error:
                rows, failure = None, {"status": "failed", "error": str(error)[:500]}
            if rows is not None:
                latest_trace_rows = [*rows, *initial_trace_rows]
            if refresh:
                if rows is None:
                    entry["diagnosis_refresh"] = failure
                else:
                    report, entry["diagnosis_refresh"] = refresh_diagnosis(initial_report, rows, output, index)
            if auto_writeback:
                if rows is None:
                    entry["experience_writeback"] = failure
                else:
                    distilled, entry["experience_writeback"] = write_back(
                        initial_experiences, latest_trace_rows, args, selection.llm_model, output, index, trajectories, synthesis)
        if memory is not None and collect_evidence and rows is not None:
            snapshot = study_memory(latest_trace_rows, rejection_history)
            write_json(output / f"study_memory_after_{index}.json", snapshot)
            entry["study_memory_counts"] = {k: len(v) for k, v in snapshot.items()}
        summary.pop("experience_writeback", None)
        summary["rounds"].append(entry)
        write_json(output / "study.json", summary)
        if getattr(args, "checkpoint", None):
            args.checkpoint(entry, index)
        if not decision["any_case_completed"] or (collect_evidence and rows is None):
            summary["stop_reason"] = "evaluation_failed"
            break
        if comparer:
            stalls = 0 if decision["acceptance_status"] == "accepted" else stalls + 1
            if decision["budget_spent"]:
                summary["stop_reason"] = "train_budget"
                break
            continue
        rejections = rejections + 1 if decision["acceptance_status"] == "rejected" else 0
        if rejections >= args.max_consecutive_rejections:
            summary["stop_reason"] = "consecutive_rejections"
            break
    else:
        summary["stop_reason"] = "no_progress" if comparer and stalls >= crr.PATIENCE else "round_limit"
    if (auto_writeback and targeted and not summary["rounds"] and not summary.get("experience_writeback")
            and summary["stop_reason"] in ("keep_policy", "no_pilot_improvement", "evidence_collected",
                                           *(("no_progress", "round_limit", "train_budget") if comparer else ()))):
        distilled, summary["experience_writeback"] = write_back(
            initial_experiences, latest_trace_rows, args, selection.llm_model, output, 0, trajectories, synthesis)
    current = active_policy(registry)
    summary["outer_token_usage"] = outer_usage(output / "llm_calls.jsonl")
    if getattr(args, "v295", False):
        attempted = len(summary["candidate_audits"])
        summary["competition_completion"] = dict(attempted=attempted, completed=len(summary["rounds"]),
            rate=len(summary["rounds"]) / attempted if attempted else None)
    summary["active_policy_version"] = current.policy_version
    write_json(output / "study.json", summary)
    write_json(output / "retained_policy.json", current.model_dump(mode="json"))
    return output, summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnosis-report", type=Path, required=True)
    parser.add_argument("--diagnosis-suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--selection-suite", type=Path,
                        default=DEFAULT_SUITE.with_name("foursquare_nyc_po_policy_selection.json"))
    parser.add_argument("--final-suite", type=Path,
                        default=DEFAULT_SUITE.with_name("foursquare_nyc_po_final_test.json"))
    parser.add_argument("--monitoring-suite", type=Path)
    parser.add_argument("--rollback-drop", type=float, default=0.02)
    parser.add_argument("--rollback-case-drop", type=float, default=0.05,
                        help="Maximum allowed single-case validation drop in post-release monitoring before rollback.")
    parser.add_argument("--release-candidate", action="store_true",
                        help="Legacy compatibility flag. PO safeguards are always active.")
    parser.add_argument("--backend", choices=("real", "mock"), default="mock")
    parser.add_argument("--proposer", choices=("auto", "rule", "llm"), default="auto",
                        help="auto uses llm for real backend and deterministic rule proposer for mock backend.")
    parser.add_argument("--proposer-model", help="Optional LLM model override for the outer-loop Proposer.")
    parser.add_argument("--proposer-base-url", help="Optional OpenAI-compatible base URL for the outer-loop Proposer.")
    parser.add_argument("--gpu-id", type=int, default=None, help="Optional CUDA GPU index (e.g., 0); omit for CPU.")
    parser.add_argument("--data-root", type=Path, default=os.environ.get("AUGMOVE_DATA_ROOT"))
    parser.add_argument("--llm-base-url")
    parser.add_argument("--experience-retrieval", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--feedback", action=argparse.BooleanOptionalAction, default=True,
                        help="Pass prior round decisions from the registry to the proposer (disable for ablation).")
    parser.add_argument("--refresh-diagnosis", action=argparse.BooleanOptionalAction, default=True,
                        help="Re-diagnose this study's diagnosis runs after each round and use the merged report next.")
    parser.add_argument("--distilled-experiences", type=Path,
                        help="Initial gated experience catalog from traj_rsi.writeback (requires retrieval).")
    parser.add_argument("--auto-writeback", action="store_true",
                        help="After each round, distill and gate this study's runs into the next round's catalog.")
    parser.add_argument("--writeback-min-gain", type=float, default=None,
                        help="Admit unverified rules whose own evidence shows a consistent mean validation change "
                             "of at least this size. Retrieval quality labels need a separate A/B run, so fresh "
                             "rules are unverified; pass a negative value to disable.")
    parser.add_argument("--writeback-quality", nargs="+", help="Optional explicit quality filter.",
                        choices=("helpful", "neutral", "harmful", "unverified"))
    parser.add_argument("--fork-audit", action="store_true", help="Audit active PO decisions with an independent R repeat and candidate fork.")
    parser.add_argument("--rounds", type=int, choices=range(1, 21), default=1)
    parser.add_argument("--candidates-per-round", type=int, choices=(1, 3, 5),
                        help="Maximum proposal slots per round (default: 3 for real LLM runs, otherwise 1). "
                        "CRR evaluates all valid proposals in complete searches before independently rechecking the leader.")
    parser.add_argument("--max-policy-edits", type=int, choices=range(1, 15), default=DEFAULT_MAX_POLICY_EDITS,
                        help="Optional policy leaf limit per proposal in every round. Omit for no limit.")
    parser.add_argument("--max-train-calls", type=int)
    parser.add_argument("--max-consecutive-rejections", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    try:
        args = parser.parse_args(argv)
        if args.max_consecutive_rejections < 1 or (args.max_train_calls is not None and args.max_train_calls < 1):
            raise ValueError("Training and rejection budgets must be positive.")
        if not 0 < args.rollback_drop <= 1 or not 0 < args.rollback_case_drop <= 1:
            raise ValueError("Rollback drop thresholds must be in (0, 1].")
        return args
    except ValueError as error:
        parser.error(str(error))


def main(argv=None):
    try:
        root, summary = cycle(parse_args(argv))
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        raise SystemExit(f"Strategy evolution failed: {error}") from error
    print(f"{summary['stop_reason']}: {root / 'study.json'}")
    return 1 if summary["stop_reason"] == "evaluation_failed" else 0


if __name__ == "__main__":
    import sys
    from cli import main as cli_main
    raise SystemExit(cli_main(["evolve", *sys.argv[1:]]))
