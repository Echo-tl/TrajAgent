"""V30.10: one fixed PO agent, multi-start search and two frozen memory catalogs."""
from argparse import Namespace
from uuid import uuid4
from pathlib import Path

from eval_harness import sequence, porto
from eval_harness.runner import evaluate_suite
from eval_harness.suite import digest_json, harness_source
from harness.experience import DistilledExperience
from harness.llm_provider import OpenAICompatibleProvider, append_llm_call
from harness.policy_registry import INITIAL_POLICY, read_json
from harness.profile import load_catalog
from harness.selection import RunnableSelection, catalog_selection, select_from_query
from harness.state import write_json
from harness.shared_baseline import BaselinePool
from .initial_exploration import first_edit, alternative_start
from . import interactions, frozen_rounds
from .distill import distill
from .lessons import directional_rules, general_rules
from .memory_probe import Probe, probe_profile, training_starts
from .memory_proposer import diagnose, propose, MAX_REQUESTS
from .memory_selector import prescreen, verify, decide, round_tests, MAX_PROBES
from .planning_hints import DEFAULT_PAUSE_ROUNDS
from .trajectory_memory import TrajectoryMemory
from . import workflow as suite_builder
from .writeback import gate, validation_noise, write_gated


def update(archive, previous, folder, index, probe, reserved, provider, recent_seeds):
    """Legacy V30.8/9 shared-history protocol for historical regression tests only."""
    rows = list(archive.experience_rows())
    noise = validation_noise(rows)
    exact = distill(rows, keep_ties=True, pool_states=True, noise=noise)
    base = [*exact, *directional_rules(exact), *general_rules(exact)]
    model = archive.suite.llm_model
    # Both arms see identical observations. B has no feedback, certification or trial labels.
    baseline, rejected = gate(base, llm_model=model, noise=noise)
    for item in baseline:
        item.evidence_grade = "B"
    sources = [f"diagnosis through round {index}"]
    write_gated(folder / "distilled.json", baseline, rejected, dict(noise=noise), sources)
    evolving = [item.model_copy(deep=True) for item in base]
    previous = dict(previous)
    trials = dict(previous.pop("interaction_trials", {}))
    prior_interactions = [DistilledExperience.model_validate(raw).require_diagnosis()
                          for report in trials.values() for raw in report.get("rules", [])]
    usage = archive.experience_usage(update_reliability=True, catalog=evolving + prior_interactions)
    for item in evolving:
        item.usage = usage.get(item.experience_id, {})
    _, rejected = gate(evolving, llm_model=model, noise=noise)
    tunable = getattr(probe, "space", {}).get("space", {})
    default_config = next((r["parent_config"] for r in rows
                           if r.get("role") == "initial" and r.get("step_id") == "optimize_po:1"
                           and r.get("parent_config")), None)
    options = interactions.candidates(exact, trials, probe.legal, tunable,
                                      default_config=default_config, noise=noise, rows=rows) if index else []
    cards = diagnose(evolving, rows, previous, probe.legal, recent_seeds, noise=noise, prioritize=True) if index else []
    card_hash = digest_json([cards, options])
    scope = dict(task=archive.task, noise=noise, seeds=sorted(recent_seeds))
    proposal_path = folder / "proposals.json"
    if proposal_path.exists():
        saved = read_json(proposal_path)
        requests, reflection = saved["proposals"], saved["reflection"]
        if saved.get("card_hash") != card_hash:
            raise ValueError("Evidence changed since proposal checkpoint")
    else:
        requests, reflection = propose(provider, cards, folder, index, scope, options) if cards or options else (
            [], dict(status="no_candidates" if index else "initial", cards=[], attempts=[]))
        if reflection["status"] in ("provider_or_schema_error", "input_too_large"):
            write_json(folder / "proposer_error.json", reflection)
            raise RuntimeError(f"Proposer could not return a usable response. Check {folder} and resume with --resume {folder.parent}")
    hypothesis = interactions.select_interaction(reflection, options)
    contrasts = interactions.paired_plans(hypothesis)
    excluded_pairs = {(digest_json(p["parent"]), digest_json(p["child"])) for p in contrasts}
    ordinary, screening = prescreen(requests, reflection["cards"], evolving, probe.legal,
                                    limit=MAX_PROBES - len(contrasts), excluded_pairs=excluded_pairs)
    plans = ordinary + contrasts
    seeds = [3000 + 3 * (index - 1) + i for i in range(3)] if plans else []
    write_json(folder / "proposals.json", dict(plans=plans, seeds=seeds, scope=scope, card_hash=card_hash,
        interaction=hypothesis,
        reflection=reflection, proposals=requests, prescreen=screening))
    print(f"Memory proposer: {reflection['status']}, ordinary={len(ordinary)}/{len(requests)}, "
          f"interaction={int(bool(hypothesis))}, paired slots={len(plans)}/{MAX_PROBES}", flush=True)
    results, calls = verify(plans, seeds, probe, archive.suite.higher_is_better,
                            reserved | {r["seed"] for r in rows}) if plans else ({}, 0)
    reserved.update(seeds)
    shared_tests = round_tests(results) if results else {}
    ordinary_results = {p["id"]: results[p["id"]] for p in ordinary}
    ordinary_tests = {p["id"]: shared_tests[p["id"]] for p in ordinary}
    live, state, decisions = decide(evolving, previous, ordinary, ordinary_results, noise, index,
                                    external_tests=ordinary_tests)
    selected_ids = {p["id"] for p in ordinary}
    for eid in selected_ids:
        if eid in state:
            state[eid]["deferred_count"] = 0
    for item in screening:
        eid = item.get("id")
        if item.get("status") == "deferred" and item.get("reason") == "budget" and eid in state and eid not in selected_ids:
            state[eid]["deferred_count"] = previous.get(eid, {}).get("deferred_count", 0) + 1
    if hypothesis:
        source = next(e for e in exact if e.experience_id == hypothesis["sources"][0])
        existing_obs = [f"{obs.run_id}/{obs.step_id}" for item in exact
                        for obs in item.supporting_evidence + item.counterexamples]
        trials[hypothesis["id"]] = interactions.evaluate(
            hypothesis, results, source, index, shared_tests=shared_tests, existing_obs=existing_obs)
    active = []
    if trials:
        state["interaction_trials"] = trials
        active = interactions.active_rules(trials, exact, live, usage_by_id=usage)
        live.extend(active)
    # Separate ungated archive: the inner agent cannot import this file.
    pending = [e.model_dump(mode="json") for e in evolving if e.evidence_grade == "C"]
    pending_ids = {e["experience_id"] for e in pending}
    write_json(folder / "pending.json", dict(status="pending_review", entries=pending,
               gate_rejections=[r for r in rejected if r["experience_id"] in pending_ids], round=index))
    write_gated(folder / "evolved.json", live, [d for d in decisions if d["grade"] == "C"],
                dict(noise=noise, version=index), sources)
    write_json(folder / "selection.json", dict(pairs=results, decisions=decisions, state=state,
                                              interaction_id=hypothesis["id"] if hypothesis else None,
                                              active_interaction_rules=[e.experience_id for e in active],
                                              usage=usage, same_config_noise=noise,
                                              verification_train_calls=calls))
    return state, calls, len(plans)


def run_search(args, suite, current, output, folder, index, provider, archives,
               previous_path, prior_edits, bonus=None):
    path = folder / "suite.json"
    write_json(path, current.model_dump(mode="json"))
    options = Namespace(suite=path, backend="real", data_root=args.data_root,
        gpu_id=args.gpu_id, version=INITIAL_POLICY.policy_version, mock_fault=None,
        llm_model=args.llm_model, llm_base_url=args.llm_base_url, trajectory_policy=False,
        experience_retrieval=bool(index), distilled_experiences=previous_path,
        diagnosis_checkpoint=True, compare_to=None, output_dir=folder / "search", save_weights=True, baseline_pool=BaselinePool(share_po=False),
        parallel=args.parallel or (3 if args.gpu_id is not None else 1))
    report, directory = evaluate_suite(options, INITIAL_POLICY)
    if len(report["cases"]) != len(current.cases) or any(r["status"] != "done" for r in report["cases"]):
        raise ValueError(f"Incomplete search: {directory}. Resume with --resume {output}")
    if not index:
        for arm in ("B", "C"):
            archives[arm] = TrajectoryMemory(output / f"{arm}.sqlite3", suite, report)
    for archive in archives.values():
        archive.record(directory / "report.json", output.name, index,
                       "normal" if index else "initial", suite=current)
    probe = Probe(args, suite, folder / "probes") if not index else None
    tried = list(report["cases"])
    def stats(batch):
        return dict(train_calls=sum(r["physical_train_calls"] for r in batch),
                    reused_baselines=sum(bool(r["baseline_reused"]) for r in batch),
                    reused_trials=sum(r.get("po_cache_hits", 0) for r in batch),
                    first_edits=[first_edit(r) if r.get("po_trials") else None for r in batch])

    branches = {"search": stats(tried)}
    for branch in (("explore_a", "explore_b") if not index else ()):
        plan_file = folder / f"{branch}_plan.json"
        if plan_file.exists():
            plan = read_json(plan_file)["plan"]
        else:
            plan = alternative_start(provider, current, INITIAL_POLICY, tried, folder / "llm_calls.jsonl",
                                     branch, prior_edits, probe.legal)
            write_json(plan_file, dict(plan=plan))
        if not plan:
            branches[branch] = dict(train_calls=0, status="no_distinct_start")
            continue
        extra = Namespace(**vars(options))
        extra.output_dir = folder / branch
        extra.initial_branch = branch
        extra.initial_overrides, extra.initial_reason = plan["overrides"], plan["reason"]
        def valid_opening(row):
            return (row["status"] == "done" and row.get("baseline_reused")
                    and first_edit(row) == plan["overrides"])
        extra.validate_exploration = valid_opening
        branch_report, branch_dir = evaluate_suite(extra, INITIAL_POLICY)
        batch = branch_report["cases"]
        branches[branch] = dict(**stats(batch), plan=plan)
        if len(batch) != len(current.cases) or not all(map(valid_opening, batch)):
            branches[branch]["status"] = "incomplete"
            write_json(folder / "branches.json", branches)
            raise ValueError(f"Incomplete exploration: {branch_dir}. Resume with --resume {output}")
        for archive in archives.values():
            archive.record(branch_dir / "report.json", output.name, index, branch, suite=current)
        tried.extend(batch)
    if bonus:
        extra = Namespace(**vars(options))
        extra.output_dir = folder / "ordinary_extra"
        extra.suite = folder / "extra_suite.json"
        extra.baseline_pool = BaselinePool(share_po=False)
        write_json(extra.suite, bonus.model_dump(mode="json"))
        other, directory = evaluate_suite(extra, INITIAL_POLICY)
        if len(other["cases"]) != len(bonus.cases) or any(c["status"] != "done" for c in other["cases"]):
            raise ValueError(f"Incomplete additional B search: {directory}")
        archives["B"].record(directory / "report.json", output.name, index, "normal", suite=bonus)
        branches["ordinary_extra"] = stats(other["cases"])
    write_json(folder / "branches.json", branches)
    return sum(b["train_calls"] for b in branches.values())


def seeded(suite, seeds):
    cases = [case.model_copy(update={"seed": seed}) for case, seed in zip(suite.cases, seeds, strict=True)]
    return suite.model_copy(update={"cases": cases})


def run_study(args, suite, final, output, rounds, provider):
    from . import autonomous
    archives, prior, evidence = {}, {}, []
    outer = provider
    if getattr(args, "outer_llm_model", None):
        outer = OpenAICompatibleProvider(args.outer_llm_model, args.llm_tool_mode, args.llm_base_url, args.llm_extra_body)
    openings = {"B": [], "C": []}
    records = []
    reserved = {c.seed for c in suite.cases + final.cases} | set(frozen_rounds.SEEDS)
    for index in range(rounds + 1):
        folder = output / f"round-{index:02d}"
        folder.mkdir(exist_ok=True)
        size = len(suite.cases)
        search = list(range(1000 + index * size, 1000 + (index+1) * size))
        match = getattr(args, "match_training_budget", False)
        extra = list(range(3000 + index * size, 3000 + (index+1) * size))
        if reserved.intersection(search + extra):
            raise ValueError("Overlapping evolution seeds")
        reserved.update(search + extra)
        current = seeded(suite, search) if index else suite
        marker = folder / "budget.json"
        if marker.exists():
            if not index:
                ck = read_json(folder / "search/checkpoint.json")
                initial = read_json(folder / "search" / ck["evaluation"] / "report.json")
                for arm in openings:
                    db = output / f"{arm}.sqlite3"
                    if not db.is_file():
                        raise ValueError(f"Missing {arm} trajectory archive")
                    archives[arm] = TrajectoryMemory(db, suite, initial)
            record = read_json(marker)
        elif index == 0:
            shared = run_search(args, suite, current, output, folder, index, provider, archives, None, [])
            b_rows = list(archives["B"].experience_rows())
            autonomous.basic(b_rows, folder / "distilled.json", index)
            autonomous.gated_from_rows(b_rows, suite.llm_model, folder / "distilled_gated.json", index)
            write_json(folder / "evolved.json", read_json(folder / "distilled_gated.json"))
            record = dict(round=0, shared_train_calls=shared, total_train_calls=shared,
                          B_train_calls=shared, C_train_calls=shared)
        else:
            write_json(folder / "suite.json", current.model_dump(mode="json"))
            previous = output / f"round-{index-1:02d}"
            calls = {}
            for arm, name in (("B", "distilled"), ("C", "evolved")):
                directory = folder / arm
                directory.mkdir(exist_ok=True)
                run_search(args, suite, current, output, directory, index, provider,
                    {arm: archives[arm]}, previous / f"{name}.json", openings[arm],
                    seeded(suite, extra) if match and arm == "B" else None)
                # Case reports omit orphaned attempts if a process died before checkpointing.
                calls[arm] = training_starts(directory)
            b_rows = list(archives["B"].experience_rows())
            autonomous.basic(b_rows, folder / "distilled.json", index)
            autonomous.gated_from_rows(b_rows, suite.llm_model, folder / "distilled_gated.json", index)
            remaining = (calls["B"] - calls["C"] if match
                         else len(extra) * (current.budget.stage_turns + 1))
            pause_rounds = getattr(args, "review_pause_rounds", DEFAULT_PAUSE_ROUNDS)
            if remaining > 0:
                probe = Probe(args, suite, folder / "probes")
                probe.limit = remaining
                used = autonomous.evolve(archives["C"], evidence, prior, probe, outer, folder, index,
                                         extra, remaining, pause_rounds=pause_rounds, search_seeds=search,
                                         active=getattr(args, "active_planning", False), allow_stop=not match)
            elif remaining == 0:
                used = autonomous.refresh_only(archives["C"], evidence, prior, folder, index, pause_rounds=pause_rounds)
            else:
                raise ValueError(f"Cannot match training budgets in {folder}: B={calls['B']}, "
                                 f"C={calls['C']}. C search already exceeded B.")
            if training_starts(folder / "probes") != used:
                raise ValueError("C probe ledger differs from physical training starts")
            experiments = read_json(folder / "experiments.json")
            record = dict(round=index, match_training_budget=match, B_train_calls=calls["B"], C_train_calls=calls["C"]+used,
                          C_search_seeds=search, C_review_seeds=extra,
                          C_reused_scores=experiments["reused"], C_explore_calls=experiments["explore_calls"],
                          C_review_calls=experiments["review_calls"],
                          C_search_calls=calls["C"], C_planned_calls=used,
                          total_train_calls=sum(calls.values())+used)
        if match and record["B_train_calls"] != record["C_train_calls"]:
            raise ValueError(f"Unequal training calls in {folder}")
        if index and (record["C_planned_calls"] + record["C_search_calls"] != record["C_train_calls"]
                      or record["C_explore_calls"] + record["C_review_calls"] != record["C_planned_calls"]):
            raise ValueError(f"Unexpected C planning budget in {folder}")
        if index and marker.exists() and any(training_starts(folder / path) != record[key] for path, key in
                (("B", "B_train_calls"), ("C", "C_search_calls"), ("probes", "C_planned_calls"))):
            raise ValueError(f"Saved budget differs from training starts in {folder}")
        if not (folder / "distilled_gated.json").exists():
            autonomous.gated_from_rows(list(archives["B"].experience_rows()), suite.llm_model,
                                       folder / "distilled_gated.json", index)
        for arm in openings:
            branch_file = (folder / arm if index else folder) / "branches.json"
            for branch in read_json(branch_file).values():
                for edit in branch.get("first_edits", []):
                    if edit and edit not in openings[arm]:
                        openings[arm].append(edit)
        if index:
            prior = read_json(folder / "selection.json")["state"]
            evidence.extend(read_json(folder / "experiments.json")["rows"])
        if not marker.exists():
            cognition = getattr(args, "cognition", False)
            reflection = getattr(args, "reflection", False)
            active = getattr(args, "active_planning", False)
            rows = [*archives["C"].experience_rows(), *evidence] if active or cognition else []
            if active:
                from .outer_budget import discovery_agenda
                _, _, probe_space = probe_profile(suite)
                coverage = discovery_agenda(rows, probe_space["space"], {}, prior.get("interaction_trials", {}))
                write_json(folder / "interaction_coverage.json", coverage)
            if cognition or reflection:
                from .cognition import publish
                publish(folder, index, outer, cognition, reflection, rows=rows)
            write_json(marker, record)
        print(record, flush=True)
        records.append(record)
        if not args.pilot:
            frozen_rounds.evaluate_round(args, suite, folder, output, index)
    return records, folder


def resolve_features(args, model):
    from harness.training_actions import IDEAS
    resume = getattr(args, "resume", None)
    saved = read_json(resume / "protocol.json") if resume else {}
    for flag in ("cognition", "reflection", "active_planning"):
        if getattr(args, flag, None) is None:
            setattr(args, flag, saved.get(flag, False) if resume else True)
    if getattr(args, "training_algorithms", None) is None:
        args.training_algorithms = (saved["suites"][0].get("training_algorithms", False)
                                    if resume else model in IDEAS)


def run_workflow(args):
    args.eval_search_turns = getattr(args, "eval_search_turns", 1)
    transfer = getattr(args, "transfer_from", None)
    if transfer and (args.pilot or getattr(args, "reuse_rounds", None) or getattr(args, "resume", None)
                     or getattr(args, "check_rounds", False)):
        raise ValueError("Transfer runs require a separate target validation directory.")
    if getattr(args, "reuse_rounds", None):
        if any(getattr(args, key, None) for key in ("cognition", "reflection", "active_planning",
                                                   "training_algorithms", "outer_llm_model")) or getattr(args, "mode", None) == "joint":
            raise ValueError("Replay uses the archived memory and action settings.")
        import os
        if (getattr(args, "match_training_budget", False) or args.pilot or args.query or args.search_turns or args.comparison_max_epochs
                or args.comparison_patience or args.fixed_optimizer_updates or args.sample_users):
            raise ValueError("Replay uses the archived training suite. Do not override evolution settings.")
        from harness.llm_provider import load_dotenv_file
        load_dotenv_file()
        args.llm_base_url = args.llm_base_url or os.environ.get("TRAJAGENT_LLM_BASE_URL")
        return frozen_rounds.replay(args)
    if getattr(args, "check_rounds", False):
        raise ValueError("--check-rounds requires --reuse-rounds")
    if not args.llm_model or not args.data_root or not isinstance(args.llm_extra_body, dict):
        raise ValueError("Supply --llm-model, --data-root and a valid LLM configuration.")
    # Freeze the same inference settings for the agent, the proposer and all final arms.
    budgets = dict(args.llm_extra_body.get("token_budget", {}))
    budgets.setdefault("inner_max_tokens", args.llm_extra_body.get("max_tokens", 32768))
    budgets.setdefault("proposer_max_tokens", 32768)
    budgets.setdefault("proposer_input_target", 48000)
    args.llm_extra_body = dict(args.llm_extra_body, token_budget=budgets, _rsi_thinking=True)
    provider = OpenAICompatibleProvider(args.llm_model, args.llm_tool_mode, args.llm_base_url, args.llm_extra_body)
    catalog = load_catalog()
    calls = []
    if args.query:
        if args.model or args.dataset:
            raise ValueError("Choose a query or structured selection.")
        result = select_from_query(args.query, provider, catalog, log=calls,
                                   eligible=set(sequence.NESTED_MODELS) | {"MulT-TTE"})
    else:
        if not args.model or not args.dataset:
            raise ValueError("Provide --model and --dataset.")
        result = catalog_selection(catalog, model=args.model, dataset=args.dataset, mode="po",
                                   task=args.task, city=args.city, metric=args.metric)
    if not isinstance(result, RunnableSelection):
        raise ValueError(result.model_dump_json())
    selection = result.selection
    resolve_features(args, selection.model)
    print("Evolution flags:", {flag: bool(getattr(args, flag, False)) for flag in (
        "cognition", "reflection", "active_planning", "training_algorithms", "match_training_budget")},
        "mode:", getattr(args, "mode", None), flush=True)
    requested_joint = getattr(args, "mode", None) == "joint" or selection.mode == "joint"
    if requested_joint:
        if selection.model != "CACSR":
            raise ValueError("Integrated DA + PO is currently available only for CACSR.")
        selection = selection.model_copy(update={"mode": "po"})
    suite, _, final = suite_builder.prepare_suites(args, selection)
    actions = dict(training_algorithms=getattr(args, "training_algorithms", False),
                   cacsr_da=requested_joint)
    if any(actions.values()):
        from eval_harness.suite import Suite
        suite, final = [Suite.model_validate({**s.model_dump(), **actions}) for s in (suite, final)]
    if not args.pilot:
        final = frozen_rounds.with_turns(final, getattr(args, "final_search_turns", 4))
    if (suite.mode != "po" or not (sequence.nested_validation(suite) or suite.model == "MulT-TTE")
            or suite.purpose != "diagnosis" or final.purpose != "final_test"
            or {c.seed for c in suite.cases} & {c.seed for c in final.cases}):
        raise ValueError("V30.10 requires nested PO with a separate sealed test suite.")
    if not args.pilot and (len(suite.cases) != 3 or {c.seed for c in suite.cases} != {10, 11, 12}):
        raise ValueError("Formal V30.10 runs require exactly the three initial seeds 10, 11 and 12.")
    if not provider.base_url:
        raise ValueError("Supply --llm-base-url or TRAJAGENT_LLM_BASE_URL.")
    args.llm_base_url = provider.base_url
    rounds = args.rounds or 3
    output = args.output_dir.resolve() / "memory-v30.10" / uuid4().hex
    resume = getattr(args, "resume", None)
    if resume:
        output = resume.resolve()
        if (output / "final").exists() and not (output / "workflow.json").exists():
            raise ValueError("Missing frozen workflow for final evaluation.")
    else:
        output.mkdir(parents=True)
    print(f"Workflow: {output}", flush=True)
    from .final import workflow_source
    workflow_hash = workflow_source()
    identity = dict(cognition=getattr(args, "cognition", False), reflection=getattr(args, "reflection", False),
        outer_llm_model=getattr(args, "outer_llm_model", None), active_planning=getattr(args, "active_planning", False),
        memory_version="30.10", eval_search_turns=args.eval_search_turns,
        review_pause_rounds=getattr(args, "review_pause_rounds", DEFAULT_PAUSE_ROUNDS),
        paired_alpha=0.05, source=harness_source(), workflow_hash=workflow_hash,
        device=args.gpu_id, pilot=args.pilot,
        endpoint_hash=digest_json(provider.base_url), rounds=rounds,
        proposer_input_target=budgets["proposer_input_target"], planner="sequential",
        match_training_budget=getattr(args, "match_training_budget", False), outer_seed_policy="current_search_or_fresh_review",
        memory_token_budget=provider.limits.inner_memory_tokens,
        thinking=True, initial_branches=3, round_branches=1,
        suites=[s.model_dump(mode="json") for s in (suite, final)])
    if suite.model == "MulT-TTE":
        identity["porto_protocol"] = porto.protocol()
    if transfer:
        rounds = 0
        identity.update(rounds=0, transfer_from=str(transfer.resolve()))
    if resume and digest_json(read_json(output / "protocol.json")) != digest_json(identity):
        raise ValueError("Resume requires identical code, data, model, budgets and runtime settings")
    if resume and (output / "workflow.json").exists():
        if args.pilot or args.no_final_test:
            raise ValueError("Diagnosis already completed. Final evaluation is disabled.")
        from .final import evaluate
        evaluate(Namespace(workflow=output / "workflow.json", data_root=args.data_root,
                           llm_base_url=provider.base_url, resume=True))
        return 0
    for call in calls:
        append_llm_call(output / "llm_calls.jsonl", call)
    write_json(output / "selection.json", result.model_dump(mode="json"))
    write_json(output / "protocol.json", identity)
    write_json(output / "evolve_suite.json", identity["suites"][0])
    write_json(output / "final_suite.json", identity["suites"][1])
    snapshots = dict(initial_policy=INITIAL_POLICY.model_dump(mode="json"),
        frozen_policy=INITIAL_POLICY.model_dump(mode="json"), initial_memory=None)
    if transfer:
        folder = output / "round-00"
        folder.mkdir()
        frozen_rounds.evaluate_round(args, suite, folder, output, 0)
        records = []
        for key in ("distilled_memory", "distilled_gated_memory", "frozen_memory"):
            path = folder / f"{key}.json"
            if path.exists():
                snapshots[key] = read_json(path)
    else:
        records, folder = run_study(args, suite, final, output, rounds, provider)
        snapshots.update(distilled_memory=read_json(folder / "distilled.json"),
            distilled_gated_memory=read_json(folder / "distilled_gated.json"),
            frozen_memory=read_json(folder / "evolved.json"))
    for name, obj in snapshots.items():
        write_json(output / f"{name}.json", obj)
    freeze = {name: digest_json(read_json(output / f"{name}.json"))
              for name in (*snapshots, "protocol", "final_suite", "evolve_suite")}
    workflow = output / "workflow.json"
    write_json(workflow, dict(completed=True, final_test_run=False, freeze=freeze, rounds=rounds,
        initial_policy=INITIAL_POLICY.policy_version, active_policy=INITIAL_POLICY.policy_version,
        budgets=records, pilot=args.pilot, comparison="memory-v30.10"))
    if not args.pilot and not args.no_final_test:
        from .final import evaluate
        evaluate(Namespace(workflow=workflow, data_root=args.data_root, llm_base_url=provider.base_url))
    print(f"Workflow result: {workflow}", flush=True)
    return 0
