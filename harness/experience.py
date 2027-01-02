import hashlib
from itertools import zip_longest
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev
import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import Field

from .diagnostic_context import DiagnosticScope, EvidenceRef
from .memory import Trial, summarize_trials, task_key
from .schemas import CheckedModel, Stage


class Conditions(CheckedModel):
    task: str
    dataset: str
    city: str
    model: str
    metric: str
    higher_is_better: bool
    stage: Stage
    parent_augmentation: Optional[Dict[str, Any]]


class Evidence(CheckedModel):
    suite_purpose: Optional[Literal["diagnosis", "policy_selection"]] = None
    trial: Trial
    partition_sha256: Optional[str]
    seed: int
    epochs: int
    problem_type: Optional[str] = None
    outcome: Literal["improvement", "regression", "no_gain", "execution_error"]


class Experience(CheckedModel):
    experience_id: str
    conditions: Conditions
    arguments: Dict[str, Any]
    evidence: List[Evidence]
    conclusion: str
    validation_status: Literal["provisional", "corroborated", "mixed"]

    def prompt_item(self):
        return {
            "experience_id": self.experience_id, "arguments": self.arguments,
            "conclusion": self.conclusion, "validation_status": self.validation_status,
            "evidence_count": len(self.evidence),
            "evidence": [item.model_dump(mode="json") for item in self.evidence[-2:]],
        }


class RuleEvidence(EvidenceRef):
    contrast_source: Optional[Literal["inner", "outer"]] = None
    reason: Optional[str] = None
    config_sha256: Optional[str] = None
    role: Optional[str] = None
    inner_gain: Optional[float] = None
    suite_purpose: Optional[Literal["diagnosis", "policy_selection"]] = None
    partition_sha256: Optional[str]
    seed: Optional[int]
    outcome: Literal["improved", "regressed", "tied"]
    validation_gain: float


def unique_observations(items):
    # Called within one parent/action/protocol. Retain conflicting measurements.
    chosen = {}
    # Prefer an actual model fingerprint over legacy observations lacking one.
    for item in sorted(items, key=lambda item: item.config_sha256 is None):
        identity = (item.partition_sha256, item.seed, item.outcome, item.validation_gain)
        key = (*identity, item.config_sha256)
        if item.seed is None or not item.partition_sha256:
            key = (item.run_id, item.step_id)
        elif not item.config_sha256 and any(existing[:-1] == identity for existing in chosen):
            continue
        if key not in chosen or (item.reason and not chosen[key].reason):
            chosen[key] = item
    return list(chosen.values())


def digest(value):
    """The same encoding as eval_harness.suite.digest_json, which recorded the parent configurations."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def direction_vote(item):
    """A noise tie retains the measured gain for statistics."""
    return 0 if getattr(item, "outcome", None) == "tied" else item.validation_gain


def paired_gains(entry):
    """One signed effect per independent unit, including ties and counterexamples."""
    groups = defaultdict(set)
    single = entry.conditions.get("single_outer")
    for obs in entry.supporting_evidence + entry.counterexamples:
        if not obs.partition_sha256 or (single and obs.seed is None):
            continue
        groups[obs.partition_sha256, obs.seed if single else None].add(obs.validation_gain)
    return [mean(values) for values in groups.values()]


def independent_gains(entry, *, votes=False):
    if not votes and ("paired_gate" in entry.usage or "observed_outcomes" in entry.usage):
        return paired_gains(entry)
    groups = defaultdict(list)
    for item in unique_observations(entry.supporting_evidence):
        if not item.partition_sha256:
            continue
        if entry.conditions.get("single_outer"):
            if item.seed is None:
                continue
            key = (item.partition_sha256, item.seed)
        else:
            key = item.partition_sha256
        groups[key].append(direction_vote(item) if votes else item.validation_gain)
    return [mean(group) for group in groups.values()]


class DistilledExperience(CheckedModel):
    experience_id: str
    scope: DiagnosticScope
    stage: Stage
    rule: str
    conditions: Dict[str, Any]
    action: Dict[str, Any]
    supporting_evidence: List[RuleEvidence]
    counterexamples: List[RuleEvidence]
    contrasts: List[RuleEvidence]
    supporting_partitions: int
    validation_status: Literal["provisional", "corroborated", "mixed"]
    confidence: Literal["low", "moderate"]
    quality: Literal["helpful", "neutral", "harmful", "unverified"] = "unverified"
    lesson: Optional[Dict[str, Any]] = None
    usage: Dict[str, Any] = Field(default_factory=dict)
    quality_evidence: List[Dict[str, Any]] = Field(default_factory=list)

    # Optional for catalogs frozen before evidence grading.
    evidence_grade: Optional[Literal["A", "B", "C"]] = None
    applicability_type: Optional[Literal["exact", "directional", "general"]] = None

    def action_type(self):
        if not self.action.get("directions"):
            return "exact"
        return "directional" if self.conditions.get("parent_config_sha256") else "general"

    def require_diagnosis(self):
        if (not self.supporting_evidence or any(item.suite_purpose != "diagnosis"
                for item in self.supporting_evidence + self.counterexamples + self.contrasts)
                or any(item.get("suite_purpose") != "diagnosis" for item in self.quality_evidence)):
            raise ValueError("Only diagnosis evidence can supply online experiences.")
        return self

    def evidence_sources(self, record):
        """Separate a first observation from an independent same-parent repeat."""
        discovery = record.get("discovery")
        review = record.get("local_review")
        if review:
            # Older snapshots also called the discovery panel a local_review.
            observed = {e.seed for e in self.supporting_evidence + self.counterexamples if e.seed is not None}
            seeds = {p["seed"] for p in review["pairs"]}
            if seeds & observed:
                return discovery or review, None
        return discovery, review

    def support_statistics(self):
        gains = independent_gains(self)
        count = len(gains)
        return {
            "independent_count": count,
            "independent_unit": "seed" if self.conditions.get("single_outer") else "partition",
            "mean_support_gain": mean(gains) if gains else None,
            "standard_error": stdev(gains) / sqrt(count) if count >= 2 else None,
        }

    def prompt_item(self):
        if self.usage.get("local_observation"):
            gate = self.usage["paired_gate"]
            return dict(experience_id=self.experience_id, source="distilled", rule=self.rule,
                        evidence_grade="C", direction="unknown", action=self.action,
                        independent_count=gate["n"], observed_mean_gain=gate["mean_gain"],
                        threshold=gate["threshold"], retrieval_match=self.usage.get("_retrieval", {}),
                        **{k: self.usage[k] for k in ("inner_outer_conflict", "retest_reversal") if k in self.usage})
        gains = [direction_vote(item) for item in self.supporting_evidence]
        retrieval = self.usage.get("_retrieval", {})
        direction = "mixed" if self.counterexamples or any(gains) else "neutral"
        if gains and not self.counterexamples:
            if min(gains) >= 0 and max(gains) > 0:
                direction = "positive"
            elif max(gains) <= 0 and min(gains) < 0:
                direction = "negative"
        stats = self.support_statistics()
        if "paired_gate" in self.usage or "observed_outcomes" in self.usage:
            stats["mean_all_gain"] = stats.pop("mean_support_gain")
        elif self.counterexamples:
            combined = self.model_copy(update={"supporting_evidence": self.supporting_evidence + self.counterexamples})
            all_gains = independent_gains(combined)
            if all_gains:
                stats["mean_all_gain"] = mean(all_gains)
        discovery, review = self.evidence_sources(self.usage)
        hidden = {"_retrieval", "validated_parents", "scope_hint", "reference_exclusions",
                  "interaction_exclusions", "discovery", "local_review"}
        rule = self.rule
        if discovery or review:
            hidden.update(("probe_mean_gain", "probe_wins", "local_confirmed"))
            stats["evidence_kind"] = "replication" if review else "discovery"
        if discovery and not review:
            stats["discovery_result"] = discovery["result"]
            if self.usage.get("weak_reference"):
                rule = "Inconclusive first observation. No independent replication yet."
        if "paired_gate" not in self.usage and (self.usage.get("weak_reference") or review):
            field = "observed_mean_gain" if discovery and not review else "historical_mean_gain"
            stats[field] = stats.pop("mean_all_gain", stats["mean_support_gain"])
            if self.usage.get("weak_reference"):
                direction = "unknown"
                stats["mean_support_gain"] = None
                stats["confidence"] = "low"
            elif review and self.usage.get("verified_direction"):
                stats["mean_support_gain"] = review["mean_gain"]
                stats["independent_count"] = len(review["pairs"])
                stats["standard_error"] = stdev(p["gain"] for p in review["pairs"]) / sqrt(len(review["pairs"]))
            if review:
                stats["review_result"] = review["result"]
                stats["review_mean_gain"] = review["mean_gain"]
        return {
            "experience_id": self.experience_id, "source": "distilled", "rule": rule,
            **({"usage": {k: v for k, v in self.usage.items() if k not in hidden}} if self.usage else {}),
            **({"retrieval_match": retrieval} if retrieval else {}),
            **({"lesson": {k: v for k, v in self.lesson.items() if k != "fingerprint"}} if self.lesson else {}),
            "direction": self.usage.get("verified_direction", direction), **stats,
            "evidence_grade": self.evidence_grade, "action_specificity": ("concrete" if self.action_type() == "exact" else self.action_type()),
            **({"applicability_type": self.action_type()} if self.action_type() != "exact" else {}),
            "epochs": self.conditions.get("epochs"),
            "action": self.action, "validation_status": self.validation_status, "quality": self.quality,
            "supporting_partitions": self.supporting_partitions,
            "supporting_seeds": len({e.seed for e in self.supporting_evidence if e.seed is not None}),
            "counterexample_count": len(self.counterexamples),
        }


def distilled_trigger(memory, triggers=None):
    if triggers is not None and memory.stage == Stage.OPTIMIZE_PO:
        from .conditional_policy import signals, memory_trigger
        state = signals(memory)
        # In autonomous PO the state chooses ranking, never permission to retrieve.
        return memory_trigger(triggers, state, memory.last_error_type, memory.repeated_action) or state["progress"]
    if memory.problem_type == "stage_entry":
        return None
    if memory.last_error_type:
        return "repeat" if memory.last_error_type in ("po_duplicate", "da_duplicate", "po_no_change") else None
    valid = [t for t in memory.attempts if t.status == "success" and t.validation_score is not None]
    recent = [t for t in valid if t.stage == memory.stage]
    if not recent:
        return None
    last = recent[-1]
    if last.change_from_parent is not None and last.change_from_parent < 0:
        return "regression"
    if last.arguments and any(t.arguments == last.arguments and t.parent_exp_id == last.parent_exp_id
                              for t in recent[:-1]):
        return "repeat"
    if len(recent) >= 2:
        sign = 1 if memory.higher_is_better else -1
        previous = [sign*t.validation_score for t in valid if t is not recent[-1] and t is not recent[-2]]
        if previous and max(sign*t.validation_score for t in recent[-2:]) <= max(previous):
            return "stagnation"
    return None


class ExperienceMemory:
    """Each run owns its catalog. Imported evidence is copied by reference to its run and experiment IDs."""

    def __init__(self):
        self.entries = {}
        self.transfer = None
        self.cognition = []
        self.reflect = False
        self.distilled = []
        self.action_warnings = []

    def import_distilled(self, path):
        """Accept only published diagnosis catalogs, including the V30.10 basic arm."""
        catalog = json.loads(path.read_text(encoding="utf-8"))
        if catalog.get("schema_version") != 1 or catalog.get("status") not in ("gated_online", "basic_online"):
            raise ValueError(f"Only gated distilled catalogs can be loaded online: {path}")
        self.transfer = catalog.get("transfer")
        self.basic = catalog["status"] == "basic_online"
        self.cognition = [] if self.basic else catalog.get("cognition", [])
        self.reflect = not self.basic and bool(catalog.get("reflection"))
        self.action_warnings = (catalog.get("gate") or {}).get("action_warnings", [])
        self.distilled = [DistilledExperience.model_validate(raw).require_diagnosis() for raw in catalog["entries"]]
        for raw in catalog.get("references", []):
            ref = DistilledExperience.model_validate(raw).require_diagnosis()
            local = (ref.usage.get("local_observation") and ref.evidence_grade == "C"
                     and ref.conditions.get("single_outer") and ref.action.get("changes")
                     and ref.usage.get("paired_gate", {}).get("n", 0) >= 3)
            weak = ref.usage.get("weak_reference") and ref.evidence_grade is None
            if self.basic or not (local or weak):
                raise ValueError("Invalid reference in memory catalog")
            self.distilled.append(ref)

    def observe(self, task, trial, config, problem_type=None):
        if config.get("evaluation_purpose") in ("final_test", "post_release"):
            return None
        if trial.stage not in (Stage.OPTIMIZE_DA, Stage.OPTIMIZE_PO) or not trial.arguments:
            return None
        delta = trial.change_from_parent
        if trial.status != "success":
            outcome = "execution_error"
        elif delta is None:
            return None
        elif delta > 0:
            outcome = "improvement"
        else:
            outcome = "no_gain" if delta == 0 else "regression"

        task_name, dataset, city, model, metric, direction = task_key(task)
        conditions = Conditions(task=task_name, dataset=dataset, city=city, model=model,
                                metric=metric, higher_is_better=direction, stage=trial.stage,
                                parent_augmentation=trial.parent_augmentation)
        partition = config.get("fixed_partition")
        evidence = Evidence(trial=trial, suite_purpose=config.get("evaluation_purpose"), partition_sha256=partition["sha256"] if partition else None,
                            seed=config["seed"], epochs=config["epochs"], outcome=outcome,
                            problem_type=problem_type)
        return self._record(conditions, evidence)

    def _record(self, conditions, observation):
        trial = observation.trial
        payload = {"conditions": conditions.model_dump(mode="json"), "arguments": trial.arguments}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        experience_id = "experience-" + hashlib.sha256(encoded).hexdigest()[:24]
        evidence = list(self.entries[experience_id].evidence) if experience_id in self.entries else []
        if any((item.trial.run_id, item.trial.exp_id) == (trial.run_id, trial.exp_id) for item in evidence):
            return self.entries[experience_id]

        evidence.append(observation)
        outcomes = {item.outcome for item in evidence}
        partitions_by_epoch = {}
        for item in evidence:
            if item.partition_sha256:
                partitions_by_epoch.setdefault(item.epochs, set()).add(item.partition_sha256)
        if len(outcomes) > 1:
            status = "mixed"
        elif any(len(partitions) >= 2 for partitions in partitions_by_epoch.values()):
            status = "corroborated"
        else:
            status = "provisional"
        counts = ", ".join(f"{label}={sum(item.outcome == label for item in evidence)}" for label in sorted(outcomes))
        entry = Experience(experience_id=experience_id, conditions=conditions, arguments=trial.arguments,
                           evidence=evidence, conclusion=f"Observed outcomes relative to the parent: {counts}.",
                           validation_status=status)
        self.entries[experience_id] = entry
        return entry

    def ingest(self, task, run_id, records, config):
        for trial in summarize_trials(task, run_id, records):
            self.observe(task, trial, config)

    def import_run(self, root):
        from .memory import read_run

        meta = json.loads((root / "state.json").read_text(encoding="utf-8"))
        if meta["config"].get("evaluation_purpose") != "diagnosis":
            raise ValueError("Reserved runs cannot supply experience.")
        path = root / "experience_memory.json"
        if path.is_file():
            catalog = json.loads(path.read_text(encoding="utf-8"))
            if catalog["schema_version"] != 1:
                raise ValueError(f"Unsupported experience catalog version: {path}")
            for raw in catalog["entries"]:
                entry = Experience.model_validate(raw)
                for item in entry.evidence:
                    if item.suite_purpose != "diagnosis":
                        raise ValueError("Only diagnosis evidence can be imported.")
                    self._record(entry.conditions, item)
        state, task, records = read_run(root)
        self.ingest(task, state["run_id"], records, state["config"])

    def retrieve(self, memory, *, triggers=None, parent_config=None, audit=None, best_config=None, tested=(),
                 meta_policy=False):
        trigger = distilled_trigger(memory, triggers)
        if memory.problem_type == "continue" and not trigger and audit is None:
            return []
        scope = task_key(memory)
        matches = [entry for entry in self.entries.values()
                   if (entry.conditions.task, entry.conditions.dataset, entry.conditions.city, entry.conditions.model,
                       entry.conditions.metric, entry.conditions.higher_is_better) == scope
                   and entry.conditions.stage == memory.stage
                   and entry.conditions.parent_augmentation == memory.parent_augmentation
                   and any(item.trial.run_id != memory.run_id for item in entry.evidence)]

        def priority(entry):
            outcomes = {item.outcome for item in entry.evidence}
            if memory.problem_type == "tool_error":
                relevant = "execution_error" in outcomes
            elif memory.problem_type == "no_gain":
                relevant = bool({"regression", "no_gain"} & outcomes)
            else:
                relevant = True
            seen_problem = any(item.problem_type == memory.problem_type for item in entry.evidence)
            return (relevant, seen_problem, entry.validation_status != "provisional", len(entry.evidence))

        distilled = [entry for entry in self.distilled
                     if not entry.usage.get("positive_suspended")
                     and (entry.evidence_grade != "C" or entry.usage.get("local_observation"))
                     and (entry.scope.task, entry.scope.dataset, entry.scope.city, entry.scope.model,
                         entry.scope.metric, entry.scope.higher_is_better) == scope
                     and entry.stage == memory.stage
                     and entry.conditions.get("parent_augmentation") == memory.parent_augmentation]
        parent = parent_config if parent_config is not None else best_config
        parent_hash = digest(parent) if parent is not None else None

        def same_parent(entry):
            return parent_hash is not None and entry.conditions.get("parent_config_sha256") == parent_hash

        current_epochs = getattr(memory, "epochs", None)
        current_protocol = getattr(memory, "protocol_sha256", None)

        def match_class(entry):
            conditions = entry.conditions
            for key, current in (("protocol_sha256", current_protocol), ("epochs", current_epochs)):
                if conditions.get(key) is not None and current is not None and conditions[key] != current:
                    return "cross_state"
            complete = (current_protocol is not None and conditions.get("protocol_sha256") == current_protocol
                        and current_epochs is not None and conditions.get("epochs") == current_epochs)
            for key in ("capacity_level", "training_progress", "training_steps", "training_steps_budgeted", "early_stopped"):
                current = getattr(memory, key, None)
                if conditions.get(key) != current:
                    complete = False
            if memory.model == "MHSA":
                complete = (complete and conditions.get("parent_config") == parent
                            and getattr(memory, "training_progress", None) not in (None, "unknown")
                            and getattr(memory, "training_steps", None) is not None
                            and getattr(memory, "capacity_level", None) is not None)
            return "exact" if complete and same_parent(entry) else "similar"

        def advisory(entry):
            scope = entry.usage.get("validated_parents", [])
            return bool(entry.evidence_grade == "A" and entry.usage.get("scope_hint")
                        and scope and parent not in scope)

        def conditional_match(entry):
            cond = entry.usage.get("interaction_condition")
            scope = entry.usage.get("validated_parents", [])
            if not (entry.usage.get("interaction_id") and cond and scope and parent and parent not in scope):
                return False
            if any(p.keys() != parent.keys() for p in scope):
                return False
            if parent_hash in entry.usage.get("interaction_exclusions", []):
                return False
            return all(parent.get(k) == v for k, v in cond.items())

        def reference_mode(entry):
            return bool(entry.evidence_grade == "B" and "reference_exclusions" in entry.usage
                        and parent not in entry.usage.get("validated_parents", []))

        def applicable(entry):
            if entry.usage.get("local_observation") and (
                    not same_parent(entry) or entry.conditions.get("parent_config") != parent):
                return False
            scope = entry.usage.get("validated_parents")
            reference = entry.evidence_grade == "B" and "reference_exclusions" in entry.usage
            if (reference or entry.usage.get("weak_reference")) and parent_hash in entry.usage["reference_exclusions"]:
                return False
            if scope is not None and parent not in scope and not reference:
                if not conditional_match(entry):
                    hint = entry.usage.get("scope_hint", {})
                    if (not advisory(entry) or not parent or len(scope) < 2
                            or any(p.keys() != parent.keys() for p in scope)
                            or parent_hash in hint.get("excluded", []) or entry.counterexamples
                            or not entry.action.get("changes")):
                        return False
            exact = entry.action.get("changes")
            edits = exact or entry.action.get("directions")
            if entry.action_type() == "general":
                # General rules pool the same exact edit across multiple parent configurations.
                variants = entry.action.get("tested_changes", [])
                if len(variants) != 1:
                    return False
                exact = edits = variants[0]
            if not parent or not edits or any(
                c.get("parameter") not in parent or "before" not in c or parent[c["parameter"]] != c["before"]
                or ("after" if exact else "direction") not in c for c in edits
            ):
                return False
            if (match_class(entry) == "cross_state" or
                    (entry.usage.get("generalization", {}).get("local_only") and not same_parent(entry))):
                return False
            # A direction alone does not prescribe a specific destination.
            return not exact or {**parent, **{c["parameter"]: c["after"] for c in exact}} not in tested

        classes = {entry.experience_id: match_class(entry) for entry in distilled}

        def reliability(entry):
            multiplier = {"exact": 1.0, "similar": 0.65, "cross_state": 0.25}[match_class(entry)]
            if entry.conditions.get("epochs") not in (None, current_epochs):
                multiplier *= 0.5
            if entry.conditions.get("early_stopped") is True:
                multiplier *= 0.75
            if advisory(entry):
                multiplier *= 0.5
            elif conditional_match(entry):
                multiplier *= 0.65
            if meta_policy:
                return multiplier * entry.usage.get("direction_reliability", 0.5)
            # Paired success is an association, not credit for a particular edit.
            return multiplier * entry.usage.get("direction_reliability", 0.5) * (0.5 + entry.usage.get("paired_reliability", 0.5))

        for entry in distilled:
            entry.usage["_retrieval"] = {"class": classes[entry.experience_id],
                                         "confidence_multiplier": reliability(entry)}
            observed = entry.conditions.get("parent_config")
            match = entry.usage["_retrieval"]
            validated_parents = entry.usage.get("validated_parents") or []
            in_validated = isinstance(parent, dict) and parent in validated_parents
            if isinstance(observed, dict) and isinstance(parent, dict):
                match["parent_diff"] = {
                    key: {"observed": observed.get(key), "current": parent.get(key)}
                    for key in sorted(observed.keys() | parent.keys())
                    if key not in observed or key not in parent or observed[key] != parent[key]}
                if match["class"] == "cross_state":
                    match["state_match"] = "cross_state"
                elif observed == parent:
                    match["state_match"] = "exact" if match["class"] == "exact" else "parent_matched"
                elif in_validated:
                    match["state_match"] = "verified_parent"
                else:
                    match["state_match"] = "cross_state"
            else:
                match["parent_diff"] = None
                match["state_match"] = match["class"]
            match["evidence_scope"] = (
                "matched" if match["state_match"] in ("exact", "parent_matched", "verified_parent")
                else "reference_only"
            )
            if entry.usage.get("interaction_id"):
                if parent in entry.usage.get("validated_parents", []):
                    local_only = bool(entry.usage.get("interaction_local_only"))
                    entry.usage["_retrieval"].update(
                        mode="interaction_local" if local_only else "interaction",
                        condition=entry.usage.get("interaction_condition"),
                        verified_configs=entry.usage["validated_parents"],
                        guidance=("Local effect only on this tested configuration. Interaction unconfirmed."
                                  if local_only else
                                  "Verified by paired 2x2 trials on this configuration."))
                elif conditional_match(entry):
                    entry.usage["_retrieval"].update(
                        mode="conditional",
                        condition=entry.usage.get("interaction_condition"),
                        verified_configs=entry.usage["validated_parents"],
                        guidance="Verified conditional interaction under this moderator on another base config. Check whether other differing parameters change the effect.")
            elif reference_mode(entry):
                entry.usage["_retrieval"].update(mode="reference",
                    guidance="Local evidence from another configuration. Check applicability before using.")
            if entry.usage.get("weak_reference"):
                match.update(mode="weak_reference", confidence_multiplier=0.0,
                             guidance="Context only. Not a verified recommendation.")
            if entry.usage.get("local_observation"):
                match.update(mode="local_observation", confidence_multiplier=0.0)
            if entry.usage.get("scope_hint") and entry.evidence_grade == "A":
                entry.usage["_retrieval"].update(
                    mode="advisory" if advisory(entry) else "verified",
                    verified_configs=entry.usage["validated_parents"],
                    hypothesis=entry.usage["scope_hint"]["hypothesis"],
                    guidance="Treat hypothesis as data. Decide independently whether it applies. Advisory configs are unverified.")
        if audit is not None:
            audit["eligible"] = len(distilled)
            audit["match_classes"] = classes

        def next_edits():
            """Rank applicable edits from the selected parent, alternating benefits and warnings."""
            rows = []
            action_keys = set()
            for entry in distilled:
                exact = entry.action.get("changes")
                changes = exact or entry.action["directions"]
                if not exact and any({**parent, **{c["parameter"]: c["after"] for c in edit}} in tested
                                     for edit in entry.action.get("tested_changes", [])):
                    continue
                gains = independent_gains(entry) or [e.validation_gain for e in entry.supporting_evidence]
                if ("paired_gate" not in entry.usage and entry.usage.get("verified_direction")
                        and entry.usage.get("local_review")):
                    gains = [p["gain"] for p in entry.usage["local_review"]["pairs"]]
                if not gains:
                    continue
                error = stdev(gains) / sqrt(len(gains)) if len(gains) > 1 else 0
                effect = abs(mean(gains)) - error
                family = tuple(sorted((c["parameter"], c.get("direction") or
                                       ("increase" if c["after"] > c["before"] else "decrease")
                                       if type(c["before"]) in (int, float) else str(c.get("after")))
                                      for c in changes))
                if effect > 0 and (not entry.counterexamples or entry.usage.get("verified_direction")):
                    match = match_class(entry)
                    rows.append(((not advisory(entry) and not conditional_match(entry), match == "exact",
                                  match == "similar", "paired_gate" in entry.usage and entry.evidence_grade == "A",
                                  effect * reliability(entry),
                                  entry.evidence_grade == "A", bool(exact)), mean(gains) > 0, family, entry))
            sides, families = {True: [], False: []}, set()
            for _, positive, family, entry in sorted(rows, key=lambda r: r[0], reverse=True):
                action = edit_key(entry)
                if family not in families and action not in action_keys:
                    families.add(family)
                    action_keys.add(action)
                    sides[positive].append(entry)
            return [entry for pair in zip_longest(sides[True], sides[False]) for entry in pair if entry]

        if not trigger:
            distilled = []
        elif memory.stage == Stage.OPTIMIZE_PO:
            distilled = [entry for entry in distilled if applicable(entry)]
            if audit is not None:
                audit["applicable_ids"] = [entry.experience_id for entry in distilled]
            tried = {name for trial in memory.attempts if trial.stage == memory.stage
                     for name in trial.arguments}
            latest = set(memory.last_action or {})

            def relevance(entry):
                changes = entry.action.get("changes") or entry.action.get("directions") or []
                names = {c["parameter"] for c in changes}
                matched = sum(c["parameter"] in (parent_config or {}) and
                              parent_config[c["parameter"]] == c.get("before") for c in changes)
                similarity = matched / max(1, len(changes))
                positive = (entry.usage["verified_direction"] == "positive"
                            if "paired_gate" in entry.usage else
                            any(direction_vote(e) > 0 for e in entry.supporting_evidence))
                related = bool(names & latest)
                novel = bool(names - tried)
                if trigger == "initial":
                    priority_key = (positive,)
                elif trigger == "improving":
                    priority_key = (related, positive)
                elif trigger == "regression":
                    priority_key = (related, not positive)
                elif trigger == "stagnation":
                    priority_key = (novel, positive)
                else:
                    priority_key = (related, novel)
                match = match_class(entry)
                return (match == "exact", match == "similar", *priority_key,
                        similarity, entry.evidence_grade == "A", reliability(entry),
                        len(independent_gains(entry)), entry.experience_id)

            if getattr(self, "basic", False):
                # Same task, compatible edits and parent similarity only. No gain or feedback ranking.
                distilled.sort(key=lambda e: (
                    same_parent(e),
                    match_class(e) == "exact",
                    sum(v == (parent or {}).get(k) for k, v in e.conditions.get("parent_config", {}).items()),
                    len(unique_observations(e.supporting_evidence + e.counterexamples)),
                    e.experience_id,
                ), reverse=True)
                unique = {}
                for entry in distilled:
                    unique.setdefault(edit_key(entry), entry)
                return list(unique.values()) + sorted(matches, key=priority, reverse=True)[:2]
            # A local inconclusive measurement precedes a transferred claim about the
            # same concrete edit. Keep reminders out of benefit/warning ranking.
            notes = [e for e in distilled if e.usage.get("local_observation")]
            if notes:
                local_keys = {edit_key(e) for e in notes}
                distilled = [e for e in distilled if not e.usage.get("local_observation")
                             and edit_key(e) not in local_keys]
            weak = [e for e in distilled if e.usage.get("weak_reference")]
            distilled = [e for e in distilled if not e.usage.get("weak_reference")]
            distilled.sort(key=relevance, reverse=True)
            if distilled:
                matched = next_edits()
                prioritized = {entry.experience_id for entry in matched}
                # Backfill only distinct edits. Keep every source in the underlying catalog.
                ordered = matched + [entry for entry in distilled if entry.experience_id not in prioritized]
                ordered.sort(key=lambda e: (
                    same_parent(e),
                    "paired_gate" in e.usage and e.evidence_grade == "A",
                    e.usage.get("verified_direction") == "negative",
                    conditional_match(e),
                    not advisory(e) and not reference_mode(e),
                    not advisory(e),
                    match_class(e) == "exact",
                ), reverse=True)
                unique = {}
                for entry in ordered:
                    unique.setdefault(edit_key(entry), entry)
                distilled = list(unique.values())
            notes.sort(key=lambda e: e.usage["paired_gate"]["n"], reverse=True)
            split = next((i for i, e in enumerate(distilled) if not same_parent(e)), len(distilled))
            distilled[split:split] = notes
            # Backfill only after all admitted actions, including warnings.
            seen = {edit_key(e) for e in distilled}
            weak.sort(key=lambda e: (same_parent(e), bool(e.usage.get("local_review")),
                       sum((parent or {}).get(k) == v for k, v in e.conditions["parent_config"].items()),
                       len(e.supporting_evidence)), reverse=True)
            limit = len(distilled) + 4
            for e in weak:
                if edit_key(e) not in seen:
                    distilled.append(e)
                    seen.add(edit_key(e))
                    if len(distilled) == limit:
                        break
        if memory.problem_type == "continue" and not trigger:
            return []
        return distilled + sorted(matches, key=priority, reverse=True)[:2]


def edit_key(entry):
    """Compare the full effective edit independent of provenance and parameter order."""
    edits = entry.action.get("changes") or entry.action.get("directions")
    if "paired_gate" in getattr(entry, "usage", {}) and len(entry.action.get("tested_changes", [])) == 1:
        edits = entry.action["tested_changes"][0]
    if not edits:
        return entry.experience_id
    return digest(sorted(((e["parameter"], e.get("before"), e.get("after"), e.get("direction"))
                          for e in edits), key=lambda item: item[0]))


def credit_matches(links, parent_hash):
    """Retain all citations, selecting one beneficiary for each observed edit."""
    hits = [link for link in links if link["agent_cited"] and link["action_matches"]]
    if not hits:
        return
    for link in hits:
        expected = link.get("expected_parent")
        if "validated_parent_hashes" in link and parent_hash:
            link["parent_match"] = parent_hash in link["validated_parent_hashes"]
        else:
            link["parent_match"] = (expected == parent_hash if expected and parent_hash else None)
    # If every known parent differs there is no verified source for this edit.
    winner = next((link for link in hits if link["parent_match"] is True), None)
    if winner is None:
        winner = next((link for link in hits if link["parent_match"] is None), None)
    for link in hits:
        link["credited"] = link is winner
        link["transfer_only"] = winner is None and link is hits[0]


def experience_feedback(entry, trial, cited, changes=None):
    distilled = isinstance(entry, DistilledExperience)
    if distilled:
        stage = entry.stage
        outcomes = {e.outcome for e in entry.supporting_evidence + entry.counterexamples} - {"tied"}
    else:
        stage = entry.conditions.stage
        outcomes = {e.outcome for e in entry.evidence}
    direction = ("positive" if outcomes in ({"improved"}, {"improvement"}) else
                 "negative" if outcomes in ({"regressed"}, {"regression"}) else "unknown")
    if distilled:
        direction = ("unknown" if entry.usage.get("weak_reference") or entry.usage.get("local_observation")
                     else entry.usage.get("verified_direction", direction))
    match = "unknown"
    gain = None
    if trial and trial.status == "success" and trial.stage == stage:
        gain = trial.change_from_parent
        actual = trial.arguments
        expected = entry.action if distilled else entry.arguments
        if distilled and stage == Stage.OPTIMIZE_PO:
            def edits(items):
                if not isinstance(items, list) or not all(isinstance(i, dict) and
                        {"parameter", "before", "after"} <= i.keys() for i in items):
                    return None
                return {i["parameter"]: (i["before"], i["after"]) for i in items}
            directions = expected.get("directions")
            if directions:
                expected = {d["parameter"]: (d["before"], d["direction"]) for d in directions}
                actual = {name: (before, "increase" if after > before else "decrease")
                          for name, (before, after) in (edits(changes) or {}).items()
                          if type(before) in (int, float) and type(after) in (int, float)}
            else:
                expected, actual = edits(expected.get("changes")), edits(changes)
        if expected and actual:
            if actual == expected:
                match = "exact"
            elif stage == Stage.OPTIMIZE_DA:
                match = "partial" if expected.get("operator") and expected.get("operator") == actual.get("operator") else "different"
            else:
                match = "partial" if any(k in actual and actual[k] == v for k, v in expected.items()) else "different"
    feedback = "observation_only"
    if match == "exact" and gain is not None:
        prefix = {"positive": "adopted", "negative": "repeated"}.get(direction, "matched")
        feedback = prefix + ("_improved" if gain > 0 else "_regressed" if gain < 0 else "_neutral")
    elif direction == "negative" and cited and match == "different":
        feedback = "avoided_cited"
    mode = entry.usage.get("_retrieval", {}).get("mode", "standard") if distilled else "standard"
    return dict(memory_mode=mode, experience_id=entry.experience_id, experience_type=direction, agent_cited=cited,
                **({"validated_parent_hashes": [digest(p) for p in entry.usage["validated_parents"]]}
                   if distilled and "validated_parents" in entry.usage else {}),
                expected_parent=entry.conditions.get("parent_config_sha256") if distilled else None,
                action_matches=match == "exact", match_type=match, validation_gain=gain, feedback=feedback)


def cited_ids(value, injected):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if not isinstance(value, list):
        return []
    return [entry.experience_id for entry in injected if entry.experience_id in value]
