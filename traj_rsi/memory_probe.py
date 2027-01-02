"""One fixed configuration on one diagnosis seed, without an LLM or optimizer."""
import json
import sys
from pathlib import Path
from uuid import uuid4
from eval_harness import sequence, porto
from eval_harness.suite import digest_json
from harness.backend import read_model_config
from harness.orchestrator import HarnessOrchestrator
from harness.policy_registry import read_json
from harness.profile import load_profile
from harness.schemas import RunConfig, TaskSpec
from harness.search_space import attach_constraints, legal_config


def training_starts(folder):
    """Include attempts interrupted before their case report was written."""
    total = 0
    for trace in folder.rglob("trace.jsonl"):
        with trace.open(encoding="utf8") as stream:
            for line in stream:
                if "training_start" in line and json.loads(line).get("event") == "training_start":
                    total += 1
    return total


def probe_profile(suite):
    from harness.training_actions import extend
    profile, model = load_profile(suite.task, suite.dataset, suite.model, mode="po")
    model = extend(model, suite)
    space = dict(space={k: dict(v) for k, v in model["parameters"].items() if v.get("tunable", True)})
    attach_constraints(space, suite.model, model)
    return profile, model, space


class Probe:
    def __init__(self, args, suite, folder):
        if suite.purpose != "diagnosis" or suite.mode != "po" or len({
                c.partition.sha256 for c in suite.cases}) != 1:
            raise ValueError("Probes require one shared diagnosis partition")
        self.suite, self.folder, self.gpu = suite, folder, args.gpu_id
        self.lr_usage = {}
        self.limit = None
        self.started = training_starts(folder)
        self.adapter = porto if suite.model == "MulT-TTE" else sequence
        self.root = (porto.source_dir(args.data_root) if self.adapter is porto
                     else sequence.source_dir(args.data_root, suite))
        self.adapter.verify(self.root, suite)
        self.profile, self.model, self.space = probe_profile(suite)

    def calls_for(self, config, seed):
        return training_starts(self.folder / str(seed) / digest_json(config)[:16])

    def legal(self, config):
        return legal_config(self.space, config)

    def __call__(self, config, seed):
        s = self.suite
        if not self.legal(config):
            raise ValueError("Invalid held configuration")
        cache = self.folder / str(seed) / (digest_json(config) + ".json")
        if cache.exists():
            saved = read_json(cache)
            if saved.get("lr_usage"):
                self.lr_usage[digest_json(config), seed] = saved["lr_usage"]
            return saved["score"]
        if self.limit is not None and self.started >= self.limit:
            raise ValueError("C outer training budget exhausted. No additional training is permitted.")
        self.started += 1
        case = s.cases[0].model_copy(update={"seed": seed})
        task = TaskSpec(**s.model_dump(include={"model","task","dataset","city","metric_name",
                                                "higher_is_better","mode"}))
        options = RunConfig(python=Path(sys.executable).absolute(), formatted_input=self.root,
            runs_dir=self.folder / str(seed) / digest_json(config)[:16], seed=seed, gpu_id=self.gpu,
            fixed_partition=case.partition, experience_retrieval=False, save_weights=True,
            sequence_outer_validation=sequence.nested_validation(s), evaluation_id=uuid4().hex,
            evaluation_purpose="diagnosis", protocol_sha256=s.training_protocol(), **s.budget.model_dump())
        harness = HarnessOrchestrator(task, options, self.profile, self.model, None)
        overrides = {k: v for k, v in config.items() if k in self.space["space"]}
        directory = harness.run(fixed_probe=overrides)
        record, = harness.state.records
        if read_model_config(directory, record) != config:
            raise ValueError(f"Realized configuration differs from proposal: {directory}")
        self.adapter.score(harness, s, case, self.root)
        from harness.state import write_json
        score = read_json(directory / "outer_metrics.json")[record.exp_id][s.metric_name]
        from harness.context import training_summary
        usage = training_summary(directory, record, s.metric_name).get("lr_usage")
        if usage:
            self.lr_usage[digest_json(config), seed] = usage
        write_json(cache, dict(score=score, directory=str(directory), lr_usage=usage))
        return score
