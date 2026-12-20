"""Share default training artifacts only within one sequential comparison block."""
from shutil import copyfile

from .splits import digest


class BaselinePool:
    def __init__(self):
        self.entries = {}
        self.outer_scores = {}

    def score(self, harness, suite, case, source, scorer):
        """Keep outer feedback outside the inner loop. Score the shared weights once."""
        import json
        from .state import write_json

        state = harness.state
        key = (case.partition.sha256, case.seed)
        if suite.purpose != "diagnosis" or key not in self.entries:
            raise ValueError("No matching baseline for outer scoring.")
        summary = json.loads((state.root / "summary.json").read_text(encoding="utf8"))
        exp = summary["baseline_exp_id"]
        cached = self.outer_scores.get(key)
        scorer(harness, suite, case, source, skip_baseline=cached is not None)
        path = state.root / "outer_metrics.json"
        metrics = json.loads(path.read_text(encoding="utf8"))
        if cached is None:
            self.outer_scores[key] = metrics[exp]
        else:
            metrics[exp] = cached
            write_json(path, metrics)
            state.trace("outer_baseline_reused", exp_id=exp)


    def train(self, state, backend, exp_id, sessions):
        cfg = state.config
        if cfg.evaluation_purpose != "diagnosis" or not cfg.save_weights:
            raise ValueError("Baseline sharing requires a validation-only search with saved weights.")
        key = (cfg.fixed_partition.sha256, cfg.seed)
        signature = (state.task.model, state.task.dataset, digest(sessions),
                     backend.model_configuration({}), cfg.gpu_id, cfg.threads)
        if key not in self.entries:
            state.trace("training_start", exp_id=exp_id)
            validation, test, artifacts = backend.train(exp_id, sessions, {})
            if test or not {"weights", "model_config", "validation", "split_info"} <= artifacts.keys():
                raise ValueError("Incomplete or unsealed shared baseline.")
            files = {name: (path, digest(state.root / path)) for name, path in artifacts.items()
                     if name in {"weights", "model_config", "validation", "split_info", "log"}}
            self.entries[key] = signature, state.root, dict(validation), files
            state.trace("baseline_created", exp_id=exp_id, weights_sha256=files["weights"][1])
            return validation, test, artifacts

        expected, root, validation, files = self.entries[key]
        if signature != expected:
            raise ValueError("Shared baseline data or training settings changed.")
        artifacts = {"sessions": state.relative(sessions)}
        for name, (path, checksum) in files.items():
            target = state.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(root / path, target)
            if digest(target) != checksum:
                raise ValueError("Shared baseline artifact changed.")
            artifacts[name] = path
        state.trace("baseline_reused", exp_id=exp_id, source_run_id=root.name,
                    weights_sha256=files["weights"][1])
        return dict(validation), {}, artifacts
