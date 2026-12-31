"""Share validated training artifacts within one sequential comparison block."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from .splits import digest


def data_digest(sessions):
    """Digest the training data. Each run writes its own cohort subset, so compare that by content, not by path."""
    data = json.loads(sessions.read_text(encoding="utf8"))
    files = data.get("files") if isinstance(data, dict) else None
    folder = sessions.parent.resolve()
    local = {name: Path(path) for name, path in (files or {}).items() if Path(path).resolve().parent == folder}
    if not local:
        return digest(sessions)
    data["files"] = {**files, **{name: "sha256:" + digest(path) for name, path in local.items()}}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class BaselinePool:
    def __init__(self, *, share_po=True):
        self.share_po = share_po
        self.entries = {}
        self.outer_scores = {}
        self.trials = {}
        self.trial_keys = {}

    def checkpoint(self, partition):
        signature, root, validation, files = self.entries[partition]
        return dict(signature=signature, root=str(root), validation=validation, files=files,
                    outer=self.outer_scores[partition])

    def restore_baseline(self, partition, saved, study):
        root = Path(saved["root"]).resolve()
        if not root.is_relative_to(study.resolve()):
            raise ValueError("Baseline outside this study")
        for relative, checksum in saved["files"].values():
            artifact = (root / relative).resolve()
            if not artifact.is_relative_to(root) or digest(artifact) != checksum:
                raise ValueError("Changed baseline artifact")
        self.entries[partition] = tuple(saved["signature"]), root, saved["validation"], saved["files"]
        self.outer_scores[partition] = saved["outer"]

    def train_po(self, state, backend, exp_id, sessions, overrides):
        cfg = state.config
        if cfg.evaluation_purpose not in ("diagnosis", "policy_selection") or not cfg.save_weights:
            raise ValueError("PO sharing requires sealed diagnosis weights.")
        partition = (cfg.fixed_partition.sha256, cfg.seed)
        signature = self.entries[partition][0]
        config = json.dumps(backend.model_configuration(overrides), sort_keys=True, allow_nan=False)
        key = (partition, state.task.model, state.task.dataset, data_digest(sessions),
               cfg.gpu_id, cfg.threads, config)
        if signature[:3] != key[1:4] or signature[-2:] != key[4:6]:
            raise ValueError("PO training context differs from shared baseline.")
        self.trial_keys[state.run_id, exp_id] = key
        if key not in self.trials:
            state.trace("training_start", exp_id=exp_id)
            validation, test, artifacts = backend.train(exp_id, sessions, overrides)
            if test or not {"weights", "model_config", "validation", "split_info"} <= artifacts.keys():
                raise ValueError("Incomplete or unsealed PO result.")
            files = {name: (path, digest(state.root / path)) for name, path in artifacts.items()
                     if name in {"weights", "model_config", "validation", "split_info", "log"}}
            self.trials[key] = state.root, exp_id, dict(validation), files
            return validation, test, artifacts
        return self.restore_trial(state, exp_id, key)

    def restore_trial(self, state, exp_id, key, *, prefix=False):
        self.trial_keys[state.run_id, exp_id] = key
        root, original, validation, files = self.trials[key]
        artifacts = {}
        for name, (path, checksum) in files.items():
            target = state.root / ("logs/" + exp_id + ".log" if name == "log" else
                                   "artifacts/experiments/" + exp_id + "/" + Path(path).name)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(root / path, target)
            if digest(target) != checksum:
                raise ValueError("Shared PO artifact changed.")
            artifacts[name] = state.relative(target)
        state.trace("prefix_restored" if prefix else "po_reused", exp_id=exp_id, source_run_id=root.name,
                    source_exp_id=original, weights_sha256=files["weights"][1])
        return dict(validation), {}, artifacts

    def score(self, harness, suite, case, source, scorer):
        """Keep outer feedback outside the inner loop. Score the shared weights once."""
        from .state import write_json

        state = harness.state
        key = (case.partition.sha256, case.seed)
        if suite.purpose not in ("diagnosis", "policy_selection") or key not in self.entries:
            raise ValueError("No matching baseline for outer scoring.")
        summary = json.loads((state.root / "summary.json").read_text(encoding="utf8"))
        exp = summary["baseline_exp_id"]
        cached = self.outer_scores.get(key)
        trials = {r.exp_id: self.trial_keys[state.run_id, r.exp_id] for r in state.records
                  if r.status == "success" and (state.run_id, r.exp_id) in self.trial_keys}
        state.cached_outer = {eid: self.outer_scores[k] for eid, k in trials.items()
                              if k in self.outer_scores}
        scorer(harness, suite, case, source, skip_baseline=cached is not None)
        path = state.root / "outer_metrics.json"
        metrics = json.loads(path.read_text(encoding="utf8"))
        metrics.update(state.cached_outer)
        for eid, trial_key in trials.items():
            self.outer_scores[trial_key] = metrics[eid]
        if cached is None:
            self.outer_scores[key] = metrics[exp]
        else:
            metrics[exp] = cached
            write_json(path, metrics)
            state.trace("outer_baseline_reused", exp_id=exp)


    def train(self, state, backend, exp_id, sessions):
        cfg = state.config
        if cfg.evaluation_purpose not in ("diagnosis", "policy_selection") or not cfg.save_weights:
            raise ValueError("Baseline sharing requires a validation-only search with saved weights.")
        key = (cfg.fixed_partition.sha256, cfg.seed)
        signature = (state.task.model, state.task.dataset, data_digest(sessions),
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
