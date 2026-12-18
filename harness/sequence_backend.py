"""Harness adapter for the pre-split AugMove trajectory datasets."""
import json
import math
import os
from pathlib import Path

from .state import write_json


class SequenceBackend:
    augmentation = None

    def __init__(self, state, runner, profile, model_profile):
        self.state, self.runner = state, runner
        self.config, self.task = state.config, state.task
        self.defaults = {k: v["default"] for k, v in model_profile["parameters"].items()}
        self.baseline = state.root / "artifacts/splits.json"

    def format_data(self):
        outer = self.task.model == "MulT-TTE" and self.config.fixed_partition is not None
        if outer and (self.task.dataset != "porto" or self.config.evaluation_purpose not in
                      ("diagnosis", "policy_selection", "final_test")):
            raise ValueError("Expected Porto evolution protocol.")
        cohort = self.config.fixed_partition and self.config.evaluation_purpose == "diagnosis" and not outer
        sealed = self.config.fixed_partition and self.config.evaluation_purpose == "final_test"
        if self.config.sample_users or (self.config.fixed_partition and not (outer or cohort or sealed)):
            raise ValueError("These sequence files have no Joint76 user IDs. Use --sample-sequences.")
        files = self.files(self.config.formatted_input)
        nested = getattr(self.config, "sequence_outer_validation", False)
        if nested:
            from eval_harness.sequence import partitions
            inner_ids = partitions(self.config.formatted_input)["inner"]
        else:
            inner_ids = list(self.config.fixed_partition.user_ids) if cohort else None
        if outer or cohort or nested:
            del files["test"]
        for path in files.values():
            if not path.is_file():
                raise ValueError(f"Missing sequence input: {path}")
        write_json(self.baseline, {"validation_ids": inner_ids,
                                   "files": {k: str(v) for k, v in files.items()},
                                   "dataset": self.task.dataset, "model": self.task.model,
                                   "sample_sequences": self.config.sample_sequences})
        return self.baseline

    def preprocess(self):
        return ({"dataset": self.task.dataset, "split": self.split,
                 "sample_sequences": self.config.sample_sequences},
                {"sessions": self.state.relative(self.baseline)})

    def model_configuration(self, overrides):
        config = {**self.defaults, **overrides, "epochs": self.config.epochs}
        patience = getattr(self.config, "early_stopping_patience", None)
        if patience is not None:
            config["early_stopping_patience"] = patience
            if "patience" in config:
                config["patience"] = patience
        if self.task.model == "TrajBERT" and config["hidden_size"] % config["num_attention_heads"]:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        return config

    def train(self, exp_id, sessions, overrides):
        root = self.state.root / "artifacts/experiments" / exp_id
        paths = {"model_config": root / "model.json", "sessions": sessions,
                 "validation": root / "validation.json", "test": root / "test.json",
                 "log": self.state.root / "logs" / (exp_id + ".log")}
        write_json(paths["model_config"], self.model_configuration(overrides))
        cfg = self.config
        repo = Path(__file__).resolve().parents[1]
        device = "cpu" if cfg.gpu_id is None else f"cuda:{cfg.gpu_id}"
        with self.runner.gpu_lock():
            self.runner.run(["-m", "harness.sequence_train", sessions.resolve(), device, cfg.seed, int(cfg.save_weights)],
                            root, dict(os.environ, PYTHONPATH=str(repo), OMP_NUM_THREADS=str(cfg.threads),
                                       MKL_NUM_THREADS=str(cfg.threads), PYTHONUNBUFFERED="1"),
                            paths["log"], train=True)
        if cfg.save_weights:
            paths["weights"] = root / "weights.pt"
            if not paths["weights"].is_file():
                raise ValueError("Missing trained weights.")
        def read(key):
            data = json.loads(paths[key].read_text(encoding="utf8"))
            if self.task.metric_name not in data or not all(math.isfinite(v) and v >= 0 for v in data.values()):
                raise ValueError("Invalid sequence metrics.")
            return data
        paths["split_info"] = root / "split_info.json"
        if cfg.fixed_partition and (self.task.model == "MulT-TTE" or cfg.evaluation_purpose == "diagnosis"
                                    or getattr(cfg, "sequence_outer_validation", False)):
            del paths["test"]
            return read("validation"), {}, {k: self.state.relative(p) for k, p in paths.items()}
        return read("validation"), read("test"), {k: self.state.relative(p) for k, p in paths.items()}


class TravelTimeBackend(SequenceBackend):
    supported_datasets = ("porto", "chengdu")
    split = "original train/val/test with city road network"

    def files(self, root):
        city = self.task.dataset
        network = root / f"network-{city}"
        return {**{s: root / f"{s}.npy" for s in ("train", "val", "test")},
                "edges": network / f"{city}_edges_new_simplify.pkl",
                "nodes": network / f"{city}_nodes_new.pkl"}


class RecoveryBackend(SequenceBackend):
    supported_datasets = ("porto", "chengdu")
    split = "train archive: seeded 90/10 train/validation; original test"

    def files(self, root):
        return {s: root / f"TrajBERT_{self.task.dataset}_{s}.npz" for s in ("train", "test")}


class GenerationBackend(SequenceBackend):
    supported_datasets = ("earthquake",)
    split = "original train/val/test"

    def files(self, root):
        return {split: root / f"data_{split}.pkl" for split in ("train", "val", "test")}


class TrajGPTBackend(SequenceBackend):
    supported_datasets = ("geolife", "porto")
    split = "prepared stop sequences in separate train/val/test CSV files"

    def files(self, root):
        return {split: root / f"{split}.csv" for split in ("train", "val", "test")}

    def model_configuration(self, overrides):
        config = super().model_configuration(overrides)
        if any(
                width * config["d_embed"] % config["num_heads"] for width in (2, 3, 4)):
            raise ValueError("TrajGPT attention heads must divide 2, 3 and 4 times d_embed.")
        return config
