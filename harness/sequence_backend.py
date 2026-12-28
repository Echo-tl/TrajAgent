"""Harness adapter for the pre-split AugMove trajectory datasets."""
import json
import math
import os
from pathlib import Path

from .backend import Augmentation
from .schemas import PaperAugmentationArgs, augmentation_args
from .state import write_json


class SequenceBackend:
    augmentation = None

    def __init__(self, state, runner, profile, model_profile):
        self.state, self.runner = state, runner
        self.config, self.task = state.config, state.task
        self.defaults = {k: v["default"] for k, v in model_profile["parameters"].items()}
        self.validation_only = False
        self.baseline = state.root / "artifacts/splits.json"

    def format_data(self):
        outer = self.task.model == "MulT-TTE" and self.config.fixed_partition is not None
        if outer and (self.task.dataset != "porto" or self.config.evaluation_purpose not in
                      ("diagnosis", "policy_selection", "final_test")):
            raise ValueError("Expected Porto evolution protocol.")
        cohort = self.config.fixed_partition and self.config.evaluation_purpose in ("diagnosis", "policy_selection") and not outer
        sealed = self.config.fixed_partition and self.config.evaluation_purpose == "final_test"
        if self.task.model == "VOLUNTEER" and self.config.sample_users and self.config.sample_sequences:
            raise ValueError("Choose either --sample-users or --sample-sequences for VOLUNTEER.")
        from .cohorts import USERS
        if (self.config.sample_users and self.task.model not in USERS | {"VOLUNTEER"}) or (self.config.fixed_partition and not (outer or cohort or sealed)):
            raise ValueError("These sequence files have no Joint76 user IDs. Use --sample-sequences.")
        files = self.files(self.config.formatted_input)
        nested = getattr(self.config, "sequence_outer_validation", False)
        from .splits import manifest
        saved = manifest(self.config.formatted_input, model=self.task.model, dataset=self.task.dataset)
        if saved:
            inner_ids = saved["inner"]
        elif nested or (getattr(self.config, "calibration", False) and self.task.model in ("TrajBERT", "TrajGPT", "GETNext", "S2TUL", "TrajCL", "MHSA", "STHR", "MM-STGED", "MobilityGPT", "VOLUNTEER", "CACSR", "MMTEC")):
            from eval_harness.sequence import partitions
            inner_ids = partitions(self.config.formatted_input, self.task.model)["inner"]
        else:
            inner_ids = list(self.config.fixed_partition.user_ids) if cohort else None
        if saved or outer or cohort or nested or getattr(self.config, "calibration", False):
            for key in [k for k in files if k == "test" or k.startswith("test_")]:
                del files[key]
        for path in files.values():
            if not path.is_file():
                raise ValueError(f"Missing sequence input: {path}")
        self.validation_only = not any(k == "test" or k.startswith("test_") for k in files)
        metadata = {}
        if self.task.model == "VOLUNTEER" and self.config.sample_users:
            metadata["sample_users"] = self.config.sample_users
        if saved:
            from .budgets import budget_for
            plan = budget_for(self.task.model, self.task.dataset)
            if plan.split is None or any(
                files[k].name != v for k, v in plan.split.files.items() if k != "test" and not k.startswith("test_")
            ):
                raise ValueError("Backend files differ from the registered split")
            metadata.update(split_sha256=saved["split_sha256"], budget=plan.model_dump())
            from .cohorts import training_subset
            if self.task.model == "VOLUNTEER" and not self.config.sample_sequences:
                metadata.setdefault("sample_users", 1000)
            metadata["cohort_version"] = 1
            metadata.update(training_subset(self.task.model, self.task.dataset, files, self.baseline.parent,
                                            self.config.sample_sequences or plan.formal_samples,
                                            self.config.sample_users))
        write_json(self.baseline, {"validation_ids": inner_ids, **metadata,
                                   **({"calibration": True} if getattr(self.config, "calibration", False) else {}),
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
        if getattr(cfg, "fixed_optimizer_updates", None) is not None:
            measured = json.loads((root / "split_info.json").read_text(encoding="utf8"))
            if measured.get("optimizer_steps") != cfg.fixed_optimizer_updates:
                raise ValueError("Training did not consume the exact optimizer budget.")
        if getattr(cfg, "calibration", False) or self.validation_only:
            info_path = root / "split_info.json"
            info = json.loads(info_path.read_text(encoding="utf8"))
            info["split_sha256"] = json.loads(self.baseline.read_text(encoding="utf8")).get("split_sha256")
            info.update(model=self.task.model, dataset=self.task.dataset, seed=cfg.seed,
                        calibration=getattr(cfg, "calibration", False))
            info.setdefault("epochs_budgeted", cfg.epochs)
            write_json(info_path, info)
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
        if self.validation_only:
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


class S2TULBackend(SequenceBackend):
    def preprocess(self):
        from .s2tul_data import training_profile
        stats, artifacts = super().preprocess()
        manifest = json.loads(self.baseline.read_text(encoding="utf8"))
        stats["training_profile"] = training_profile(manifest["files"]["train"], manifest.get("sample_sequences"))
        return stats, artifacts

    supported_datasets = ("foursquare", "brightkite")
    split = "Complete user sessions, fixed training labels and disjoint validation session IDs"

    def files(self, root):
        if self.task.dataset == "foursquare" and self.task.city != "NewYork":
            raise ValueError("The registered Foursquare S2TUL input covers NYC only.")
        return {name: root / (name + ".csv") for name in ("train", "val", "test")}


class GETNextBackend(SequenceBackend):
    supported_datasets = ("foursquare",)
    split = "prepared check-in sessions in separate train/val/test CSV files with user-group validation splits"

    def files(self, root):
        return {split: root / f"{split}.csv" for split in ("train", "val", "test")}

    def model_configuration(self, overrides):
        config = super().model_configuration(overrides)
        embed_size = (
            config["poi-embed-dim"]
            + config["user-embed-dim"]
            + config["time-embed-dim"]
            + config["cat-embed-dim"]
        )
        if embed_size % 2 != 0:
            raise ValueError("GETNext combined embedding dimension must be even (divisible by 2 attention heads).")
        return config


class TrajCLBackend(SequenceBackend):
    supported_datasets = ("porto", "chengdu")
    split = "prepared GPS training trajectories with fixed retrieval query/gallery splits"

    def files(self, root):
        return {
            "train": root / "train.csv",
            "val_queries": root / "val_queries.jsonl",
            "val_gallery": root / "val_gallery.jsonl",
            "val_pairs": root / "val_pairs.csv",
            "test_queries": root / "test_queries.jsonl",
            "test_gallery": root / "test_gallery.jsonl",
            "test_pairs": root / "test_pairs.csv",
        }

    def model_configuration(self, overrides):
        config = super().model_configuration(overrides)
        if config["embedding_dim"] % config["trans_attention_head"] != 0:
            raise ValueError("embedding_dim must be divisible by trans_attention_head.")
        return config


class MHSABackend(SequenceBackend):
    supported_datasets = ("geolife", "foursquare")
    split = "prepared stay-point or check-in sessions in separate train/val/test CSV files"

    def files(self, root):
        return {split: root / f"{split}.csv" for split in ("train", "val", "test")}

    def preprocess(self):
        from .mhsa_data import training_profile
        stats, artifacts = super().preprocess()
        manifest = json.loads(self.baseline.read_text(encoding="utf8"))
        stats["training_profile"] = training_profile(manifest["files"]["train"], manifest.get("sample_sequences"))
        return stats, artifacts

    def model_configuration(self, overrides):
        config = super().model_configuration(overrides)
        updates = getattr(self.config, "fixed_optimizer_updates", None)
        if updates is not None:
            config["fixed_optimizer_updates"] = updates
            config.pop("early_stopping_patience", None)
        if config["base_emb_size"] % config["nhead"] != 0:
            raise ValueError("base_emb_size must be divisible by nhead.")
        return config


class STHRBackend(SequenceBackend):
    def preprocess(self):
        from .sthr_data import training_profile
        stats, artifacts = super().preprocess()
        manifest = json.loads(self.baseline.read_text(encoding="utf8"))
        stats["training_profile"] = training_profile(manifest["files"]["train"], manifest.get("sample_sequences"))
        return stats, artifacts

    supported_datasets = ("porto", "chengdu")
    split = "original train/val/test road-network journeys with leakage-free train-only speed histograms"

    def files(self, root):
        city = self.task.dataset
        network = root / f"network-{city}"
        return {**{s: root / f"{s}.npy" for s in ("train", "val", "test")},
                "edges": network / f"{city}_edges_new_simplify.pkl",
                "nodes": network / f"{city}_nodes_new.pkl"}

    def model_configuration(self, overrides):
        config = super().model_configuration(overrides)
        for key in ("st_total_key_depth", "st_total_value_depth", "global_num_hidden"):
            if config[key] % 2 != 0:
                raise ValueError(f"STHR {key} must be even (divisible by 2 attention heads).")
        return config


class MMSTGEDBackend(SequenceBackend):
    supported_datasets = ("porto", "chengdu")
    split = "road-network journeys with deterministic sparse masking and train-only macro transition priors"

    def files(self, root):
        city = self.task.dataset
        network = root / f"network-{city}"
        return {**{s: root / f"{s}.npy" for s in ("train", "val", "test")},
                "edges": network / f"{city}_edges_new_simplify.pkl",
                "nodes": network / f"{city}_nodes_new.pkl"}

    def model_configuration(self, overrides):
        config = super().model_configuration(overrides)
        if config["hidden_dim"] % config["num_heads"] != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        return config


class MobilityGPTBackend(SequenceBackend):
    supported_datasets = ("porto", "chengdu")
    split = "road-network trajectories with Road Connectivity Matrix (RCM) constrained autoregressive decoding"

    def files(self, root):
        city = self.task.dataset
        network = root / f"network-{city}"
        return {**{s: root / f"{s}.npy" for s in ("train", "val", "test")},
                "edges": network / f"{city}_edges_new_simplify.pkl",
                "nodes": network / f"{city}_nodes_new.pkl"}

    def model_configuration(self, overrides):
        config = super().model_configuration(overrides)
        if config["n_embd"] % config["n_head"] != 0:
            raise ValueError("n_embd must be divisible by n_head.")
        return config


class VOLUNTEERBackend(SequenceBackend):
    supported_datasets = ("foursquare",)
    split = "prepared check-in activity sessions in separate train/val/test CSV files with user-group validation splits"

    def files(self, root):
        return {split: root / f"{split}.csv" for split in ("train", "val", "test")}


class CACSRBackend(SequenceBackend):
    supported_datasets = ("foursquare", "gowalla")
    split = "prepared check-in sequences with user-group validation splits and optional train-only check-in DA"
    augmentation = Augmentation("trajectory_da", PaperAugmentationArgs)

    def __init__(self, state, runner, profile, model_profile):
        super().__init__(state, runner, profile, model_profile)
        self.augmentation = Augmentation("trajectory_da", augmentation_args(getattr(self.config, "policy", None)))

    def files(self, root):
        return {split: root / f"{split}.csv" for split in ("train", "val", "test")}

    def preprocess(self):
        stats, artifacts = super().preprocess()
        if self.baseline.is_file():
            manifest = json.loads(self.baseline.read_text(encoding="utf8"))
            train_path = Path(manifest["files"]["train"])
            if train_path.is_file():
                from .cacsr_data import compute_training_profile, read_sessions
                train_sessions = read_sessions(train_path, limit=self.config.sample_sequences)
                stats["training_profile"] = compute_training_profile(train_sessions)
        return stats, artifacts

    def augment(self, source, output, action):
        from .cacsr_data import augment_checkin_csv

        manifest = json.loads(Path(source).read_text(encoding="utf8"))
        files = dict(manifest["files"])
        vocab_train = files.get("vocab_train", files["train"])
        augmented_csv = Path(output).parent / "train_augmented.csv"
        outcome = augment_checkin_csv(Path(files["train"]), augmented_csv, action, seed=self.config.seed)
        files["vocab_train"] = vocab_train
        files["train"] = str(augmented_csv.resolve())
        updated = {**manifest, "files": files, "augmentation": action.model_dump(mode="json", exclude_none=True)}
        write_json(output, updated)
        return outcome


class MMTECBackend(SequenceBackend):
    supported_datasets = ("porto", "chengdu")
    split = "road-network journeys with dual discrete/continuous views and destination prediction probing"

    def files(self, root):
        city = self.task.dataset
        network = root / f"network-{city}"
        return {**{s: root / f"{s}.npy" for s in ("train", "val", "test")},
                "edges": network / f"{city}_edges_new_simplify.pkl",
                "nodes": network / f"{city}_nodes_new.pkl"}

    def model_configuration(self, overrides):
        config = super().model_configuration(overrides)
        if config["d_model"] % config["num_heads"] != 0:
            raise ValueError("d_model must be divisible by num_heads.")
        return config
