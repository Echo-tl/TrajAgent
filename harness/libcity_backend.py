import json
import math
import os
from pathlib import Path

from .backend import Augmentation
from .env_runner import ExecutionError
from .libcity_data import BASELINE, augment_training_sessions, prepare_sessions, stage_formatted_csv
from .schemas import PaperAugmentationArgs, augmentation_args
from .state import write_json


# Registry maps a family to an adapter; the orchestrator does not branch on task or model names.
class LibCityTrajectoryBackend:
    # Session preparation below writes the Foursquare LibCity layout.
    supported_datasets = ("foursquare",)
    augmentation = Augmentation("trajectory_da", PaperAugmentationArgs)

    def __init__(self, state, runner, task_profile, model_profile):
        self.state = state
        self.runner = runner
        self.task = state.task
        self.config = state.config
        self.augmentation = Augmentation("trajectory_da", augmentation_args(self.config.policy))
        self.task_profile = task_profile
        self.model_profile = model_profile
        self.repo = Path(__file__).resolve().parents[1]
        self.library = self.repo / "UniEnv/model_lib/libcity"
        self.data_root = state.root / "artifacts/data"
        self.source = self.data_root / "dataset/input_format/target" / f"target_{self.task.dataset}_{self.task.city}.csv"
        self.baseline = self.data_root / "dataset/sessions" / (BASELINE + ".json")
        self.libcity_data = self.data_root / "dataset/input_format/libcity"
        self.split = json.loads((self.library / "config/data/TrajectoryDataset.json").read_text(encoding="utf-8"))
        self.environment = dict(os.environ, AUGMOVE_DATA_ROOT=str(self.data_root),
                                AUGMOVE_AUX_PATH=str(self.data_root / "dataset/augmentation_metadata"),
                                PYTHONPATH=os.pathsep.join(map(str, (self.library.parent, self.repo))),
                                PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                                PYTHONHASHSEED=str(self.config.seed),
                                CUBLAS_WORKSPACE_CONFIG=":4096:8",
                                OMP_NUM_THREADS=str(self.config.threads), MKL_NUM_THREADS=str(self.config.threads),
                                OPENBLAS_NUM_THREADS=str(self.config.threads))

    def format_data(self):
        stage_formatted_csv(self.config.formatted_input, self.source)
        return self.source

    def preprocess(self):
        log = self.state.root / "logs/preprocess.log"
        snapshot = os.environ.get("TRAJRSI_LIBCITY_PREPROCESS_SNAPSHOT")
        if snapshot and self.config.fixed_partition is not None:
            snapshot_dir = Path(snapshot).resolve()
            source = snapshot_dir / (BASELINE + ".json")
            mapping = snapshot_dir / "map_loc_dict.json"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(f"Using fixed-partition preprocessing snapshot: {snapshot_dir}\n", encoding="utf-8")
        else:
            self.runner.run(
                ["-m", "preprocess.traj_preprocess", "--model", self.task.model,
                 "--dataset", self.task.dataset, "--city", self.task.city,
                 "--base_model", "harness", "--memory_length", 1],
                self.repo, self.environment, log,
            )
            dataset = self.data_root / "dataset"
            group = Path(self.task.dataset) / "LibCity" / self.task.city
            source = dataset / "input_timeloc" / group / "harness/1" / (BASELINE + ".json")
            mapping = dataset / "input_aug" / group / "map_loc_dict.json"
        # The shared loader requires this field for STRNN. DeepMove consumes the generated POI table.
        write_json(self.libcity_data / "config.json", {"distance_upper": 1})
        stats = prepare_sessions(source, mapping, self.baseline, self.libcity_data / f"foursquare_{self.task.city}",
                                 self.split, self.config.sample_users, self.config.fixed_partition)
        return stats, {"sessions": self.state.relative(self.baseline), "log": self.state.relative(log)}

    def augment(self, source, output, action):
        return augment_training_sessions(source, output, action, self.split, seed=self.config.seed)

    def model_configuration(self, overrides):
        default_file = self.library / "config/model" / self.task_profile["backend_task"] / (self.task.model + ".json")
        model = json.loads(default_file.read_text(encoding="utf-8"))
        model.update(batch_size=self.model_profile["batch_size"], learning_rate=self.model_profile["learning_rate"])
        model.update(overrides)
        model.update(max_epoch=self.config.epochs)
        return model

    def train(self, exp_id, sessions, overrides):
        state = self.state
        workdir = state.root / "artifacts/experiments" / exp_id
        snapshot = workdir / "model.json"
        write_json(snapshot, self.model_configuration(overrides))
        test = state.root / "metrics" / (exp_id + ".json")
        validation = state.root / "metrics" / (exp_id + ".validation.json")
        test.parent.mkdir(exist_ok=True)
        log = state.root / "logs" / (exp_id + ".log")
        argv = [
            self.library / "run_model.py", "--task", self.task_profile["backend_task"],
            "--model", self.task.model, "--dataset", self.task.dataset, "--city", self.task.city,
            "--config_file", snapshot.with_suffix(""), "--use_aug", "--aug_name", sessions.stem,
            "--input_session_path", sessions.parent, "--output_json", test,
            "--validation_output_json", validation, "--seed", self.config.seed,
            "--exp_id", exp_id, "--saved_model", str(self.config.save_weights).lower(),
            "--gpu", str(self.config.gpu_id is not None).lower(), "--gpu_id", self.config.gpu_id or 0,
        ]
        artifacts = {
            "model_config": snapshot, "sessions": sessions, "log": log, "validation": validation, "test": test,
        }
        try:
            with self.runner.gpu_lock():
                self.runner.run(argv, workdir, self.environment, log, train=True)
            if self.config.save_weights:
                checkpoint = workdir / "libcity/cache" / exp_id / "model_cache" / f"{self.task.model}_{self.task.dataset}.m"
                if not checkpoint.is_file():
                    raise ValueError("Missing trained checkpoint.")
                artifacts["weights"] = checkpoint
            return self.read_metrics(validation), self.read_metrics(test), {
                key: state.relative(path) for key, path in artifacts.items()
            }
        except ExecutionError as error:
            error.artifacts = {key: state.relative(path) for key, path in artifacts.items() if path.is_file()}
            raise

    def read_metrics(self, path):
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(metrics, dict) or self.task.metric_name not in metrics:
                raise ValueError(f"Missing metric {self.task.metric_name}")
            if any(type(value) not in (float, int) or not math.isfinite(value) for value in metrics.values()):
                raise ValueError("Expected finite numeric metrics.")
        except (OSError, ValueError) as error:
            raise ExecutionError("invalid_metrics", f"{path.name}: {error}") from error
        return metrics
