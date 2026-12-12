from harness.backend import Augmentation
from harness.env_runner import ExecutionError
from harness.schemas import PaperAugmentationArgs, ToolResult, augmentation_args
from harness.state import write_json


class MockBackend:
    augmentation = Augmentation("trajectory_da", PaperAugmentationArgs)

    def __init__(self, state, fault, model_profile):
        self.state = state
        self.supported_datasets = tuple(model_profile["datasets"])
        self.augmentation = Augmentation("trajectory_da", augmentation_args(state.config.policy))
        self.fault = fault
        self.baseline = state.root / "artifacts/sessions.json"
        self.defaults = {key: model_profile[key] for key in ("learning_rate", "batch_size")}

    def format_data(self):
        path = self.state.root / "artifacts/formatted.json"
        write_json(path, {"mock": True})
        return path

    def preprocess(self):
        write_json(self.baseline, {"mock": True})
        return {"users": len(self.state.config.fixed_partition.user_ids)}, {"sessions": self.state.relative(self.baseline)}

    def augment(self, source, output, action):
        write_json(output, action.model_dump(mode="json"))
        return ToolResult(summary="Mock augmentation", data={"changed_sessions": 1})

    def model_configuration(self, overrides):
        return {**self.defaults, **overrides, "max_epoch": self.state.config.epochs}

    def train(self, exp_id, sessions, overrides):
        if self.fault and exp_id != "exp-001":
            raise ExecutionError(self.fault, f"Simulated {self.fault}.")
        metric = self.state.task.metric_name
        validation = 0.6 if overrides else 0.55 if sessions != self.baseline else 0.5
        test = 0.45 if overrides else 0.48 if sessions != self.baseline else 0.5
        config = self.state.root / "artifacts/experiments" / exp_id / "model.json"
        write_json(config, self.model_configuration(overrides))
        return {metric: validation}, {metric: test}, {
            "sessions": self.state.relative(sessions), "model_config": self.state.relative(config),
        }
