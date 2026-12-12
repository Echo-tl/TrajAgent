import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol, Tuple, Type

from .schemas import CheckedModel, ToolResult


@dataclass(frozen=True)
class Augmentation:
    name: str
    arguments: Type[CheckedModel]


class TrainingBackend(Protocol):
    baseline: Path
    augmentation: Optional[Augmentation]
    supported_datasets: Tuple[str, ...]

    def format_data(self) -> Path:
        ...

    def preprocess(self) -> Tuple[Dict[str, Any], Dict[str, str]]:
        ...

    def augment(self, source: Path, output: Path, action: CheckedModel) -> ToolResult:
        ...

    def model_configuration(self, overrides: Mapping[str, Any]) -> Dict[str, Any]:
        ...

    def train(self, exp_id: str, sessions: Path, overrides: Mapping[str, Any]
              ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, str]]:
        ...


def read_model_config(root, record):
    relative = record.artifacts.get("model_config") if record else None
    if not relative:
        return None
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Configuration artifact leaves run directory: {relative}")
    if not path.is_file():
        return None
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected an object in {path}")
    return config


def config_diff(before, after):
    if before is None or after is None:
        return None
    return [
        {"parameter": key, "before": before.get(key), "after": after.get(key),
         "present_before": key in before, "present_after": key in after}
        for key in sorted(before.keys() | after.keys())
        if (key in before) != (key in after) or before.get(key) != after.get(key)
    ]
