"""Training budgets shared by single runs and real strategy studies."""
from typing import Literal
from pydantic import Field, BaseModel, ConfigDict, PositiveInt, TypeAdapter, model_validator
from .profile import SKILL


class SplitSpec(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    source: str
    manifest: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    files: dict[str, str]
    unit: Literal["archive_row", "sequence", "journey_id", "user_id", "query_id"]

    @model_validator(mode="after")
    def validate_files(self):
        from pathlib import PureWindowsPath
        for value in (self.source, self.manifest, *self.files.values()):
            path = PureWindowsPath(value)
            if path.anchor or not path.parts or ".." in path.parts:
                raise ValueError("Expected a relative path under the dataset root")
        if self.unit == "archive_row":
            expected = {"train", "test"}
        elif self.unit == "query_id":
            expected = {"train", "val_queries", "val_gallery", "val_pairs", "test_queries", "test_gallery", "test_pairs"}
        else:
            expected = {"train", "val", "test"}
        if set(self.files) != expected:
            raise ValueError("Invalid split file roles")
        return self


class Budget(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    status: Literal["calibrated", "provisional", "pending"]
    calibration_epochs: PositiveInt
    screen_epochs: PositiveInt | None
    formal_epochs: PositiveInt
    patience: PositiveInt | None
    stage_turns: PositiveInt
    screen_turns: PositiveInt
    split: SplitSpec | None = None
    formal_samples: PositiveInt | None = None
    screen_samples: PositiveInt | None = None
    final_epochs: PositiveInt | None = None

    @model_validator(mode="after")
    def check(self):
        if (self.screen_epochs or 0) > self.formal_epochs or not self.screen_turns <= self.stage_turns <= 20:
            raise ValueError("Invalid screening or search budget")
        if self.status == "calibrated" and self.patience is None:
            raise ValueError("Calibrated runs need patience")
        if (self.screen_samples or 0) > (self.formal_samples or 0):
            raise ValueError("Screen sample count exceeds formal samples")
        return self


def registry():
    return TypeAdapter(dict[str, dict[str, Budget]]).validate_json(
        (SKILL / "specs/training_budgets.json").read_bytes())


def budget_for(model, dataset):
    try:
        return registry()[model][dataset]
    except KeyError as exc:
        raise ValueError(f"No training budget for {model}/{dataset}") from exc
