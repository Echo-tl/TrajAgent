import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import Field, model_serializer, model_validator

from harness.profile import CATALOG_PATH, SKILL
from harness.schemas import CheckedModel, FixedPartition


REPO = Path(__file__).resolve().parents[1]


class EvaluationCase(CheckedModel):
    case_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    seed: int = Field(ge=0, le=2**32 - 1)
    partition: FixedPartition


class Budget(CheckedModel):
    sample_users: Optional[int] = Field(default=None, ge=1)
    sample_sequences: Optional[int] = Field(default=None, ge=1)
    epochs: int = Field(ge=1)
    fixed_optimizer_updates: Optional[int] = Field(default=None, strict=True, ge=1)
    early_stopping_patience: Optional[int] = Field(default=None, ge=1)
    stage_turns: int = Field(ge=1, le=20)
    timeout_seconds: Optional[int] = Field(ge=1)
    total_seconds: Optional[int] = Field(ge=1)
    threads: int = Field(ge=1)

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        for field in ("sample_users", "sample_sequences", "fixed_optimizer_updates", "early_stopping_patience"):
            if data.get(field) is None:
                data.pop(field, None)
        return data


class Suite(CheckedModel):
    suite_id: str
    purpose: Optional[Literal["diagnosis", "policy_selection", "post_release", "final_test"]] = None
    task: str
    dataset: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    city: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    model: str
    mode: Literal["baseline", "da", "po", "joint"]
    metric_name: str
    higher_is_better: bool
    data_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    llm_model: str
    llm_tool_mode: Literal["auto", "native", "text"]
    llm_extra_body: Dict[str, Any]
    budget: Budget
    training_algorithms: bool = False
    cacsr_da: bool = False
    screen_turns: Optional[int] = Field(default=None, ge=1, le=20)
    cases: List[EvaluationCase] = Field(min_length=1)

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        for key in ("training_algorithms", "cacsr_da"):
            if not data.get(key):
                data.pop(key, None)
        if data.get("screen_turns") is None:
            data.pop("screen_turns", None)
        return data

    @model_validator(mode="after")
    def check_cases(self):
        from harness.training_actions import IDEAS
        if self.training_algorithms and self.model not in IDEAS:
            raise ValueError("Unsupported algorithm search model")
        if self.cacsr_da and (self.model != "CACSR" or self.mode != "po"):
            raise ValueError("Integrated DA edits require CACSR PO")
        if self.budget.fixed_optimizer_updates is not None and self.model != "MHSA":
            raise ValueError("Fixed optimizer updates require MHSA.")
        if self.screen_turns is not None and self.screen_turns > self.budget.stage_turns:
            raise ValueError("Screening cannot exceed the formal search budget.")
        case_ids = [case.case_id for case in self.cases]
        partitions = {case.partition.sha256: case.partition.user_ids for case in self.cases}
        users = [user for cohort in partitions.values() for user in cohort]
        replicas = {(case.partition.sha256, case.seed) for case in self.cases}
        if (len(set(case_ids)) != len(case_ids) or len(replicas) != len(self.cases)
                or len(set(users)) != len(users) or any(
                    partitions[case.partition.sha256] != case.partition.user_ids for case in self.cases)):
            raise ValueError("Case IDs and partition/seed pairs must be unique, with disjoint cohorts.")
        return self

    def training_protocol(self):
        """Compatible training evidence across roles, search seeds and memory snapshots."""
        return digest_json({**self.model_dump(include={"task", "model", "dataset", "city", "metric_name",
                                                        "higher_is_better", "data_sha256", "mode", "training_algorithms", "cacsr_da"}),
                            "training": self.budget.model_dump(include={"epochs", "early_stopping_patience",
                                "fixed_optimizer_updates", "sample_users", "sample_sequences", "threads"})})

    def protocol(self):
        # Policy model can be the intervention. All other suite inputs must match.
        excluded = {"llm_model"}
        if self.purpose is None:
            excluded.add("purpose")
        return self.model_dump(mode="json", exclude=excluded)


def digest_json(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def harness_source():
    roots = ["harness", "preprocess", "data_format/utils", "data_augmentation/da_operator",
             "data_augmentation/utils", "UniEnv/etc", "UniEnv/model_lib/libcity",
             "UniEnv/model_lib/MulT-TTE", "UniEnv/model_lib/DSTPP", "UniEnv/model_lib/TrajBERT",
             "UniEnv/model_lib/TrajCL", "UniEnv/model_lib/TrajGPT", "UniEnv/model_lib/GETNext", "UniEnv/model_lib/S2TUL",
             "UniEnv/model_lib/MHSA", "UniEnv/model_lib/STHR",
             "UniEnv/model_lib/MM-STGED", "UniEnv/model_lib/MobilityGPT",
             "UniEnv/model_lib/VOLUNTEER", "UniEnv/model_lib/CACSR", "UniEnv/model_lib/MMTEC"]
    excluded = {"__pycache__", "log", "logs", "cache", "tmp"}
    files = [
        path for name in roots for path in (REPO / name).rglob("*")
        if path.is_file() and path.suffix in (".py", ".json", ".yaml", ".yml")
        and excluded.isdisjoint(path.relative_to(REPO).parts)
    ]
    files.extend([CATALOG_PATH, SKILL / "specs/training_budgets.json", REPO / "eval_harness/porto_po_protocol.json"])
    files.extend(SKILL.rglob("*.md"))
    hashes = {}
    for path in sorted(files):
        # Keep the same identity after checking out on Windows or Linux.
        contents = path.read_bytes().replace(b"\r\n", b"\n")
        hashes[path.relative_to(REPO).as_posix()] = hashlib.sha256(contents).hexdigest()
    return {"sha256": digest_json(hashes), "file_count": len(hashes)}
