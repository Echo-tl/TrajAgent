"""Publish complete rounds only. Each workflow evolves its own private working copy."""
import shutil
from uuid import uuid4

from harness.policy_registry import active_policy, read_json
from harness.state import write_json
from .writeback import read_gated


def compatibility(identity):
    def suite_key(s):
        return {**{k: s.get(k) for k in ("task", "model", "dataset", "city", "mode", "metric_name",
                                          "higher_is_better", "data_sha256", "purpose")},
                **{k: s["budget"][k] for k in ("epochs", "early_stopping_patience") if k in s["budget"]},
                "partitions": sorted({c["partition"]["sha256"] for c in s["cases"]})}
    return [suite_key(s) for s in identity["suites"]] + (
        [suite_key(identity["diagnosis"])] if "diagnosis" in identity else []) + (
        [{"trajectory_policy": identity["trajectory_policy"],
          **({"strategy_version": "29.5"} if identity.get("strategy_version") == "29.5" else {}),
          **({"policy_config_evidence": True} if identity.get("policy_config_evidence") else {})}]
        if "trajectory_policy" in identity else [])


def copy_state(source, target, gated):
    active_policy(source)
    entries = read_gated(gated)
    target.mkdir(parents=True, exist_ok=True)
    for name in ("registry.json", "trajectories.sqlite3", "evolution_memory.jsonl"):
        shutil.copyfile(source / name, target / name)
    if (source / "strategy_memory.json").is_file():
        shutil.copyfile(source / "strategy_memory.json", target / "strategy_memory.json")
    archive = gated.with_suffix(".evidence.json")
    if archive.exists():
        shutil.copyfile(archive, target / "gated.evidence.json")
    shutil.copyfile(gated, target / "gated.json")
    return len(entries)


class TaskMemory:
    def __init__(self, root, identity, legacy=None):
        self.key = compatibility(identity)
        task = self.key[0]
        self.root = root / task["task"] / task["model"] / task["dataset"]
        self.pointer = self.root / "latest.json"
        self.previous = read_json(self.pointer) if self.pointer.exists() else None
        self.source = None
        if self.previous:
            if legacy:
                raise ValueError("Shared memory already exists; import into a new --memory-root.")
            if self.previous["compatibility"] != self.key:
                raise ValueError("Incompatible data, partitions, mode, metric or epochs. Use a separate --memory-root or --no-long-term-memory.")
            self.source = self.root / self.previous["checkpoint"]
        elif legacy:
            base = legacy.resolve()
            if base.name == "real":
                base = base.parent
            protocols = list(base.glob("workflows/*/protocol.json"))
            if not protocols or any(compatibility(read_json(p)) != self.key for p in protocols):
                raise ValueError("Legacy memory has missing or incompatible workflow protocols.")
            self.source = base / "real"

    def restore(self, registry):
        if self.source is None:
            return 0
        return copy_state(self.source, registry, self.source / "gated.json")

    def publish(self, registry, gated, index):
        self.root.mkdir(parents=True, exist_ok=True)
        name = uuid4().hex
        count = copy_state(registry, self.root / name, gated)
        manifest = dict(checkpoint=name, compatibility=self.key, round_index=index,
                        experiences=count, policy=active_policy(registry).policy_version)
        lock = self.root / "publish.lock"
        handle = lock.open("x")
        try:
            current = read_json(self.pointer) if self.pointer.exists() else None
            if current != self.previous:
                raise RuntimeError("Another workflow published newer memory; refusing to overwrite it.")
            temp = self.root / name / "manifest.json"
            write_json(temp, manifest)
            temp.replace(self.pointer)
            self.previous = manifest
        finally:
            handle.close()
            lock.unlink()
