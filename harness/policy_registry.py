import json
from contextlib import contextmanager

from .schemas import OptimizerPolicy
from .state import write_json


INITIAL_POLICY = OptimizerPolicy(policy_version="po-unrestricted-v1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def active_policy(registry):
    path = registry / "registry.json"
    return OptimizerPolicy.model_validate(read_json(path)["current"]) if path.is_file() else INITIAL_POLICY


def published_policy(registry, backend):
    state = read_json(registry / "registry.json")
    if state.get("backend") and state["backend"] != backend:
        raise ValueError("The registry belongs to a different evaluation backend.")
    return OptimizerPolicy.model_validate(state["current"])


@contextmanager
def registry_transaction(registry):
    lock = registry / "commit.lock"
    try:
        guard = lock.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise RuntimeError(f"Another strategy decision is being committed in {registry}.") from error
    try:
        with guard:
            path = registry / "registry.json"
            state = read_json(path) if path.is_file() else {
                "current": INITIAL_POLICY.model_dump(mode="json"), "decisions": [],
            }
            yield state
            write_json(path, state)
    finally:
        lock.unlink()
