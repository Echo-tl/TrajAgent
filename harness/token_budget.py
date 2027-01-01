"""Local request budgets. Never forward these settings to inference endpoints."""
import json
import re

from pydantic import BaseModel, ConfigDict, PositiveInt


class TokenBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    inner_max_tokens: PositiveInt = 800
    inner_memory_tokens: PositiveInt = 8192
    diagnosis_max_tokens: PositiveInt = 16384
    proposer_max_tokens: PositiveInt = 32768
    diagnosis_input_target: PositiveInt = 40000
    proposer_input_target: PositiveInt = 48000
    context_window: PositiveInt = 131072

    @classmethod
    def from_options(cls, options):
        options = options or {}
        if not isinstance(options.get("token_budget", {}), dict):
            raise ValueError("token_budget must be a JSON object.")
        settings = dict(options.get("token_budget", {}))
        if "max_tokens" in options:
            settings.setdefault("inner_max_tokens", options["max_tokens"])
        return cls(**settings)


def estimate(messages, tools=None):
    """Offline approximation for JSON-heavy prompts, including tool schemas and chat framing."""
    texts = [m["content"] for m in messages]
    if tools:
        texts.append(json.dumps(tools, ensure_ascii=False))
    # Allow for punctuation, numbers in groups of three and multi-byte text.
    pieces = re.findall(r"[a-zA-Z_]+|[0-9]{1,3}|[!-/:-@\[-\x60{-~]+|[^\s]", "\n".join(texts))
    return 4 + 6 * len(texts) + sum((len(p) + 3) // 4 if p.isascii() else 2 for p in pieces)


def request_budget(messages, limits, role, tools=None):
    size = estimate(messages, tools)
    ceiling = getattr(limits, role + "_max_tokens")
    target = getattr(limits, role + "_input_target", None)
    available = limits.context_window - size
    # Reserve a margin for differences between local estimates and the endpoint tokenizer.
    maximum = min(ceiling, available - min(2048, limits.context_window // 20))
    if maximum < min(512, ceiling):
        raise RuntimeError(f"{role} estimated input {size} exceeds usable context "
                           f"({limits.context_window} tokens). Increase context_window or use a larger model. "
                           "No trajectory was clipped.")
    return dict(estimated_input_tokens=size, context_window=limits.context_window,
                input_target=target, over_target=bool(target and size > target),
                output_limit=ceiling, requested_output_tokens=maximum)


def outer_usage(path):
    """Aggregate every logged attempt, including incomplete responses, separately by round and role."""
    totals = {}
    if not path.exists():
        return totals
    with path.open(encoding="utf8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("kind") not in ("outer_proposer", "trajectory_diagnosis", "experience_synthesis", "policy_revision",
                                           "strategy_critic", "strategy_reflector"):
                continue
            group = totals.setdefault(str(record.get("round")), {})
            row = group.setdefault(record["kind"], dict(calls=0, retries=0, truncated=0,
                input_tokens=0, output_tokens=0, missing_usage=0, estimated_input_tokens=0, over_target=0))
            response = record["response"]
            usage = response.get("usage") or {}
            budget = record.get("token_budget", {})
            row["calls"] += 1
            row["retries"] += record.get("attempt", 1) > 1
            row["truncated"] += response.get("finish_reason") == "length"
            row["missing_usage"] += any(usage.get(k) is None for k in ("prompt_tokens", "completion_tokens"))
            row["input_tokens"] += usage.get("prompt_tokens") or 0
            row["output_tokens"] += usage.get("completion_tokens") or 0
            row["estimated_input_tokens"] += budget.get("estimated_input_tokens", 0)
            row["over_target"] += budget.get("over_target", False)
    return totals
