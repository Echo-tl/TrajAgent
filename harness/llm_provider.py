import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Protocol


DEFAULT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_dotenv_file(path: Optional[Path] = None, environ=None):
    """Load non-empty KEY=VALUE entries from .env without overriding existing environment variables."""
    target = Path(path) if path is not None else DEFAULT_ENV_FILE
    if not target.is_file():
        return {}
    env = os.environ if environ is None else environ
    loaded = {}
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and value and key not in env:
            env[key] = value
            loaded[key] = value
    return loaded


def resolve_api_key(environ=None):
    env = os.environ if environ is None else environ
    return (env.get("TRAJAGENT_LLM_API_KEY")
            or env.get("NEX_TOKEN_API_KEY")
            or env.get("OPENAI_API_KEY"))


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Optional[Dict[str, Any]]
    input_tokens: int = 0
    output_tokens: int = 0
    source: str = "offline"
    response_model: Optional[str] = None
    system_fingerprint: Optional[str] = None
    finish_reason: Optional[str] = None
    # Full request and raw reply of a real model call, for the llm_calls.jsonl audit log.
    exchange: Optional[Dict[str, Any]] = field(default=None, compare=False, repr=False)


_LOG_LOCK = threading.Lock()


def reply_record(reply):
    """The raw model reply: text, reasoning, tool calls, finish reason, identity and token usage."""
    choice = reply.choices[0] if reply.choices else None
    message = choice.message if choice else None
    usage = reply.usage
    return {
        "content": getattr(message, "content", None),
        # vLLM servers return the thinking text as "reasoning"; older ones as "reasoning_content".
        "reasoning_content": getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None),
        "tool_calls": [{"name": call.function.name, "arguments": call.function.arguments}
                       for call in (getattr(message, "tool_calls", None) or [])],
        "finish_reason": getattr(choice, "finish_reason", None),
        "model": getattr(reply, "model", None),
        "system_fingerprint": getattr(reply, "system_fingerprint", None),
        "usage": {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                  "completion_tokens": getattr(usage, "completion_tokens", None)} if usage else None,
    }


def append_llm_call(path, record):
    """Append one model exchange to a JSONL log. Credentials never enter the record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"time": datetime.now(timezone.utc).isoformat(), **record}, ensure_ascii=False, default=str)
    with _LOG_LOCK, path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


class ModelProvider(Protocol):
    def complete(self, messages, tools, turn, timeout) -> ToolCall:
        ...


class OfflineProvider:
    def __init__(self, task_profile, model_profile):
        self.augmentations = task_profile.get("default_augmentation_proposals", [])
        self.parameters = model_profile.get("default_proposals", [])

    def complete(self, messages, tools, turn, timeout):
        names = {tool["name"] for tool in tools}
        if "try_augmentation" in names and turn <= len(self.augmentations):
            return ToolCall("try_augmentation", self.augmentations[turn - 1])
        if "try_parameters" in names and turn <= len(self.parameters):
            return ToolCall("try_parameters", {"overrides": self.parameters[turn - 1]})
        return ToolCall("finish_stage", {})


def parse_text_call(text):
    """Return (name, arguments) from the first JSON object that names a tool, else None."""
    decoder = json.JSONDecoder()
    text = text.rsplit("</think>", 1)[-1]
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            value = None
        if isinstance(value, dict):
            name = value.get("tool", value.get("name"))
            arguments = value.get("arguments", value.get("parameters", {}))
            if isinstance(name, str) and name:
                return name, arguments if isinstance(arguments, dict) else None
        start = text.find("{", start + 1)
    return None


def text_protocol(tools):
    # Models without native tool calls (e.g. Llama 3 on DeepInfra) receive the schemas in the prompt instead.
    return (
        "\nReply with exactly one JSON object and nothing else, in the form "
        '{"tool": "<name>", "arguments": {...}}. Available tools and their argument schemas:\n'
        + json.dumps(tools, ensure_ascii=False)
    )


def decode_object_arguments(arguments, tool_name, tools):
    """Decode JSON-encoded object fields returned by some OpenAI-compatible servers."""
    if not isinstance(arguments, dict):
        return None
    schema = next((tool["parameters"] for tool in tools if tool["name"] == tool_name), {})
    result = dict(arguments)
    for name, value in arguments.items():
        field = schema.get("properties", {}).get(name, {})
        reference = field.get("$ref", "")
        if reference.startswith("#/$defs/"):
            field = schema.get("$defs", {}).get(reference.rsplit("/", 1)[-1], {})
        if field.get("type") != "object" or not isinstance(value, str):
            continue
        try:
            parsed = json.loads(value)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            result[name] = parsed
    return result


class OpenAICompatibleProvider:
    """tool_mode: "native" sends tools only; "text" puts schemas in the prompt; "auto" sends tools and
    falls back to parsing the reply text when the model returns no tool call."""

    def __init__(self, model, tool_mode="auto", base_url=None, extra_body=None):
        if tool_mode not in ("auto", "native", "text"):
            raise ValueError(f"Unknown tool mode: {tool_mode}")
        load_dotenv_file()
        self.model = model
        self.tool_mode = tool_mode
        self.base_url = base_url or os.environ.get("TRAJAGENT_LLM_BASE_URL")
        self.extra_body = dict(extra_body or {})
        self.max_tokens = self.extra_body.pop("max_tokens", 800)
        self.client = None

    def complete(self, messages, tools, turn, timeout):
        from openai import OpenAI, OpenAIError

        request = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.max_tokens,
                   "timeout": timeout}
        if self.extra_body:
            request["extra_body"] = self.extra_body
        if self.tool_mode != "native":
            system, *rest = messages
            request["messages"] = [{**system, "content": system["content"] + text_protocol(tools)}, *rest]
        if self.tool_mode != "text":
            # "required" is ignored by several hosted open models, so it is not relied on.
            request["tools"] = [{"type": "function", "function": tool} for tool in tools]
            request["tool_choice"] = "auto"
        try:
            if self.client is None:
                load_dotenv_file()
                key = resolve_api_key()
                # Self-hosted servers (llama.cpp, vLLM) accept any key, but the client requires one.
                if not key and self.base_url:
                    key = "not-required"
                # The AutoDL HTTP client can decode gzip without a Brotli extension.
                self.client = OpenAI(api_key=key, base_url=self.base_url, max_retries=0,
                                     default_headers={"Accept-Encoding": "gzip"})
            started = time.monotonic()
            reply = self.client.chat.completions.create(**request)
            latency = round(time.monotonic() - started, 3)
        except OpenAIError as error:
            # API exceptions can contain service URLs, headers or request bodies.
            raise RuntimeError(f"Model provider failed ({type(error).__name__}).") from None
        usage = reply.usage
        identity = {"response_model": getattr(reply, "model", None),
                    "system_fingerprint": getattr(reply, "system_fingerprint", None),
                    "finish_reason": getattr(reply.choices[0], "finish_reason", None) if reply.choices else None}
        tokens = ((usage.prompt_tokens or 0) if usage else 0, (usage.completion_tokens or 0) if usage else 0)
        sent = {key: value for key, value in request.items() if key != "timeout"}
        identity["exchange"] = {"request": sent, "response": reply_record(reply), "latency_seconds": latency}
        message = reply.choices[0].message if reply.choices else None
        calls = (message.tool_calls or []) if message else []
        if calls:
            function = calls[0].function
            try:
                arguments = json.loads(function.arguments)
            except (ValueError, TypeError):
                arguments = None
            return ToolCall(function.name, decode_object_arguments(arguments, function.name, tools), *tokens,
                            source="tool_call", **identity)
        parsed = parse_text_call(message.content or "") if message and self.tool_mode != "native" else None
        if parsed:
            return ToolCall(parsed[0], parsed[1], *tokens, source="text", **identity)
        return ToolCall("", None, *tokens, source="none", **identity)
