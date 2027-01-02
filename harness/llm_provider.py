import json
import os
import threading
import time
from urllib.parse import urlsplit
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from .token_budget import TokenBudget, request_budget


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


# Errors that mean the endpoint did not answer: timeouts, refused or broken connections, and 5xx replies.
# Matched by class name so the check also holds for the openai stand-ins used in tests.
FALLBACK_ERRORS = ("APIConnectionError", "InternalServerError")
# Rejected or exhausted credentials and rate limits. A fallback route with another key can still answer.
KEY_STATUS = (401, 402, 403, 429)
# Seconds each endpoint gets, in route order. The last configured endpoint always gets the final, longest wait.
# Inner decisions are short; outer proposals think for thousands of tokens.
INNER_WAITS = (100, 100, 100)
OUTER_WAITS = (100, 100, 150)
# Fallback endpoints in the order they are tried, by environment variable prefix.
FALLBACK_PREFIXES = ("TRAJAGENT_LLM_FALLBACK", "TRAJAGENT_LLM_FALLBACK2")


def fallback_routes(environ=None):
    """The optional later endpoints, from <prefix>_MODEL, <prefix>_BASE_URL and <prefix>_API_KEY.

    An unset base URL or key falls back to the primary endpoint's."""
    env = os.environ if environ is None else environ
    routes = []
    for prefix in FALLBACK_PREFIXES:
        model = env.get(f"{prefix}_MODEL")
        if model:
            routes.append({"model": model,
                           "base_url": env.get(f"{prefix}_BASE_URL") or env.get("TRAJAGENT_LLM_BASE_URL"),
                           "api_key": env.get(f"{prefix}_API_KEY") or resolve_api_key(env)})
    return routes


def inference_request(request, endpoint, *, thinking):
    """Select the endpoint-specific thinking control, including fallback routes."""
    options = dict(request.get("extra_body") or {})
    mode = options.pop("_rsi_thinking", False)
    if urlsplit(endpoint or "").hostname != "api.deepseek.com":
        if not mode:
            return request
        if "thinking" in options:
            options["thinking"] = {"type": "enabled"}
        elif "reasoning_effort" not in options:
            options["chat_template_kwargs"] = dict(options.get("chat_template_kwargs") or {},
                                                   enable_thinking=True)
        return dict(request, extra_body=options)
    thinking = thinking or mode
    options.pop("temperature", None)
    options["thinking"] = {"type": "enabled" if thinking else "disabled"}
    configured = dict(request, extra_body=options)
    if thinking:
        configured.pop("temperature", None)
    else:
        configured["temperature"] = 0
    return configured


BALANCE_LIMIT = 86400
BALANCE_RETRY = 60


def create_with_fallback(request, base_url, budget=None, clients=None, waits=INNER_WAITS, *, thinking=False):
    """Set TRAJAGENT_BALANCE_WAIT_SECONDS to 0 to fail immediately on HTTP 402."""
    limit = max(0, int(os.getenv("TRAJAGENT_BALANCE_WAIT_SECONDS", BALANCE_LIMIT)))
    waited = 0
    while True:
        try:
            result = _send_with_fallback(request, base_url, budget, clients, waits, thinking=thinking)
        except Exception as error:
            if getattr(error, "status_code", None) != 402 or waited >= limit:
                if waited or getattr(error, "status_code", None) == 402:
                    print(f"API request failed after {waited}s of balance waits.", flush=True)
                raise
            delay = min(BALANCE_RETRY, limit - waited)
            print(f"HTTP 402. Retrying in {delay}s. Balance wait {waited}/{limit}s.", flush=True)
            time.sleep(delay)
            waited += delay
            continue
        if waited:
            print(f"API request recovered after {waited}s of balance waits.", flush=True)
        return result


def _send_with_fallback(request, base_url, budget, clients, waits, *, thinking):
    """Send a chat request to the primary endpoint, then to each fallback in turn while none has answered.

    Endpoint i waits waits[i] seconds and the last endpoint waits[-1], all within the caller's remaining
    budget in seconds. Returns (reply, latency_seconds, route): route is None
    for the primary, else the answering model and the primary error class name. Rejected or exhausted keys and
    rate limits also move on. Other errors, such as invalid requests, are raised without a fallback."""
    from openai import OpenAI

    load_dotenv_file()
    clients = {} if clients is None else clients
    routes = [(request["model"], base_url, resolve_api_key())]
    for fallback in fallback_routes():
        if (fallback["model"], fallback["base_url"], fallback["api_key"]) not in routes:
            routes.append((fallback["model"], fallback["base_url"], fallback["api_key"]))
    deadline = None if budget is None else time.monotonic() + budget
    primary_error = None
    for index, (model, url, api_key) in enumerate(routes):
        if (url, api_key) not in clients:
            # Self-hosted servers (llama.cpp, vLLM) accept any key, but the client requires one.
            # The AutoDL HTTP client can decode gzip without a Brotli extension.
            clients[(url, api_key)] = OpenAI(api_key=api_key or ("not-required" if url else None), base_url=url,
                                             max_retries=0, default_headers={"Accept-Encoding": "gzip"})
        # A spare key for the same endpoint must not shorten the wait of the first one.
        same_endpoint = all(route[:2] == (model, url) for route in routes[index + 1:])
        timeout = waits[-1] if same_endpoint else waits[min(index, len(waits) - 1)]
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
        try:
            started = time.monotonic()
            sent = inference_request(dict(request, model=model), url, thinking=thinking)
            reply = clients[(url, api_key)].chat.completions.create(**sent, timeout=timeout)
            latency = round(time.monotonic() - started, 3)
        except Exception as error:
            retry = (any(kind.__name__ in FALLBACK_ERRORS for kind in type(error).__mro__)
                     or getattr(error, "status_code", None) in KEY_STATUS)
            out_of_time = deadline is not None and deadline - time.monotonic() <= 0
            if not retry or index == len(routes) - 1 or out_of_time:
                raise
            primary_error = primary_error or type(error).__name__
            continue
        # Keep the logged request identical to the successful route.
        request.clear()
        request.update(sent)
        route = {"fallback_model": model, "primary_error": primary_error} if index else None
        return reply, latency, route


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
    # Set when the primary endpoint did not answer and the fallback model produced this call.
    fallback_model: Optional[str] = None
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


def parse_text_call(text, *, allow_bare_edit=False):
    """Only infer a missing tool from a complete, unambiguous PO argument object."""
    decoder = json.JSONDecoder()
    text = text.rsplit("</think>", 1)[-1]
    start = text.find("{")
    while start != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            value = None
        if isinstance(value, dict):
            name = value.get("tool", value.get("name"))
            if (allow_bare_edit and not text[:start].strip() and not text[end:].strip()
                    and set(value) <= {"overrides", "reason", "experience_ids", "reflection"}
                    and isinstance(value.get("overrides"), dict) and value["overrides"]):
                return "try_parameters", value
            arguments = value.get("arguments", value.get("parameters", {}))
            if "arguments" not in value and "parameters" not in value and "overrides" in value:
                # Some replies omit the wrapper and put the tool fields next to the tool name.
                arguments = {k: value[k] for k in ("overrides", "experience_ids", "reason", "reflection") if k in value}
            if isinstance(name, str) and name:
                return name, arguments if isinstance(arguments, dict) else None
        start = text.find("{", start + 1)
    return None


def require_edit_reason(tool):
    """Request decision metadata separately from executable model overrides."""
    params = tool["parameters"]
    params["properties"]["reason"] = {
        "type": "string", "minLength": 1, "maxLength": 300,
        "description": "In one short sentence, cite available evidence for this edit and its intended effect.",
    }
    params.setdefault("required", []).append("reason")
    tool["description"] += " Include reason alongside overrides before training."


def pop_edit_reason(name, arguments):
    """Keep missing or invalid annotations from changing experiment execution."""
    if name != "try_parameters" or arguments is None:
        return None
    value = arguments.pop("reason", None)
    if isinstance(value, str):
        return " ".join(value.split())[:300] or None
    return None


def text_protocol(tools):
    # Models without native tool calls (e.g. Llama 3 on DeepInfra) receive the schemas in the prompt instead.
    return (
        "\nReply with exactly one JSON object and nothing else, in the form "
        '{"tool": "<name>", "arguments": {...}}. Check both fields before sending.'
        + (' For edits use {"tool":"try_parameters","arguments":{"overrides":{...},"reason":"..."}}.'
           ' Never send overrides alone.' if any(t["name"] == "try_parameters" for t in tools) else "")
        + " Available tools and their argument schemas:\n"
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
        self.thinking = bool(self.extra_body.get("_rsi_thinking"))
        self.limits = TokenBudget.from_options(self.extra_body)
        self.max_tokens = self.limits.inner_max_tokens
        self.extra_body.pop("token_budget", None)
        self.extra_body.pop("max_tokens", None)
        self.clients = {}

    def complete(self, messages, tools, turn, timeout):
        from openai import OpenAIError

        request = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.max_tokens}
        if self.extra_body:
            request["extra_body"] = self.extra_body
        if self.tool_mode != "native":
            system, *rest = messages
            request["messages"] = [{**system, "content": system["content"] + text_protocol(tools)}, *rest]
        if self.tool_mode != "text":
            # "required" is ignored by several hosted open models, so it is not relied on.
            request["tools"] = [{"type": "function", "function": tool} for tool in tools]
            request["tool_choice"] = "auto"
        proposer_tools = ("submit_memory_edits", "plan_experiments", "publish_cognition")
        role = "proposer" if len(tools) == 1 and tools[0]["name"] in proposer_tools else "inner"
        budget = request_budget(request["messages"], self.limits, role, request.get("tools"))
        if role == "proposer" and not self.thinking:
            budget["requested_output_tokens"] = min(4096, budget["requested_output_tokens"])
        request["max_tokens"] = budget["requested_output_tokens"]
        try:
            reply, latency, route = create_with_fallback(
                request, self.base_url, timeout, self.clients,
                waits=(300, 300, 300) if role == "proposer" else INNER_WAITS, thinking=self.thinking)
        except OpenAIError as error:
            # API exceptions can contain service URLs, headers or request bodies.
            raise RuntimeError(f"Model provider failed ({type(error).__name__}).") from None
        usage = reply.usage
        identity = {"response_model": getattr(reply, "model", None),
                    "system_fingerprint": getattr(reply, "system_fingerprint", None),
                    "finish_reason": getattr(reply.choices[0], "finish_reason", None) if reply.choices else None,
                    "fallback_model": route["fallback_model"] if route else None}
        tokens = ((usage.prompt_tokens or 0) if usage else 0, (usage.completion_tokens or 0) if usage else 0)
        sent = {**request, "model": route["fallback_model"]} if route else request
        identity["exchange"] = {"token_budget": budget, "request": sent, "response": reply_record(reply), "latency_seconds": latency,
                                **({"fallback_from": self.model, "primary_error": route["primary_error"]} if route else {})}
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
        parsed = parse_text_call(message.content or "", allow_bare_edit=any(
            t["name"] == "try_parameters" for t in tools)) if message and self.tool_mode != "native" else None
        if parsed:
            return ToolCall(parsed[0], parsed[1], *tokens, source="text", **identity)
        return ToolCall("", None, *tokens, source="none", **identity)
