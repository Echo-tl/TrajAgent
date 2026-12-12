from dataclasses import dataclass
from time import monotonic
from typing import Callable, Type

from pydantic import ValidationError

from .env_runner import ExecutionError
from .schemas import CheckedModel, ToolResult


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_schema: Type[CheckedModel]
    execute: Callable[[CheckedModel], ToolResult]

    def definition(self):
        return {"name": self.name, "description": self.description,
                "parameters": self.args_schema.model_json_schema()}


class ToolRegistry:
    def __init__(self, state):
        self.state = state
        self.tools = {}

    def register(self, tool):
        if tool.name in self.tools:
            raise ValueError("Duplicate tool: " + tool.name)
        self.tools[tool.name] = tool

    def definitions(self, allowed):
        return [self.tools[name].definition() for name in allowed]

    def invoke(self, allowed, name, arguments):
        start = monotonic()
        self.state.trace("tool_start", tool=name)
        try:
            if name not in allowed:
                raise ValueError("Tool is unavailable in this stage: " + name)
            tool = self.tools[name]
            result = tool.execute(tool.args_schema.model_validate(arguments))
        except (ValidationError, ValueError) as error:
            # Validation errors can include arbitrary model-provided input.
            detail = str(error) if not isinstance(error, ValidationError) else "; ".join(
                "{}: {}".format(".".join(map(str, item["loc"])), item["msg"])
                for item in error.errors(include_input=False, include_url=False)
            )
            result = ToolResult(ok=False, summary=detail[:800], error_type="validation_error")
        except (ExecutionError, OSError) as error:
            result = ToolResult(ok=False, summary=str(error)[:1800],
                                error_type=getattr(error, "kind", "runtime_error"))
        experiment = {"exp_id": result.data["exp_id"]} if "exp_id" in result.data else {}
        self.state.trace("tool_end", tool=name, ok=result.ok, error_type=result.error_type, **experiment,
                         summary=result.summary, artifacts=result.artifacts,
                         duration_seconds=round(monotonic() - start, 3))
        return result
