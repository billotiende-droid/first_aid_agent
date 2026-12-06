from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from app.schemas.tool_schemas import (
    EvaluateRedFlagsArgs,
    GetFirstAidStepsArgs,
    LookupEmergencyContactsArgs
)

from app.tools.triage import evaluate_red_flags
from app.tools.first_aid import get_first_aid_steps
from app.tools.emergency_contacts import lookup_emergency_contacts

@dataclass(frozen=True)
class RegisteredTool:
    name: str 
    func: Callable[..., Any]
    args_model: type[BaseModel]


TOOLS_REGISTRY: dict[str, RegisteredTool] = {
    "evaluate_red_flags": RegisteredTool(
        name="evaluate_red_flags",
        func=evaluate_red_flags,
        args_model=EvaluateRedFlagsArgs
    ),
    "get_first_aid_steps": RegisteredTool(
        name="get_first_aid_steps",
        func=get_first_aid_steps,
        args_model=GetFirstAidStepsArgs
    ),
    "lookup_emergency_contacts": RegisteredTool(
        name="lookup_emergency_contacts",
        func=lookup_emergency_contacts,
        args_model=LookupEmergencyContactsArgs
    ),
}

TOOLS: dict[str, Callable[..., Any]] = {
    name: tool.func for name, tool in TOOLS_REGISTRY.items()
}





def get_tool(name: str) -> RegisteredTool:
    try:
        return TOOLS_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"Unregistered tool: {name}") from exc


def execute_tool(name: str, raw_args: dict[str, Any] | None = None) -> Any:
    tool = get_tool(name)
    validated_args = tool.args_model.model_validate(raw_args or {})
    return tool.func(**validated_args.model_dump())