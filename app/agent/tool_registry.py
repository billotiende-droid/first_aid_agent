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







TOOLS: dict[str, Callable[..., Any]] = {
    "evaluate_red_flags": evaluate_red_flags,
    "get_first_aid_steps": get_first_aid_steps,
    "lookup_emergency_contacts": lookup_emergency_contacts,
}

def get_tool(name: str) -> Callable[..., Any]:
    try:
        return TOOLS[name]
    except KeyError as exc:
        raise KeyError(f"Unregistered tool: {name}") from exc