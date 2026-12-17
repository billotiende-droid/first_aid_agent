from typing import Literal
from pydantic import BaseModel, Field

Urgency_level = Literal [
    "RED EMERGENCY",
    "GREEN FIRST AID",
    "YELLOW URGENT",
    "UNDETERMINED",
]

class TriageResponse(BaseModel):
    urgency: Urgency_level
    call_emergency_now: bool = False
    scenario_key: str | None = None
    protocol_title: str | None = None
    red_flags_detected: list[str] = Field(default_factory=list)
    urgent_flags_detected: list[str] = Field(default_factory=list)
    immediate_actions: list[str] = Field(default_factory=list)
    seek_care_if: str | None = None
    country_code: str | None = None
    emergency_numbers: list[str] = Field(default_factory=list)
    emergency_guidance: str | None = None
    explanation: str
    disclaimer: str