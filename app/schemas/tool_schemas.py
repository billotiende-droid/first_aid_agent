from pydantic import BaseModel, Field

from app.data.protocols import FIRST_AID_PROTOCOLS

class EvaluateRedFlagsArgs(BaseModel):
    symptoms: list[str] = Field(default_factory=list)
    responsive: bool = True
    breathing_normal: bool = True
    heavy_bleeding: bool = False


class GetFirstAidStepsArgs(BaseModel):
    scenario_key: str


class LookupEmergencyContactsArgs(BaseModel):
    country_code: str = "KE"


AVAILABLE_SCENARIOS: list[str] = list(FIRST_AID_PROTOCOLS.keys())


TOOLS: list[dict] = [
    {
            "type": "function",
            "function": {
                "name": "evaluate_red_flags",
                "description": "Evaluate symptoms, responsiveness, breathing, and bleeding to classify emergency urgency.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "symptoms": {"type": "array", "items": {"type": "string"}},
                        "responsive": {"type": "boolean"},
                        "breathing_normal": {"type": "boolean"},
                        "heavy_bleeding": {"type": "boolean"},
                    },
                    "required": ["symptoms", "responsive", "breathing_normal", "heavy_bleeding"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_first_aid_steps",
                "description": "Fetch structured first-aid steps for a scenario: minor_burn, minor_cut_bleeding, or general_assessment.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scenario_key": {
                            "type": "string",
                            "enum": ["minor_burn", "minor_cut_bleeding", "general_assessment"],
                        }
                    },
                    "required": ["scenario_key"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "lookup_emergency_contacts",
                "description": "Retrieve emergency dispatch numbers for a two-letter country code such as KE or US.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "country_code": {"type": "string"},
                    },
                    "required": ["country_code"],
                },
            },
        },
    
]

    