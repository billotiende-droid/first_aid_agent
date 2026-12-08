import json
import os
from typing import Any
from urllib import error, request

from app.agent.prompts import DEFAULT_DISCLAIMER, SYSTEM_PROMPT, build_triage_user_prompt
from app.schemas.requests import TriageRequest
from app.schemas.responses import TriageResponse, Urgency_level
from app.schemas.tool_schemas import TOOLS
from app.agent.tool_registry import execute_tool

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

def _normalize_urgency(raw_level: str | None, has_symptoms: bool) -> Urgency_level:
    if not raw_level:
        return "UNDETERMINED" if not has_symptoms else "GREEN FIRST AID"

    cleaned = raw_level.strip().upper().replace("_", " ")
    mapping: dict[str, Urgency_level] = {
        "RED EMERGENCY": "RED EMERGENCY",
        "YELLOW URGENT": "YELLOW URGENT",
        "GREEN FIRST AID": "GREEN FIRST AID",
        "UNDETERMINED": "UNDETERMINED",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    return "UNDETERMINED" if not has_symptoms else "GREEN FIRST AID"
    