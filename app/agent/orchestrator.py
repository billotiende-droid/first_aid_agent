import json
import os
from typing import Any
from urllib import error, request

from app.agent.prompts import DEFAULT_DISCLAIMER, SYSTEM_PROMPT, build_triage_user_prompt
from app.schemas.requests import TriageRequest
from app.schemas.responses import TriageResponse, Urgency_level
from app.schemas.tool_schemas import TOOLS
from app.agent.tool_registry import execute_tool