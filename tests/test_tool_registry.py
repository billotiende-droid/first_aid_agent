from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock, patch

from pydantic import BaseModel, ValidationError
import pytest

from app.schemas.tool_schemas import (
    EvaluateRedFlagsArgs,
    GetFirstAidStepsArgs,
    LookupEmergencyContactsArgs,
)
from app.tools import emergency_contacts, first_aid, triage
from app.agent.tool_registry import (
    TOOLS,
    TOOLS_REGISTRY,
    RegisteredTool,
    execute_tool,
    get_tool,
)

