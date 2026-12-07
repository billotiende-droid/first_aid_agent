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


def test_registry_and_callable_map_wiring():
    # Arrange
    expected_bindings = {
        "evaluate_red_flags": (triage.evaluate_red_flags, EvaluateRedFlagsArgs),
        "get_first_aid_steps": (first_aid.get_first_aid_steps, GetFirstAidStepsArgs),
        "lookup_emergency_contacts": (
            emergency_contacts.lookup_emergency_contacts,
            LookupEmergencyContactsArgs,
        ),
    }

    # Act
    registered_keys = set(TOOLS_REGISTRY.keys())
    callable_keys = set(TOOLS.keys())

    # Assert
    assert registered_keys == set(expected_bindings.keys())
    assert callable_keys == set(expected_bindings.keys())
    for name, (expected_func, expected_model) in expected_bindings.items():
        entry = TOOLS_REGISTRY[name]
        assert isinstance(entry, RegisteredTool)
        assert entry.name == name
        assert entry.func is expected_func
        assert entry.args_model is expected_model
        assert TOOLS[name] is entry.func

