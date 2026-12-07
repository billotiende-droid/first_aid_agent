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


def test_registered_tool_is_frozen():
    # Arrange
    tool = TOOLS_REGISTRY["evaluate_red_flags"]

    # Act & Assert
    with pytest.raises(FrozenInstanceError):
        tool.name = "mutated_name"  # type: ignore[misc]


def test_get_tool_returns_registered_tool():
    # Arrange
    tool_name = "get_first_aid_steps"

    # Act
    result = get_tool(tool_name)

    # Assert
    assert result is TOOLS_REGISTRY[tool_name]
    assert result.name == tool_name


def test_get_tool_raises_key_error_for_unknown_tool():
    # Arrange
    unknown_name = "non_existent_tool"

    # Act & Assert
    with pytest.raises(KeyError, match=f"Unregistered tool: {unknown_name}"):
        get_tool(unknown_name)


def test_execute_tool_validates_and_forwards_args():
    # Arrange
    mock_func = MagicMock(return_value={"status": "ok"})
    fake_tool = RegisteredTool(
        name="get_first_aid_steps",
        func=mock_func,
        args_model=GetFirstAidStepsArgs,
    )
    sample_args = GetFirstAidStepsArgs.model_construct(scenario_key="minor_burn").model_dump()

    # Act
    with patch.dict(TOOLS_REGISTRY, {"get_first_aid_steps": fake_tool}, clear=False):
        output = execute_tool("get_first_aid_steps", sample_args)

    # Assert
    assert output == {"status": "ok"}
    mock_func.assert_called_once_with(**sample_args)


def test_execute_tool_handles_none_raw_args():
    # Arrange
    class OptionalArgs(BaseModel):
        note: str = "default"

    mock_func = MagicMock(return_value="handled")
    fake_tool = RegisteredTool(
        name="optional_tool",
        func=mock_func,
        args_model=OptionalArgs,
    )

    # Act
    with patch.dict(TOOLS_REGISTRY, {"optional_tool": fake_tool}, clear=False):
        output = execute_tool("optional_tool", None)

    # Assert
    assert output == "handled"
    mock_func.assert_called_once_with(note="default")


def test_execute_tool_raises_validation_error_on_invalid_args():
    # Arrange
    mock_func = MagicMock()
    fake_tool = RegisteredTool(
        name="lookup_emergency_contacts",
        func=mock_func,
        args_model=LookupEmergencyContactsArgs,
    )
    invalid_raw_args = {"__strict_invalid_field_check__": object()}

    # Act & Assert
    with patch.dict(TOOLS_REGISTRY, {"lookup_emergency_contacts": fake_tool}, clear=False):
        if LookupEmergencyContactsArgs.model_config.get("extra") == "forbid":
            with pytest.raises(ValidationError):
                execute_tool("lookup_emergency_contacts", invalid_raw_args)
            mock_func.assert_not_called()
        else:
            # If extra fields are allowed, test a required field missing when required fields exist
            required_fields = [
                field_name
                for field_name, field_info in LookupEmergencyContactsArgs.model_fields.items()
                if field_info.is_required()
            ]
            if required_fields:
                with pytest.raises(ValidationError):
                    execute_tool("lookup_emergency_contacts", {})
                mock_func.assert_not_called()


def test_execute_tool_raises_key_error_for_unregistered_tool():
    # Arrange
    missing_name = "missing_tool"

    # Act & Assert
    with pytest.raises(KeyError, match=f"Unregistered tool: {missing_name}"):
        execute_tool(missing_name, {"foo": "bar"})