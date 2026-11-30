import copy
import pytest


from app.data.protocols import FIRST_AID_PROTOCOLS
from app.tools.first_aid import get_first_aid_steps


@pytest.mark.parametrize(
    "scenario_key", 
    [
        "minor_burn",
        "minor_cut_bleeding",
        "general_assessment",
    ],
)

def test_valid_scenario_key_returns_protocols(scenario_key):
    # Arrange
    expected_protocol = FIRST_AID_PROTOCOLS[scenario_key]

    # Act
    result = get_first_aid_steps(scenario_key)

    # Assert
    assert result == {
        "scenario_key": scenario_key,
        "title": expected_protocol['title'],
        "steps": expected_protocol['steps'],
        "seek_care_if": expected_protocol['seek_care_if']
    }

@pytest.mark.parametrize(
    "raw_key, expected_key",
    [
        (" MINOR_BURN ", "minor_burn"),
        ("\tMinor_Cut_Bleeding\n", "minor_cut_bleeding"),
        (" GeNeRaL_ASSessMenT ", "general_assessment"),
    ],
)
def test_whitespace_and_case_normalization(raw_key, expected_key):
    # Arrange
    expected_protocol = FIRST_AID_PROTOCOLS[expected_key]

    # Act
    result = get_first_aid_steps(raw_key)

    # Assert 
    assert result == {
        "scenario_key": expected_key,
        "title": expected_protocol['title'],
        "steps": expected_protocol['steps'],
        "seek_care_if": expected_protocol['seek_care_if']
    }

@pytest.mark.parametrize(
    "unknown_key",
    [
        "burns",
        "choking",
        " UNKNOWN_SCENARIO ",
        "",
        "  ",
    ],
)
def test_unknown_scenario_returns_error_and_available_scenarios(unknown_key):
    # Arrange
    expected_available = list(FIRST_AID_PROTOCOLS.keys())

    # Act
    result = get_first_aid_steps(unknown_key)

    # Assert
    assert result == {
        "error": f"Unknown scenario `{unknown_key}`",
        "available_scenarios": expected_available,
    }

def test_lookup_does_not_mutate_first_aid_protocols():

    # Arrange
    snapshot = copy.deepcopy(FIRST_AID_PROTOCOLS)

    # Act
    _=get_first_aid_steps(" minor_burn ")

    # Assert 
    assert FIRST_AID_PROTOCOLS == snapshot

 