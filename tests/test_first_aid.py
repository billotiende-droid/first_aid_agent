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