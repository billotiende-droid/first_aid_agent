import pytest
import copy

from app.data.emergency_contacts import EMERGENCY_CONTACTS
from app.tools.emergency_contacts import lookup_emergency_contacts

def test_default_lookup_returns_ke_contacts():
    # Arrange
    expected_contact = EMERGENCY_CONTACTS["KE"]


    # Act
    result = lookup_emergency_contacts()

    #Asssert
    assert result == {
        "country_code": "KE",
        "country": expected_contact['country'],
        "emergency_numbers": expected_contact['emergency_numbers'],
        "guidance": expected_contact['guidance']   
        
   }
    
@pytest.mark.parametrize(
    "raw_code, expected_code",
    [
        ("ke", "KE"),
        (" ke ", "KE"),
        ("\tke\n", "KE"),
        ("us", "US"),
        (" uS  ", "US")
    ],
)
def test_lookup_normalize_case_and_whitespace(raw_code,expected_code):
    #  Arrange
    expected = EMERGENCY_CONTACTS[expected_code]


    # Act
    results = lookup_emergency_contacts(raw_code)

    # Assert
    assert results == {
        "country_code": expected_code,
        "country": expected['country'],
        "emergency_numbers": expected['emergency_numbers'],
        "guidance": expected['guidance']

    }

@pytest.mark.parametrize(
    "unknown_raw_code,expected_normalized_code",
    [
        ("GB", "GB"),
        ("  ng  ", "NG"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_unknown_country_code_returns_fallback_numbers(
    unknown_raw_code, expected_normalized_code
):
    # Arrange
    expected_result = {
        "country_code": expected_normalized_code,
        "emergency_numbers": ["112", "999"],
        "guidance": "Dial your local emergency medical dispatch number immediately.",
    }

    # Act
    result = lookup_emergency_contacts(unknown_raw_code)

    # Assert
    assert result == expected_result


def test_lookup_does_not_mutate_emergency_contacts():
    # Arrange
    snapshot = copy.deepcopy(EMERGENCY_CONTACTS)

    # Act
    _ = lookup_emergency_contacts("  us ")

    # Assert
    assert EMERGENCY_CONTACTS == snapshot    

