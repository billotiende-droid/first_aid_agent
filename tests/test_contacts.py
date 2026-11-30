import pytest

from app.data.emergency_contacts import EMERGENCY_CONTACTS
from app.tools.emergency_contacts import lookup_emergency_contacts

def test_default_lookup_returns_ke_contacts():
    # Arrange
    expected_contact = EMERGENCY_CONTACTS["KE"]


    # Act
    result = lookup_emergency_contacts()

    #Asssert
    assert result == {"country_code": "KE", **expected_contact}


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
def test_lookup_normalize_case_and_whitespave()
