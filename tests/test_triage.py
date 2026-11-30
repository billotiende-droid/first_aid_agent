import pytest

from app.tools.triage import evaluate_red_flags

def test_green_first_aid_with_nomal_symptoms ():
    #  Arrange
    symptoms = ["mild headache", "bruises","scrapped knee", "shaking", "trembling", "crying", "irritability", "sweating"]
    responsive = True
    breathing_normal = True
    heavy_bleeding = False

    #  ACT
    result = evaluate_red_flags(symptoms, responsive, breathing_normal, heavy_bleeding )

    assert result == {
        "triage_level": "GREEN FIRST AID",
        "call_emergency_now": False,
        "red_flags_detected": []
    }
    
@pytest.mark.parametrize(
    "responsive,breathing_normal,heavy_bleeding,expected_reason",
    [
        (False, True, False, "unresponsive"),
        (True, False, False, "abnormal breathing"),
        (True, True, True, "heavy bleeding"),
    ],
)

def test_single_boolean_triggers_red_emergency(
    responsive, breathing_normal, heavy_bleeding, expected_reason
):

    # Arrange
    symptoms = ["bruise"]

    # Act
    result = evaluate_red_flags(symptoms, responsive, breathing_normal, heavy_bleeding)


    # Assert
    assert result == {
        "triage_level": "RED EMERGENCY",
        "call_emergency_now": True,
        "red_flags_detected": [expected_reason],
    }


def test_keyword_case_normalization_and_sorted_order():
    # Arrange
    symptoms = [
        "SEVERE BURN on forearm",
        "Patient had a SEIZURE earlier",
        "Mild CHEST PAIN when walking",
    ]

    # Act
    result = evaluate_red_flags(
        symptoms,
        responsive=True,
        breathing_normal=True,
        heavy_bleeding=False
    )

    #  Assert
    assert result["triage_level"] == "RED EMERGENCY"
    assert result["call_emergency_now"] is True
    assert result["red_flags_detected"] == sorted(
        ["chest pain", "seizure", "severe burn"]
    )

def test_combined_boolean_flags_and_keywords_preserve_order():

    # Arrange
    symptoms = ["sudden fainting", "severe head injury"]

    # Act
    result = evaluate_red_flags(
        symptoms,
        responsive = False,
        breathing_normal=False,
        heavy_bleeding=True
    )

    # Assert
    assert result == {
        "triage_level": "RED EMERGENCY",
        "call_emergency_now": True,
        "red_flags_detected": [
            "unresponsive",
            "abnormal breathing",
            "heavy bleeding",
            "fainting",
            "severe head injury",
        ],
    }


@pytest.mark.parametrize(
    "symptoms",
    [
        ["cough", "sore throat", "stiff neck"],
        ["mild headache", "  minor scratch  "],
    ],
)


def test_edge_case_non_matching_symptoms_stay_green(symptoms):

    # Arrange
    responsive = True
    breathing_normal = True
    heavy_bleeding = False

    # Act
    result = evaluate_red_flags(symptoms, responsive, breathing_normal, heavy_bleeding)


    #  Assert
    assert result == {
        "triage_level": "GREEN FIRST AID",
        "call_emergency_now": False,
        "red_flags_detected": [],
        
    }

@pytest.mark.parametrize(
    "symptoms,expected_urgent_flags",
    [
        (["high fever"], ["high fever"]),
        (["  PERSISTENT VOMITING  ", "minor scratch"], ["persistent vomiting"]),
        (["moderate burn", "dizziness"], ["dizziness", "moderate burn"]),
    ],
)
def test_yellow_urgent_when_urgent_keyword_matches(symptoms, expected_urgent_flags):
    # Arrange
    responsive = True
    breathing_normal = True
    heavy_bleeding = False

    # Act
    result = evaluate_red_flags(
        symptoms=symptoms,
        responsive=responsive,
        breathing_normal=breathing_normal,
        heavy_bleeding=heavy_bleeding,
    )

    # Assert
    assert result == {
        "triage_level": "YELLOW URGENT",
        "call_emergency_now": False,
        "red_flags_detected": [],
        "urgent_flags_detected": expected_urgent_flags,
    }


@pytest.mark.parametrize(
    "symptoms",
    [
        [],
        [""],
        ["   ", "\t\n"],
    ],
)
def test_undetermined_when_no_symptoms_and_vitals_normal(symptoms):
    # Arrange
    responsive = True
    breathing_normal = True
    heavy_bleeding = False

    # Act
    result = evaluate_red_flags(
        symptoms=symptoms,
        responsive=responsive,
        breathing_normal=breathing_normal,
        heavy_bleeding=heavy_bleeding,
    )

    # Assert
    assert result == {
        "triage_level": "UNDETERMINED",
        "call_emergency_now": False,
        "red_flags_detected": [],
    }    
