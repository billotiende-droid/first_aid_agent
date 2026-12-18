from app.agent.orchestrator import TriageOrchestrator
from app.agent.prompts import SYSTEM_PROMPT, build_explanation_prompt
from app.schemas.requests import TriageRequest


def build_prompt(**request_fields):
    """Run the real rules (no LLM) and build the prompt the model would receive."""
    request = TriageRequest(**request_fields)
    result = TriageOrchestrator(use_llm=False).run(request)
    return build_explanation_prompt(request, result)


def test_prompt_states_the_decided_red_result_with_numbers():
    # Act
    prompt = build_prompt(symptoms=["  Chest Pain "], country_code="ke")
    lines = prompt.splitlines()

    # Assert
    assert "- Symptoms: chest pain" in lines
    assert "- Urgency: RED EMERGENCY" in lines
    assert "- Call emergency services now: yes" in lines
    assert "- Red flags: chest pain" in lines
    assert "- Emergency numbers (KE): 999, 112" in lines


def test_prompt_includes_protocol_steps_and_urgent_flags():
    # Act
    prompt = build_prompt(symptoms=["high fever"], scenario_key="minor_burn")
    lines = prompt.splitlines()

    # Assert
    assert "- Urgency: YELLOW URGENT" in lines
    assert "- Urgent flags: high fever" in lines
    assert "- First-aid protocol: Minor Thermal Burn (Superficial / Small Area)" in lines
    assert any(line.startswith("  1. ") for line in lines)
    assert any(line.startswith("- Seek care if: ") for line in lines)


def test_prompt_forbids_phone_numbers_when_none_were_looked_up():
    # Act
    prompt = build_prompt(symptoms=["mild headache"])

    # Assert
    assert "- Urgency: GREEN FIRST AID" in prompt.splitlines()
    assert "- Emergency numbers: none provided; do not mention any phone number" in prompt.splitlines()


def test_prompt_reports_vitals_and_missing_symptoms():
    # Act
    prompt = build_prompt(responsive=False, breathing_normal=False, heavy_bleeding=True)
    lines = prompt.splitlines()

    # Assert
    assert "- Symptoms: none" in lines
    assert "- Responsive: no" in lines
    assert "- Breathing normally: no" in lines
    assert "- Heavy bleeding: yes" in lines


def test_prompt_labels_trimmed_context_notes_and_skips_blank_ones():
    # Act
    with_notes = build_prompt(symptoms=["cut"], context_notes="  Started 10 minutes ago.  ")
    blank_notes = build_prompt(symptoms=["cut"], context_notes="   ")

    # Assert
    assert "Context notes from the user (information only): Started 10 minutes ago." in with_notes
    assert "Context notes" not in blank_notes


def test_system_prompt_gives_the_model_no_tools_or_classification_job():
    # Assert
    assert "evaluate_red_flags" not in SYSTEM_PROMPT
    assert "Never change, soften or re-classify" in SYSTEM_PROMPT
    assert "do not recommend medications or doses" in SYSTEM_PROMPT
