from unittest.mock import patch
import pytest

from app.schemas.requests import TriageRequest
from app.agent.prompts import build_triage_user_prompt


def test_build_triage_user_prompt_normalizes_symptoms_and_codes():
    request = TriageRequest(
        symptoms=["  Minor Burn ", "", "   ", "Dizziness\n"],
        responsive=True,
        breathing_normal=True,
        heavy_bleeding=False,
        scenario_key="  MINOR_BURN ",
        country_code=" ke ",
        context_notes=None,
    )

    prompt = build_triage_user_prompt(request)
    lines = prompt.splitlines()

    assert "Symptoms: ['minor burn', 'dizziness']" in lines
    assert "Responsive: True" in lines
    assert "Breathing normal: True" in lines
    assert "Heavy bleeding: False" in lines
    assert "Requested scenario_key: minor_burn" in lines
    assert "Country code: KE" in lines
    assert not any(line.startswith("Context notes:") for line in lines)


def test_build_triage_user_prompt_handles_missing_optional_fields():
    request = TriageRequest(
        symptoms=[],
        responsive=False,
        breathing_normal=False,
        heavy_bleeding=True,
        scenario_key=None,
        country_code="us",
        context_notes="   ",
    )

    prompt = build_triage_user_prompt(request)
    lines = prompt.splitlines()

    assert "Symptoms: none provided" in lines
    assert "Responsive: False" in lines
    assert "Breathing normal: False" in lines
    assert "Heavy bleeding: True" in lines
    assert "Requested scenario_key: none" in lines
    assert "Country code: US" in lines
    assert not any(line.startswith("Context notes:") for line in lines)


def test_build_triage_user_prompt_includes_trimmed_context_notes():
    request = TriageRequest(
        symptoms=["cut on palm"],
        responsive=True,
        breathing_normal=True,
        heavy_bleeding=True,
        scenario_key="minor_cut_bleeding",
        country_code="ke",
        context_notes="  Bleeding started 10 minutes ago; no known allergies.  ",
    )

    prompt = build_triage_user_prompt(request)
    lines = prompt.splitlines()

    assert "Context notes: Bleeding started 10 minutes ago; no known allergies." in lines


def test_build_triage_user_prompt_uses_fallback_scenarios_when_empty():
    request = TriageRequest(
        symptoms=["cough"],
        responsive=True,
        breathing_normal=True,
        heavy_bleeding=False,
        scenario_key="general_assessment",
        country_code="ke",
    )

    with patch("app.agent.prompts.AVAILABLE_SCENARIOS", []):
        prompt = build_triage_user_prompt(request)

    assert (
        "Available protocol scenarios: minor_burn, minor_cut_bleeding, general_assessment"
        in prompt.splitlines()
    )


def test_system_prompt_lets_the_model_only_escalate_and_never_reclassify():
    from app.agent.prompts import SYSTEM_PROMPT

    assert "Always call `evaluate_red_flags` first" in SYSTEM_PROMPT
    assert "Never remove a reported symptom or make a vital less serious" in SYSTEM_PROMPT
    assert "Never change, soften or re-classify it" in SYSTEM_PROMPT
    assert "do not recommend medications or doses" in SYSTEM_PROMPT
