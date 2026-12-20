from pathlib import Path

import pytest

from app.agent import orchestrator as orchestrator_module
from app.agent.orchestrator import GuardedToolExecutor, TriageOrchestrator, _normalize_urgency
from app.agent.prompts import SYSTEM_PROMPT, build_triage_user_prompt
from app.agent.tool_registry import execute_tool
from app.schemas.requests import TriageRequest
from app.schemas.tool_schemas import TOOLS
from providers.base import LLMProviderError
from providers.bedrock_provider import BedrockProviderError


class FakeProvider:
    """Stands in for an LLM provider.

    Makes the scripted `tool_calls` through the orchestrator's executor (as a model would),
    then raises `error` or returns `result`. Records each call's arguments.
    """

    def __init__(self, result=None, error=None, tool_calls=()):
        self.result = result
        self.error = error
        self.tool_calls = list(tool_calls)
        self.calls = []

    def run_tool_loop(self, **kwargs):
        self.calls.append(kwargs)
        for name, args in self.tool_calls:
            kwargs["tool_executor"](name, args)
        if self.error:
            raise self.error
        return self.result

    def describe(self):
        return "fake provider"


def red_flags_call(symptoms=(), responsive=True, breathing_normal=True, heavy_bleeding=False):
    return ("evaluate_red_flags", {
        "symptoms": list(symptoms),
        "responsive": responsive,
        "breathing_normal": breathing_normal,
        "heavy_bleeding": heavy_bleeding,
    })


def run_triage(use_llm=False, provider=None, **request_fields):
    orchestrator = TriageOrchestrator(use_llm=use_llm, provider=provider or FakeProvider())
    return orchestrator.run(TriageRequest(**request_fields))


# Urgency normalization

@pytest.mark.parametrize(
    "raw_level, has_symptoms, expected",
    [
        (" yellow_urgent ", True, "YELLOW URGENT"),  # messy but known
        ("PURPLE", True, "GREEN FIRST AID"),         # unknown, with symptoms
        (None, False, "UNDETERMINED"),               # missing, no symptoms
    ],
)
def test_normalize_urgency(raw_level, has_symptoms, expected):
    # Act
    result = _normalize_urgency(raw_level, has_symptoms)

    # Assert
    assert result == expected


# One test per urgency level, using the real tools

def test_red_emergency_calls_for_help_and_adds_contacts():
    # Arrange / Act
    response = run_triage(symptoms=["chest pain"], country_code="KE")

    # Assert
    assert response.urgency == "RED EMERGENCY"
    assert response.call_emergency_now is True
    assert response.red_flags_detected == ["chest pain"]
    assert response.emergency_numbers == ["999", "112"]


def test_yellow_urgent_keeps_urgent_flags_and_adds_contacts():
    # Arrange / Act
    response = run_triage(symptoms=["high fever"])

    # Assert
    assert response.urgency == "YELLOW URGENT"
    assert response.call_emergency_now is False
    assert response.urgent_flags_detected == ["high fever"]
    assert "due to high fever" in response.explanation
    assert response.emergency_numbers != []


def test_green_first_aid_adds_protocol_but_no_contacts():
    # Arrange / Act
    response = run_triage(symptoms=["mild headache"], scenario_key="minor_burn")

    # Assert
    assert response.urgency == "GREEN FIRST AID"
    assert response.protocol_title is not None
    assert response.immediate_actions != []
    assert response.emergency_numbers == []


def test_no_symptoms_is_undetermined():
    # Arrange / Act
    response = run_triage()

    # Assert
    assert response.urgency == "UNDETERMINED"
    assert response.call_emergency_now is False


# Edge cases in the request

def test_messy_input_is_cleaned():
    # Arrange / Act
    response = run_triage(
        symptoms=["  CHEST PAIN ", "", "   "], country_code=" ug ", scenario_key=" Minor_Burn "
    )

    # Assert
    assert response.red_flags_detected == ["chest pain"]
    assert response.country_code == "UG"
    assert response.scenario_key == "minor_burn"


@pytest.mark.parametrize("env_value, expected", [("tz", "TZ"), (None, "KE")])
def test_blank_country_code_uses_env_default_then_ke(monkeypatch, env_value, expected):
    # Arrange
    if env_value:
        monkeypatch.setenv("DEFAULT_COUNTRY_CODE", env_value)
    else:
        monkeypatch.delenv("DEFAULT_COUNTRY_CODE", raising=False)

    # Act
    response = run_triage(country_code="   ")

    # Assert
    assert response.country_code == expected


def test_tools_returning_non_dicts_do_not_crash(monkeypatch):
    # Arrange
    monkeypatch.setattr(orchestrator_module, "execute_tool", lambda name, args: None)

    # Act
    response = run_triage(symptoms=["something"], scenario_key="minor_burn")

    # Assert
    assert response.urgency == "GREEN FIRST AID"
    assert response.protocol_title is None
    assert response.red_flags_detected == []


# LLM tool calling

def test_llm_is_not_called_when_disabled():
    # Arrange
    provider = FakeProvider(result="LLM text")

    # Act
    response = run_triage(use_llm=False, provider=provider, symptoms=["mild headache"])

    # Assert
    assert provider.calls == []
    assert response.explanation.startswith("Classified as GREEN FIRST AID")


def test_llm_gets_tool_prompts_tools_and_a_guarded_executor():
    # Arrange
    provider = FakeProvider(result="ok")
    request = TriageRequest(symptoms=["high fever"], scenario_key="minor_burn", country_code="UG")

    # Act
    TriageOrchestrator(use_llm=True, provider=provider).run(request)

    # Assert
    call = provider.calls[0]
    assert call["system_prompt"] == SYSTEM_PROMPT
    assert call["user_prompt"] == build_triage_user_prompt(request)
    assert call["tools"] is TOOLS
    assert isinstance(call["tool_executor"], GuardedToolExecutor)


def test_model_tool_calls_build_the_response_and_its_text_is_used(monkeypatch):
    # Arrange
    calls = []
    monkeypatch.setattr(orchestrator_module, "execute_tool",
                        lambda name, args=None: calls.append(name) or execute_tool(name, args))
    provider = FakeProvider(
        result="Call 999 now. Chest pain is a red flag.",
        tool_calls=[red_flags_call(["chest pain"]), ("lookup_emergency_contacts", {"country_code": "KE"})],
    )

    # Act
    response = run_triage(use_llm=True, provider=provider, symptoms=["chest pain"])

    # Assert
    assert response.urgency == "RED EMERGENCY"
    assert response.emergency_numbers == ["999", "112"]
    assert response.explanation == "Call 999 now. Chest pain is a red flag."
    assert calls == ["evaluate_red_flags", "lookup_emergency_contacts"]  # nothing run twice


def test_model_text_never_changes_the_urgency():
    # Arrange: the model's text says the case is minor
    provider = FakeProvider(
        result="This looks minor.",
        tool_calls=[red_flags_call(["chest pain"]), ("lookup_emergency_contacts", {})],
    )

    # Act
    response = run_triage(use_llm=True, provider=provider, symptoms=["chest pain"])

    # Assert
    assert response.urgency == "RED EMERGENCY"
    assert response.call_emergency_now is True


# Guard: the model may escalate with red flags, never downgrade

def test_model_cannot_drop_symptoms_or_soften_vitals():
    # Arrange: the model drops "chest pain" and claims breathing is normal
    provider = FakeProvider(result="ok", tool_calls=[red_flags_call([], breathing_normal=True)])

    # Act
    response = run_triage(use_llm=True, provider=provider,
                          symptoms=["chest pain"], breathing_normal=False)

    # Assert
    assert response.urgency == "RED EMERGENCY"
    assert response.red_flags_detected == ["abnormal breathing", "chest pain"]


def test_model_cannot_change_country_or_requested_scenario():
    # Arrange
    provider = FakeProvider(result="ok", tool_calls=[
        red_flags_call(["chest pain"]),
        ("lookup_emergency_contacts", {"country_code": "US"}),
        ("get_first_aid_steps", {"scenario_key": "general_assessment"}),
    ])

    # Act
    response = run_triage(use_llm=True, provider=provider, symptoms=["chest pain"],
                          country_code="KE", scenario_key="minor_burn")

    # Assert
    assert response.emergency_numbers == ["999", "112"]
    assert response.scenario_key == "minor_burn"
    assert response.protocol_title.startswith("Minor Thermal Burn")


def test_model_can_escalate_with_red_flags_from_context_notes(caplog):
    # Arrange: structured fields look fine, but the notes describe an emergency
    provider = FakeProvider(result="Call 999 now.", tool_calls=[
        red_flags_call(["unconscious"], responsive=False),
        ("lookup_emergency_contacts", {}),
    ])

    # Act
    with caplog.at_level("WARNING", logger="app.agent.orchestrator"):
        response = run_triage(use_llm=True, provider=provider,
                              context_notes="Found him collapsed and he won't wake up.")

    # Assert
    assert response.urgency == "RED EMERGENCY"
    assert response.red_flags_detected == ["unresponsive", "unconscious"]
    assert response.emergency_numbers == ["999", "112"]
    assert "Model escalated triage input" in caplog.text


def test_model_cannot_add_symptoms_that_are_not_red_flags():
    # Arrange: "high fever" is a YELLOW keyword, not a red flag
    provider = FakeProvider(result="ok", tool_calls=[red_flags_call(["mild headache", "high fever"])])

    # Act
    response = run_triage(use_llm=True, provider=provider, symptoms=["mild headache"])

    # Assert
    assert response.urgency == "GREEN FIRST AID"
    assert response.urgent_flags_detected == []


def test_escalations_stick_when_the_model_calls_again_without_them():
    # Arrange
    provider = FakeProvider(result="ok", tool_calls=[
        red_flags_call(["unconscious"]),
        red_flags_call([]),
        ("lookup_emergency_contacts", {}),
    ])

    # Act
    response = run_triage(use_llm=True, provider=provider)

    # Assert
    assert response.urgency == "RED EMERGENCY"
    assert response.red_flags_detected == ["unconscious"]


# Gap filling: tools the model skipped are run by the orchestrator

def test_skipped_red_flag_check_is_run_and_model_text_discarded(caplog):
    # Arrange: the model calls no tools and just answers
    provider = FakeProvider(result="All fine.")

    # Act
    with caplog.at_level("WARNING", logger="app.agent.orchestrator"):
        response = run_triage(use_llm=True, provider=provider, symptoms=["chest pain"])

    # Assert
    assert response.urgency == "RED EMERGENCY"
    assert response.emergency_numbers == ["999", "112"]
    assert response.explanation.startswith("Classified as RED EMERGENCY")
    assert "Model skipped evaluate_red_flags" in caplog.text


def test_red_case_without_contacts_call_still_gets_numbers():
    # Arrange
    provider = FakeProvider(result="Call for help.", tool_calls=[red_flags_call(["chest pain"])])

    # Act
    response = run_triage(use_llm=True, provider=provider, symptoms=["chest pain"])

    # Assert
    assert response.emergency_numbers == ["999", "112"]
    assert response.explanation.startswith("Classified as RED EMERGENCY")


def test_model_may_pick_a_scenario_when_none_was_requested():
    # Arrange
    provider = FakeProvider(result="Cool the burn.", tool_calls=[
        red_flags_call(["burn"]),
        ("get_first_aid_steps", {"scenario_key": "minor_burn"}),
    ])

    # Act
    response = run_triage(use_llm=True, provider=provider, symptoms=["burn"])

    # Assert
    assert response.scenario_key == "minor_burn"
    assert response.protocol_title.startswith("Minor Thermal Burn")
    assert response.explanation == "Cool the burn."


# Fallback to deterministic triage

@pytest.mark.parametrize(
    "provider, expected_log",
    [
        (FakeProvider(error=LLMProviderError("timed out")), "timed out"),
        (FakeProvider(error=BedrockProviderError("Bedrock ThrottlingException")), "ThrottlingException"),
        (FakeProvider(result=None), "no explanation"),
        (FakeProvider(result=""), "no explanation"),
    ],
    ids=["provider-error", "bedrock-error", "model-none", "model-empty"],
)
def test_llm_failure_gives_the_rules_only_response_and_is_logged(provider, expected_log, caplog):
    # Arrange
    rules_only = run_triage(use_llm=False, symptoms=["chest pain"])

    # Act
    with caplog.at_level("WARNING", logger="app.agent.orchestrator"):
        response = run_triage(use_llm=True, provider=provider, symptoms=["chest pain"])

    # Assert
    assert response == rules_only
    assert expected_log in caplog.text


def test_escalation_survives_a_provider_error_mid_conversation():
    # Arrange: the model escalates, then the backend times out
    provider = FakeProvider(error=LLMProviderError("timed out"),
                            tool_calls=[red_flags_call(["seizure"])])

    # Act
    response = run_triage(use_llm=True, provider=provider)

    # Assert
    assert response.urgency == "RED EMERGENCY"
    assert response.red_flags_detected == ["seizure"]
    assert response.explanation.startswith("Classified as RED EMERGENCY")


def test_unexpected_llm_error_is_not_swallowed():
    # Arrange
    provider = FakeProvider(error=RuntimeError("bug"))

    # Act / Assert
    with pytest.raises(RuntimeError, match="bug"):
        run_triage(use_llm=True, provider=provider, symptoms=["mild headache"])


# Provider wiring

def test_default_provider_comes_from_the_factory(monkeypatch):
    # Arrange
    built = FakeProvider()
    monkeypatch.setattr(orchestrator_module, "build_provider", lambda: built)

    # Act / Assert
    assert TriageOrchestrator().provider is built


def test_rules_only_mode_builds_no_provider(monkeypatch):
    # Arrange
    monkeypatch.setattr(orchestrator_module, "build_provider",
                        lambda: pytest.fail("rules-only mode must not build a provider"))

    # Act
    orchestrator = TriageOrchestrator(use_llm=False)

    # Assert
    assert orchestrator.provider is None
    assert orchestrator.run(TriageRequest(symptoms=["seizure"])).urgency == "RED EMERGENCY"


def test_non_provider_errors_are_not_swallowed():
    # A bug is not a provider failure: it must surface, not silently become a fallback.
    with pytest.raises(KeyError):
        run_triage(use_llm=True, provider=FakeProvider(error=KeyError("bug")), symptoms=["burn"])


def test_orchestrator_does_not_import_a_concrete_provider():
    source = Path(orchestrator_module.__file__).read_text().lower()

    assert "ollama" not in source
    assert "bedrock" not in source
