import pytest

from app.agent import orchestrator as orchestrator_module
from app.agent.orchestrator import TriageOrchestrator, _normalize_urgency
from app.agent.prompts import SYSTEM_PROMPT, build_explanation_prompt
from app.agent.tool_registry import execute_tool
from app.schemas.requests import TriageRequest
from providers.ollama_provider import OllamaProviderError


class FakeProvider:
    """Stands in for OllamaProvider: returns `result` or raises `error`, and records each call's arguments."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result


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


# LLM explanation

def test_llm_is_not_called_when_disabled():
    # Arrange
    provider = FakeProvider(result="LLM text")

    # Act
    response = run_triage(use_llm=False, provider=provider, symptoms=["mild headache"])

    # Assert
    assert provider.calls == []
    assert response.explanation.startswith("Classified as GREEN FIRST AID")


def test_llm_gets_only_the_prompts_built_from_the_decided_result():
    # Arrange
    provider = FakeProvider(result="ok")
    request = TriageRequest(symptoms=["high fever"], scenario_key="minor_burn", country_code="UG")
    rules_only = TriageOrchestrator(use_llm=False, provider=FakeProvider()).run(request)

    # Act
    TriageOrchestrator(use_llm=True, provider=provider).run(request)

    # Assert: no tools or executor are passed, so the model cannot call any tool
    assert provider.calls == [
        {
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": build_explanation_prompt(request, rules_only),
        }
    ]


def test_each_tool_runs_exactly_once_with_llm_enabled(monkeypatch):
    # Arrange
    calls = []

    def counting_execute_tool(name, args=None):
        calls.append(name)
        return execute_tool(name, args)

    monkeypatch.setattr(orchestrator_module, "execute_tool", counting_execute_tool)

    # Act
    run_triage(use_llm=True, provider=FakeProvider(result="ok"),
               symptoms=["chest pain"], scenario_key="minor_burn")

    # Assert
    assert sorted(calls) == ["evaluate_red_flags", "get_first_aid_steps", "lookup_emergency_contacts"]


def test_llm_text_replaces_only_the_explanation():
    # Arrange
    rules_only = run_triage(use_llm=False, symptoms=["chest pain"], scenario_key="minor_burn")

    # Act
    response = run_triage(use_llm=True, provider=FakeProvider(result="Call 999 now."),
                          symptoms=["chest pain"], scenario_key="minor_burn")

    # Assert
    assert response.explanation == "Call 999 now."
    assert response.model_dump(exclude={"explanation"}) == rules_only.model_dump(exclude={"explanation"})


@pytest.mark.parametrize(
    "provider, expected_start",
    [
        (FakeProvider(result="Rest and drink water."), "Rest and drink water."),
        (FakeProvider(result=None), "Classified as"),
        (FakeProvider(result=""), "Classified as"),
        (FakeProvider(error=OllamaProviderError("down")), "Classified as"),
    ],
    ids=["model-text", "model-none", "model-empty", "provider-error"],
)
def test_llm_explanation_or_fallback(provider, expected_start):
    # Act
    response = run_triage(use_llm=True, provider=provider, symptoms=["mild headache"])

    # Assert
    assert response.explanation.startswith(expected_start)


@pytest.mark.parametrize(
    "provider, expected_log",
    [
        (FakeProvider(error=OllamaProviderError("timed out")), "timed out"),
        (FakeProvider(result=None), "no explanation"),
    ],
    ids=["provider-error", "model-none"],
)
def test_llm_fallback_is_deterministic_and_logged(provider, expected_log, caplog):
    # Arrange
    rules_only = run_triage(use_llm=False, symptoms=["chest pain"])

    # Act
    with caplog.at_level("WARNING", logger="app.agent.orchestrator"):
        response = run_triage(use_llm=True, provider=provider, symptoms=["chest pain"])

    # Assert
    assert response == rules_only
    assert expected_log in caplog.text


def test_unexpected_llm_error_is_not_swallowed():
    # Arrange
    provider = FakeProvider(error=RuntimeError("bug"))

    # Act / Assert
    with pytest.raises(RuntimeError, match="bug"):
        run_triage(use_llm=True, provider=provider, symptoms=["mild headache"])
    