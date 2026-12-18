from __future__ import annotations

import logging
import os
from typing import Any

from providers.base import LLMProvider, LLMProviderError
from providers.ollama_provider import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_TEMPERATURE,
    OllamaConfig,
    OllamaProvider,
)
from app.agent.prompts import DEFAULT_DISCLAIMER, SYSTEM_PROMPT, build_triage_user_prompt
from app.agent.tool_registry import execute_tool
from app.schemas.requests import TriageRequest
from app.schemas.responses import TriageResponse, Urgency_level
from app.schemas.tool_schemas import TOOLS
from app.tools.triage import RED_FLAG_KEYWORDS

logger = logging.getLogger(__name__)

URGENT_LEVELS = ("RED EMERGENCY", "YELLOW URGENT")


def _normalize_urgency(raw_level: str | None, has_symptoms: bool) -> Urgency_level:
    if not raw_level:
        return "UNDETERMINED" if not has_symptoms else "GREEN FIRST AID"

    cleaned = raw_level.strip().upper().replace("_", " ")
    mapping: dict[str, Urgency_level] = {
        "RED EMERGENCY": "RED EMERGENCY",
        "YELLOW URGENT": "YELLOW URGENT",
        "GREEN FIRST AID": "GREEN FIRST AID",
        "UNDETERMINED": "UNDETERMINED",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    return "UNDETERMINED" if not has_symptoms else "GREEN FIRST AID"


def _is_red_flag(symptom: str) -> bool:
    return any(keyword in symptom for keyword in RED_FLAG_KEYWORDS)


class GuardedToolExecutor:
    """Runs tool calls for one request and records their results.

    The model chooses which tools to call, but it can never make a case less serious:
    - evaluate_red_flags always receives the reported symptoms and vitals. The model may
      only escalate: add a symptom that is a red flag (e.g. read from the context notes)
      or make a vital more serious. Escalations stick for the rest of the conversation.
    - lookup_emergency_contacts always uses the request's country code.
    - get_first_aid_steps uses the requested scenario_key when one was given.
    Every call still goes through execute_tool, which validates the arguments.
    """

    def __init__(
        self,
        symptoms: list[str],
        responsive: bool,
        breathing_normal: bool,
        heavy_bleeding: bool,
        country_code: str,
        scenario_key: str | None,
    ) -> None:
        self.symptoms = list(symptoms)
        self.responsive = responsive
        self.breathing_normal = breathing_normal
        self.heavy_bleeding = heavy_bleeding
        self.country_code = country_code
        self.scenario_key = scenario_key
        self.results: dict[str, Any] = {}
        self.escalations: list[str] = []

    def __call__(self, name: str, args: dict[str, Any] | None = None) -> Any:
        args = dict(args or {})
        if name == "evaluate_red_flags":
            self._accept_escalations(args)
            args = self.red_flag_args()
        elif name == "lookup_emergency_contacts":
            args = {"country_code": self.country_code}
        elif name == "get_first_aid_steps" and self.scenario_key:
            args = {"scenario_key": self.scenario_key}

        result = execute_tool(name, args)
        self.results[name] = result
        return result

    def red_flag_args(self) -> dict[str, Any]:
        return {
            "symptoms": list(self.symptoms),
            "responsive": self.responsive,
            "breathing_normal": self.breathing_normal,
            "heavy_bleeding": self.heavy_bleeding,
        }

    def _accept_escalations(self, model_args: dict[str, Any]) -> None:
        model_symptoms = model_args.get("symptoms")
        if isinstance(model_symptoms, list):
            for raw in model_symptoms:
                symptom = raw.strip().lower() if isinstance(raw, str) else ""
                if symptom and symptom not in self.symptoms and _is_red_flag(symptom):
                    self.symptoms.append(symptom)
                    self._escalate(f"added red-flag symptom '{symptom}'")

        if model_args.get("responsive") is False and self.responsive:
            self.responsive = False
            self._escalate("marked person unresponsive")
        if model_args.get("breathing_normal") is False and self.breathing_normal:
            self.breathing_normal = False
            self._escalate("marked breathing as abnormal")
        if model_args.get("heavy_bleeding") is True and not self.heavy_bleeding:
            self.heavy_bleeding = True
            self._escalate("marked heavy bleeding")

    def _escalate(self, description: str) -> None:
        self.escalations.append(description)
        logger.warning("Model escalated triage input: %s", description)


class TriageOrchestrator:
    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        use_llm: bool = True,
        temperature: float = DEFAULT_OLLAMA_TEMPERATURE,
        provider: LLMProvider | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.use_llm = use_llm
        self.temperature = temperature
        self.provider: LLMProvider = provider or OllamaProvider(
            OllamaConfig(
                model=self.model,
                base_url=self.base_url,
                temperature=self.temperature,
            )
        )

    def run(self, triage_request: TriageRequest) -> TriageResponse:
        normalized_symptoms = [
            s.strip().lower()
            for s in triage_request.symptoms
            if isinstance(s, str) and s.strip()
        ]
        default_country = (os.getenv("DEFAULT_COUNTRY_CODE") or "KE").strip().upper() or "KE"
        country_code = (
            triage_request.country_code.strip().upper()
            if isinstance(triage_request.country_code, str) and triage_request.country_code.strip()
            else default_country
        )
        scenario_key = (
            triage_request.scenario_key.strip().lower()
            if isinstance(triage_request.scenario_key, str) and triage_request.scenario_key.strip()
            else None
        )

        executor = GuardedToolExecutor(
            symptoms=normalized_symptoms,
            responsive=triage_request.responsive,
            breathing_normal=triage_request.breathing_normal,
            heavy_bleeding=triage_request.heavy_bleeding,
            country_code=country_code,
            scenario_key=scenario_key,
        )

        # Step 1: the model drives the tool calls through the guarded executor.
        llm_explanation = self._run_llm_tool_loop(triage_request, executor) if self.use_llm else None

        # Step 2: run any tool the model skipped. Without the LLM this runs every tool.
        filled = self._fill_missing_results(executor)
        if llm_explanation and filled:
            logger.warning(
                "Model skipped %s; using template explanation so the text matches the result.",
                ", ".join(filled),
            )
            llm_explanation = None

        # Step 3: build every field from the recorded tool results, never from model text.
        return self._build_response(executor, llm_explanation)

    def _run_llm_tool_loop(
        self,
        triage_request: TriageRequest,
        executor: GuardedToolExecutor,
    ) -> str | None:
        try:
            explanation = self.provider.run_tool_loop(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=build_triage_user_prompt(triage_request),
                tools=TOOLS,
                tool_executor=executor,
            )
        except LLMProviderError as exc:
            logger.warning("LLM tool calling failed, using deterministic triage: %s", exc)
            return None

        if not explanation:
            logger.warning("LLM returned no explanation, using template explanation.")
            return None
        return explanation

    def _fill_missing_results(self, executor: GuardedToolExecutor) -> list[str]:
        """Run every tool the response needs that the model did not call. Returns their names."""
        filled: list[str] = []

        if "evaluate_red_flags" not in executor.results:
            executor("evaluate_red_flags")
            filled.append("evaluate_red_flags")

        if executor.scenario_key and "get_first_aid_steps" not in executor.results:
            executor("get_first_aid_steps", {"scenario_key": executor.scenario_key})
            filled.append("get_first_aid_steps")

        urgency, call_emergency_now = self._urgency_of(executor)
        needs_contacts = call_emergency_now or urgency in URGENT_LEVELS
        if needs_contacts and "lookup_emergency_contacts" not in executor.results:
            executor("lookup_emergency_contacts")
            filled.append("lookup_emergency_contacts")

        return filled

    @staticmethod
    def _urgency_of(executor: GuardedToolExecutor) -> tuple[Urgency_level, bool]:
        triage_result = executor.results.get("evaluate_red_flags")
        if not isinstance(triage_result, dict):
            triage_result = {}
        urgency = _normalize_urgency(
            triage_result.get("triage_level"),
            has_symptoms=bool(executor.symptoms),
        )
        call_emergency_now = bool(triage_result.get("call_emergency_now", urgency == "RED EMERGENCY"))
        return urgency, call_emergency_now

    def _build_response(
        self,
        executor: GuardedToolExecutor,
        llm_explanation: str | None,
    ) -> TriageResponse:
        triage_result = executor.results.get("evaluate_red_flags")
        if not isinstance(triage_result, dict):
            triage_result = {}
        urgency, call_emergency_now = self._urgency_of(executor)
        red_flags = list(triage_result.get("red_flags_detected") or [])
        urgent_flags = list(triage_result.get("urgent_flags_detected") or [])

        scenario_key = executor.scenario_key
        protocol_title: str | None = None
        immediate_actions: list[str] = []
        seek_care_if: str | None = None
        protocol_data = executor.results.get("get_first_aid_steps")
        if isinstance(protocol_data, dict) and not protocol_data.get("error"):
            scenario_key = scenario_key or protocol_data.get("scenario_key")
            protocol_title = protocol_data.get("title") or protocol_data.get("protocol_title")
            immediate_actions = list(
                protocol_data.get("steps")
                or protocol_data.get("immediate_actions")
                or []
            )
            seek_care_if = protocol_data.get("seek_care_if")

        emergency_numbers: list[str] = []
        emergency_guidance: str | None = None
        contacts_data = executor.results.get("lookup_emergency_contacts")
        if (call_emergency_now or urgency in URGENT_LEVELS) and isinstance(contacts_data, dict):
            emergency_numbers = list(
                contacts_data.get("emergency_numbers")
                or contacts_data.get("numbers")
                or []
            )
            emergency_guidance = (
                contacts_data.get("guidance")
                or contacts_data.get("emergency_guidance")
            )

        explanation = llm_explanation or self._build_fallback_explanation(
            urgency=urgency,
            red_flags=red_flags,
            call_emergency_now=call_emergency_now,
            urgent_flags=urgent_flags,
        )

        return TriageResponse(
            urgency=urgency,
            call_emergency_now=call_emergency_now,
            scenario_key=scenario_key,
            protocol_title=protocol_title,
            red_flags_detected=red_flags,
            urgent_flags_detected=urgent_flags,
            immediate_actions=immediate_actions,
            seek_care_if=seek_care_if,
            country_code=executor.country_code,
            emergency_numbers=emergency_numbers,
            emergency_guidance=emergency_guidance,
            explanation=explanation,
            disclaimer=DEFAULT_DISCLAIMER,
        )

    def _build_fallback_explanation(
        self,
        urgency: Urgency_level,
        red_flags: list[str],
        call_emergency_now: bool,
        urgent_flags: list[str] | None = None,
    ) -> str:
        if urgency == "RED EMERGENCY" or call_emergency_now:
            flags_text = ", ".join(red_flags) if red_flags else "critical vitals or symptoms"
            return (
                f"Classified as RED EMERGENCY due to {flags_text}. "
                "Seek immediate emergency care."
            )

        if urgency == "YELLOW URGENT":
            if urgent_flags:
                return (
                    f"Classified as YELLOW URGENT due to {', '.join(urgent_flags)}. "
                    "Arrange prompt medical evaluation."
                )
            return "Classified as YELLOW URGENT. Arrange prompt medical evaluation."

        if urgency == "UNDETERMINED":
            return (
                "Classified as UNDETERMINED because no clear symptoms were provided "
                "with normal vitals."
            )

        return "Classified as GREEN FIRST AID with no immediate red-flag indicators."
