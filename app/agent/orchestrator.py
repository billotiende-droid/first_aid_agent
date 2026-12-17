from __future__ import annotations

import logging
import os

from providers.ollama_provider import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_TEMPERATURE,
    OllamaConfig,
    OllamaProvider,
    OllamaProviderError,
)
from app.agent.prompts import DEFAULT_DISCLAIMER, SYSTEM_PROMPT, build_triage_user_prompt
from app.agent.tool_registry import execute_tool
from app.schemas.requests import TriageRequest
from app.schemas.responses import TriageResponse, Urgency_level
from app.schemas.tool_schemas import TOOLS

logger = logging.getLogger(__name__)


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


class TriageOrchestrator:
    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        use_llm: bool = True,
        max_tool_rounds: int = 3,
        temperature: float = DEFAULT_OLLAMA_TEMPERATURE,
        provider: OllamaProvider | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.use_llm = use_llm
        self.max_tool_rounds = max_tool_rounds
        self.temperature = temperature
        self.provider = provider or OllamaProvider(
            OllamaConfig(
                model=self.model,
                base_url=self.base_url,
                temperature=self.temperature,
                max_tool_rounds=self.max_tool_rounds,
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

        # Step 1: Deterministic red-flag evaluation
        triage_result = execute_tool(
            "evaluate_red_flags",
            {
                "symptoms": normalized_symptoms,
                "responsive": triage_request.responsive,
                "breathing_normal": triage_request.breathing_normal,
                "heavy_bleeding": triage_request.heavy_bleeding,
            },
        )
        if not isinstance(triage_result, dict):
            triage_result = {}

        urgency = _normalize_urgency(
            triage_result.get("triage_level"),
            has_symptoms=bool(normalized_symptoms),
        )
        call_emergency_now = bool(
            triage_result.get("call_emergency_now", urgency == "RED EMERGENCY")
        )
        red_flags = list(triage_result.get("red_flags_detected") or [])
        urgent_flags = list(triage_result.get("urgent_flags_detected") or [])

        # Step 2: Optional first-aid protocol lookup
        protocol_title: str | None = None
        immediate_actions: list[str] = []
        seek_care_if: str | None = None
        scenario_key = (
            triage_request.scenario_key.strip().lower()
            if isinstance(triage_request.scenario_key, str) and triage_request.scenario_key.strip()
            else None
        )
        if scenario_key:
            protocol_data = execute_tool(
                "get_first_aid_steps",
                {"scenario_key": scenario_key},
            )
            if isinstance(protocol_data, dict):
                protocol_title = protocol_data.get("title") or protocol_data.get("protocol_title")
                immediate_actions = list(
                    protocol_data.get("steps")
                    or protocol_data.get("immediate_actions")
                    or []
                )
                seek_care_if = protocol_data.get("seek_care_if")

        # Step 3: Emergency contact lookup for high/urgent cases
        emergency_numbers: list[str] = []
        emergency_guidance: str | None = None
        if call_emergency_now or urgency in ("RED EMERGENCY", "YELLOW URGENT"):
            contacts_data = execute_tool(
                "lookup_emergency_contacts",
                {"country_code": country_code},
            )
            if isinstance(contacts_data, dict):
                emergency_numbers = list(
                    contacts_data.get("emergency_numbers")
                    or contacts_data.get("numbers")
                    or []
                )
                emergency_guidance = (
                    contacts_data.get("guidance")
                    or contacts_data.get("emergency_guidance")
                )

        # Always compute deterministic fallback explanation at top level of run()
        explanation = self._build_fallback_explanation(
            urgency=urgency,
            red_flags=red_flags,
            call_emergency_now=call_emergency_now,
            urgent_flags=urgent_flags,
        )

        # Step 4: Optional Ollama tool-calling and narrative refinement
        if self.use_llm:
            llm_explanation = self._run_ollama_loop(
                triage_request=triage_request,
                fallback_explanation=explanation,
            )
            if llm_explanation:
                explanation = llm_explanation

        return TriageResponse(
            urgency=urgency,
            call_emergency_now=call_emergency_now,
            scenario_key=scenario_key,
            protocol_title=protocol_title,
            red_flags_detected=red_flags,
            urgent_flags_detected=urgent_flags,
            immediate_actions=immediate_actions,
            seek_care_if=seek_care_if,
            country_code=country_code,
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

    def _run_ollama_loop(
        self,
        triage_request: TriageRequest,
        fallback_explanation: str,
    ) -> str | None:
        try:
            refined = self.provider.run_tool_loop(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=build_triage_user_prompt(triage_request),
                tools=TOOLS,
                tool_executor=execute_tool,
            )
        except OllamaProviderError as exc:
            logger.warning("LLM explanation failed, using template explanation: %s", exc)
            return fallback_explanation

        if not refined:
            logger.warning("LLM returned no explanation, using template explanation.")
            return fallback_explanation
        return refined