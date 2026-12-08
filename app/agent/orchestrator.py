import json
import os
from typing import Any
from urllib import error, request

from app.agent.prompts import DEFAULT_DISCLAIMER, SYSTEM_PROMPT, build_triage_user_prompt
from app.schemas.requests import TriageRequest
from app.schemas.responses import TriageResponse, Urgency_level
from app.schemas.tool_schemas import TOOLS
from app.agent.tool_registry import execute_tool

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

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


def call_ollama_chat(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        timeout_seconds: float = 30.0,
        model: str = OLLAMA_MODEL,
        base_url: str = OLLAMA_BASE_URL,
) -> dict[str, Any]:
    resolved_base_url = base_url.rstrip("/")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
        },
    }
    if tools:
        payload["tools"] = tools


    req = request.Request(
        url=f"{resolved_base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )  
    with request.urlopen(req, timeout=timeout_seconds) as resp:
        return json.loads(resp.read().decode("utf-8"))


OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.3"))   

class TriageOrchestrator:
    def __init__(
            self,
            model: str = OLLAMA_MODEL,
            base_url: str = OLLAMA_BASE_URL,
            use_llm: bool = True,
            max_tool_rounds: int = 3,
            temperature: float = OLLAMA_TEMPERATURE,
    ) -> None:
        self.model = model
        self.base_url=base_url.rstrip("/")
        self.use_llm = use_llm
        self.max_tool_rounds = max_tool_rounds
        self.temperature = temperature

    def run(self, triage_request: TriageRequest) -> TriageResponse:
        normalized_symptoms = [
            s.strip().lower()
            for s in triage_request.symptoms
            if isinstance (s, str) and s.strip()
        ] 
        country_code = triage_request.country_code.strip().upper() or "KE"


        triage_result = execute_tool(
            "evaluate_red_flags",
            {
                "symptoms": normalized_symptoms,
                "responsive": triage_request.responsive,
                "breathing_normal": triage_request.breathing_normal,
                "heavy_bleeding": triage_request.heavy_bleeding,
            },
        )

        urgency = _normalize_urgency(
            triage_result.get("triage_level"),
            has_symptoms=bool(normalized_symptoms),
        )
        call_emergency_now = bool(
            triage_result.get("call_emergency_now", urgency == "RED EMERGENCY")
        )
        red_flags = list(triage_result.get("red_flags_detected") or [])

        # step 2: Optional First Aid lookup
        protocol_title: str | None = None
        immediate_actions : list[str] = []
        seek_care_if: str | None = None
        scenario_key = (
            triage_request.scenario_key.strip().lower()
            if triage_request.scenario_key and triage_request.scenario_key.strip()
            else None
        )
        if scenario_key:
            protocol_data = execute_tool(
                "get_first_aid_steps",
                {"scenario_key": scenario_key}
            )
            if isinstance(protocol_data, dict):
                protocol_title = protocol_data.get("title") or protocol_data.get("protocol_title")
                immediate_actions = list(
                    protocol_data.get("steps")
                    or protocol_data.get("immediate_actions")
                    or []
                )
                seek_care_if = protocol_data.get("seek_care_if")


        # Step 3: Emergency contact looku[ for high/urgent cases
        emergency_numbers: list[str] = []
        emergency_guidance: str | None = None
        if call_emergency_now or urgency in ("RED EMERGENCY", "YELLOW URGENT"):
            contacts_data = execute_tool(
                "lookup_emergency_contacts",
                {"country_code": country_code}
            )
            if isinstance(contacts_data, dict):
                emergency_numbers = list(
                    contacts_data.get("emergency_numbers")
                    or contacts_data.get("numbers")
                    or []
                )
                emergency_guidance = contacts_data.get("guidance") or contacts_data.get("emergency_guidance")

            explanation = self._build_fallback_explanation(
                    urgency=urgency,
                    red_flags=red_flags,
                    call_emergency_now=call_emergency_now,
                )

        # Step 4 Optional Ollama tool-calling and narrative refinement
        if self.use_llm:
            llm_explanation = self._run_ollama_loop(
                triage_request=triage_request,
                fallback_explanation=explanation
            )
            if llm_explanation:
                explanation = llm_explanation

        return TriageResponse (
            urgency=urgency,
            call_emergency_now=call_emergency_now,
            scenario_key=scenario_key,
            protocol_title=protocol_title,
            red_flags_detected=red_flags,
            immediate_actions=immediate_actions,
            seek_care_if=seek_care_if,
            country_code=country_code,
            emergency_numbers=emergency_numbers,
            emergency_guidance=emergency_guidance,
            explanation=explanation,
            disclaimer=DEFAULT_DISCLAIMER

        )   

    def _build_fallback_explanation(
            self,
            urgency: Urgency_level,
            red_flags: list[str],
            call_emergency_now: bool,
    )  -> str:
        if urgency == "RED EMERGENCY" or call_emergency_now:
            flags_text = ", ".join(red_flags) if red_flags else "critical vitals or symptoms"
            return f"Classified as RED EMERGENCY due to {flags_text}. Seek immediate emergency care."

        if urgency == "YELLOW URGENT":
            return "Classified as YELLOW URGENT. Arrange prompt medical evaluation."

        if urgency == "UNDETERMINED":
            return "Classified as UNDETERMINED because no clear symptoms were provided with normal vitals."
        return "Classified as GREEN FIRST AID with no immediate red-flag indicators."

    def _run_ollama_loop(
            self,
            triage_request: TriageRequest,
            fallback_explanation: str,
    ) -> str | None:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_triage_user_prompt(triage_request)}
        ]

        try:
            for _ in range(self.max_tool_rounds, ):
                response_data = call_ollama_chat(
                    messages=messages,
                    tools=TOOLS,
                    temperature=self.temperature,
                    model=self.model,
                    base_url=self.base_url,
                )
                assistant_msg = response_data.get("message") or {}
                messages.append(assistant_msg)

                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls:
                    content = (assistant_msg.get("content") or "").strip()
                    return content or fallback_explanation

                for call in tool_calls:
                    fn = call.get("function") or {}
                    tool_name = fn.get("name")
                    raw_args = fn.get("arguments") or {}
                    if isinstance(raw_args, str):
                        raw_args = json.loads(raw_args)
                    if not tool_name:
                        continue   
                    tool_output = execute_tool(tool_name, raw_args)
                    messages.append(
                        {
                            "role": "tool",
                            "name": tool_name,
                            "content": json.dumps(tool_output),
                        }
                    )
        except (error.URLError, TimeoutError, json.JSONDecodeError, KeyError, ValueError):
            return fallback_explanation

        return fallback_explanation   




