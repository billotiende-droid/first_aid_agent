from app.schemas.requests import TriageRequest
from app.schemas.tool_schemas import AVAILABLE_SCENARIOS


DEFAULT_DISCLAIMER = (
    "This guidance is for informational first-aid support only and does not replace "
    "professional medical evaluation or emergency dispatch."
)


SYSTEM_PROMPT = """
You are a clinical triage and first-aid coordination assistant.

Follow these rules strictly.
1. Always evaluate urgency using `evaluate_red_flags` when symptoms or vitals are provided.
2. Use `get_first_aid_steps` when a scenario protocol applies (`minor_burn`, `minor_cut_bleeding`, or `general_assessment`).
3. Use `lookup_emergency_contacts` whenever `call_emergency_now` is true or urgency is `RED_EMERGENCY` or `YELLOW_URGENT`.
4. Never invent emergency phone numbers or override red-flag safety escalations.
5. Classify urgency strictly using one of these exact strings:
   - "RED EMERGENCY"
   - "YELLOW URGENT"
   - "GREEN FIRST AID"
   - "UNDETERMINED"
6. Keep `explanation` clear, concise, and grounded in tool results. Always include a clear safety disclaimer.
""".strip()

def build_triage_user_prompt(request: TriageRequest) -> str:
    normalized_symptoms= [
        s.strip().lower() for s in request.symptoms if isinstance(s, str) and s.strip()
    ]
    scenario_text = ", ".join(AVAILABLE_SCENARIOS) if AVAILABLE_SCENARIOS else (
        "minor_burn, minor_cut_bleeding, general_assessment"
    )

    lines = [
        f"Symptoms: {normalized_symptoms if normalized_symptoms else 'none provided'}",
        f"Responsive: {request.responsive}",
        f"Breathing normal: {request.breathing_normal}",
        f"Heavy bleeding: {request.heavy_bleeding}",
        f"Requested scenario_key: {request.scenario_key.strip().lower() if request.scenario_key else 'none'}",
        f"Country code: {request.country_code.strip().upper()}",
        f"Available protocol scenarios: {scenario_text}"
    ]

    if request.context_notes and request.context_notes.strip():
        lines.append(f"Context notes: {request.context_notes.strip()}")


    return "\n".join(lines)