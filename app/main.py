"""First Aid Agent entry points.

API:  uvicorn app.main:app --reload          (from the project root)
CLI:  python -m app.main [--no-llm] [--json]  (from the project root)
"""

from dotenv import load_dotenv

# Must run before the imports below: the provider reads OLLAMA_* env vars when it is imported.
load_dotenv()

import argparse  
import logging  
import os  
import sys  
import time  
from typing import Callable  

from fastapi import FastAPI  

from app.agent.orchestrator import TriageOrchestrator  
from app.schemas.requests import TriageRequest  
from app.schemas.responses import TriageResponse  
from app.tools.first_aid import FIRST_AID_PROTOCOLS  

# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

app = FastAPI(title="First Aid Agent")
orchestrator = TriageOrchestrator()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Plain def (not async): the Ollama call blocks, so FastAPI runs this in its thread pool.
@app.post("/triage", response_model=TriageResponse)
def triage(request: TriageRequest) -> TriageResponse:
    return orchestrator.run(request)


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

QUIT_WORDS = {"q", "quit", "exit"}
SCENARIOS = list(FIRST_AID_PROTOCOLS)


class QuitCLI(Exception):
    """Raised when the user asks to leave the CLI."""


def _ask(prompt: str, input_fn: Callable[[str], str]) -> str:
    answer = input_fn(prompt).strip()
    if answer.lower() in QUIT_WORDS:
        raise QuitCLI
    return answer


def _ask_yes_no(prompt: str, default: bool, input_fn: Callable[[str], str]) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        answer = _ask(f"{prompt} [{hint}]: ", input_fn).lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  Please answer y or n.")


def _ask_scenario(input_fn: Callable[[str], str]) -> str | None:
    options = ", ".join(f"{i}={name}" for i, name in enumerate(SCENARIOS, start=1))
    while True:
        answer = _ask(f"Scenario ({options}, Enter to skip): ", input_fn)
        if not answer:
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(SCENARIOS):
            return SCENARIOS[int(answer) - 1]
        if answer.lower() in SCENARIOS:
            return answer.lower()
        print("  Unknown scenario, pick a number from the list.")


def prompt_for_request(input_fn: Callable[[str], str] = input) -> TriageRequest:
    """Ask the user about the incident and build a TriageRequest from the answers."""
    default_country = (os.getenv("DEFAULT_COUNTRY_CODE") or "KE").strip().upper()

    symptoms_text = _ask("Symptoms (comma-separated, Enter for none): ", input_fn)
    symptoms = [s.strip() for s in symptoms_text.split(",") if s.strip()]
    responsive = _ask_yes_no("Is the person responsive?", True, input_fn)
    breathing_normal = _ask_yes_no("Are they breathing normally?", True, input_fn)
    heavy_bleeding = _ask_yes_no("Is there heavy bleeding?", False, input_fn)
    scenario_key = _ask_scenario(input_fn)
    country_code = _ask(f"Country code [{default_country}]: ", input_fn) or default_country

    return TriageRequest(
        symptoms=symptoms,
        responsive=responsive,
        breathing_normal=breathing_normal,
        heavy_bleeding=heavy_bleeding,
        scenario_key=scenario_key,
        country_code=country_code,
    )


def format_response(response: TriageResponse, elapsed_seconds: float) -> str:
    """Render a TriageResponse as readable terminal text."""
    lines = [
        "",
        "=" * 60,
        f"URGENCY: {response.urgency}",
    ]
    if response.call_emergency_now:
        lines.append(">>> CALL EMERGENCY SERVICES NOW <<<")
    if response.red_flags_detected:
        lines.append(f"Red flags:    {', '.join(response.red_flags_detected)}")
    if response.urgent_flags_detected:
        lines.append(f"Urgent flags: {', '.join(response.urgent_flags_detected)}")
    if response.emergency_numbers:
        lines.append(
            f"Emergency numbers ({response.country_code}): {', '.join(response.emergency_numbers)}"
        )
    if response.emergency_guidance:
        lines.append(f"Guidance: {response.emergency_guidance}")
    if response.protocol_title:
        lines.append("")
        lines.append(f"First aid: {response.protocol_title}")
        lines.extend(f"  {i}. {step}" for i, step in enumerate(response.immediate_actions, start=1))
    if response.seek_care_if:
        lines.append(f"Seek care if: {response.seek_care_if}")
    lines += [
        "",
        f"Explanation: {response.explanation}",
        "",
        response.disclaimer,
        f"({elapsed_seconds:.1f}s)",
        "=" * 60,
        "",
    ]
    return "\n".join(lines)


def run_cli(argv: list[str] | None = None, input_fn: Callable[[str], str] = input) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.main",
        description="Interactive terminal client for the First Aid Agent.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="skip Ollama and use the rule-based explanation only (fast)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the raw TriageResponse JSON instead of formatted text",
    )
    args = parser.parse_args(argv)

    # Show provider warnings (e.g. Ollama timeouts) in the terminal.
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(name)s: %(message)s")

    cli_orchestrator = TriageOrchestrator(use_llm=not args.no_llm)
    if args.no_llm:
        mode = "rules only (no LLM)"
    else:
        config = cli_orchestrator.provider.config
        mode = f"LLM {config.model} at {config.base_url}, timeout {config.timeout_seconds:.0f}s"

    print("First Aid Agent CLI")
    print(f"Mode: {mode}")
    print("Type 'q' at any prompt to quit.\n")

    while True:
        try:
            request = prompt_for_request(input_fn)
        except (QuitCLI, EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0

        if not args.no_llm:
            print("Thinking... (the local model can take a while)")
        started = time.perf_counter()
        try:
            response = cli_orchestrator.run(request)
        except KeyboardInterrupt:
            print("\nCancelled.\n")
            continue
        except Exception as exc:  # Keep the CLI alive so the next case can be tried
            print(f"\nError: {type(exc).__name__}: {exc}\n", file=sys.stderr)
            continue
        elapsed = time.perf_counter() - started

        if args.json:
            print(response.model_dump_json(indent=2))
        else:
            print(format_response(response, elapsed))


if __name__ == "__main__":
    sys.exit(run_cli())
