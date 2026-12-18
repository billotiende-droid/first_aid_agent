# First Aid Triage Agent

A safety-first first-aid triage agent: deterministic Python rules decide how urgent a case is, and an LLM calls the triage tools and explains the result in plain language. The model can make a case more serious when the free text shows a red flag, but it can never make one less serious.

![Python](https://img.shields.io/badge/python-3.11-blue)
![Pydantic](https://img.shields.io/badge/pydantic-v2-e92063)
![FastAPI](https://img.shields.io/badge/FastAPI-API%20%2B%20CLI-009688)
![pytest](https://img.shields.io/badge/pytest-105%20tests-0a9edc)
![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Bedrock%20(planned)-ff9900)

> **Not medical advice.** A prototype for informational first-aid support. In an emergency, call your local emergency number first.

## Request flow

```mermaid
flowchart LR
    A["TriageRequest<br/>API or CLI"] --> B["Orchestrator"]
    B -->|"LLM on"| C["LLM tool loop<br/>max 3 rounds"]
    C -->|"tool call"| D["Guarded executor<br/>escalate-only"]
    D --> E["Python tools<br/>Pydantic-validated"]
    E -->|"result"| C
    C -->|"final text"| F["Run any skipped tools"]
    B -->|"LLM off or error"| F
    F --> G["TriageResponse<br/>fields from tool results"]
```

Every response field comes from a tool result. The model's text is used only as `explanation`, and only when the model saw every result; otherwise a template explanation is used.

## Key engineering decisions

| Decision | Why | Cost |
|---|---|---|
| Rules decide urgency; the LLM never sets a response field | Escalation is deterministic, testable, and can't be argued away | Keyword rules miss paraphrases |
| Escalate-only guard on model tool calls | The model can catch red flags in free text (e.g. "won't wake up" → unconscious) without being able to downgrade a case | Free-text escalation still depends on the model following the prompt |
| Guarded tool-calling loop instead of one explanation-only call | The model reads the notes and chooses tools and arguments, which a single call cannot do | Up to 4 model calls per request, each resending the tool definitions |
| Template fallback on any LLM failure | Every request gets a correct answer, even with the model down or slow | The fallback text is generic |
| Provider contract (`LLMProvider`), local Ollama first | Data stays local by default, and the backend can be swapped without touching the orchestrator | A small local model is slow on CPU |

## Quickstart

Runs fully offline: the tests and `--no-llm` mode need no Ollama server and no API key.

```bash
git clone https://github.com/billotiende-droid/first_aid_agent.git && cd first_aid_agent
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q              # 105 tests; the LLM is replaced by fakes
python -m app.main --no-llm      # smoke test: interactive CLI, rules only
```

With a local model ([Ollama](https://ollama.com) running):

```bash
ollama pull qwen3:4b && echo "OLLAMA_MODEL=qwen3:4b" > .env
python -m app.main                # CLI with LLM tool calling
uvicorn app.main:app --reload     # API: POST /triage, GET /health, docs at /docs
```

```bash
curl -s -X POST localhost:8000/triage -H 'Content-Type: application/json' \
  -d '{"symptoms": ["chest pain"], "country_code": "KE"}'
```

Run every command from the project root (`python -m app.main`, not `python app/main.py`).

## Architecture walkthrough

### `app/tools/`: the source of truth

| File | What it does | Decision / tradeoff |
|---|---|---|
| `triage.py` | `evaluate_red_flags`: vitals plus 13 red and 7 yellow keywords; the first matching level wins | Substring matching is predictable, but "chest hurts" is GREEN and "no chest pain" is RED |
| `first_aid.py` | `get_first_aid_steps`: fixed protocol by scenario key | Steps are never written by the model |
| `emergency_contacts.py` | `lookup_emergency_contacts`: numbers by country code | Unknown countries get generic `112, 999` |

### `app/schemas/`: typed contracts (Pydantic v2)

| File | What it does | Decision / tradeoff |
|---|---|---|
| `requests.py` | `TriageRequest`: symptoms, yes/no vitals, scenario, country, free-text `context_notes` | Critical signs are explicit fields, not inferred from prose |
| `responses.py` | `TriageResponse`: urgency (`Literal` of 4 levels), flags, steps, numbers, explanation, disclaimer | The disclaimer is attached by code, not by the model |
| `tool_schemas.py` | Argument models plus the `TOOLS` definitions sent to the model | The scenario `enum` is hardcoded, so it can drift from the data |

### `app/data/`: static content

- `protocols.py`: 3 protocols (`minor_burn`, `minor_cut_bleeding`, `general_assessment`).
- `emergency_contacts.py`: KE and US only.
- Plain Python dicts: easy to review, but there are no cited sources yet.

### `app/agent/`: orchestration and guardrails

| File | What it does | Decision / tradeoff |
|---|---|---|
| `orchestrator.py` | `TriageOrchestrator.run()` and `GuardedToolExecutor`: keeps the reported symptoms and vitals, accepts only red-flag escalations (which stick), locks the country and any requested scenario, records results, then runs skipped tools | Safety lives in code, not in the prompt; escalations are logged |
| `prompts.py` | The system prompt: call `evaluate_red_flags` first, never re-classify, no diagnoses or doses, quote only numbers the tools returned | These rules are prompt-only; the explanation text is not checked against them |
| `tool_registry.py` | `execute_tool()` validates arguments with Pydantic before running a tool | Bad model arguments become an error result instead of a crash |

`app/main.py` holds the FastAPI app and the CLI (`--no-llm`, `--json`).

### `providers/`: swappable LLM backends

| File | What it does | Decision / tradeoff |
|---|---|---|
| `base.py` | The `LLMProvider` Protocol (`run_tool_loop`, `describe`), `LLMProviderError`, `ToolExecutor` | The orchestrator catches one error type for any backend |
| `ollama_provider.py` | Ollama SDK tool loop (3 rounds plus a final call); thinking off; 60 s timeout; every SDK and network error wrapped | Local and private, but slow on CPU |

### `app/scripts/`

- `measure_prompt.py`: measures how long the local model takes to read the real prompt. On an 8-core CPU it took 19.1 s for 543 tokens, which is why requests often fall back on modest hardware.

### `tests/`: offline, behaviour-focused

| File | Tests | Covers |
|---|---:|---|
| `test_orchestrator.py` | 28 | Each urgency level, input edge cases, the guard (no downgrade, red-flag-only, sticky, locked country and scenario), gap-filling, fallback |
| `test_ollama_provider.py` | 27 | Real SDK against a fake HTTP server: request shape, error mapping, tool loop, contract |
| `test_triage.py` | 14 | Rule levels, keyword normalization and ordering |
| `test_first_aid.py` / `test_contacts.py` | 12 / 11 | Lookups, normalization, no mutation of data |
| `test_tool_registry.py` / `test_prompts.py` | 8 / 5 | Argument validation; prompt content |

Disabling the guard makes 10 orchestrator tests fail, which confirms the safety tests check real behaviour.

## Current status & next steps

**Works now:**
- API and CLI.
- Deterministic triage.
- Guarded LLM tool calling on Ollama.
- Template fallback.
- 105 offline tests.

**Known gaps:**
- No labelled evaluation set, so there's no red-flag recall figure.
- No cited sources for protocols or numbers.
- Only two countries have verified numbers.
- On CPU-only machines the model often times out, which loses the model's text and any free-text escalation.

**Next:**
1. Bedrock provider implementing `LLMProvider`, plus an `LLM_PROVIDER=ollama|bedrock` factory (`boto3` is already a dependency).
2. A labelled evaluation set measuring red-flag recall, with a minimum threshold that fails CI.
3. Cited, verified protocols and emergency numbers.
4. A deterministic free-text red-flag check, so escalation doesn't depend on the model.
