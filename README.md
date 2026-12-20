# First Aid Triage Agent

A safety-first first-aid triage agent: deterministic Python rules decide how urgent a case is, and an LLM calls the triage tools and explains the result in plain language. The model can make a case more serious when the free text shows a red flag, but it can never make one less serious.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API%20%2B%20CLI-009688?logo=fastapi&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-ASGI%20server-499848)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![Amazon Bedrock](https://img.shields.io/badge/Amazon%20Bedrock-Converse%20API-FF9900?logo=amazonwebservices&logoColor=white)
![boto3](https://img.shields.io/badge/boto3-AWS%20SDK-232F3E?logo=amazonwebservices&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-000000?logo=ollama&logoColor=white)
![HTTPX](https://img.shields.io/badge/HTTPX-HTTP%20client-1F6FEB)
![python-dotenv](https://img.shields.io/badge/python--dotenv-.env%20config-ECD53F?logo=dotenv&logoColor=black)
![pytest](https://img.shields.io/badge/pytest-158%20tests-0A9EDC?logo=pytest&logoColor=white)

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

## Why Amazon Bedrock: a hybrid architecture

I started on a local Ollama model and switched the LLM to Amazon Bedrock, because local inference was too slow on an 8-core CPU. Measured with `app/scripts/measure_prompt.py` (qwen3:4b, 7.5 GB RAM):

- Reading the 543-token triage prompt took 19.1 s (about 28 tokens/s).
- Generation ran at about 8 tokens/s.
- A request can make up to 4 model calls, so it often hit the 60 s timeout. Each timeout fell back to rules, which lost the model's explanation and any red-flag escalation from the free text.

The result is a hybrid design: the safety-critical work stays local and deterministic, and only the language work goes to a managed cloud model.

| Layer | Runs | Does |
|---|---|---|
| Deterministic core | In-process Python, always | Red-flag rules and urgency, first-aid protocols, emergency numbers, the escalate-only guard, and every response field |
| LLM layer | Amazon Bedrock (Converse API); Ollama kept as a local, offline option | Reads the free text, chooses tool calls and arguments, writes the plain-language `explanation` |
| Fallback | In-process Python | If the LLM is off, slow or failing, the deterministic result and a template explanation are returned |

Both LLM backends implement the same `LLMProvider` contract, so switching is one setting, `LLM_PROVIDER=bedrock`, with no change to the orchestrator. The code default is still `ollama`, so the tests and a fresh clone run without an AWS account. With Bedrock, the request text (symptoms and notes) is sent to AWS in your chosen region.

## Key engineering decisions

| Decision | Why | Cost |
|---|---|---|
| Rules decide urgency; the LLM never sets a response field | Escalation is deterministic, testable, and can't be argued away | Keyword rules miss paraphrases |
| Escalate-only guard on model tool calls | The model can catch red flags in free text (e.g. "won't wake up" → unconscious) without being able to downgrade a case | Free-text escalation still depends on the model following the prompt |
| Guarded tool-calling loop instead of one explanation-only call | The model reads the notes and chooses tools and arguments, which a single call cannot do | Up to 4 model calls per request, each resending the tool definitions |
| Template fallback on any LLM failure | Every request gets a correct answer, even with the model down or slow | The fallback text is generic |
| Bedrock for the LLM, behind a provider contract (`LLMProvider`) and an `LLM_PROVIDER` factory | Local CPU inference was too slow for a multi-call tool loop; the contract lets Bedrock replace Ollama without touching the orchestrator | Request text leaves the machine; AWS setup and per-token cost; two providers to maintain |

## Quickstart

Runs fully offline: the tests and `--no-llm` mode need no Ollama server, no AWS account and no API key.

```bash
git clone https://github.com/billotiende-droid/first_aid_agent.git && cd first_aid_agent
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then edit; .env is gitignored
python -m pytest -q              # 158 tests; LLMs and AWS are replaced by fakes and stubs
python -m app.main --no-llm      # smoke test: interactive CLI, rules only
```

With a local model ([Ollama](https://ollama.com) running), the default provider:

```bash
ollama pull qwen3:4b              # then set OLLAMA_MODEL=qwen3:4b in .env
python -m app.main                # CLI with LLM tool calling
uvicorn app.main:app --reload     # API: POST /triage, GET /health, docs at /docs
```

With Amazon Bedrock instead:

1. Sign in with the AWS CLI (`aws configure`, `aws configure sso` or `aws login`). Credentials stay in `~/.aws/`; never put keys in `.env`. `aws login` credentials need the CRT extra, which `boto3[crt]` in `requirements.txt` installs.
2. Give your IAM user or role `bedrock:InvokeModel`, and check model access in the Bedrock console for your region.
3. In `.env`, set `LLM_PROVIDER=bedrock`, `AWS_REGION` and `BEDROCK_MODEL_ID` (no default; some models need a cross-region inference-profile ID such as `us.` or `eu.` prefixed).
4. Run `python -m app.main`. The `Mode:` line should name `Amazon Bedrock <model> in <region>`; if a call fails, the warning log names the AWS error code and the response falls back to rules.

```bash
curl -s -X POST localhost:8000/triage -H 'Content-Type: application/json' \
  -d '{"symptoms": ["chest pain"], "country_code": "KE"}'
```

Run every command from the project root (`python -m app.main`, not `python app/main.py`).

## Configuration

Settings come from environment variables, loaded from `.env` at startup. `.env.example` lists them with their defaults.

| Variable | Default | Used by |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Factory: `ollama` or `bedrock`; anything else stops startup with `ProviderConfigError` |
| `DEFAULT_COUNTRY_CODE` | `KE` | Emergency numbers when a request gives no country |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.1:8b` | Ollama provider |
| `OLLAMA_TEMPERATURE` / `OLLAMA_TIMEOUT_SECONDS` / `OLLAMA_THINK` | `0.3` / `60` / `false` | Ollama provider |
| `AWS_REGION` (or `AWS_DEFAULT_REGION`) | none, required | Bedrock provider; `AWS_REGION` wins |
| `BEDROCK_MODEL_ID` | none, required | Bedrock model or inference-profile ID |
| `BEDROCK_MAX_TOKENS` / `BEDROCK_TEMPERATURE` | `512` / `0.3` | Bedrock `inferenceConfig` |
| `BEDROCK_TIMEOUT_SECONDS` | `120` | Connect and read timeout per Converse call |
| `BEDROCK_MAX_TOOL_ROUNDS` / `BEDROCK_MAX_RETRIES` | `3` / `2` | Tool-round cap; botocore `standard` retries |

With `LLM_PROVIDER=bedrock`, a missing model ID or region stops startup with `BedrockProviderError` rather than silently running without the LLM. `--no-llm` builds no provider, so it needs none of these.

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
| `tool_schemas.py` | Argument models pl  us the `TOOLS` definitions sent to the model | The scenario `enum` is hardcoded, so it can drift from the data |

### `app/data/`: static content

- `protocols.py`: 3 protocols (`minor_burn`, `minor_cut_bleeding`, `general_assessment`).
- `emergency_contacts.py`: KE and US only.
- Plain Python dicts: easy to review, but there are no cited sources yet.

### `app/agent/`: orchestration and guardrails

| File | What it does | Decision / tradeoff |
|---|---|---|
| `orchestrator.py` | `TriageOrchestrator(use_llm, provider)` and `GuardedToolExecutor`: keeps the reported symptoms and vitals, accepts only red-flag escalations (which stick), locks the country and any requested scenario, records results, then runs skipped tools. Gets its provider from the factory and catches only `LLMProviderError` | Safety lives in code, not in the prompt; escalations are logged; imports no concrete provider |
| `prompts.py` | The system prompt: call `evaluate_red_flags` first, never re-classify, no diagnoses or doses, quote only numbers the tools returned | These rules are prompt-only; the explanation text is not checked against them |
| `tool_registry.py` | `execute_tool()` validates arguments with Pydantic before running a tool | Bad model arguments become an error result instead of a crash |

`app/main.py` holds the FastAPI app and the CLI (`--no-llm`, `--json`).

### `providers/`: swappable LLM backends

| File | What it does | Decision / tradeoff |
|---|---|---|
| `base.py` | The `LLMProvider` Protocol (`run_tool_loop`, `describe`), `LLMProviderError`, `ToolExecutor` | The orchestrator catches one error type for any backend |
| `factory.py` | `build_provider()` reads `LLM_PROVIDER` and imports only the chosen provider module | Unknown values fail at startup instead of quietly falling back |
| `ollama_provider.py` | Ollama SDK tool loop (3 rounds plus a final call); thinking off; 60 s timeout; every SDK and network error wrapped | Local and private, but slow on CPU |
| `bedrock_provider.py` | boto3 Converse tool loop: `toolUse` → guarded executor → `toolResult` with the matching `toolUseId`, 3 rounds plus a final call; failure stop reasons, malformed replies and AWS/botocore errors raise `BedrockProviderError` with the AWS error code | Credentials come from the AWS chain and are never logged; boto3 is imported only when a real client is built |

### `app/scripts/`

- `measure_prompt.py`: measures how long the local Ollama model takes to read the real prompt (Ollama only). On an 8-core CPU it took 19.1 s for 543 tokens, which is why requests often fall back on modest hardware.

### `tests/`: offline, behaviour-focused

| File | Tests | Covers |
|---|---:|---|
| `test_orchestrator.py` | 33 | Each urgency level, input edge cases, the guard (no downgrade, red-flag-only, sticky, locked country and scenario), gap-filling, fallback, provider wiring |
| `test_bedrock_provider.py` | 28 | botocore `Stubber` on a real client with fake credentials: request shape, `toolUseId` round trip, round cap, failure stop reasons, AWS errors, no credential leaks, client timeouts, an end-to-end orchestrator run |
| `test_ollama_provider.py` | 26 | Real SDK against a fake HTTP server: request shape, error mapping, tool loop |
| `test_provider_factory.py` | 14 | Default and named selection, unsupported values, no AWS client for Ollama, no AWS SDK loaded at import |
| `test_provider_contract.py` | 7 | Both providers match the `LLMProvider` method signatures exactly |
| `test_triage.py` | 14 | Rule levels, keyword normalization and ordering |
| `test_first_aid.py` / `test_contacts.py` | 12 / 11 | Lookups, normalization, no mutation of data |
| `test_tool_registry.py` / `test_prompts.py` | 8 / 5 | Argument validation; prompt content |

`test_agent.py` and `test_safety.py` are empty placeholders.

Disabling the guard makes 10 orchestrator tests fail, and sending back a wrong `toolUseId` makes 4 Bedrock tests fail, which confirms the tests check real behaviour.

## Current status & next steps

**Implemented and active by default:**
- API and CLI.
- Deterministic triage.
- Guarded LLM tool calling on Ollama (`LLM_PROVIDER` unset or `ollama`).
- Template fallback.
- 158 offline tests.

**Implemented, opt-in, verified live by hand:**
- Amazon Bedrock provider (`LLM_PROVIDER=bedrock`). A manual live call has succeeded, and offline Stubber tests cover it. No automated test calls real AWS, and no live latency or cost figures are recorded yet.

**Known gaps:**
- No labelled evaluation set, so there's no red-flag recall figure.
- No cited sources for protocols or numbers.
- Only two countries have verified numbers.
- With the local Ollama provider on CPU-only machines, the model often times out, which loses the model's text and any free-text escalation. This is why Bedrock is used.

**Next:**
1. An automated (opt-in) live Bedrock smoke test, and recorded latency and token use per request.
2. A labelled evaluation set measuring red-flag recall, with a minimum threshold that fails CI.
3. Cited, verified protocols and emergency numbers.
4. A deterministic free-text red-flag check, so escalation doesn't depend on the model.
