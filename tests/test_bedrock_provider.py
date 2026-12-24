import logging
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError, NoCredentialsError, ReadTimeoutError
from botocore.stub import Stubber

from app.agent.orchestrator import TriageOrchestrator
from app.schemas.requests import TriageRequest
from app.schemas.tool_schemas import TOOLS
from providers import bedrock_provider as bedrock_module
from providers.bedrock_provider import (
    BedrockConfig,
    BedrockProvider,
    BedrockProviderError,
    clean_reply,
    to_bedrock_tool_config,
)

FAKE_KEY_ID = "AKIAFAKEKEYID000TEST"
FAKE_SECRET = "fake-secret-access-key-do-not-log"
MODEL_ID = "test.model-v1"
USER_MSG = {"role": "user", "content": [{"text": "the request"}]}
TOOL = {"type": "function", "function": {
    "name": "lookup", "description": "Look something up.",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
}}


def make_config(**overrides):
    values = dict(model_id=MODEL_ID, region="us-east-1", temperature=0.2, max_tokens=256,
                  timeout_seconds=30, max_tool_rounds=3, max_retries=1)
    return BedrockConfig(**{**values, **overrides})


@pytest.fixture
def stubbed():
    """A real client with fake credentials; Stubber checks requests and responses against the API model."""
    client = boto3.client("bedrock-runtime", region_name="us-east-1",
                          aws_access_key_id=FAKE_KEY_ID, aws_secret_access_key=FAKE_SECRET)
    with Stubber(client) as stubber:
        yield (lambda **config: BedrockProvider(make_config(**config), client=client)), stubber
        stubber.assert_no_pending_responses()


class ScriptedClient:
    """Fake client for responses the API model would reject, and for raised errors."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)

    def converse(self, **request):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def reply(content, stop_reason="end_turn"):
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop_reason,
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}, "metrics": {"latencyMs": 42}}


def tool_use(tool_use_id, name, tool_input):
    return {"toolUse": {"toolUseId": tool_use_id, "name": name, "input": tool_input}}


def tool_result(tool_use_id, payload, status="success"):
    return {"toolResult": {"toolUseId": tool_use_id, "content": [{"json": payload}], "status": status}}


def expected_request(messages):
    return {
        "modelId": MODEL_ID,
        "messages": messages,
        "system": [{"text": "rules"}],
        "inferenceConfig": {"maxTokens": 256, "temperature": 0.2},
        "toolConfig": to_bedrock_tool_config([TOOL]),
    }


def run(provider, executor=lambda name, args: {}):
    return provider.run_tool_loop("rules", "the request", [TOOL], executor)


# Request and tool round trip

def test_triage_tools_convert_to_bedrock_tool_specs():
    specs = [tool["toolSpec"] for tool in to_bedrock_tool_config(TOOLS)["tools"]]

    assert [s["name"] for s in specs] == ["evaluate_red_flags", "get_first_aid_steps", "lookup_emergency_contacts"]
    assert all(s["inputSchema"] == {"json": t["function"]["parameters"]} for s, t in zip(specs, TOOLS))


def test_text_answer_is_returned_trimmed(stubbed):
    factory, stubber = stubbed
    stubber.add_response("converse", reply([{"text": "  Call 999 now.  "}]), expected_request([USER_MSG]))

    assert run(factory()) == "Call 999 now."


def test_tool_result_goes_back_with_the_matching_tool_use_id(stubbed):
    factory, stubber = stubbed
    assistant = {"role": "assistant", "content": [tool_use("t-1", "lookup", {"q": "burn"})]}
    stubber.add_response("converse", reply(assistant["content"], "tool_use"), expected_request([USER_MSG]))
    stubber.add_response("converse", reply([{"text": "Cool the burn."}]), expected_request([
        USER_MSG, assistant, {"role": "user", "content": [tool_result("t-1", {"advice": "cool water"})]},
    ]))
    calls = []

    result = run(factory(), lambda name, args: calls.append((name, args)) or {"advice": "cool water"})

    assert result == "Cool the burn."
    assert calls == [("lookup", {"q": "burn"})]


@pytest.mark.parametrize(
    "tool_input, executor, error",
    [
        ({"q": "x"}, lambda n, a: 1 / 0, "Tool 'lookup' execution failed: division by zero"),
        (["not", "an", "object"], lambda n, a: pytest.fail("tool must not run"),
         "Arguments for tool 'lookup' must be a JSON object."),
    ],
    ids=["tool-raises", "input-not-an-object"],
)
def test_bad_tool_calls_become_error_results_and_the_loop_continues(stubbed, tool_input, executor, error):
    factory, stubber = stubbed
    content = [tool_use("t-1", "lookup", tool_input)]
    stubber.add_response("converse", reply(content, "tool_use"), None)
    stubber.add_response("converse", reply([{"text": "recovered"}]), expected_request([
        USER_MSG, {"role": "assistant", "content": content},
        {"role": "user", "content": [tool_result("t-1", {"error": error}, status="error")]},
    ]))

    assert run(factory(), executor) == "recovered"


def test_round_cap_keeps_tool_config_and_asks_for_a_final_answer(stubbed):
    factory, stubber = stubbed
    content = [tool_use("t-1", "lookup", {"q": "x"})]
    stubber.add_response("converse", reply(content, "tool_use"), None)
    stubber.add_response("converse", reply([{"text": "final"}]), expected_request([
        USER_MSG, {"role": "assistant", "content": content},
        {"role": "user", "content": [
            tool_result("t-1", {}),
            {"text": "Tool limit reached. Answer now using the tool results above, without calling more tools."},
        ]},
    ]))

    assert run(factory(max_tool_rounds=1)) == "final"


# Inline reasoning (e.g. Amazon Nova's <thinking> tags) never reaches the user

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("<thinking>Chest pain, so call tools.</thinking>\n\nCall 112 now.", "Call 112 now."),
        ("<THINKING>caps</THINKING>Call 112 now.", "Call 112 now."),
        ("Checking urgency first.</thinking> Call 112 now.", "Call 112 now."),
        ("Call 112 now. <thinking>reasoning cut off", "Call 112 now."),
        ("<think>qwen style</think>Call 112 now.", "Call 112 now."),
        ("Call 112 now.   Keep them   still.\n\n\n\nStay with them.",
         "Call 112 now. Keep them still.\n\nStay with them."),
        ("Call 112 now.", "Call 112 now."),
    ],
    ids=["closed", "uppercase", "stray-close", "unclosed", "think-tag", "whitespace", "already-clean"],
)
def test_clean_reply_removes_reasoning_and_tidies_text(raw, expected):
    assert clean_reply(raw) == expected


def test_reply_is_cleaned_before_it_is_returned(stubbed, caplog):
    factory, stubber = stubbed
    stubber.add_response("converse", reply([
        {"text": "<thinking>The person is unresponsive.</thinking>"},
        {"text": "Call 112 now. Check their breathing."},
    ]), None)

    with caplog.at_level(logging.INFO, logger="providers.bedrock_provider"):
        result = run(factory())

    assert result == "Call 112 now. Check their breathing."
    assert "unresponsive" not in caplog.text


def test_reasoning_only_reply_returns_none_so_the_template_is_used(stubbed):
    factory, stubber = stubbed
    stubber.add_response("converse", reply([{"text": "<thinking>Only reasoning here.</thinking>"}]), None)

    assert run(factory()) is None


# Failures must raise, never return partial text or an empty success

@pytest.mark.parametrize(
    "response, message",
    [
        *[(reply([{"text": "partial"}], reason), reason) for reason in sorted(bedrock_module._FAILURE_STOP_REASONS)],
        (reply([{"text": "x"}], "something_new"), "Unexpected Bedrock stopReason"),
        ({"output": {}, "stopReason": "end_turn"}, "missing assistant output.message"),
        (reply([{"text": "using tools"}], "tool_use"), "no toolUse blocks"),
        (reply([{"toolUse": {"name": "lookup", "input": {}}}], "tool_use"), "no toolUseId"),
    ],
)
def test_bad_stop_reasons_and_malformed_responses_raise(response, message):
    with pytest.raises(BedrockProviderError, match=message):
        run(BedrockProvider(make_config(), client=ScriptedClient(response)))


def test_tool_request_after_round_cap_raises():
    client = ScriptedClient(reply([tool_use("t-1", "lookup", {})], "tool_use"),
                            reply([tool_use("t-2", "lookup", {})], "tool_use"))

    with pytest.raises(BedrockProviderError, match="after the round limit"):
        run(BedrockProvider(make_config(max_tool_rounds=1), client=client))


@pytest.mark.parametrize(
    "error, message, code",
    [
        (ClientError({"Error": {"Code": "AccessDeniedException"}}, "Converse"), "bedrock:InvokeModel",
         "AccessDeniedException"),
        (ClientError({"Error": {"Code": "ThrottlingException"}}, "Converse"), "quota exceeded",
         "ThrottlingException"),
        (NoCredentialsError(), "NoCredentialsError", None),
        (ReadTimeoutError(endpoint_url="https://bedrock"), "ReadTimeoutError", None),
    ],
    ids=["access-denied", "throttled", "no-credentials", "timeout"],
)
def test_aws_errors_become_provider_errors(error, message, code):
    with pytest.raises(BedrockProviderError, match=message) as raised:
        run(BedrockProvider(make_config(), client=ScriptedClient(error)))

    assert raised.value.aws_error_code == code


def test_credentials_never_appear_in_errors_or_logs(stubbed, caplog):
    factory, stubber = stubbed
    stubber.add_client_error("converse", service_error_code="UnrecognizedClientException", http_status_code=403)
    provider = factory()

    with caplog.at_level(logging.DEBUG), pytest.raises(BedrockProviderError) as raised:
        run(provider)

    for secret in (FAKE_KEY_ID, FAKE_SECRET):
        assert secret not in str(raised.value) + caplog.text + provider.describe()


# Configuration and isolation

@pytest.mark.parametrize("missing, message", [("model_id", "BEDROCK_MODEL_ID"), ("region", "AWS region")])
def test_missing_model_or_region_fails_at_startup(missing, message):
    with pytest.raises(BedrockProviderError, match=message):
        BedrockProvider(make_config(**{missing: ""}), client=ScriptedClient())


def test_real_client_gets_the_configured_timeouts_and_retries(monkeypatch):
    captured = {}
    monkeypatch.setattr("boto3.client", lambda service, **kwargs: captured.update(service=service, **kwargs))
    monkeypatch.delenv("BEDROCK_TIMEOUT_SECONDS", raising=False)

    BedrockProvider(BedrockConfig(model_id=MODEL_ID, region="eu-west-1"))

    config = captured["config"]
    assert (captured["service"], captured["region_name"]) == ("bedrock-runtime", "eu-west-1")
    assert (config.connect_timeout, config.read_timeout) == (120.0, 120.0)
    assert config.retries == {"max_attempts": 2, "mode": "standard"}


def test_injected_client_means_no_client_is_built(monkeypatch):
    monkeypatch.setattr("boto3.client", lambda *a, **k: pytest.fail("must not build a client"))

    BedrockProvider(make_config(), client=ScriptedClient())


def test_module_has_no_ollama_dependency():
    assert "ollama" not in Path(bedrock_module.__file__).read_text().lower()


# End to end with the real orchestrator, tools and guard (still offline)

def test_orchestrator_runs_a_bedrock_tool_conversation(stubbed):
    factory, stubber = stubbed
    for content, stop in [
        ([tool_use("t-1", "evaluate_red_flags", {"symptoms": ["unconscious"], "responsive": False,
                                                 "breathing_normal": True, "heavy_bleeding": False})], "tool_use"),
        ([tool_use("t-2", "lookup_emergency_contacts", {"country_code": "KE"})], "tool_use"),
        ([{"text": "Call 999 now."}], "end_turn"),
    ]:
        stubber.add_response("converse", reply(content, stop), None)

    response = TriageOrchestrator(provider=factory()).run(
        TriageRequest(context_notes="He collapsed and won't wake up."))

    assert response.urgency == "RED EMERGENCY"
    assert response.red_flags_detected == ["unresponsive", "unconscious"]
    assert response.emergency_numbers == ["999", "112"]
    assert response.explanation == "Call 999 now."
