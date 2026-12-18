import json

import httpx
import ollama
import pytest

from providers.base import LLMProvider, LLMProviderError
from providers.ollama_provider import OllamaConfig, OllamaProvider, OllamaProviderError


# Helpers

def make_provider(handler, **config):
    """Provider whose SDK client talks to a fake Ollama server instead of the network."""
    provider = OllamaProvider(OllamaConfig(model="test-model", **config))
    provider._client = ollama.Client(
        host="http://ollama.test", transport=httpx.MockTransport(handler)
    )
    return provider


def text_reply(content):
    return {"model": "test-model", "message": {"role": "assistant", "content": content}}


def tool_reply(name, arguments):
    return {
        "model": "test-model",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
        },
    }


def scripted_server(replies):
    """Fake server that returns `replies` in order and records every request body."""
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=replies[len(requests) - 1])

    return handler, requests


TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]


# chat()

def test_chat_sends_model_temperature_and_tools():
    handler, requests = scripted_server([text_reply("hi")])
    provider = make_provider(handler, temperature=0.1)

    provider.chat([{"role": "user", "content": "hello"}], tools=TOOLS)

    body = requests[0]
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["options"]["temperature"] == 0.1
    assert body["tools"][0]["function"]["name"] == "lookup"


def test_chat_disables_thinking_by_default():
    handler, requests = scripted_server([text_reply("hi")])
    provider = make_provider(handler)

    provider.chat([{"role": "user", "content": "hello"}])

    assert requests[0]["think"] is False


def test_chat_sends_think_true_when_enabled():
    handler, requests = scripted_server([text_reply("hi")])
    provider = make_provider(handler, think=True)

    provider.chat([{"role": "user", "content": "hello"}])

    assert requests[0]["think"] is True


def test_chat_temperature_argument_overrides_config():
    handler, requests = scripted_server([text_reply("hi")])
    provider = make_provider(handler, temperature=0.1)

    provider.chat([{"role": "user", "content": "hello"}], temperature=0.9)

    assert requests[0]["options"]["temperature"] == 0.9


def test_chat_returns_plain_dict_without_empty_fields():
    handler, _ = scripted_server([text_reply("hi")])
    provider = make_provider(handler)

    data = provider.chat([{"role": "user", "content": "hello"}])

    assert isinstance(data, dict)
    assert data["message"] == {"role": "assistant", "content": "hi"}


def test_chat_http_error_becomes_provider_error():
    provider = make_provider(lambda request: httpx.Response(404, json={"error": "model not found"}))

    with pytest.raises(OllamaProviderError, match="404"):
        provider.chat([{"role": "user", "content": "hello"}])


def test_chat_connection_failure_becomes_provider_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    provider = make_provider(handler)

    with pytest.raises(OllamaProviderError, match="connection failed"):
        provider.chat([{"role": "user", "content": "hello"}])


def test_chat_timeout_becomes_provider_error():
    def handler(request):
        raise httpx.ReadTimeout("too slow")

    provider = make_provider(handler)

    with pytest.raises(OllamaProviderError, match="connection failed"):
        provider.chat([{"role": "user", "content": "hello"}])


def test_chat_invalid_json_body_becomes_provider_error():
    provider = make_provider(lambda request: httpx.Response(200, content=b"not json"))

    with pytest.raises(OllamaProviderError):
        provider.chat([{"role": "user", "content": "hello"}])


# run_tool_loop()

def test_loop_returns_text_when_model_answers_directly():
    handler, requests = scripted_server([text_reply("  Apply pressure.  ")])
    provider = make_provider(handler)

    result = provider.run_tool_loop("system", "user", TOOLS, lambda name, args: None)

    assert result == "Apply pressure."
    assert requests[0]["messages"][0] == {"role": "system", "content": "system"}
    assert requests[0]["messages"][1] == {"role": "user", "content": "user"}


def test_loop_returns_none_for_empty_answer():
    handler, _ = scripted_server([text_reply("   ")])
    provider = make_provider(handler)

    assert provider.run_tool_loop("system", "user", TOOLS, lambda name, args: None) is None


def test_loop_runs_tool_and_sends_result_with_tool_name():
    handler, requests = scripted_server([tool_reply("lookup", {"q": "burn"}), text_reply("done")])
    provider = make_provider(handler)
    calls = []

    def executor(name, args):
        calls.append((name, args))
        return {"advice": "cool water"}

    result = provider.run_tool_loop("system", "user", TOOLS, executor)

    assert result == "done"
    assert calls == [("lookup", {"q": "burn"})]
    tool_msg = requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_name"] == "lookup"
    assert json.loads(tool_msg["content"]) == {"advice": "cool water"}


def test_loop_feeds_tool_exception_back_to_model():
    handler, requests = scripted_server([tool_reply("lookup", {}), text_reply("recovered")])
    provider = make_provider(handler)

    def executor(name, args):
        raise ValueError("database down")

    result = provider.run_tool_loop("system", "user", TOOLS, executor)

    assert result == "recovered"
    error = json.loads(requests[1]["messages"][-1]["content"])["error"]
    assert "database down" in error


def test_loop_string_arguments_are_rejected_by_sdk():
    # The SDK requires tool-call arguments to be a dict, so string arguments fail in chat()
    # before _parse_tool_call sees them. The orchestrator falls back on this error.
    handler, _ = scripted_server([tool_reply("lookup", "{bad json"), text_reply("unused")])
    provider = make_provider(handler)
    calls = []

    with pytest.raises(OllamaProviderError, match="Invalid Ollama request or response"):
        provider.run_tool_loop("system", "user", TOOLS, lambda name, args: calls.append(name))

    assert calls == []


def test_loop_makes_final_call_without_tools_after_max_rounds():
    handler, requests = scripted_server(
        [tool_reply("lookup", {"n": 1}), tool_reply("lookup", {"n": 2}), text_reply("final answer")]
    )
    provider = make_provider(handler, max_tool_rounds=2)

    result = provider.run_tool_loop("system", "user", TOOLS, lambda name, args: args)

    assert result == "final answer"
    assert len(requests) == 3
    assert "tools" in requests[1]
    assert not requests[2].get("tools")
    assert requests[2]["messages"][-1]["role"] == "tool"


def test_loop_propagates_provider_error():
    provider = make_provider(lambda request: httpx.Response(500, json={"error": "boom"}))

    with pytest.raises(OllamaProviderError):
        provider.run_tool_loop("system", "user", TOOLS, lambda name, args: None)


# _parse_tool_call()

@pytest.mark.parametrize(
    "call, expected",
    [
        ({"function": {"name": " lookup ", "arguments": {"q": 1}}}, ("lookup", {"q": 1}, None)),
        ({"function": {"name": "lookup", "arguments": '{"q": 1}'}}, ("lookup", {"q": 1}, None)),
        ({"function": {"name": "lookup"}}, ("lookup", {}, None)),
        ({"function": {"name": "lookup", "arguments": "[1, 2]"}}, ("lookup", {}, None)),
        ({"function": {"name": ""}}, (None, {}, None)),
        ({"function": "not a dict"}, (None, {}, None)),
        ("not a dict", (None, {}, None)),
    ],
)
def test_parse_tool_call(call, expected):
    assert OllamaProvider._parse_tool_call(call) == expected


def test_parse_tool_call_reports_malformed_json():
    name, args, error = OllamaProvider._parse_tool_call(
        {"function": {"name": "lookup", "arguments": "{bad"}}
    )

    assert name == "lookup"
    assert args == {}
    assert "Malformed JSON arguments for tool 'lookup'" in error


# Provider-neutral contract (providers/base.py)

def test_ollama_provider_satisfies_llm_provider_protocol():
    provider = OllamaProvider(OllamaConfig(model="test-model"))

    assert isinstance(provider, LLMProvider)


def test_ollama_errors_are_shared_llm_provider_errors():
    provider = make_provider(lambda request: httpx.Response(500, json={"error": "boom"}))

    with pytest.raises(LLMProviderError):
        provider.run_tool_loop("system", "user", TOOLS, lambda name, args: None)


def test_describe_names_model_url_timeout_and_rounds():
    provider = OllamaProvider(
        OllamaConfig(model="qwen3:4b", base_url="http://ollama.local:11434/", timeout_seconds=20)
    )

    assert provider.describe() == (
        "Ollama qwen3:4b at http://ollama.local:11434, timeout 20s, max 3 tool rounds"
    )


# generate()

def test_generate_sends_system_and_user_messages_without_tools():
    handler, requests = scripted_server([text_reply("Call 999 now.")])
    provider = make_provider(handler)

    provider.generate("system rules", "the decided result")

    body = requests[0]
    assert body["messages"] == [
        {"role": "system", "content": "system rules"},
        {"role": "user", "content": "the decided result"},
    ]
    assert not body.get("tools")
    assert body["think"] is False


def test_generate_returns_stripped_text():
    handler, _ = scripted_server([text_reply("  Apply pressure.  ")])
    provider = make_provider(handler)

    assert provider.generate("system", "user") == "Apply pressure."


def test_generate_returns_none_for_empty_text():
    handler, _ = scripted_server([text_reply("   ")])
    provider = make_provider(handler)

    assert provider.generate("system", "user") is None


def test_generate_makes_exactly_one_request():
    handler, requests = scripted_server([text_reply("ok")])
    provider = make_provider(handler)

    provider.generate("system", "user")

    assert len(requests) == 1


def test_generate_raises_provider_error_on_server_failure():
    provider = make_provider(lambda request: httpx.Response(500, json={"error": "boom"}))

    with pytest.raises(OllamaProviderError, match="500"):
        provider.generate("system", "user")
