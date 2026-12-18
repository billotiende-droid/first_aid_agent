import json

import httpx
import ollama
import pytest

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
