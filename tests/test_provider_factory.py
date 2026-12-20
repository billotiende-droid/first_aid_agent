import subprocess
import sys

import pytest

from providers.bedrock_provider import BedrockProvider, BedrockProviderError
from providers.factory import ProviderConfigError, build_provider
from providers.ollama_provider import OllamaProvider


@pytest.fixture
def fake_boto3_client(monkeypatch):
    """Record boto3.client calls instead of creating a real AWS client."""
    calls = []
    monkeypatch.setattr("boto3.client",
                        lambda service, **kwargs: calls.append(service) or object())
    return calls


@pytest.mark.parametrize("value", [None, "", "  ", "ollama", " OLLAMA "], ids=repr)
def test_defaults_to_ollama_when_unset_blank_or_named(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("LLM_PROVIDER", value)

    assert isinstance(build_provider(), OllamaProvider)

