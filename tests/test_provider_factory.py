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


def test_builds_bedrock_and_only_then_creates_the_aws_client(monkeypatch, fake_boto3_client):
    monkeypatch.setenv("LLM_PROVIDER", "Bedrock")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "test.model")
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    provider = build_provider()

    assert isinstance(provider, BedrockProvider)
    assert fake_boto3_client == ["bedrock-runtime"]


def test_ollama_does_not_create_an_aws_client(monkeypatch, fake_boto3_client):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    build_provider()

    assert fake_boto3_client == []


def test_name_argument_overrides_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")

    assert isinstance(build_provider("ollama"), OllamaProvider)


@pytest.mark.parametrize("value", ["openai", "olama", "bedrock-v2"])
def test_unsupported_provider_is_a_clear_configuration_error(monkeypatch, value):
    monkeypatch.setenv("LLM_PROVIDER", value)

    with pytest.raises(ProviderConfigError, match=rf"Unsupported LLM_PROVIDER '{value}'.*ollama, bedrock"):
        build_provider()


def test_bedrock_missing_model_id_surfaces_the_bedrock_error(monkeypatch, fake_boto3_client):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    with pytest.raises(BedrockProviderError, match="BEDROCK_MODEL_ID"):
        build_provider()
    assert fake_boto3_client == []


@pytest.mark.parametrize("module", ["providers.factory", "providers.bedrock_provider"])
def test_importing_provider_modules_does_not_load_the_aws_sdk(module):
    # A fresh interpreter, since this test process has already imported boto3 elsewhere.
    code = f"import sys, {module}; print('boto3' in sys.modules or 'botocore' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "False"
