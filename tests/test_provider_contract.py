"""Every LLM provider must satisfy providers.base.LLMProvider exactly.

A runtime isinstance() check only proves the method names exist, so each provider's
method signatures are also compared with the Protocol's. Add new providers here.
"""

import inspect

import pytest

from providers.base import LLMProvider
from providers.bedrock_provider import BedrockConfig, BedrockProvider
from providers.ollama_provider import OllamaConfig, OllamaProvider

PROVIDER_CLASSES = [OllamaProvider, BedrockProvider]

PROTOCOL_METHODS = ["run_tool_loop", "describe"]


def _signature(func):
    """Parameter names, kinds, defaults and annotations, plus the return annotation."""
    sig = inspect.signature(func)
    params = [(p.name, p.kind, p.default, p.annotation) for p in sig.parameters.values()]
    return params, sig.return_annotation


@pytest.mark.parametrize("provider_cls", PROVIDER_CLASSES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("method_name", PROTOCOL_METHODS)
def test_provider_method_signature_matches_protocol(provider_cls, method_name):
    expected = _signature(getattr(LLMProvider, method_name))
    actual_member = getattr(provider_cls, method_name, None)

    assert callable(actual_member), f"{provider_cls.__name__}.{method_name} is not a method"
    assert _signature(actual_member) == expected


def test_protocol_method_list_is_complete():
    members = sorted(
        name for name, value in vars(LLMProvider).items()
        if callable(value) and not name.startswith("_")
    )

    assert members == sorted(PROTOCOL_METHODS)


@pytest.mark.parametrize(
    "provider",
    [
        OllamaProvider(OllamaConfig(model="test-model")),
        BedrockProvider(BedrockConfig(model_id="test.model", region="us-east-1"), client=object()),
    ],
    ids=["OllamaProvider", "BedrockProvider"],
)
def test_provider_instances_satisfy_the_protocol(provider):
    assert isinstance(provider, LLMProvider)
