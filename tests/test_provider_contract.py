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

