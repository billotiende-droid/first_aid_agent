"""Choose the LLM provider from the LLM_PROVIDER environment variable.

    LLM_PROVIDER=ollama   (default, also used when unset or blank)
    LLM_PROVIDER=bedrock

Each provider module is imported only when it is selected, so importing this module never
imports boto3 or creates an AWS client, and an Ollama setup does not need AWS configured.
"""

from __future__ import annotations

import os

from providers.base import LLMProvider

DEFAULT_PROVIDER = "ollama"
SUPPORTED_PROVIDERS = ("ollama", "bedrock")


class ProviderConfigError(ValueError):
    """LLM_PROVIDER names a provider this app does not support."""


def build_provider(name: str | None = None) -> LLMProvider:
    """Build the configured provider. `name` overrides LLM_PROVIDER (useful in tests)."""
    raw = os.getenv("LLM_PROVIDER", "") if name is None else name
    choice = raw.strip().lower() or DEFAULT_PROVIDER

    if choice == "ollama":
        from providers.ollama_provider import OllamaProvider

        return OllamaProvider()

    if choice == "bedrock":
        from providers.bedrock_provider import BedrockProvider

        return BedrockProvider()

    raise ProviderConfigError(
        f"Unsupported LLM_PROVIDER {raw.strip()!r}. Use one of: {', '.join(SUPPORTED_PROVIDERS)}."
    )
