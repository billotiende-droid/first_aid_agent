"""Provider-neutral contract for the LLM that drives triage tool calls.

The model decides which tools to call and with which arguments. The orchestrator owns
the tool executor it hands to the provider, so it can validate and guard every call
and build the response from the recorded tool results. Any backend (Ollama, Amazon
Bedrock, ...) implements this Protocol.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable

# Called by a provider for each tool call the model makes: (tool_name, arguments) -> result.
ToolExecutor = Callable[[str, dict[str, Any]], Any]


class LLMProviderError(RuntimeError):
    """Raised by any provider when its backend fails or returns an unusable response.

    Providers must wrap every SDK, network, auth and parsing error in a subclass of this,
    so callers can fall back to deterministic triage by catching one type.
    """


@runtime_checkable
class LLMProvider(Protocol):
    """An LLM backend that runs a bounded tool-calling conversation."""

    def run_tool_loop(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: ToolExecutor,
    ) -> str | None:
        """Let the model call tools through `tool_executor`, then return its final text.

        Returns None if the model ends with no text. Raises LLMProviderError (or a
        subclass) on any backend failure.
        """
        ...

    def describe(self) -> str:
        """Return a one-line, human-readable description, e.g. for logs and the CLI."""
        ...
