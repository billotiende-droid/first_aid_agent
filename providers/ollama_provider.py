from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import httpx
from ollama import Client, RequestError, ResponseError
from pydantic import ValidationError

from providers.base import LLMProviderError, ToolExecutor

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
DEFAULT_OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.3"))
DEFAULT_OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60.0"))
# Thinking models (e.g. qwen3) reason before answering, which is far too slow on CPU.
DEFAULT_OLLAMA_THINK = os.getenv("OLLAMA_THINK", "false").strip().lower() in ("1", "true", "yes")


class OllamaProviderError(LLMProviderError):
    """Raised when the Ollama backend fails or returns an unparseable payload."""


@dataclass(frozen=True)
class OllamaConfig:
    """Immutable runtime configuration for connecting to an Ollama instance."""

    model: str = DEFAULT_OLLAMA_MODEL
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    temperature: float = DEFAULT_OLLAMA_TEMPERATURE
    timeout_seconds: float = DEFAULT_OLLAMA_TIMEOUT
    think: bool = DEFAULT_OLLAMA_THINK
    max_tool_rounds: int = 3

    def normalized_base_url(self) -> str:
        return self.base_url.rstrip("/")


class OllamaProvider:
    """Runs bounded tool-calling chats against Ollama. Implements providers.base.LLMProvider."""

    def __init__(self, config: OllamaConfig | None = None) -> None:
        self.config = config or OllamaConfig()
        self._client = Client(
            host=self.config.normalized_base_url(),
            timeout=self.config.timeout_seconds,
        )

    def describe(self) -> str:
        return (
            f"Ollama {self.config.model} at {self.config.normalized_base_url()}, "
            f"timeout {self.config.timeout_seconds:.0f}s, max {self.config.max_tool_rounds} tool rounds"
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Send a single non-streaming chat request and return the response as a plain dict."""
        resolved_temp = self.config.temperature if temperature is None else temperature
        try:
            response = self._client.chat(
                model=self.config.model,
                messages=messages,
                tools=tools or None,
                stream=False,
                think=self.config.think,
                options={"temperature": resolved_temp},
            )
        except ResponseError as exc:
            raise OllamaProviderError(f"Ollama HTTP {exc.status_code}: {exc.error}") from exc
        except (ConnectionError, httpx.HTTPError) as exc:
            raise OllamaProviderError(f"Ollama connection failed: {exc}") from exc
        except (RequestError, ValidationError, json.JSONDecodeError) as exc:
            raise OllamaProviderError(f"Invalid Ollama request or response: {exc}") from exc

        # exclude_none keeps the assistant message clean when it is sent back next round.
        return response.model_dump(exclude_none=True)

    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        """Send one system + user message without tools and return the stripped reply text.

        Returns None when the model replies with no text.
        """
        response_data = self.chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        message = response_data.get("message")
        if not isinstance(message, dict):
            raise OllamaProviderError("Missing or invalid 'message' object in Ollama response.")
        content = (message.get("content") or "").strip()
        return content or None

    def run_tool_loop(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: ToolExecutor,
    ) -> str | None:
        """
        Execute a bounded tool-calling conversation and return the final assistant text.
        Returns None if the model produces empty text or exhausts max_tool_rounds.
        """
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        for round_idx in range(self.config.max_tool_rounds):
            response_data = self.chat(messages=messages, tools=tools)
            assistant_msg = response_data.get("message")
            if not isinstance(assistant_msg, dict):
                raise OllamaProviderError("Missing or invalid 'message' object in Ollama response.")

            messages.append(assistant_msg)
            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                content = (assistant_msg.get("content") or "").strip()
                return content or None

            for call in tool_calls:
                tool_name, tool_args, parse_error = self._parse_tool_call(call)
                if not tool_name:
                    continue

                if parse_error:  # Feed bad arguments back so model can retry
                    logger.warning("Tool '%s' had bad arguments in round %s: %s", tool_name, round_idx + 1, parse_error)
                    tool_output = {"error": parse_error}
                else:
                    try:
                        tool_output = tool_executor(tool_name, tool_args)
                    except Exception as exc:  # Feed tool error back so model can recover
                        logger.warning("Tool '%s' failed during round %s: %s", tool_name, round_idx + 1, exc)
                        tool_output = {"error": f"Tool '{tool_name}' execution failed: {exc}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": json.dumps(tool_output, default=str),
                    }
                )

        # Tool rounds used up: ask once more without tools so the last results are not wasted.
        logger.warning("Ollama reached max_tool_rounds (%s); requesting final answer without tools.", self.config.max_tool_rounds)
        final_msg = self.chat(messages=messages).get("message")
        if not isinstance(final_msg, dict):
            raise OllamaProviderError("Missing or invalid 'message' object in Ollama response.")
        content = (final_msg.get("content") or "").strip()
        return content or None

    @staticmethod
    def _parse_tool_call(call: dict[str, Any]) -> tuple[str | None, dict[str, Any], str | None]:
        """Normalize Ollama tool_call entries into (tool_name, args_dict, parse_error)."""
        if not isinstance(call, dict):
            return None, {}, None

        fn = call.get("function") or {}
        if not isinstance(fn, dict):
            return None, {}, None

        tool_name = fn.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return None, {}, None
        tool_name = tool_name.strip()

        raw_args = fn.get("arguments") or {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                return tool_name, {}, f"Malformed JSON arguments for tool '{tool_name}': {exc}"

        if not isinstance(raw_args, dict):
            return tool_name, {}, None

        return tool_name, raw_args, None