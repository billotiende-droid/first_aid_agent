"""Amazon Bedrock provider: runs the triage tool-calling loop through the Converse API.

Implements providers.base.LLMProvider. The provider only relays the conversation:
the orchestrator's tool executor validates and guards every tool call, and the
orchestrator builds every response field from the tool results.

Configuration (environment, read when a BedrockConfig is created):
    BEDROCK_MODEL_ID             required, model or inference-profile ID
    AWS_REGION / AWS_DEFAULT_REGION  required, AWS_REGION wins if both are set
    BEDROCK_TEMPERATURE          default 0.3
    BEDROCK_MAX_TOKENS           default 512
    BEDROCK_TIMEOUT_SECONDS      default 120 (connect and read timeout per call)
    BEDROCK_MAX_TOOL_ROUNDS      default 3
    BEDROCK_MAX_RETRIES          default 2 (botocore "standard" retry mode)

Credentials come from the standard AWS chain (profile, SSO, IAM role, env vars);
they are never read, stored or logged by this module.

boto3 and botocore are imported only inside the methods that need them, so importing this
module loads no AWS SDK, and an injected client (e.g. a Stubber-wrapped or fake client in
tests) means no client is ever created here.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from providers.base import LLMProviderError, ToolExecutor

logger = logging.getLogger(__name__)

# stopReason values that end the conversation with a usable text answer.
_TEXT_STOP_REASONS = {"end_turn", "stop_sequence"}

# stopReason values that mean the answer is unusable; each becomes a BedrockProviderError.
_FAILURE_STOP_REASONS = {
    "max_tokens": "the reply was cut off at maxTokens",
    "guardrail_intervened": "a Bedrock guardrail blocked the reply",
    "content_filtered": "the reply was blocked by content filtering",
    "malformed_model_output": "the model produced malformed output",
    "malformed_tool_use": "the model produced a malformed tool call",
    "model_context_window_exceeded": "the conversation exceeded the model's context window",
}

# Content block types the provider understands; anything else is logged and ignored.
_KNOWN_BLOCK_TYPES = {"text", "toolUse", "reasoningContent"}

# Some models (e.g. Amazon Nova) write their reasoning inline as <thinking>...</thinking>
# inside ordinary text blocks. It is not meant for the user, so it is removed from replies.
_REASONING_TAGS = r"(?:thinking|think|reasoning)"
_CLOSED_REASONING = re.compile(rf"<{_REASONING_TAGS}>.*?</{_REASONING_TAGS}>", re.IGNORECASE | re.DOTALL)
_STRAY_CLOSE = re.compile(rf"^.*</{_REASONING_TAGS}>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_OPEN = re.compile(rf"<{_REASONING_TAGS}>.*$", re.IGNORECASE | re.DOTALL)

# Short, credential-free hints for the AWS error codes people hit most often.
_ERROR_HINTS = {
    "AccessDeniedException": "check IAM permission bedrock:InvokeModel and model access in this region",
    "UnrecognizedClientException": "AWS credentials are invalid or expired",
    "ExpiredTokenException": "AWS session token has expired",
    "ThrottlingException": "request rate or token quota exceeded",
    "ValidationException": "the request was rejected as invalid",
    "ResourceNotFoundException": "model ID not found in this region",
    "ModelNotReadyException": "model is not ready, retry later",
    "ModelTimeoutException": "model took too long to respond",
    "ServiceUnavailableException": "Bedrock is temporarily unavailable",
    "InternalServerException": "Bedrock internal error",
    "ModelErrorException": "the model returned an error",
}


def clean_reply(text: str) -> str:
    """Remove inline reasoning and tidy whitespace so only the answer reaches the user.

    Handles a closed <thinking>...</thinking> block, a reply that starts mid-reasoning
    and only has the closing tag, and a reasoning block that was never closed.
    """
    text = _CLOSED_REASONING.sub("", text)
    text = _STRAY_CLOSE.sub("", text)
    text = _UNCLOSED_OPEN.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


class BedrockProviderError(LLMProviderError):
    """Raised when Bedrock fails, is misconfigured, or returns an unusable response."""

    def __init__(self, message: str, aws_error_code: str | None = None) -> None:
        super().__init__(message)
        self.aws_error_code = aws_error_code


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_region() -> str:
    return (os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "").strip()


@dataclass(frozen=True)
class BedrockConfig:
    """Immutable runtime configuration for the Bedrock Converse API."""

    model_id: str = field(default_factory=lambda: os.getenv("BEDROCK_MODEL_ID", "").strip())
    region: str = field(default_factory=_env_region)
    temperature: float = field(default_factory=lambda: _env_float("BEDROCK_TEMPERATURE", 0.3))
    max_tokens: int = field(default_factory=lambda: _env_int("BEDROCK_MAX_TOKENS", 512))
    timeout_seconds: float = field(default_factory=lambda: _env_float("BEDROCK_TIMEOUT_SECONDS", 120.0))
    max_tool_rounds: int = field(default_factory=lambda: _env_int("BEDROCK_MAX_TOOL_ROUNDS", 3))
    max_retries: int = field(default_factory=lambda: _env_int("BEDROCK_MAX_RETRIES", 2))


def to_bedrock_tool_config(tools: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert neutral tool definitions ({"type": "function", "function": {...}}) to toolConfig."""
    specs = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
            raise BedrockProviderError(f"Tool definition has no function name: {tool!r}")
        spec: dict[str, Any] = {
            "name": fn["name"].strip(),
            "inputSchema": {"json": fn.get("parameters") or {"type": "object", "properties": {}}},
        }
        if fn.get("description"):
            spec["description"] = fn["description"]
        specs.append({"toolSpec": spec})
    return {"tools": specs}


class BedrockProvider:
    """Runs bounded tool-calling conversations on Amazon Bedrock. Implements providers.base.LLMProvider."""

    def __init__(self, config: BedrockConfig | None = None, client: Any | None = None) -> None:
        self.config = config or BedrockConfig()
        if not self.config.model_id:
            raise BedrockProviderError("BEDROCK_MODEL_ID is not set.")
        if not self.config.region:
            raise BedrockProviderError("AWS region is not set (AWS_REGION or AWS_DEFAULT_REGION).")
        self._client = client if client is not None else self._create_client()

    def _create_client(self) -> Any:
        """Build the real bedrock-runtime client. Only called when no client was injected."""
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError

        try:
            return boto3.client(
                "bedrock-runtime",
                region_name=self.config.region,
                config=Config(
                    connect_timeout=self.config.timeout_seconds,
                    read_timeout=self.config.timeout_seconds,
                    retries={"max_attempts": self.config.max_retries, "mode": "standard"},
                ),
            )
        except BotoCoreError as exc:
            raise BedrockProviderError(f"Could not create Bedrock client: {type(exc).__name__}") from exc

    def describe(self) -> str:
        return (
            f"Amazon Bedrock {self.config.model_id} in {self.config.region}, "
            f"timeout {self.config.timeout_seconds:.0f}s, max {self.config.max_tool_rounds} tool rounds"
        )

    def run_tool_loop(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: ToolExecutor,
    ) -> str | None:
        """Let the model call tools for up to max_tool_rounds rounds, then return its final text.

        Returns None only when the model ends normally with no text. Every failure,
        including cut-off, blocked or malformed replies, raises BedrockProviderError.
        """
        tool_config = to_bedrock_tool_config(tools) if tools else None
        messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": user_prompt}]}]

        for round_idx in range(self.config.max_tool_rounds):
            response = self._converse(system_prompt, messages, tool_config)
            message, stop_reason = self._assistant_message(response)
            messages.append(message)

            if stop_reason != "tool_use":
                return self._final_text(message, stop_reason)

            tool_uses = [block["toolUse"] for block in message["content"] if "toolUse" in block]
            if not tool_uses:
                raise BedrockProviderError("stopReason was tool_use but the reply had no toolUse blocks.")
            messages.append(
                {
                    "role": "user",
                    "content": [self._run_tool(use, tool_executor, round_idx) for use in tool_uses],
                }
            )

        # Rounds used up. Bedrock rejects a conversation containing toolUse/toolResult blocks
        # without toolConfig, so keep the tools and ask for a final answer instead.
        logger.warning(
            "Bedrock reached max_tool_rounds (%s); requesting final answer.", self.config.max_tool_rounds
        )
        messages[-1]["content"].append(
            {"text": "Tool limit reached. Answer now using the tool results above, without calling more tools."}
        )
        response = self._converse(system_prompt, messages, tool_config)
        message, stop_reason = self._assistant_message(response)
        if stop_reason == "tool_use":
            raise BedrockProviderError("Model requested more tools after the round limit.")
        return self._final_text(message, stop_reason)

    def _converse(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_config: dict[str, Any] | None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "modelId": self.config.model_id,
            "messages": messages,
            "inferenceConfig": {
                "maxTokens": self.config.max_tokens,
                "temperature": self.config.temperature,
            },
        }
        if system_prompt:
            request["system"] = [{"text": system_prompt}]
        if tool_config:
            request["toolConfig"] = tool_config

        from botocore.exceptions import BotoCoreError, ClientError

        try:
            response = self._client.converse(**request)
        except ClientError as exc:
            error = exc.response.get("Error", {}) if isinstance(exc.response, dict) else {}
            code = error.get("Code") or "UnknownError"
            hint = _ERROR_HINTS.get(code, "Bedrock request failed")
            raise BedrockProviderError(f"Bedrock {code}: {hint}.", aws_error_code=code) from exc
        except BotoCoreError as exc:
            # e.g. NoCredentialsError, ReadTimeoutError, EndpointConnectionError, ParamValidationError
            raise BedrockProviderError(f"Bedrock request failed: {type(exc).__name__}.") from exc

        if not isinstance(response, dict):
            raise BedrockProviderError("Bedrock returned a non-object response.")
        usage = response.get("usage") or {}
        metrics = response.get("metrics") or {}
        logger.info(
            "Bedrock converse: stopReason=%s inputTokens=%s outputTokens=%s latencyMs=%s",
            response.get("stopReason"), usage.get("inputTokens"), usage.get("outputTokens"),
            metrics.get("latencyMs"),
        )
        return response

    @staticmethod
    def _assistant_message(response: dict[str, Any]) -> tuple[dict[str, Any], str]:
        output = response.get("output")
        message = output.get("message") if isinstance(output, dict) else None
        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or not isinstance(message.get("content"), list)
        ):
            raise BedrockProviderError("Unexpected Converse response: missing assistant output.message.")

        for block in message["content"]:
            if not isinstance(block, dict) or not (set(block) & _KNOWN_BLOCK_TYPES):
                kinds = sorted(block) if isinstance(block, dict) else [type(block).__name__]
                logger.warning("Ignoring unexpected Bedrock content block: %s", kinds)

        stop_reason = response.get("stopReason")
        if not isinstance(stop_reason, str):
            raise BedrockProviderError("Unexpected Converse response: missing stopReason.")
        return message, stop_reason

    @staticmethod
    def _final_text(message: dict[str, Any], stop_reason: str) -> str | None:
        if stop_reason in _FAILURE_STOP_REASONS:
            raise BedrockProviderError(f"Bedrock stopped with {stop_reason}: {_FAILURE_STOP_REASONS[stop_reason]}.")
        if stop_reason not in _TEXT_STOP_REASONS:
            raise BedrockProviderError(f"Unexpected Bedrock stopReason: {stop_reason!r}.")
        raw = "\n".join(
            block["text"] for block in message["content"]
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
        text = clean_reply(raw)
        if text != raw.strip():
            # Log only that cleaning happened, never the model's text.
            logger.info("Removed inline reasoning or extra whitespace from the Bedrock reply.")
        return text or None

    @staticmethod
    def _run_tool(tool_use: Any, tool_executor: ToolExecutor, round_idx: int) -> dict[str, Any]:
        """Run one toolUse block and return the matching toolResult block."""
        tool_use_id = tool_use.get("toolUseId") if isinstance(tool_use, dict) else None
        if not isinstance(tool_use_id, str) or not tool_use_id:
            raise BedrockProviderError("toolUse block has no toolUseId, so its result cannot be returned.")

        name = tool_use.get("name")
        tool_input = tool_use.get("input")
        status = "success"
        if not isinstance(name, str) or not name.strip():
            output: Any = {"error": "Tool call has no tool name."}
            status = "error"
        elif not isinstance(tool_input, dict):
            output = {"error": f"Arguments for tool '{name}' must be a JSON object."}
            status = "error"
        else:
            try:
                output = tool_executor(name.strip(), tool_input)
            except Exception as exc:  # Feed tool errors back so the model can recover
                logger.warning("Tool '%s' failed during round %s: %s", name, round_idx + 1, type(exc).__name__)
                output = {"error": f"Tool '{name}' execution failed: {exc}"}
                status = "error"

        # toolResult json must be a JSON object; round-trip to drop anything not serializable.
        payload = output if isinstance(output, dict) else {"result": output}
        payload = json.loads(json.dumps(payload, default=str))
        return {"toolResult": {"toolUseId": tool_use_id, "content": [{"json": payload}], "status": status}}
