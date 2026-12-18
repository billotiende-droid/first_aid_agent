"""Amazon Bedrock provider: runs the triage tool-calling loop through the Converse API.

Implements providers.base.LLMProvider. The provider only relays the conversation:
the orchestrator's tool executor validates and guards every tool call, and the
orchestrator builds every response field from the tool results.

Configuration (environment, read when a BedrockConfig is created):
    BEDROCK_MODEL_ID             required, model or inference-profile ID
    AWS_REGION / AWS_DEFAULT_REGION  required, AWS_REGION wins if both are set
    BEDROCK_TEMPERATURE          default 0.3
    BEDROCK_MAX_TOKENS           default 512
    BEDROCK_TIMEOUT_SECONDS      default 60 (connect and read timeout per call)
    BEDROCK_MAX_TOOL_ROUNDS      default 3
    BEDROCK_MAX_RETRIES          default 2 (botocore "standard" retry mode)

Credentials come from the standard AWS chain (profile, SSO, IAM role, env vars);
they are never read, stored or logged by this module.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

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
