import logging
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError, NoCredentialsError, ReadTimeoutError
from botocore.stub import Stubber

from app.agent.orchestrator import TriageOrchestrator
from app.schemas.requests import TriageRequest
from app.schemas.tool_schemas import TOOLS
from providers import bedrock_provider as bedrock_module
from providers.bedrock_provider import (
    BedrockConfig,
    BedrockProvider,
    BedrockProviderError,
    to_bedrock_tool_config,
)

FAKE_KEY_ID = "AKIAFAKEKEYID000TEST"
FAKE_SECRET = "fake-secret-access-key-do-not-log"
MODEL_ID = "test.model-v1"
USER_MSG = {"role": "user", "content": [{"text": "the request"}]}
TOOL = {"type": "function", "function": {
    "name": "lookup", "description": "Look something up.",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
}}


def make_config(**overrides):
    values = dict(model_id=MODEL_ID, region="us-east-1", temperature=0.2, max_tokens=256,
                  timeout_seconds=30, max_tool_rounds=3, max_retries=1)
    return BedrockConfig(**{**values, **overrides})


@pytest.fixture
def stubbed():
    """A real client with fake credentials; Stubber checks requests and responses against the API model."""
    client = boto3.client("bedrock-runtime", region_name="us-east-1",
                          aws_access_key_id=FAKE_KEY_ID, aws_secret_access_key=FAKE_SECRET)
    with Stubber(client) as stubber:
        yield (lambda **config: BedrockProvider(make_config(**config), client=client)), stubber
        stubber.assert_no_pending_responses()

