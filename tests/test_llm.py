import pytest
import os
from olii.config import config
from olii.core.llm import LLMClient

def test_config():
    """Verifies that config reads attributes correctly."""
    token_env = os.environ.get("HF_TOKEN", "")
    assert config.hf_token == token_env
    assert config.default_provider in ["anthropic", "openai", "huggingface"]

def test_llm_client_mock():
    """Verifies LLMClient handles test payloads deterministically."""
    client = LLMClient(provider="openai", model="gpt-4o")
    messages = [{"role": "user", "content": "test-llm-echo: Hello Olii!"}]
    res = client.generate(messages)
    assert "Echo:" in res
    assert "test-llm-echo" in res
