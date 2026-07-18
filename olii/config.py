import os

class Config:
    """Configuration manager for the olii agent."""

    @property
    def hf_token(self) -> str:
        # Strictly read from environment variable to preserve security boundaries and prevent hardcoding
        return os.environ.get("HF_TOKEN", "")

    @property
    def openai_api_key(self) -> str:
        return os.environ.get("OPENAI_API_KEY", "")

    @property
    def anthropic_api_key(self) -> str:
        return os.environ.get("ANTHROPIC_API_KEY", "")

    @property
    def default_provider(self) -> str:
        return os.environ.get("OLII_PROVIDER", "anthropic")

    @property
    def default_model(self) -> str:
        provider = self.default_provider
        if provider == "anthropic":
            return os.environ.get("OLII_MODEL", "claude-3-7-sonnet-latest")
        elif provider == "openai":
            return os.environ.get("OLII_MODEL", "gpt-4o")
        elif provider == "huggingface":
            return os.environ.get("OLII_MODEL", "meta-llama/Llama-3-70b-chat-hf")
        else:
            return os.environ.get("OLII_MODEL", "ollama/llama3")

config = Config()
