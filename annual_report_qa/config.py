"""Settings. Providers, models and keys come from .env and nowhere else in the code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROVIDERS = ("openai", "gemini", "anthropic")
_DEFAULT_MODELS = {
    "openai": "gpt-6.1-terra",
    "gemini": "gemini-3.8-flash",
    "anthropic": "claude-sonnet-5-6",
}
_KEY_NAMES = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


class ConfigurationError(Exception):
    """A setting is missing or invalid; the message says which one."""


@dataclass(frozen=True)
class Settings:
    provider: str = "openai"
    model: str = _DEFAULT_MODELS["openai"]
    api_key: str = field(default="", repr=False)
    base_url: str | None = None
    request_timeout_seconds: float = 120.0
    max_output_tokens: int = 16_000
    context_chunks: int = 24
    plan_queries: bool = True
    data_dir: Path = Path("data")
    max_upload_mb: int = 100
    host: str = "127.0.0.1"
    port: int = 8001

    @classmethod
    def from_env(cls) -> Settings:
        # .env is the authority. Without override, a key or provider left over in the machine's
        # own environment would silently win over the one written in the file.
        load_dotenv(override=True)
        env = os.environ
        provider = env.get("LLM_PROVIDER", cls.provider).strip().lower()
        if provider not in PROVIDERS:
            raise ConfigurationError(
                f"LLM_PROVIDER is {provider!r}; use one of: {', '.join(PROVIDERS)}"
            )
        prefix = provider.upper()
        return cls(
            provider=provider,
            model=env.get(f"{prefix}_MODEL") or _DEFAULT_MODELS[provider],
            api_key=env.get(_KEY_NAMES[provider], "").strip(),
            base_url=env.get(f"{prefix}_BASE_URL") or None,
            request_timeout_seconds=float(env.get("LLM_TIMEOUT_SECONDS", 120)),
            max_output_tokens=int(env.get("LLM_MAX_OUTPUT_TOKENS", 16_000)),
            context_chunks=int(env.get("CONTEXT_CHUNKS", 24)),
            plan_queries=env.get("PLAN_QUERIES", "true").strip().lower() in {"1", "true", "yes"},
            data_dir=Path(env.get("DATA_DIR", "data")),
            max_upload_mb=int(env.get("MAX_UPLOAD_MB", 100)),
            host=env.get("HOST", cls.host),
            port=int(env.get("PORT", cls.port)),
        )

    def require_api_key(self) -> str:
        if not self.api_key:
            raise ConfigurationError(
                f"{_KEY_NAMES[self.provider]} is empty. Add it to .env, or set LLM_PROVIDER to a "
                "provider whose key you have, then restart."
            )
        return self.api_key
