"""Maps the configured provider name to its adapter. Adding a provider means adding one line here.

Adapters are imported on demand, so only the selected provider's SDK has to be installed.
"""

from __future__ import annotations

from importlib import import_module

from ..config import Settings
from .base import LLMProvider

_ADAPTERS = {
    "openai": (".openai_provider", "OpenAIProvider"),
    "gemini": (".gemini_provider", "GeminiProvider"),
    "anthropic": (".anthropic_provider", "AnthropicProvider"),
}


def create_provider(settings: Settings) -> LLMProvider:
    module, class_name = _ADAPTERS[settings.provider]
    adapter = getattr(import_module(module, __package__), class_name)
    return adapter(
        api_key=settings.require_api_key(),
        model=settings.model,
        max_output_tokens=settings.max_output_tokens,
        timeout=settings.request_timeout_seconds,
        base_url=settings.base_url,
    )
