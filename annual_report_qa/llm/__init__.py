"""LLM access behind one small interface. The rest of the application imports only this package."""

from .base import LLMError, LLMProvider
from .factory import create_provider

__all__ = ["LLMError", "LLMProvider", "create_provider"]
