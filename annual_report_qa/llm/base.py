"""The contract every provider adapter fulfils."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMError(Exception):
    """A provider call failed. The message is safe to show and never contains credentials."""


class LLMProvider(ABC):
    """Text in, JSON text out.

    The interface accepts strings only. That is intentional: there is no parameter through which a
    PDF, or a reference to an uploaded file, could reach a model.
    """

    def __init__(self, model: str, max_output_tokens: int) -> None:
        self.model = model
        self.max_output_tokens = max_output_tokens

    @property
    @abstractmethod
    def name(self) -> str:
        """Display name, such as "OpenAI"."""

    @abstractmethod
    def generate_json(self, *, system: str, prompt: str, schema: dict) -> str:
        """Return JSON text that conforms to `schema`, or raise LLMError.

        Implementations use the provider's native structured output, and must raise if the reply
        was refused or cut short: a truncated reply must never be mistaken for an answer.
        """

    def _failure(self, reason: str) -> LLMError:
        return LLMError(f"{self.name} ({self.model}): {reason}")
