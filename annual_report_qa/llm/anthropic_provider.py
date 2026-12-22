from __future__ import annotations

import anthropic

from .base import LLMProvider


class AnthropicProvider(LLMProvider):
    name = "Anthropic"

    def __init__(
        self,
        api_key: str,
        model: str,
        max_output_tokens: int,
        timeout: float,
        base_url: str | None = None,
    ) -> None:
        super().__init__(model, max_output_tokens)
        self._client = anthropic.Anthropic(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=3
        )

    def generate_json(self, *, system: str, prompt: str, schema: dict) -> str:
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_output_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )
        except anthropic.AuthenticationError as error:
            raise self._failure("the API key was rejected") from error
        except anthropic.RateLimitError as error:
            raise self._failure("rate limit or quota reached") from error
        except anthropic.APITimeoutError as error:
            raise self._failure("the request timed out") from error
        except anthropic.APIStatusError as error:
            raise self._failure(f"HTTP {error.status_code}: {error.message}") from error
        except anthropic.APIError as error:
            raise self._failure("could not be reached") from error

        if response.stop_reason == "refusal":
            raise self._failure("declined to answer")
        text = "".join(block.text for block in response.content if block.type == "text")
        if response.stop_reason != "end_turn" or not text:
            raise self._failure(f"incomplete reply ({response.stop_reason})")
        return text
