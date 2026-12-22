from __future__ import annotations

import openai

from .base import LLMProvider


class OpenAIProvider(LLMProvider):
    name = "OpenAI"

    def __init__(
        self,
        api_key: str,
        model: str,
        max_output_tokens: int,
        timeout: float,
        base_url: str | None = None,
    ) -> None:
        super().__init__(model, max_output_tokens)
        self._client = openai.OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=3
        )

    def generate_json(self, *, system: str, prompt: str, schema: dict) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                max_completion_tokens=self.max_output_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "reply", "strict": True, "schema": schema},
                },
            )
        except openai.AuthenticationError as error:
            raise self._failure("the API key was rejected") from error
        except openai.RateLimitError as error:
            raise self._failure("rate limit or quota reached") from error
        except openai.APITimeoutError as error:
            raise self._failure("the request timed out") from error
        except openai.APIStatusError as error:
            raise self._failure(f"HTTP {error.status_code}: {error.message}") from error
        except openai.APIError as error:
            raise self._failure("could not be reached") from error

        choice = response.choices[0]
        if choice.message.refusal:
            raise self._failure("declined to answer")
        if choice.finish_reason != "stop" or not choice.message.content:
            raise self._failure(f"incomplete reply ({choice.finish_reason})")
        return choice.message.content
