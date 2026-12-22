from __future__ import annotations

from google import genai
from google.genai import errors, types

from .base import LLMProvider

_RETRYABLE = [408, 429, 500, 502, 503, 504]


class GeminiProvider(LLMProvider):
    name = "Google Gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        max_output_tokens: int,
        timeout: float,
        base_url: str | None = None,
    ) -> None:
        super().__init__(model, max_output_tokens)
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                base_url=base_url,
                timeout=int(timeout * 1000),
                retry_options=types.HttpRetryOptions(attempts=4, http_status_codes=_RETRYABLE),
            ),
        )

    def generate_json(self, *, system: str, prompt: str, schema: dict) -> str:
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    max_output_tokens=self.max_output_tokens,
                    response_mime_type="application/json",
                    response_json_schema=schema,
                ),
            )
        except errors.APIError as error:
            raise self._failure(_describe(error)) from error
        except Exception as error:
            # The SDK lets transport errors through from whichever HTTP library it is using.
            raise self._failure(f"could not be reached ({type(error).__name__})") from error

        candidate = response.candidates[0] if response.candidates else None
        if candidate is None:
            raise self._failure("declined to answer")
        if candidate.finish_reason != types.FinishReason.STOP or not response.text:
            reason = candidate.finish_reason.name if candidate.finish_reason else "no text"
            raise self._failure(f"incomplete reply ({reason})")
        return response.text


def _describe(error: errors.APIError) -> str:
    if error.code in (401, 403) or "API key" in (error.message or ""):
        return "the API key was rejected"
    if error.code == 429:
        return "rate limit or quota reached"
    return f"HTTP {error.code}: {error.message}"
