"""LLM protocol and lazy-initialized Google Gemini client."""

from typing import Any, Protocol, runtime_checkable

from knowflow.core.logging import get_logger

logger = get_logger(__name__)


class LLMConfigurationError(RuntimeError):
    """Raised when LLM generation is invoked without required credentials."""


@runtime_checkable
class LLMClient(Protocol):
    """Interface for text generation providers."""

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion given system instructions and a user prompt."""
        ...


class GeminiClient:
    """Lazy-initialized wrapper around the official google-genai SDK."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.0,
    ) -> None:
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.model = model
        self.temperature = temperature
        self._client: Any = None

    def _get_client(self) -> Any:
        if not self._api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is required for answer generation. "
                "Set GEMINI_API_KEY in your environment or .env file."
            )
        if self._client is None:
            from google import genai

            logger.info("Initializing Gemini client", extra={"gemini_model": self.model})
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        from google.genai import types

        response = client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.temperature,
            ),
        )
        return (response.text or "").strip()
