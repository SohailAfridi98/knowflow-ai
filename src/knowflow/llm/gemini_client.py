"""LLM protocol and lazy-initialized Google Gemini client with transient retry backoff."""

from __future__ import annotations

import re
import time
from typing import Any, Protocol, runtime_checkable

from knowflow.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_BACKOFF_SCHEDULE: tuple[float, ...] = (5.0, 15.0, 30.0)
_TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({429, 503})
_RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry\s+(?:in|after)\s+)(\d+(?:\.\d+)?)\s*s?",
    re.IGNORECASE,
)


class LLMConfigurationError(RuntimeError):
    """Raised when LLM generation is invoked without required credentials."""


@runtime_checkable
class LLMClient(Protocol):
    """Interface for text generation providers."""

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion given system instructions and a user prompt."""
        ...


def _is_transient_api_error(exc: Exception) -> bool:
    """Detect transient 429 (RESOURCE_EXHAUSTED) and 503 (Service Unavailable) errors."""
    for attr in ("code", "status_code"):
        code = getattr(exc, attr, None)
        if isinstance(code, int) and code in _TRANSIENT_STATUS_CODES:
            return True

    message = str(exc)
    upper = message.upper()
    return (
        "429" in message
        or "RESOURCE_EXHAUSTED" in upper
        or "503" in message
        or "SERVICE UNAVAILABLE" in upper
        or "UNAVAILABLE" in upper
    )


def _resolve_retry_delay(exc: Exception, *, default_delay: float) -> float:
    """Extract an explicit retry delay from the error text if present, else use backoff."""
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        try:
            parsed = float(match.group(1))
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return default_delay


class GeminiClient:
    """Lazy-initialized wrapper around the official google-genai SDK with bounded retries."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        temperature: float = 0.0,
        max_retries: int = 3,
        backoff_schedule: tuple[float, ...] = DEFAULT_BACKOFF_SCHEDULE,
    ) -> None:
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.model = model
        self.temperature = temperature
        self.max_retries = max(0, max_retries)
        self.backoff_schedule = backoff_schedule or DEFAULT_BACKOFF_SCHEDULE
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

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
        )

        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                return (response.text or "").strip()
            except Exception as exc:
                if not _is_transient_api_error(exc) or attempt >= self.max_retries:
                    raise

                schedule_idx = min(attempt, len(self.backoff_schedule) - 1)
                delay = _resolve_retry_delay(
                    exc,
                    default_delay=self.backoff_schedule[schedule_idx],
                )
                logger.warning(
                    "Transient Gemini API error; backing off before retry",
                    extra={
                        "attempt": attempt + 1,
                        "max_retries": self.max_retries,
                        "delay_seconds": delay,
                        "error_type": type(exc).__name__,
                    },
                )
                time.sleep(delay)

        raise RuntimeError("Unreachable retry loop termination")
