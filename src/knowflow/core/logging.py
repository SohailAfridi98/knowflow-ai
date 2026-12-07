"""Structured JSON logging with automatic secret redaction."""

import json
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import SecretStr

REDACTED = "[REDACTED]"

_SENSITIVE_KEY_MARKERS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "token",
    "authorization",
    "cookie",
    "credential",
    "private_key",
)

_STANDARD_LOG_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return any(marker in normalized for marker in _SENSITIVE_KEY_MARKERS)


def _mask_text(text: str, secret_values: Sequence[str]) -> str:
    masked = text
    for secret in secret_values:
        if secret and secret in masked:
            masked = masked.replace(secret, REDACTED)
    return masked


def _sanitize_value(value: Any, secret_values: Sequence[str]) -> Any:
    if isinstance(value, SecretStr):
        return REDACTED
    if isinstance(value, str):
        return _mask_text(value, secret_values)
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = REDACTED
            else:
                sanitized[key_str] = _sanitize_value(v, secret_values)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, secret_values) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _mask_text(str(value), secret_values)


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON while redacting secrets."""

    def __init__(self, secret_values: Sequence[str] | None = None) -> None:
        super().__init__()
        self._secret_values: tuple[str, ...] = tuple(
            s for s in (secret_values or ()) if isinstance(s, str) and s
        )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": _mask_text(record.getMessage(), self._secret_values),
        }

        for key, value in record.__dict__.items():
            if key in _STANDARD_LOG_RECORD_ATTRS or key.startswith("_"):
                continue
            if _is_sensitive_key(key):
                payload[key] = REDACTED
            else:
                payload[key] = _sanitize_value(value, self._secret_values)

        if record.exc_info:
            payload["exception"] = _mask_text(
                self.formatException(record.exc_info),
                self._secret_values,
            )

        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(
    level: str | int = "INFO",
    *,
    secret_values: Sequence[str] | None = None,
) -> None:
    """Configure root structured JSON logging."""
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(StructuredJsonFormatter(secret_values=secret_values))

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
