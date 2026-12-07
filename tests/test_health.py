"""Tests for health endpoint, configuration loading, and structured logging."""

import json
import logging

from fastapi.testclient import TestClient
from pytest import MonkeyPatch

from knowflow.api.main import app, create_app
from knowflow.core.config import Settings
from knowflow.core.logging import REDACTED, StructuredJsonFormatter


def test_health_endpoint_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["app_name"], str) and body["app_name"]
    assert isinstance(body["environment"], str) and body["environment"]


def test_health_endpoint_reflects_injected_settings() -> None:
    custom_settings = Settings(
        _env_file=None,
        app_name="KnowFlow Test",
        app_env="testing",
        debug=False,
    )
    test_app = create_app(settings=custom_settings)

    with TestClient(test_app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app_name": "KnowFlow Test",
        "environment": "testing",
    }


def test_settings_load_without_gemini_api_key(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.gemini_api_key is None

    monkeypatch.setenv("GEMINI_API_KEY", "")
    settings_empty = Settings(_env_file=None)
    assert settings_empty.gemini_api_key is None


def test_structured_logging_redacts_secrets() -> None:
    secret_value = "super-secret-gemini-key-12345"
    formatter = StructuredJsonFormatter(secret_values=[secret_value])

    record = logging.LogRecord(
        name="knowflow.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=f"Request failed with key={secret_value}",
        args=(),
        exc_info=None,
    )
    record.gemini_api_key = secret_value
    record.request_context = {
        "user": "analyst",
        "authorization": "Bearer top-secret-token",
        "note": f"leaked {secret_value}",
    }

    parsed = json.loads(formatter.format(record))

    assert secret_value not in parsed["message"]
    assert REDACTED in parsed["message"]
    assert parsed["gemini_api_key"] == REDACTED
    assert parsed["request_context"]["user"] == "analyst"
    assert parsed["request_context"]["authorization"] == REDACTED
    assert secret_value not in parsed["request_context"]["note"]
    assert REDACTED in parsed["request_context"]["note"]
