"""Application configuration backed by pydantic-settings."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://localhost:3000",
    "http://localhost:8501",
)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "KnowFlow AI"
    app_env: str = "development"
    debug: bool = False

    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    qdrant_path: str = "./storage/qdrant"
    qdrant_url: str | None = Field(default=None)
    database_url: str = "sqlite:///./storage/knowflow.db"
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_CORS_ORIGINS)
    )
    frontend_dist_dir: str | None = Field(default=None)
    auto_seed_sample_corpus: bool = False

    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=80, ge=0)
    retrieval_top_k: int = Field(default=5, gt=0)

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        """Treat blank environment variables (e.g. GEMINI_API_KEY=) as unset."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("qdrant_url", "frontend_dist_dir", mode="before")
    @classmethod
    def _empty_optional_str_to_none(cls, value: object) -> object:
        """Treat blank optional string env vars (e.g. QDRANT_URL=) as unset."""
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        """Support empty string (defaults), comma-separated string, or JSON array."""
        if value is None:
            return list(DEFAULT_CORS_ORIGINS)
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return list(DEFAULT_CORS_ORIGINS)
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    cleaned = [str(item).strip() for item in parsed if str(item).strip()]
                    return cleaned or list(DEFAULT_CORS_ORIGINS)
            cleaned = [item.strip() for item in stripped.split(",") if item.strip()]
            return cleaned or list(DEFAULT_CORS_ORIGINS)
        if isinstance(value, (list, tuple)):
            cleaned = [str(item).strip() for item in value if str(item).strip()]
            return cleaned or list(DEFAULT_CORS_ORIGINS)
        raise ValueError("cors_origins must be a list of origins or comma-separated string")

    @model_validator(mode="after")
    def _validate_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        return self

    def secret_values(self) -> list[str]:
        """Return configured raw secret strings for log redaction."""
        secrets: list[str] = []
        if self.gemini_api_key is not None:
            raw = self.gemini_api_key.get_secret_value()
            if raw:
                secrets.append(raw)
        return secrets


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
