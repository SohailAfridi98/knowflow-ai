"""Application configuration backed by pydantic-settings."""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    database_url: str = "sqlite:///./storage/knowflow.db"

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

    @model_validator(mode="after")
    def _validate_chunking(self) -> "Settings":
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
