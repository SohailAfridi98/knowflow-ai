"""FastAPI application entrypoint for KnowFlow AI."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from knowflow import __version__
from knowflow.core.config import Settings, get_settings
from knowflow.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


class HealthResponse(BaseModel):
    """Response schema for the service health check."""

    status: str
    app_name: str
    environment: str


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    active_settings = settings or get_settings()
    configure_logging(
        level="DEBUG" if active_settings.debug else "INFO",
        secret_values=active_settings.secret_values(),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting application",
            extra={
                "app_name": active_settings.app_name,
                "environment": active_settings.app_env,
                "debug": active_settings.debug,
            },
        )
        yield
        logger.info(
            "Shutting down application",
            extra={
                "app_name": active_settings.app_name,
                "environment": active_settings.app_env,
            },
        )

    application = FastAPI(
        title=active_settings.app_name,
        version=__version__,
        debug=active_settings.debug,
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app_name=active_settings.app_name,
            environment=active_settings.app_env,
        )

    return application


app = create_app()
