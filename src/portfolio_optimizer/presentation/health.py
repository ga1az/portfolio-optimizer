from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from portfolio_optimizer.infrastructure.settings import AppSettings


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str
    version: str
    environment: str


def create_health_router(settings: AppSettings) -> APIRouter:
    router = APIRouter(tags=["health"])

    @router.get("/health", response_model=HealthResponse, summary="Service health check")
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=settings.app_name,
            version=settings.app_version,
            environment=settings.environment,
        )

    return router
