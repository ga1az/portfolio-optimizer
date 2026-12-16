import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from portfolio_optimizer.application.optimize_portfolio import OptimizePortfolio
from portfolio_optimizer.domain.result import Err, Ok
from portfolio_optimizer.presentation.error_mapper import map_domain_error


class OptimizePortfolioResponse(BaseModel):
    optimal_portfolio: dict[str, float]


class ErrorDetail(BaseModel):
    code: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorDetail


_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    413: {"model": ErrorResponse, "description": "Uploaded CSV exceeds size limit."},
    422: {"model": ErrorResponse, "description": "Invalid input, CSV, or infeasible constraints."},
    500: {"model": ErrorResponse, "description": "Unexpected internal error."},
    503: {
        "model": ErrorResponse,
        "description": "Server busy or solver timeout.",
        "headers": {"Retry-After": {"schema": {"type": "integer"}}},
    },
}


def create_portfolio_router(
    *,
    optimize_portfolio: OptimizePortfolio,
    max_csv_bytes: int,
    solve_semaphore: asyncio.Semaphore,
    max_concurrent_solves: int,
) -> APIRouter:
    router = APIRouter(tags=["portfolio"])

    @router.post(
        "/optimize-portfolio",
        response_model=OptimizePortfolioResponse,
        responses=_ERROR_RESPONSES,
        summary="Optimize portfolio weights",
        description=(
            "Maximizes expected return subject to annualized Wasserstein DRO-CVaR(95%) "
            "and per-asset weight caps."
        ),
    )
    async def optimize_portfolio_endpoint(
        file: Annotated[UploadFile, File(description="CSV of daily decimal returns.")],
        risk_level: Annotated[float, Form(description="Max annualized worst-case CVaR(95%).")],
        max_weight: Annotated[float, Form(description="Max weight per asset in (0, 1].")],
    ) -> OptimizePortfolioResponse | JSONResponse:
        if solve_semaphore.locked():
            await file.close()
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "2"},
                content={
                    "error": {
                        "code": "server_busy",
                        "details": {"max_concurrent_solves": max_concurrent_solves},
                    }
                },
            )

        await solve_semaphore.acquire()
        try:
            try:
                raw_csv = await file.read(max_csv_bytes + 1)
            finally:
                await file.close()

            result = await run_in_threadpool(
                optimize_portfolio.execute,
                raw_csv=raw_csv,
                risk_level=risk_level,
                max_weight=max_weight,
            )
        finally:
            solve_semaphore.release()

        match result:
            case Ok(portfolio):
                return OptimizePortfolioResponse(optimal_portfolio=dict(portfolio.weights))
            case Err(error):
                status_code, payload, headers = map_domain_error(error)
                return JSONResponse(
                    status_code=status_code,
                    content=payload,
                    headers=headers or None,
                )

    return router
