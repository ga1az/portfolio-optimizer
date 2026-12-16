import asyncio
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from portfolio_optimizer.application.optimize_portfolio import OptimizePortfolio
from portfolio_optimizer.infrastructure.csv_returns_parser import CsvReturnsParser
from portfolio_optimizer.infrastructure.optimizers.wasserstein_dro_cvar import (
    WassersteinDROCVaROptimizer,
)
from portfolio_optimizer.infrastructure.settings import AppSettings
from portfolio_optimizer.presentation.docs import create_docs_router
from portfolio_optimizer.presentation.error_mapper import (
    map_http_exception,
    map_request_validation_error,
)
from portfolio_optimizer.presentation.health import create_health_router
from portfolio_optimizer.presentation.middleware import (
    MULTIPART_OVERHEAD_BYTES,
    SECURITY_HEADERS_MAP,
    MaxBodySizeMiddleware,
    SecurityHeadersMiddleware,
)
from portfolio_optimizer.presentation.portfolio import create_portfolio_router

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"

_API_DESCRIPTION = "Long-only portfolio optimization using Wasserstein DRO-CVaR (95%)."


def create_app(settings: AppSettings | None = None) -> FastAPI:
    resolved_settings = settings or AppSettings()
    logging.getLogger("portfolio_optimizer").setLevel(resolved_settings.log_level.upper())
    openapi_url = "/openapi.json"

    app = FastAPI(
        title=resolved_settings.app_name,
        description=_API_DESCRIPTION,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        docs_url=None,
        redoc_url=None,
        openapi_url=openapi_url,
    )
    app.state.settings = resolved_settings
    app.add_middleware(
        MaxBodySizeMiddleware,
        max_body_bytes=resolved_settings.max_csv_bytes + MULTIPART_OVERHEAD_BYTES,
    )
    app.add_middleware(SecurityHeadersMiddleware)

    parser = CsvReturnsParser(
        max_csv_bytes=resolved_settings.max_csv_bytes,
        max_rows=resolved_settings.max_csv_rows,
        max_assets=resolved_settings.max_csv_assets,
    )
    optimizer = WassersteinDROCVaROptimizer(
        alpha=resolved_settings.cvar_alpha,
        epsilon_multiplier=resolved_settings.wasserstein_epsilon_multiplier,
        time_limit_seconds=resolved_settings.solver_time_limit_seconds,
    )
    optimize_portfolio = OptimizePortfolio(parser=parser, optimizer=optimizer)
    solve_semaphore = asyncio.BoundedSemaphore(resolved_settings.max_concurrent_solves)

    app.include_router(create_health_router(resolved_settings))
    app.include_router(
        create_portfolio_router(
            optimize_portfolio=optimize_portfolio,
            max_csv_bytes=resolved_settings.max_csv_bytes,
            solve_semaphore=solve_semaphore,
            max_concurrent_solves=resolved_settings.max_concurrent_solves,
        )
    )
    app.include_router(
        create_docs_router(
            title=resolved_settings.app_name,
            openapi_url=openapi_url,
        )
    )
    app.frontend("/", directory=_STATIC_DIR, fallback=None)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        status_code, payload = map_http_exception(exc.status_code, exc.detail)
        merged_headers = {**(exc.headers or {}), **SECURITY_HEADERS_MAP}
        return JSONResponse(status_code=status_code, content=payload, headers=merged_headers)

    @app.exception_handler(RequestValidationError)
    async def request_validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        status_code, payload = map_request_validation_error(exc.errors())
        return JSONResponse(status_code=status_code, content=payload)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            headers=SECURITY_HEADERS_MAP,
            content={
                "error": {
                    "code": "internal_error",
                    "details": {},
                }
            },
        )

    return app
