from fastapi import APIRouter
from fastapi.responses import HTMLResponse
from scalar_fastapi import get_scalar_api_reference


def create_docs_router(title: str, openapi_url: str) -> APIRouter:
    router = APIRouter()

    @router.get("/docs", include_in_schema=False)
    def scalar_docs() -> HTMLResponse:
        return get_scalar_api_reference(
            openapi_url=openapi_url,
            title=title,
        )

    return router
