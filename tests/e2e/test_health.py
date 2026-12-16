import asyncio
import inspect

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Message, Receive, Scope, Send

from portfolio_optimizer.infrastructure.settings import AppSettings
from portfolio_optimizer.main import app as default_app
from portfolio_optimizer.presentation.factory import create_app
from portfolio_optimizer.presentation.health import create_health_router
from portfolio_optimizer.presentation.middleware import (
    MaxBodySizeMiddleware,
    SecurityHeadersMiddleware,
)


def _assert_security_headers(headers: httpx.Headers) -> None:
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["referrer-policy"] == "no-referrer"


def test_health_returns_expected_payload_and_is_async(
    client: TestClient,
    test_settings: AppSettings,
) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    _assert_security_headers(response.headers)
    assert response.json() == {
        "status": "ok",
        "service": test_settings.app_name,
        "version": test_settings.app_version,
        "environment": test_settings.environment,
    }

    health_routes = [
        route
        for route in create_health_router(test_settings).routes
        if getattr(route, "path", None) == "/health"
    ]
    assert len(health_routes) == 1
    assert inspect.iscoroutinefunction(getattr(health_routes[0], "endpoint", None))


def test_default_main_app_health() -> None:
    with TestClient(default_app) as test_client:
        response = test_client.get("/health")

    assert response.status_code == 200
    _assert_security_headers(response.headers)
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == "0.1.0"


def test_unhandled_exception_returns_sanitized_500_with_security_headers() -> None:
    app = create_app(AppSettings(environment="test"))

    @app.get("/boom", include_in_schema=False)
    def boom() -> dict[str, str]:
        raise RuntimeError("secret database connection string")

    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get("/boom")

    assert response.status_code == 500
    _assert_security_headers(response.headers)
    assert response.json() == {
        "error": {
            "code": "internal_error",
            "details": {},
        }
    }
    assert "secret database connection string" not in response.text


def test_http_exceptions_use_unified_error_envelope_and_preserve_headers(
    client: TestClient,
) -> None:
    not_found_resp = client.get("/nonexistent-endpoint")
    assert not_found_resp.status_code == 404
    _assert_security_headers(not_found_resp.headers)
    assert not_found_resp.json() == {
        "error": {
            "code": "not_found",
            "details": {"detail": "Not Found"},
        }
    }

    method_not_allowed_resp = client.post("/health")
    assert method_not_allowed_resp.status_code == 405
    _assert_security_headers(method_not_allowed_resp.headers)
    assert "GET" in method_not_allowed_resp.headers["allow"]
    assert method_not_allowed_resp.json() == {
        "error": {
            "code": "method_not_allowed",
            "details": {"detail": "Method Not Allowed"},
        }
    }

    custom_app = create_app(AppSettings(environment="test"))

    @custom_app.get("/teapot", include_in_schema=False)
    def teapot() -> dict[str, str]:
        raise StarletteHTTPException(
            status_code=418,
            detail="I'm a teapot",
            headers={"X-Teapot": "short-and-stout"},
        )

    with TestClient(custom_app) as custom_client:
        teapot_resp = custom_client.get("/teapot")

    assert teapot_resp.status_code == 418
    _assert_security_headers(teapot_resp.headers)
    assert teapot_resp.headers["x-teapot"] == "short-and-stout"
    assert teapot_resp.json() == {
        "error": {
            "code": "http_error",
            "details": {"detail": "I'm a teapot"},
        }
    }


@pytest.mark.parametrize("invalid_limit", [0, -10, True])
def test_max_body_size_middleware_rejects_invalid_limit(invalid_limit: int) -> None:
    async def _noop_app(scope: Scope, receive: Receive, send: Send) -> None:
        return None

    with pytest.raises(ValueError, match="max_body_bytes"):
        MaxBodySizeMiddleware(_noop_app, max_body_bytes=invalid_limit)


def test_asgi_middlewares_handle_edge_protocol_messages() -> None:
    sent_messages: list[Message] = []

    async def _inner_app(scope: Scope, receive: Receive, send: Send) -> None:
        msg = await receive()
        assert msg["type"] == "http.disconnect"
        await send(
            {
                "type": "http.response.start",
                "status": 204,
                "headers": [(b"x-frame-options", b"SAMEORIGIN")],
            }
        )
        await send({"type": "http.response.body", "body": b""})

    guarded = SecurityHeadersMiddleware(MaxBodySizeMiddleware(_inner_app, max_body_bytes=128))

    async def _run_protocol_edges() -> None:
        # 1. Conflicting duplicate Content-Length headers rejected immediately as 413
        dup_sent: list[Message] = []

        async def _never_receive() -> Message:
            raise AssertionError("Body must not be read when Content-Length headers conflict")

        async def _collect_dup(message: Message) -> None:
            dup_sent.append(message)

        dup_scope: Scope = {
            "type": "http",
            "method": "POST",
            "path": "/optimize-portfolio",
            "headers": [(b"content-length", b"10"), (b"content-length", b"20")],
        }
        await guarded(dup_scope, _never_receive, _collect_dup)
        assert dup_sent[0]["status"] == 413

        # 2. Non-http.request message (http.disconnect) passes through limited_receive,
        # and pre-existing security header is preserved without duplication.
        async def _disconnect_receive() -> Message:
            return {"type": "http.disconnect"}

        async def _collect(message: Message) -> None:
            sent_messages.append(message)

        post_scope: Scope = {
            "type": "http",
            "method": "POST",
            "path": "/optimize-portfolio",
            "headers": [],
        }
        await guarded(post_scope, _disconnect_receive, _collect)

    asyncio.run(_run_protocol_edges())
    start_headers = list(sent_messages[0]["headers"])
    frame_headers = [v for k, v in start_headers if k.lower() == b"x-frame-options"]
    assert frame_headers == [b"SAMEORIGIN"]
    header_map = {k.lower(): v for k, v in start_headers}
    assert header_map[b"x-content-type-options"] == b"nosniff"
    assert header_map[b"referrer-policy"] == b"no-referrer"
