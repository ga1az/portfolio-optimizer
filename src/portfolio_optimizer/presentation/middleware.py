from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MULTIPART_OVERHEAD_BYTES = 65_536

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
)

SECURITY_HEADERS_MAP: dict[str, str] = {
    name.decode("latin-1"): value.decode("latin-1") for name, value in SECURITY_HEADERS
}


class _BodyTooLargeError(BaseException):
    def __init__(self, received_bytes: int) -> None:
        super().__init__(received_bytes)
        self.received_bytes = received_bytes


def _parse_content_length(headers: list[tuple[bytes, bytes]]) -> tuple[bool, int | str | None]:
    raw_values = [
        value.decode("latin-1").strip()
        for name, value in headers
        if name.lower() == b"content-length"
    ]
    if not raw_values:
        return True, None
    if len(set(raw_values)) > 1:
        return False, ", ".join(raw_values)
    raw_cl = raw_values[0]
    if not raw_cl.isascii() or not raw_cl.isdigit():
        return False, raw_cl
    return True, int(raw_cl)


class MaxBodySizeMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        if isinstance(max_body_bytes, bool) or max_body_bytes <= 0:
            raise ValueError("max_body_bytes must be a positive integer")
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method", "").upper() != "POST":
            await self.app(scope, receive, send)
            return

        is_valid, content_length = _parse_content_length(list(scope.get("headers", ())))
        if not is_valid or (
            isinstance(content_length, int) and content_length > self.max_body_bytes
        ):
            await self._send_413(scope, receive, send, received_bytes=content_length)
            return

        total_bytes = 0

        async def limited_receive() -> Message:
            nonlocal total_bytes
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                total_bytes += len(chunk)
                if total_bytes > self.max_body_bytes:
                    raise _BodyTooLargeError(received_bytes=total_bytes)
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLargeError as exc:
            await self._send_413(scope, receive, send, received_bytes=exc.received_bytes)

    async def _send_413(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        received_bytes: int | str | None,
    ) -> None:
        response = JSONResponse(
            status_code=413,
            content={
                "error": {
                    "code": "file_too_large",
                    "details": {
                        "max_bytes": self.max_body_bytes,
                        "received_bytes": received_bytes,
                    },
                }
            },
        )
        await response(scope, receive, send)


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", ()))
                existing = {name.lower() for name, _ in headers}
                for header_name, header_value in SECURITY_HEADERS:
                    if header_name not in existing:
                        headers.append((header_name, header_value))
                updated_message: Message = {**message, "headers": headers}
                await send(updated_message)
                return
            await send(message)

        await self.app(scope, receive, send_with_security_headers)
