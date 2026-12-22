"""Request body size limit (FastAPI has none of its own)."""

from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 10 * 1024 * 1024


class BodySizeLimitMiddleware:
    """Answer 413 for bodies above ``max_bytes``.

    ``Content-Length`` is checked first; the body is also counted while it is read, so chunked
    requests are limited too. At most ``max_bytes`` (plus one message) is buffered.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def reject(status: int, detail: str) -> None:
            await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)

        for name, value in scope["headers"]:
            if name.lower() == b"content-length":
                if not value.isdigit():
                    await reject(400, "invalid Content-Length")
                    return
                if int(value) > self.max_bytes:
                    await reject(413, "request body too large")
                    return

        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return  # client disconnected
            body += message.get("body", b"")
            if len(body) > self.max_bytes:
                await reject(413, "request body too large")
                return
            more = message.get("more_body", False)

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)
