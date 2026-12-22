"""FastAPI application: ``uvicorn app.main:app`` (localhost only, there is no authentication)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.middleware import BodySizeLimitMiddleware
from app.api.routes import router
from app.deps import get_container
from app.retrieval.embedders import EmbedderError
from app.retrieval.store import StoreError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Build the components at startup so configuration errors show up immediately.
    app.dependency_overrides.get(get_container, get_container)()
    yield


app = FastAPI(title="docs-rag-assistant", lifespan=lifespan)
app.add_middleware(BodySizeLimitMiddleware)
# Added last, so it runs first. Blocks DNS rebinding: a web page cannot reach this API by name.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.include_router(router)


# The messages of these errors can hold absolute paths: log them, return a fixed text.
@app.exception_handler(StoreError)
def store_error(request: Request, exc: StoreError) -> JSONResponse:
    logger.error("index error", exc_info=exc)
    return JSONResponse({"detail": "index error; see the server log"}, status_code=500)


@app.exception_handler(EmbedderError)
def embedder_error(request: Request, exc: EmbedderError) -> JSONResponse:
    logger.error("embedder error", exc_info=exc)
    return JSONResponse({"detail": "embedder error; see the server log"}, status_code=500)


@app.exception_handler(RequestValidationError)
def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Without "input": it can be megabytes large or not encodable.
    errors = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
    for error in errors:
        error["loc"] = [
            p.encode("utf-8", "replace").decode() if isinstance(p, str) else p for p in error["loc"]
        ]
    return JSONResponse({"detail": errors}, status_code=422)
