"""The ``/health``, ``/ingest`` and ``/ask`` endpoints."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas import (
    AskRequest,
    AskResponse,
    BackendInfo,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    Source,
)
from app.deps import Container, get_container
from app.ingest.loaders import MAX_TEXT_CHARS
from app.ingest.paths import PathError
from app.ingest.service import ingest

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_TEXT_BYTES = MAX_TEXT_CHARS  # "2 MB text per document", counted as UTF-8 bytes
SNIPPET_CHARS = 300
UNAVAILABLE = "the index could not be loaded; delete or rebuild it, then restart the server"

Components = Annotated[Container, Depends(get_container)]


def _require_index(container: Container) -> None:
    if container.index.load_failed:
        raise HTTPException(503, UNAVAILABLE)


@router.get("/health", response_model=HealthResponse)
def health(container: Components) -> HealthResponse:
    store = container.index.store
    return HealthResponse(
        status="degraded" if container.index.load_failed else "ok",
        embedder=container.embedder.name,
        llm=container.backend.name,
        documents=store.n_docs,
        chunks=store.n_chunks,
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest_route(request: IngestRequest, container: Components) -> dict:
    _require_index(container)
    for number, document in enumerate(request.documents):
        if len(document.text.encode("utf-8")) > MAX_TEXT_BYTES:
            raise HTTPException(413, f"documents[{number}].text is larger than 2 MB")
    try:
        return ingest(container, request.paths, [d.model_dump() for d in request.documents])
    except PathError as exc:
        raise HTTPException(400, str(exc)) from None
    except OSError:
        logger.exception("ingest failed on a file system error")
        raise HTTPException(500, "could not update the index; see the server log") from None


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, container: Components) -> AskResponse:
    _require_index(container)
    store = container.index.store  # one snapshot for the whole request
    if store.n_chunks == 0:
        raise HTTPException(409, "index is empty, call /ingest first")
    k = request.top_k or container.settings.top_k
    found = container.retriever.retrieve(store, request.question, k)
    answer = container.backend.answer(request.question, found)
    sources = []
    for rank, scored in enumerate(answer.sources, start=1):
        document = store.get_document(scored.chunk.doc_id)
        sources.append(
            Source(
                rank=rank,
                doc_id=scored.chunk.doc_id,
                title=document.title,
                source=document.source,
                chunk_id=scored.chunk.chunk_id,
                score=round(scored.score, 4),
                snippet=scored.chunk.text[:SNIPPET_CHARS],
            )
        )
    return AskResponse(
        answer=answer.text,
        sources=sources,
        backend=BackendInfo(
            embedder=container.embedder.name,
            llm=container.backend.name,
            fallback=answer.fallback,
        ),
    )
