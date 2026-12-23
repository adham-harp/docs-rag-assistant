"""Build the application components once and hand them to the routes.

Tests replace ``get_container`` through ``app.dependency_overrides``.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import Settings, get_settings
from app.llm.backends import AnswerBackend, build_backend
from app.retrieval.embedders import Embedder, build_embedder
from app.retrieval.retriever import Retriever
from app.retrieval.store import NumpyVectorStore, StoreError

logger = logging.getLogger(__name__)


class IndexState:
    """The in-memory snapshot of the index.

    ``store`` is never changed in place: an ingest holds ``lock``, changes a copy, saves it and
    then assigns the copy to ``store``. If an existing index cannot be loaded, ``load_failed`` is
    set and nothing may be served from or written to it.
    """

    def __init__(self, index_dir: str | Path, embedder: Embedder) -> None:
        self.index_dir = Path(index_dir)
        self.lock = threading.Lock()
        self.load_failed = False
        self.store = NumpyVectorStore(embedder.name, embedder.dim, embedder.config)
        try:
            if NumpyVectorStore.current_version(self.index_dir) is not None:
                self.store = NumpyVectorStore.load(
                    self.index_dir, embedder.name, embedder.dim, embedder.config
                )
            elif any(self.index_dir.glob("v*/meta.json")):
                raise StoreError("index versions exist but the CURRENT pointer is missing")
        except (StoreError, OSError):
            logger.exception("could not load the index; /ingest and /ask are disabled")
            self.load_failed = True


@dataclass
class Container:
    settings: Settings
    embedder: Embedder
    index: IndexState
    retriever: Retriever
    backend: AnswerBackend


def build_container(settings: Settings) -> Container:
    embedder = build_embedder(settings)
    return Container(
        settings=settings,
        embedder=embedder,
        index=IndexState(settings.index_dir, embedder),
        retriever=Retriever(embedder, settings.retrieval_mode),
        backend=build_backend(settings),
    )


@lru_cache(maxsize=1)
def get_container() -> Container:
    return build_container(get_settings())
