"""Top-k retrieval: embed the question and search a store snapshot."""

from __future__ import annotations

from app.models import ScoredChunk
from app.retrieval.embedders import Embedder
from app.retrieval.store import VectorStore


class Retriever:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def retrieve(self, store: VectorStore, question: str, k: int) -> list[ScoredChunk]:
        """Return up to ``k`` chunks of ``store``, best cosine similarity first."""
        if k <= 0 or store.n_chunks == 0:
            return []
        return store.search(self.embedder.embed([question])[0], k)
