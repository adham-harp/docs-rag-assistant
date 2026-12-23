"""Top-k retrieval: embed the question and search a store snapshot.

Modes (``RETRIEVAL_MODE``):

* ``dense`` (default): cosine similarity of the embeddings, as always.
* ``bm25``: chunks with at least one shared non-stopword term, ordered by BM25.
* ``hybrid``: reciprocal rank fusion (k=60) of the full dense ranking and the BM25 ranking.

Score semantics: ``ScoredChunk.score`` is ALWAYS the dense cosine similarity of the chunk, whatever
the mode. BM25 and RRF values are not comparable with it or between questions, so they only decide
the order. The per-chunk abstain rule of the answer backend (``score > MIN_SCORE`` plus a shared
non-stopword token in a sentence) is unchanged in every mode.

What differs by mode is WHICH chunks are chosen, so abstain outcomes can differ too: on the eval
set the unanswerable questions abstained 1/5 in dense mode and 0/5 in bm25 and hybrid mode. In
bm25 mode fewer than ``k`` usable chunks may be returned, because a chunk ranked high by BM25 can
have a tiny dense score and is discarded later by the ``MIN_SCORE`` filter. Sources may therefore
not be in descending score order, since the order comes from BM25 or RRF, not from the score.
"""

from __future__ import annotations

from app.models import ScoredChunk
from app.retrieval.embedders import Embedder
from app.retrieval.store import NumpyVectorStore, VectorStore

MODES = ("dense", "bm25", "hybrid")
RRF_K = 60


class Retriever:
    def __init__(self, embedder: Embedder, mode: str = "dense") -> None:
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}; use one of {', '.join(MODES)}")
        self.embedder = embedder
        self.mode = mode

    def retrieve(self, store: VectorStore, question: str, k: int) -> list[ScoredChunk]:
        """Return up to ``k`` chunks of ``store``, best first (see the module docstring)."""
        if k <= 0 or store.n_chunks == 0:
            return []
        query = self.embedder.embed([question])[0]
        if self.mode == "dense":
            return store.search(query, k)
        if not isinstance(store, NumpyVectorStore):
            raise TypeError("bm25 and hybrid retrieval need a NumpyVectorStore")
        chunks = store.chunks()
        dense = [float(s) for s in store.dense_scores(query)]
        lexical = store.bm25().scores(question)
        ids = [c.chunk_id for c in chunks]
        # Ties are broken by chunk_id, so the order is deterministic.
        lex_rank = sorted(
            (i for i in range(len(chunks)) if lexical[i] > 0), key=lambda i: (-lexical[i], ids[i])
        )
        if self.mode == "bm25":
            order = lex_rank
        else:
            dense_rank = sorted(range(len(chunks)), key=lambda i: (-dense[i], ids[i]))
            fused = [0.0] * len(chunks)
            for ranking in (dense_rank, lex_rank):
                for position, i in enumerate(ranking, start=1):
                    fused[i] += 1.0 / (RRF_K + position)
            order = sorted(range(len(chunks)), key=lambda i: (-round(fused[i], 12), ids[i]))
        return [ScoredChunk(chunks[i], dense[i]) for i in order[:k]]
