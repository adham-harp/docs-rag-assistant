"""Text embedders: a deterministic hashing embedder and an optional sentence-transformers one.

All embedders return float32 arrays of shape ``[n, dim]`` whose rows are L2-normalised (the
hashing embedder returns an all-zero row for text without any word, which has cosine 0 with
everything).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from app.config import Settings

_WORD_RE = re.compile(r"\w+")


class EmbedderError(RuntimeError):
    """Raised when an embedder cannot be built or used (missing package, missing model)."""


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array ``[len(texts), dim]`` with L2-normalised rows."""
        ...

    @property
    def config(self) -> dict[str, Any]:
        """JSON-friendly settings that determine the vectors (stored in the index meta)."""
        ...


class HashEmbedder:
    """Signed feature hashing of lowercased word unigrams and bigrams.

    Stateless: no fitting, so adding documents never changes existing vectors. Uses
    ``hashlib.blake2b`` (not ``hash()``) so vectors are identical across processes and machines.
    Term weights are ``1 + ln(count)`` (sublinear tf), then the row is L2-normalised.
    """

    name = "hash"

    def __init__(self, dim: int = 1024) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim

    @property
    def config(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "features": "word unigrams+bigrams",
            "hash": "blake2b-8",
            "tf": "sublinear",
        }

    @staticmethod
    def _features(text: str) -> list[str]:
        words = _WORD_RE.findall(text.lower())
        return words + [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big")
        sign = -1.0 if h >> 63 else 1.0
        return (h & ((1 << 63) - 1)) % self.dim, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, count in Counter(self._features(text)).items():
                bucket, sign = self._bucket(feature)
                out[row, bucket] += sign * (1.0 + math.log(count))
            norm = float(np.linalg.norm(out[row]))
            if norm > 0.0:
                out[row] /= norm
        return out


class SentenceTransformerEmbedder:
    """Optional embedder backed by ``sentence-transformers`` (imported lazily)."""

    name = "st"

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbedderError(
                "EMBEDDING_BACKEND=st needs the 'sentence-transformers' package: "
                "pip install -r requirements-ml.txt"
            ) from exc
        try:
            self._model = SentenceTransformer(model_name, trust_remote_code=False)
        except Exception as exc:  # download/offline/invalid name errors vary by library version
            raise EmbedderError(
                f"could not load sentence-transformers model '{model_name}': {exc}"
            ) from exc
        dim = self._model.get_sentence_embedding_dimension()
        if not dim:
            raise EmbedderError(f"model '{model_name}' did not report an embedding size")
        self.model_name = model_name
        self.batch_size = batch_size
        self.dim = int(dim)

    @property
    def config(self) -> dict[str, Any]:
        return {"model": self.model_name, "dim": self.dim}

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)


def build_embedder(settings: Settings) -> Embedder:
    """Build the embedder chosen by ``EMBEDDING_BACKEND``. Never falls back silently."""
    if settings.embedding_backend == "hash":
        return HashEmbedder(settings.hash_dim)
    if settings.embedding_backend == "st":
        return SentenceTransformerEmbedder(settings.embedding_model)
    raise EmbedderError(f"unknown embedding backend: {settings.embedding_backend!r}")
