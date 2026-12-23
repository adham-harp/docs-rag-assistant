"""Exact (brute-force cosine) vector store persisted to a versioned directory.

On-disk layout (see docs/PLAN.md section 5)::

    INDEX_DIR/CURRENT         one line, e.g. "v3": the active version
    INDEX_DIR/v3/meta.json    schema_version, embedder, dim, embedder_config, created_at, ...
    INDEX_DIR/v3/documents.json
    INDEX_DIR/v3/chunks.jsonl     row order == vectors row order
    INDEX_DIR/v3/vectors.npy      float32 [n_chunks, dim], loaded with allow_pickle=False

A save writes a new ``v{n+1}`` directory, swaps ``CURRENT`` with ``os.replace`` and then removes
older versions. If anything fails before the swap, the previous version stays active.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.models import Chunk, Document, ScoredChunk
from app.retrieval.bm25 import BM25

SCHEMA_VERSION = 1
_VERSION_RE = re.compile(r"v([0-9]{1,9})")


class StoreError(RuntimeError):
    """Base error for index problems (missing, corrupt, wrong schema)."""


class StoreMismatchError(StoreError):
    """The stored index was built with a different embedder or dimension."""


class VectorStore(Protocol):
    def add(self, document: Document, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    def delete(self, doc_id: str) -> bool: ...

    def search(self, query_vec: np.ndarray, k: int) -> list[ScoredChunk]: ...

    @property
    def n_docs(self) -> int: ...

    @property
    def n_chunks(self) -> int: ...


class NumpyVectorStore:
    def __init__(self, embedder: str, dim: int, embedder_config: dict[str, Any] | None = None):
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.embedder = embedder
        self.dim = dim
        self.embedder_config: dict[str, Any] = dict(embedder_config or {})
        self._documents: dict[str, Document] = {}
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        # Built on first use and dropped by add/delete; copy() and load() start without it.
        self._bm25: BM25 | None = None
        self._bm25_lock = threading.Lock()

    # ---- state -------------------------------------------------------------------------
    @property
    def n_docs(self) -> int:
        return len(self._documents)

    @property
    def n_chunks(self) -> int:
        return len(self._chunks)

    def documents(self) -> list[Document]:
        return list(self._documents.values())

    def get_document(self, doc_id: str) -> Document | None:
        return self._documents.get(doc_id)

    def chunks(self) -> list[Chunk]:
        """All chunks, in the row order of the vectors."""
        return list(self._chunks)

    def dense_scores(self, query_vec: np.ndarray) -> np.ndarray:
        """Cosine score of every chunk (row order), rounded as in ``search``."""
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"query vector has dim {q.shape[0]}, index has dim {self.dim}")
        return np.round((self._vectors @ q).astype(np.float64), 6)

    def bm25(self) -> BM25:
        """BM25 index over the chunk texts (row order), built once per change of the chunks."""
        with self._bm25_lock:
            if self._bm25 is None:
                self._bm25 = BM25([c.text for c in self._chunks])
            return self._bm25

    def chunks_of(self, doc_id: str) -> list[Chunk]:
        return [c for c in self._chunks if c.doc_id == doc_id]

    def copy(self) -> NumpyVectorStore:
        """Independent copy, so changes can be prepared while readers use this store."""
        new = type(self)(self.embedder, self.dim, self.embedder_config)
        new._documents = dict(self._documents)
        new._chunks = list(self._chunks)
        new._vectors = self._vectors.copy()
        return new

    # ---- mutation ----------------------------------------------------------------------
    def add(self, document: Document, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Add ``document`` and its chunks, replacing any existing chunks of the same doc_id."""
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape != (len(chunks), self.dim):
            raise ValueError(
                f"vectors must have shape ({len(chunks)}, {self.dim}), got {vectors.shape}"
            )
        if any(c.doc_id != document.doc_id for c in chunks):
            raise ValueError("every chunk must belong to the given document")
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chunk_id in chunks")
        vectors = vectors.astype(np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError("vectors must be finite (no NaN or inf)")
        self.delete(document.doc_id)
        self._documents[document.doc_id] = document
        self._chunks.extend(chunks)
        self._vectors = np.concatenate([self._vectors, vectors])
        self._bm25 = None

    def delete(self, doc_id: str) -> bool:
        """Remove a document and its chunks. Returns False if the document is unknown."""
        known = self._documents.pop(doc_id, None) is not None
        keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        if len(keep) != len(self._chunks):
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = self._vectors[keep]
            self._bm25 = None
        return known

    # ---- search ------------------------------------------------------------------------
    def search(self, query_vec: np.ndarray, k: int) -> list[ScoredChunk]:
        """Top ``k`` chunks by cosine similarity; ties are broken by ``chunk_id``."""
        if k <= 0 or not self._chunks:
            return []
        # Rounded in dense_scores so float noise (e.g. BLAS blocking) cannot reorder equal rows.
        scores = self.dense_scores(query_vec)
        order = sorted(
            range(len(self._chunks)), key=lambda i: (-float(scores[i]), self._chunks[i].chunk_id)
        )
        return [ScoredChunk(self._chunks[i], float(scores[i])) for i in order[:k]]

    # ---- persistence -------------------------------------------------------------------
    @staticmethod
    def current_version(index_dir: str | Path) -> str | None:
        pointer = Path(index_dir) / "CURRENT"
        if not pointer.is_file():
            return None
        try:
            name = pointer.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError as exc:
            raise StoreError(
                f"corrupt index pointer {pointer.name}: not valid UTF-8; rebuild the index"
            ) from exc
        if not _VERSION_RE.fullmatch(name):
            raise StoreError(
                f"corrupt index pointer {pointer.name}: {name[:40]!r}; rebuild the index"
            )
        return name

    def save(self, index_dir: str | Path) -> Path:
        """Write a new version directory, swap ``CURRENT`` atomically, remove old versions."""
        root = Path(index_dir)
        root.mkdir(parents=True, exist_ok=True)
        try:
            old = self.current_version(root)
        except StoreError:  # corrupt pointer: rebuild over it
            old = None
        existing = [int(m.group(1)) for p in root.iterdir() if (m := _VERSION_RE.fullmatch(p.name))]
        number = max([*existing, int(old[1:]) if old else 0]) + 1
        name = f"v{number}"
        target = root / name
        tmp_pointer = root / f"CURRENT.tmp-{os.getpid()}"
        target.mkdir()  # outside the try: never remove a directory this call did not create
        try:
            _write_text(
                target / "documents.json",
                json.dumps([d.to_dict() for d in self._documents.values()], indent=2),
            )
            _write_text(
                target / "chunks.jsonl",
                "".join(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in self._chunks),
            )
            with open(target / "vectors.npy", "wb") as fh:
                np.save(fh, np.ascontiguousarray(self._vectors, dtype=np.float32))
                fh.flush()
                os.fsync(fh.fileno())
            # Written last: a version directory with meta.json is complete.
            meta = {
                "schema_version": SCHEMA_VERSION,
                "embedder": self.embedder,
                "dim": self.dim,
                "embedder_config": self.embedder_config,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "n_docs": self.n_docs,
                "n_chunks": self.n_chunks,
            }
            _write_text(target / "meta.json", json.dumps(meta, indent=2))
            _write_text(tmp_pointer, name + "\n")
            os.replace(tmp_pointer, root / "CURRENT")
        except BaseException:
            tmp_pointer.unlink(missing_ok=True)
            # The swap may have happened before the exception: keep a version CURRENT names.
            if not _pointer_names(root, name):
                shutil.rmtree(target, ignore_errors=True)
            raise
        for path in root.iterdir():
            match = _VERSION_RE.fullmatch(path.name)
            if match and int(match.group(1)) < number and (path / "meta.json").is_file():
                shutil.rmtree(path, ignore_errors=True)
        return target

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        embedder: str,
        dim: int,
        embedder_config: dict[str, Any] | None = None,
    ) -> NumpyVectorStore:
        """Load the current version, refusing an index built by a different embedder.

        Raises ``StoreError`` if nothing is stored or the files are corrupt, and
        ``StoreMismatchError`` if embedder, dim or embedder config differ.
        """
        root = Path(index_dir)
        version = cls.current_version(root)
        if version is None:
            raise StoreError(f"no index found in '{root}'; ingest documents first")
        vdir = root / version
        try:
            meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("meta.json is not an object")
            if meta.get("schema_version") != SCHEMA_VERSION:
                raise StoreMismatchError(
                    f"index schema_version {meta.get('schema_version')!r} is not supported "
                    f"(expected {SCHEMA_VERSION}); rebuild the index"
                )
            stored = (meta["embedder"], int(meta["dim"]), meta.get("embedder_config", {}))
            wanted = (embedder, dim, dict(embedder_config or {}))
            if stored != wanted:
                raise StoreMismatchError(
                    f"index was built with embedder={stored[0]!r} dim={stored[1]} "
                    f"config={stored[2]}, but the configured embedder is {wanted[0]!r} "
                    f"dim={wanted[1]} config={wanted[2]}; rebuild the index"
                )
            docs_raw = json.loads((vdir / "documents.json").read_text(encoding="utf-8"))
            documents = [Document.from_dict(d) for d in docs_raw]
            chunks = [
                Chunk.from_dict(json.loads(line))
                for line in (vdir / "chunks.jsonl").read_text(encoding="utf-8").split("\n")
                if line.strip()
            ]
            vectors = np.load(vdir / "vectors.npy", allow_pickle=False)
        except StoreError:
            raise
        except Exception as exc:  # any parse/read failure means a corrupt index
            raise StoreError(
                f"index '{version}' in '{root}' is missing or corrupt ({type(exc).__name__}: "
                f"{exc}); rebuild the index"
            ) from exc

        if not isinstance(vectors, np.ndarray):
            raise StoreError(
                f"index '{version}' is corrupt: vectors.npy is not a single array; "
                "rebuild the index"
            )
        if vectors.dtype != np.float32 or vectors.shape != (len(chunks), dim):
            raise StoreError(
                f"index '{version}' is corrupt: vectors {vectors.dtype}{vectors.shape} do not "
                f"match {len(chunks)} chunks x dim {dim}; rebuild the index"
            )
        if not np.isfinite(vectors).all():
            raise StoreError(
                f"index '{version}' is corrupt: non-finite vector values; rebuild the index"
            )
        if meta.get("n_chunks") != len(chunks) or meta.get("n_docs") != len(documents):
            raise StoreError(f"index '{version}' is corrupt: meta counts do not match the data")
        doc_ids = {d.doc_id for d in documents}
        if len(doc_ids) != len(documents) or any(c.doc_id not in doc_ids for c in chunks):
            raise StoreError(f"index '{version}' is corrupt: chunks and documents disagree")
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise StoreError(f"index '{version}' is corrupt: duplicate chunk ids")

        store = cls(embedder, dim, embedder_config)
        store._documents = {d.doc_id: d for d in documents}
        store._chunks = chunks
        store._vectors = vectors
        return store


def _pointer_names(root: Path, name: str) -> bool:
    """True if ``CURRENT`` names ``name``, or cannot be read (then keep the data)."""
    try:
        return (root / "CURRENT").read_text(encoding="utf-8").strip() == name
    except FileNotFoundError:
        return False
    except (OSError, UnicodeDecodeError):
        return True


def _write_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
