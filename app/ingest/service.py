"""Ingest files and inline texts into the index."""

from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

from app.deps import Container
from app.ingest.chunker import chunk_document
from app.ingest.loaders import (
    SUPPORTED_EXTENSIONS,
    LoaderError,
    LoaderReadError,
    list_supported_files,
    load_file,
    make_inline_document,
)
from app.ingest.paths import is_gone, is_listed, on_disk_spelling, resolve_request_path
from app.models import Document
from app.retrieval.store import NumpyVectorStore

MAX_CHUNKS_PER_DOC = 5000
MAX_TOTAL_CHUNKS = 20_000
ALL_FILES = "*"


def _printable(text: str) -> str:
    """Make a filename safe for a JSON response (undecodable bytes become ``?``)."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _source_label(data_dir: str, rel: str) -> str:
    """``data/raw/x.md``; only the last folder name if ``data_dir`` is absolute."""
    base = PurePosixPath(Path(data_dir).as_posix())
    if base.is_absolute() or PureWindowsPath(data_dir).drive:
        base = PurePosixPath(base.name)
    return (base / rel).as_posix()


def _file_id(rel: str) -> str:
    return hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16]


def _stored_files(store: NumpyVectorStore, data_dir: str) -> list[tuple[str, str]]:
    """``(doc_id, rel)`` of the documents that were loaded from files (not inline ones)."""
    prefix = _source_label(data_dir, "x")[:-1]
    found = []
    for doc in store.documents():
        rel = doc.source.removeprefix(prefix)
        if doc.source.startswith(prefix) and doc.doc_id == _file_id(rel):
            found.append((doc.doc_id, rel))
    return found


def _is_missing(path: Path) -> bool:
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except (OSError, ValueError):
        return False
    return False


def _case_twin(store: NumpyVectorStore, data_dir: str, rel: str) -> tuple[str, str] | None:
    """``(doc_id, rel)`` of a stored file whose path differs from ``rel`` only in case."""
    for doc_id, other in _stored_files(store, data_dir):
        if other != rel and other.casefold() == rel.casefold():
            return doc_id, other
    return None


class _Run:
    def __init__(self, container: Container, store: NumpyVectorStore) -> None:
        self.container = container
        self.store = store
        self.changed = False
        self.ingested: list[dict] = []
        self.skipped: list[dict] = []

    def skip(self, path: str, reason: str) -> None:
        self.skipped.append({"path": path, "reason": reason})

    def add(self, document: Document, label: str) -> None:
        settings = self.container.settings
        chunking = f"{settings.chunk_size}/{settings.chunk_overlap}"
        document = dataclasses.replace(document, chunking=chunking)
        existing = self.store.get_document(document.doc_id)
        if existing is not None and (existing.sha256, existing.chunking) == (
            document.sha256,
            chunking,
        ):
            self.skip(label, "unchanged")
            return
        chunks = chunk_document(document, settings.chunk_size, settings.chunk_overlap)
        others = self.store.n_chunks - len(self.store.chunks_of(document.doc_id))
        reason = None
        if not chunks:
            reason = "no text"
        elif len(chunks) > MAX_CHUNKS_PER_DOC:
            reason = f"too many chunks ({len(chunks)} > {MAX_CHUNKS_PER_DOC})"
        elif others + len(chunks) > MAX_TOTAL_CHUNKS:
            reason = "index is full"
        if reason:
            # The old chunks no longer match the content, so they must not stay.
            self.remove(document.doc_id)
            self.skip(label, reason)
            return
        vectors = self.container.embedder.embed([c.text for c in chunks])
        self.store.add(document, chunks, vectors)
        self.changed = True
        self.ingested.append(
            {"doc_id": document.doc_id, "title": document.title, "chunks": len(chunks)}
        )

    def remove(self, doc_id: str) -> None:
        self.changed |= self.store.delete(doc_id)

    def prune(self) -> None:
        """Remove file documents whose file is gone. Inline documents stay."""
        data_dir = Path(self.container.settings.data_dir)
        if not data_dir.is_dir():
            return
        for doc_id, rel in _stored_files(self.store, self.container.settings.data_dir):
            if is_gone(data_dir, rel):
                self.remove(doc_id)
                self.skip(rel, "no longer on disk, removed from the index")

    def add_file(self, rel: str, label: str) -> None:
        data_dir = Path(self.container.settings.data_dir)
        if PurePosixPath(rel).suffix.lower() not in SUPPORTED_EXTENSIONS:
            self.skip(label, "unsupported extension")
            return
        try:
            rel.encode("utf-8")
        except UnicodeEncodeError:
            self.skip(label, "file name is not valid UTF-8")
            return
        if os.path.exists(data_dir / rel) and not is_listed(data_dir, rel):
            self.skip(label, "use the exact file name")
            return
        twin = _case_twin(self.store, self.container.settings.data_dir, rel)
        if twin is not None and is_listed(data_dir, twin[1]) and is_listed(data_dir, rel):
            self.skip(label, "differs only in letter case from an already ingested file")
            return
        try:
            document = load_file(data_dir, rel)
        except LoaderError as exc:
            # Old chunks must not outlive the content, unless the failure may be temporary.
            if not (isinstance(exc, LoaderReadError) and not _is_missing(data_dir / rel)):
                self.remove(_file_id(rel))
            self.skip(label, str(exc))
            return
        if twin is not None and not is_listed(data_dir, twin[1]):  # renamed on disk
            self.remove(twin[0])
        source = _source_label(self.container.settings.data_dir, rel)
        self.add(dataclasses.replace(document, source=source), label)


def _expand_paths(data_dir: Path, paths: list[str]) -> list[tuple[str, str]]:
    """``(rel, label)`` pairs without repeats. Raises ``PathError`` before anything is read."""
    checked = [(p, None if p == ALL_FILES else resolve_request_path(data_dir, p)) for p in paths]
    items: dict[str, str] = {}
    for given, rel in checked:
        if rel is None:
            for found, _ in list_supported_files(data_dir):
                items.setdefault(found, _printable(found))
        else:
            items.setdefault(on_disk_spelling(data_dir, rel), given)
    return list(items.items())


def ingest(container: Container, paths: list[str], documents: list[dict]) -> dict:
    """Add files and inline ``documents`` to the index and return the API response body.

    The work happens on a copy of the store, which replaces the live one only after it was saved.
    """
    files = _expand_paths(Path(container.settings.data_dir), paths)
    with container.index.lock:
        run = _Run(container, container.index.store.copy())
        if ALL_FILES in paths:
            run.prune()
        for rel, label in files:
            run.add_file(rel, label)
        for number, item in enumerate(documents):
            run.add(make_inline_document(**item), f"documents[{number}]")
        if run.changed:
            run.store.save(container.index.index_dir)
            container.index.store = run.store
        return {
            "ingested": run.ingested,
            "skipped": run.skipped,
            "total_documents": run.store.n_docs,
            "total_chunks": run.store.n_chunks,
        }
