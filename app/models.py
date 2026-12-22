"""Plain data classes shared by the ingest, index and API layers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Document:
    """A loaded document. ``text`` is only kept in memory, not in stored metadata."""

    doc_id: str
    title: str
    source: str
    license: str
    sha256: str
    n_chars: int
    ingested_at: str
    text: str = ""
    chunking: str = ""  # "size/overlap" used to chunk it

    def to_dict(self, include_text: bool = False) -> dict[str, Any]:
        """Return a JSON-friendly dict. The text is omitted unless ``include_text``."""
        data = asdict(self)
        if not include_text:
            del data["text"]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Document:
        return cls(
            doc_id=str(data["doc_id"]),
            title=str(data["title"]),
            source=str(data["source"]),
            license=str(data.get("license", "")),
            sha256=str(data["sha256"]),
            n_chars=int(data["n_chars"]),
            ingested_at=str(data["ingested_at"]),
            text=str(data.get("text", "")),
            chunking=str(data.get("chunking", "")),
        )


@dataclass(frozen=True)
class Chunk:
    """A slice of a document: ``chunk_id`` is ``"{doc_id}:{index}"``."""

    chunk_id: str
    doc_id: str
    index: int
    text: str
    heading: str
    start_char: int
    end_char: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            index=int(data["index"]),
            text=str(data["text"]),
            heading=str(data.get("heading", "")),
            start_char=int(data["start_char"]),
            end_char=int(data["end_char"]),
        )


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk returned by a vector search with its cosine similarity ``score``."""

    chunk: Chunk
    score: float
