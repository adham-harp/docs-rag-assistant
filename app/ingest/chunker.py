"""Deterministic, character-based chunking of markdown and plain text.

Algorithm
---------
1. The text is split into blocks: markdown heading lines (each its own block) and runs of
   lines separated by blank lines. Fenced code blocks (``` or ~~~, closed by the same marker) are
   never split on blank lines inside the fence.
2. A block longer than ``chunk_size`` is cut into pieces of at most ``chunk_size - overlap``
   chars, at a sentence end, else a line break, else a word boundary, else a hard cut.
3. Blocks and pieces are packed greedily into windows of at most ``chunk_size`` chars. A
   heading line starts a new chunk (no packing across sections, no overlap across sections).
4. Within a section, a new chunk starts with up to ``overlap`` trailing chars of the previous
   chunk, taken from a word boundary.

Offsets
-------
Every chunk is one contiguous slice of the document, so ``doc.text[start_char:end_char] ==
chunk.text`` always holds (``end_char`` is exclusive). Chunks never start or end with
whitespace. ``start_char`` of a chunk that carries overlap lies before the first new block, and
``chunk.heading`` is the nearest heading at the first new (non-overlap) block, ``""`` before the
first heading.

Only ATX headings (``# Title``) are recognised; setext headings (underlined with ``===`` or
``---``) are not detected. A code fence that is never closed is treated as plain text.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.ingest.markdown import code_fence_flags, heading
from app.models import Chunk, Document


@dataclass(frozen=True)
class _Piece:
    start: int
    end: int
    heading: str
    section_start: bool = False


def _split_blocks(text: str) -> list[_Piece]:
    """Split ``text`` into blocks with trimmed (non-whitespace) boundaries."""
    blocks: list[_Piece] = []
    current = ""
    block_start: int | None = None
    block_end = 0
    pos = 0

    def close() -> None:
        nonlocal block_start
        if block_start is not None:
            blocks.append(_Piece(block_start, block_end, current))
            block_start = None

    lines = text.split("\n")
    flags = code_fence_flags(lines)
    for line, in_fence in zip(lines, flags, strict=True):
        line_start = pos
        pos += len(line) + 1
        stripped = line.strip()
        if not stripped:
            if not in_fence:
                close()
            continue  # blank line inside a fence: keep the block open, do not extend it
        if not in_fence:
            h = heading(line)
            if h is not None:
                close()
                current = h[1]
                lead = len(line) - len(line.lstrip())
                blocks.append(
                    _Piece(line_start + lead, line_start + len(line.rstrip()), h[1], True)
                )
                continue
        if block_start is None:
            block_start = line_start + (len(line) - len(line.lstrip()))
        block_end = line_start + len(line.rstrip())
    close()
    return blocks


def _cut_point(text: str, start: int, end: int, limit: int) -> int:
    """Pick an exclusive cut position in (start, min(start + limit, end)] for a long span."""
    hard = start + limit
    if hard >= end:
        return end
    window_lo = start + max(1, limit // 2)
    # 1. sentence end: punctuation followed by whitespace
    for i in range(hard - 1, window_lo - 1, -1):
        if text[i] in ".!?" and text[i + 1].isspace():
            return i + 1
    # 2. line break, 3. any whitespace
    for i in range(hard, start, -1):
        if text[i] == "\n":
            return i
    for i in range(hard, start, -1):
        if text[i].isspace():
            return i
    return hard  # hard cut


def _split_long(text: str, block: _Piece, limit: int) -> list[_Piece]:
    pieces: list[_Piece] = []
    start = block.start
    first = True
    while start < block.end:
        cut = _cut_point(text, start, block.end, limit)
        end = cut
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:  # defensive, cannot happen for non-whitespace start
            end = cut
        pieces.append(_Piece(start, end, block.heading, block.section_start and first))
        first = False
        start = cut
        while start < block.end and text[start].isspace():
            start += 1
    return pieces


def _overlap_start(text: str, cs: int, ce: int, overlap: int) -> int | None:
    """Start of the overlap prefix for the chunk after [cs, ce), or None for no overlap."""
    if overlap <= 0:
        return None
    s = ce - overlap
    if s <= cs:
        return None
    while s < ce and not text[s - 1].isspace():
        s += 1
    while s < ce and text[s].isspace():
        s += 1
    return s if s < ce else None


def chunk_document(doc: Document, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Split ``doc.text`` into chunks of at most ``chunk_size`` chars (see module docstring)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    text = doc.text
    pieces: list[_Piece] = []
    for block in _split_blocks(text):
        if block.end - block.start > chunk_size:
            pieces.extend(_split_long(text, block, chunk_size - overlap))
        else:
            pieces.append(block)

    spans: list[tuple[int, int, str]] = []
    cur_start = cur_end = -1
    cur_heading = ""
    for piece in pieces:
        if cur_start >= 0:
            if piece.section_start or piece.end - cur_start > chunk_size:
                spans.append((cur_start, cur_end, cur_heading))
                new_start = None
                if not piece.section_start:
                    new_start = _overlap_start(text, cur_start, cur_end, overlap)
                if new_start is None or piece.end - new_start > chunk_size:
                    new_start = piece.start
                cur_start = new_start
                cur_end = piece.end
                cur_heading = piece.heading
            else:
                cur_end = piece.end
        else:
            cur_start, cur_end, cur_heading = piece.start, piece.end, piece.heading
    if cur_start >= 0:
        spans.append((cur_start, cur_end, cur_heading))

    return [
        Chunk(
            chunk_id=f"{doc.doc_id}:{i}",
            doc_id=doc.doc_id,
            index=i,
            text=text[s:e],
            heading=h,
            start_char=s,
            end_char=e,
        )
        for i, (s, e, h) in enumerate(spans)
    ]
