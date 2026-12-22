"""Load .md, .txt and text-based .pdf files into :class:`Document` objects.

Error messages never contain absolute paths, only the relative POSIX path given by the caller.
"""

from __future__ import annotations

import hashlib
import os
import stat
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath

from app.ingest.markdown import first_h1
from app.models import Document

SUPPORTED_EXTENSIONS = (".md", ".txt", ".pdf")
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 2 * 1024 * 1024
MAX_TITLE_CHARS = 300
MAX_PDF_PAGES = 500
MAX_PDF_SECONDS = 30.0
# Decompression limits handed to pypdf (bytes) so a small "PDF bomb" cannot exhaust memory/time.
PDF_MAX_OUTPUT_BYTES = 10_000_000
PDF_MAX_DECLARED_STREAM_BYTES = 20_000_000
_READ_CHUNK = 1024 * 1024


class LoaderError(ValueError):
    """Any loader failure. Messages hold only the relative POSIX path, never an absolute one."""


class LoaderReadError(LoaderError):
    """The operating system could not read the file; this may be temporary."""


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalise_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_pdf(raw: bytes, rel_posix: str) -> str:
    import pypdf

    started = time.monotonic()
    try:
        with pypdf.apply_configuration(
            zlib_maximum_output_length=PDF_MAX_OUTPUT_BYTES,
            lzw_maximum_output_length=PDF_MAX_OUTPUT_BYTES,
            run_length_maximum_output_length=PDF_MAX_OUTPUT_BYTES,
            array_based_stream_maximum_output_length=PDF_MAX_OUTPUT_BYTES,
            jbig2_maximum_output_length=PDF_MAX_OUTPUT_BYTES,
            image_maximum_buffer_size=PDF_MAX_OUTPUT_BYTES,
            maximum_declared_stream_length=PDF_MAX_DECLARED_STREAM_BYTES,
        ):
            reader = pypdf.PdfReader(BytesIO(raw))
            n_pages = len(reader.pages)
            if n_pages > MAX_PDF_PAGES:
                raise LoaderError(
                    f"PDF has too many pages ({n_pages} > {MAX_PDF_PAGES}): {rel_posix}"
                )
            parts: list[str] = []
            total = 0
            for page in reader.pages:
                if time.monotonic() - started > MAX_PDF_SECONDS:
                    raise LoaderError(f"PDF took too long to parse: {rel_posix}")
                # extract_text() swallows decoding errors; call this first so a stream that
                # exceeds the decompression limits fails loudly instead of yielding no text.
                page.get_contents()
                part = (page.extract_text() or "").strip()
                total += len(part)
                if total > MAX_TEXT_CHARS:
                    raise LoaderError(
                        f"text too large (more than {MAX_TEXT_CHARS} chars): {rel_posix}"
                    )
                if part:
                    parts.append(part)
    except LoaderError:
        raise
    except Exception as exc:  # pypdf raises many exception types on broken files
        raise LoaderError(f"failed to parse PDF: {rel_posix} ({type(exc).__name__})") from None
    return "\n\n".join(parts)


def _check_rel_posix(rel_posix: str) -> None:
    if not isinstance(rel_posix, str) or not rel_posix:
        raise LoaderError("invalid path: empty")
    if "\\" in rel_posix or "\0" in rel_posix:
        raise LoaderError(f"invalid path (backslash or NUL not allowed): {rel_posix!r}")
    if rel_posix.startswith("/") or PureWindowsPath(rel_posix).drive:
        raise LoaderError(f"invalid path (must be relative): {rel_posix}")
    if ".." in PurePosixPath(rel_posix).parts:
        raise LoaderError(f"invalid path (parent reference not allowed): {rel_posix}")


def _read_regular_file(target: Path, rel_posix: str) -> bytes:
    """Open ``target`` once, check it is a regular file within the size limit, read it."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(target, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise LoaderError(f"not a regular file: {rel_posix}")
        if st.st_size > MAX_FILE_BYTES:
            raise LoaderError(
                f"file too large ({st.st_size} bytes > {MAX_FILE_BYTES}): {rel_posix}"
            )
        limit = MAX_FILE_BYTES + 1
        chunks: list[bytes] = []
        remaining = limit
        while remaining > 0:
            block = os.read(fd, min(_READ_CHUNK, remaining))
            if not block:
                break
            chunks.append(block)
            remaining -= len(block)
        raw = b"".join(chunks)
    finally:
        os.close(fd)
    if len(raw) > MAX_FILE_BYTES:
        raise LoaderError(f"file too large (> {MAX_FILE_BYTES} bytes): {rel_posix}")
    return raw


def load_file(data_dir: Path, rel_posix: str) -> Document:
    """Load one file. ``rel_posix`` is its POSIX path relative to ``data_dir``.

    The resolved target must stay inside ``data_dir`` and be a regular file. All failures raise
    :class:`LoaderError` with a message that holds only ``rel_posix``.
    """
    _check_rel_posix(rel_posix)
    ext = PurePosixPath(rel_posix).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise LoaderError(f"unsupported extension: {rel_posix}")
    try:
        root = Path(data_dir).resolve()
        target = (root / rel_posix).resolve()
        if not target.is_relative_to(root):
            raise LoaderError(f"path escapes the data directory: {rel_posix}")
        raw = _read_regular_file(target, rel_posix)
    except OSError as exc:
        raise LoaderReadError(f"cannot read file: {rel_posix} ({type(exc).__name__})") from None
    except RuntimeError:  # symlink loop on older Pythons
        raise LoaderError(f"cannot read file: {rel_posix} (RuntimeError)") from None
    if ext == ".pdf":
        text = _read_pdf(raw, rel_posix)
    else:
        text = raw.decode("utf-8-sig", errors="replace")
    # PDF extraction can yield lone surrogates, which cannot be stored or returned.
    text = _normalise_newlines(text.encode("utf-8", "replace").decode("utf-8"))
    if len(text) > MAX_TEXT_CHARS:
        raise LoaderError(f"text too large ({len(text)} chars > {MAX_TEXT_CHARS}): {rel_posix}")
    title = (first_h1(text) if ext == ".md" else None) or PurePosixPath(rel_posix).stem
    return Document(
        doc_id=_sha256_hex(rel_posix.encode("utf-8"))[:16],
        title=title[:MAX_TITLE_CHARS],
        source=rel_posix,
        license="",
        sha256=_sha256_hex(raw),
        n_chars=len(text),
        ingested_at=_now_iso(),
        text=text,
    )


def make_inline_document(
    title: str, text: str, source: str = "inline", license: str = ""
) -> Document:
    """Build a Document from inline text; ``doc_id`` is derived from the text only.

    The id is hashed with an ``inline\\0`` prefix, which no file path can contain, so inline text
    can never take the id of a file.
    """
    text = _normalise_newlines(text)
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"text too large ({len(text)} chars > {MAX_TEXT_CHARS})")
    digest = _sha256_hex(text.encode("utf-8"))
    return Document(
        doc_id=_sha256_hex(b"inline\0" + text.encode("utf-8"))[:16],
        title=title,
        source=source,
        license=license,
        sha256=digest,
        n_chars=len(text),
        ingested_at=_now_iso(),
        text=text,
    )


def list_supported_files(data_dir: Path) -> list[tuple[str, Path]]:
    """List supported regular files under ``data_dir`` as ``(rel_posix, path)`` pairs.

    The result is sorted by ``rel_posix``.

    Symlinks that resolve outside ``data_dir`` are skipped, and several paths that resolve to the
    same file are listed once (the first in sorted order).
    """
    root = Path(data_dir).resolve()
    candidates: list[tuple[str, Path]] = []
    for p in Path(data_dir).rglob("*"):
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        candidates.append((p.relative_to(data_dir).as_posix(), p))
    candidates.sort(key=lambda item: item[0])
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for rel, p in candidates:
        try:
            resolved = p.resolve()
            if not resolved.is_file() or not resolved.is_relative_to(root):
                continue
        except (OSError, RuntimeError):
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        found.append((rel, p))
    return found
