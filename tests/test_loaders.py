import hashlib
import os
import sys
import time
import zlib
from pathlib import Path

import pytest

from app.ingest import loaders
from app.ingest.loaders import (
    LoaderError,
    list_supported_files,
    load_file,
    make_inline_document,
)

FIX = Path(__file__).parent / "fixtures"


def test_load_markdown_title_and_fields():
    raw = (FIX / "guide_with_code.md").read_bytes()
    doc = load_file(FIX, "guide_with_code.md")
    assert doc.title == "Garden Notes"  # anchor suffix stripped
    assert doc.source == "guide_with_code.md"
    assert doc.sha256 == hashlib.sha256(raw).hexdigest()
    assert doc.n_chars == len(doc.text)
    assert "\r" not in doc.text


def test_load_txt_title_is_stem():
    doc = load_file(FIX, "plain_notes.txt")
    assert doc.title == "plain_notes"
    assert "Step one" in doc.text


def test_load_markdown_without_h1_uses_stem(tmp_path):
    p = tmp_path / "nohead.md"
    p.write_text("just text\n\n## sub\n", encoding="utf-8")
    assert load_file(tmp_path, "nohead.md").title == "nohead"


def test_h1_inside_fence_ignored(tmp_path):
    p = tmp_path / "f.md"
    p.write_text("```\n# not a title\n```\n\n# Real\n", encoding="utf-8")
    assert load_file(tmp_path, "f.md").title == "Real"


def test_load_pdf():
    doc = load_file(FIX, "lighthouse.pdf")
    assert "page one" in doc.text and "blue cabinet" in doc.text
    assert doc.title == "lighthouse"


def test_doc_id_is_path_based_and_stable(tmp_path):
    expected = hashlib.sha256(b"sub/a.txt").hexdigest()[:16]
    (tmp_path / "sub").mkdir()
    a = tmp_path / "sub" / "a.txt"
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "a.txt").write_text("x", encoding="utf-8")
    a.write_text("one", encoding="utf-8")
    d1 = load_file(tmp_path, "sub/a.txt")
    a.write_text("two", encoding="utf-8")
    d2 = load_file(tmp_path, "sub/a.txt")
    assert d1.doc_id == d2.doc_id == expected
    assert d1.sha256 != d2.sha256
    assert load_file(tmp_path, "other/a.txt").doc_id != d1.doc_id


def test_newlines_normalised_and_invalid_utf8_replaced(tmp_path):
    p = tmp_path / "n.txt"
    p.write_bytes(b"a\r\nb\rc\xff")
    doc = load_file(tmp_path, "n.txt")
    assert doc.text == "a\nb\nc�"


def test_unsupported_extension_no_absolute_path(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"x")
    with pytest.raises(LoaderError, match="unsupported extension") as exc:
        load_file(tmp_path, "img.png")
    assert str(tmp_path) not in str(exc.value)


def test_oversize_file_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(loaders, "MAX_FILE_BYTES", 10)
    p = tmp_path / "big.txt"
    p.write_text("x" * 50, encoding="utf-8")
    with pytest.raises(LoaderError, match="too large") as exc:
        load_file(tmp_path, "big.txt")
    assert str(tmp_path) not in str(exc.value)


def test_oversize_text_rejected(tmp_path):
    p = tmp_path / "long.txt"
    p.write_text("x" * (loaders.MAX_TEXT_CHARS + 1), encoding="utf-8")
    with pytest.raises(LoaderError, match="text too large"):
        load_file(tmp_path, "long.txt")


def test_pdf_page_limit(monkeypatch):
    monkeypatch.setattr(loaders, "MAX_PDF_PAGES", 1)
    with pytest.raises(LoaderError, match="too many pages"):
        load_file(FIX, "lighthouse.pdf")


def test_broken_pdf_is_loader_error(tmp_path):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"not a pdf")
    with pytest.raises(LoaderError, match="failed to parse PDF") as exc:
        load_file(tmp_path, "bad.pdf")
    assert str(tmp_path) not in str(exc.value)


def test_inline_document():
    doc = make_inline_document("Note", "hello\r\nworld", license="CC0-1.0")
    assert doc.text == "hello\nworld"
    assert doc.sha256 == hashlib.sha256(b"hello\nworld").hexdigest()
    assert doc.doc_id == hashlib.sha256(b"inline\0hello\nworld").hexdigest()[:16]
    assert doc.source == "inline" and doc.license == "CC0-1.0"
    assert make_inline_document("Other title", "hello\nworld").doc_id == doc.doc_id


def test_list_supported_files_sorted_and_filtered(tmp_path):
    (tmp_path / "b.md").write_text("b")
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "skip.png").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.pdf").write_bytes(b"x")
    pairs = list_supported_files(tmp_path)
    assert [rel for rel, _ in pairs] == ["a.txt", "b.md", "sub/c.pdf"]
    assert all(path == tmp_path / rel for rel, path in pairs)


def test_list_supported_files_skips_outside_symlinks(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("s")
    data = tmp_path / "data"
    data.mkdir()
    (data / "ok.txt").write_text("ok")
    try:
        (data / "link.txt").symlink_to(outside / "secret.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    assert [rel for rel, _ in list_supported_files(data)] == ["ok.txt"]


def test_loader_error_is_value_error():
    assert issubclass(LoaderError, ValueError)


def test_bom_stripped_and_title_found(tmp_path):
    (tmp_path / "b.md").write_bytes(b"\xef\xbb\xbf# Hello\n\nbody\n")
    doc = load_file(tmp_path, "b.md")
    assert doc.title == "Hello"
    assert doc.text.startswith("# Hello")


def test_h1_closing_hashes_and_indent(tmp_path):
    (tmp_path / "h.md").write_text("  # Title ##  { #anchor }\n", encoding="utf-8")
    assert load_file(tmp_path, "h.md").title == "Title"


def test_tilde_does_not_close_backtick_fence(tmp_path):
    (tmp_path / "f.md").write_text("```\n~~~\n# Hidden\n```\n\n# Real\n", encoding="utf-8")
    assert load_file(tmp_path, "f.md").title == "Real"


def test_long_heading_line_is_fast(tmp_path):
    line = "# a" + " " * 1_000_000 + "b\n"
    (tmp_path / "long.md").write_text(line, encoding="utf-8")
    start = time.monotonic()
    doc = load_file(tmp_path, "long.md")
    assert time.monotonic() - start < 2.0
    assert doc.title.startswith("a")


def test_missing_file_and_directory_no_absolute_path(tmp_path):
    (tmp_path / "dir.md").mkdir()
    for rel in ("missing.md", "dir.md"):
        with pytest.raises(LoaderError, match="cannot read file|not a regular") as exc:
            load_file(tmp_path, rel)
        assert str(tmp_path) not in str(exc.value)
        assert rel in str(exc.value)


@pytest.mark.parametrize(
    "rel",
    ["", "a\\b.md", "..\\x.md", "../x.md", "sub/../../x.md", "/etc/x.md", "a\0b.md", "C:x.md"],
)
def test_bad_relative_paths_rejected(tmp_path, rel):
    with pytest.raises(LoaderError) as exc:
        load_file(tmp_path, rel)
    assert str(tmp_path) not in str(exc.value)


def test_outside_symlink_rejected(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    data = tmp_path / "data"
    data.mkdir()
    try:
        (data / "link.txt").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    with pytest.raises(LoaderError, match="escapes") as exc:
        load_file(data, "link.txt")
    assert str(tmp_path) not in str(exc.value)


def test_inside_symlink_allowed_and_deduped(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    try:
        (tmp_path / "b.txt").symlink_to(tmp_path / "a.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    assert load_file(tmp_path, "b.txt").text == "hello"
    assert [rel for rel, _ in list_supported_files(tmp_path)] == ["a.txt"]


@pytest.mark.skipif(not hasattr(os, "mkfifo") or sys.platform == "win32", reason="needs FIFOs")
def test_fifo_rejected_without_blocking(tmp_path):
    os.mkfifo(tmp_path / "pipe.txt")
    start = time.monotonic()
    with pytest.raises(LoaderError, match="not a regular file"):
        load_file(tmp_path, "pipe.txt")
    assert time.monotonic() - start < 2.0
    assert list_supported_files(tmp_path) == []


def test_oserror_becomes_loader_error(tmp_path, monkeypatch):
    (tmp_path / "x.txt").write_text("x")

    def boom(*args, **kwargs):
        raise PermissionError(f"denied: {tmp_path}")

    monkeypatch.setattr(loaders.os, "open", boom)
    with pytest.raises(LoaderError) as exc:
        load_file(tmp_path, "x.txt")
    assert str(tmp_path) not in str(exc.value)
    assert "PermissionError" in str(exc.value) and "x.txt" in str(exc.value)


def _bomb_pdf(n_pages: int, stream_len: int) -> bytes:
    """A tiny PDF whose pages share one Flate stream that inflates to ``stream_len`` bytes."""
    stream = zlib.compress(b" " * stream_len, 9)
    n_obj = 3 + n_pages
    kids = " ".join(f"{3 + i} 0 R" for i in range(n_pages))
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode(),
    ]
    for _ in range(n_pages):
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents {n_obj} 0 R >>".encode()
        )
    objs.append(
        f"<< /Length {len(stream)} /Filter /FlateDecode >>\nstream\n".encode()
        + stream
        + b"\nendstream"
    )
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def test_pdf_limit_constants_are_tight():
    assert loaders.PDF_MAX_OUTPUT_BYTES <= 10_000_000
    assert loaders.PDF_MAX_DECLARED_STREAM_BYTES <= 20_000_000
    assert loaders.MAX_PDF_PAGES == 500
    assert loaders.MAX_PDF_SECONDS <= 30


def test_pdf_bomb_rejected_quickly(tmp_path):
    raw = _bomb_pdf(n_pages=20, stream_len=40_000_000)
    assert len(raw) < 200_000
    (tmp_path / "bomb.pdf").write_bytes(raw)
    start = time.monotonic()
    with pytest.raises(LoaderError, match="failed to parse PDF|text too large") as exc:
        load_file(tmp_path, "bomb.pdf")
    assert time.monotonic() - start < 20.0
    assert str(tmp_path) not in str(exc.value)


def test_pdf_time_budget(monkeypatch):
    monkeypatch.setattr(loaders, "MAX_PDF_SECONDS", -1.0)
    with pytest.raises(LoaderError, match="too long"):
        load_file(FIX, "lighthouse.pdf")


def test_pdf_char_budget(monkeypatch):
    monkeypatch.setattr(loaders, "MAX_TEXT_CHARS", 20)
    with pytest.raises(LoaderError, match="text too large"):
        load_file(FIX, "lighthouse.pdf")


def test_pdf_surrogates_are_replaced(tmp_path, monkeypatch):
    (tmp_path / "a.pdf").write_bytes(b"x")
    monkeypatch.setattr(loaders, "_read_pdf", lambda raw, rel: "bad \ud800 text")
    assert load_file(tmp_path, "a.pdf").text == "bad ? text"
