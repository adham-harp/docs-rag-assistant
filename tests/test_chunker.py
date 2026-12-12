import random
import re
import time
from pathlib import Path

import pytest

from app.ingest.chunker import chunk_document
from app.ingest.loaders import list_supported_files, load_file, make_inline_document

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).parent / "fixtures"


def _doc(text: str):
    return make_inline_document("t", text)


def _check_invariants(doc, chunks, chunk_size):
    for i, c in enumerate(chunks):
        assert c.text.strip() != ""
        assert c.text == c.text.strip()
        assert len(c.text) <= chunk_size
        assert doc.text[c.start_char : c.end_char] == c.text
        assert c.chunk_id == f"{doc.doc_id}:{i}" and c.index == i
        assert c.doc_id == doc.doc_id
    starts = [c.start_char for c in chunks]
    assert starts == sorted(starts) and len(set(starts)) == len(starts)


def test_empty_and_blank_text():
    assert chunk_document(_doc("")) == []
    assert chunk_document(_doc("  \n\n \n")) == []


def test_short_doc_single_chunk():
    doc = _doc("Hello world.\n\nSecond paragraph.")
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].text == doc.text
    assert (chunks[0].start_char, chunks[0].end_char) == (0, len(doc.text))


@pytest.mark.parametrize("chunk_size,overlap", [(1, 0), (0, 0), (10, 10), (10, -1), (-5, 0)])
def test_invalid_params(chunk_size, overlap):
    if chunk_size == 1 and overlap == 0:
        assert chunk_document(_doc("abc def"), 1, 0)  # valid minimum
        return
    with pytest.raises(ValueError):
        chunk_document(_doc("abc"), chunk_size, overlap)


def test_headings_tracked():
    doc = load_file(FIX, "guide_with_code.md")
    chunks = chunk_document(doc, chunk_size=200, overlap=30)
    _check_invariants(doc, chunks, 200)
    by_text = {c.heading for c in chunks}
    assert {"Garden Notes", "Watering", "Tracking with code", "Pests"} <= by_text
    watering = [c for c in chunks if "Water early" in c.text][0]
    assert watering.heading == "Watering"
    assert chunks[0].heading == "Garden Notes"


def test_text_before_first_heading_has_empty_heading():
    chunks = chunk_document(_doc("intro text\n\n# Title\n\nbody"))
    assert chunks[0].heading == ""
    assert chunks[1].heading == "Title"


def test_fenced_code_not_split_on_blank_lines():
    doc = load_file(FIX, "guide_with_code.md")
    chunks = chunk_document(doc, chunk_size=800, overlap=0)
    code = "def log_watering(plant, litres):\n    entries = []\n\n    entries.append"
    assert any(code in c.text for c in chunks)
    # a small chunk size forces a split inside the fence, but sizes are still respected
    small = chunk_document(doc, chunk_size=60, overlap=0)
    _check_invariants(doc, small, 60)


def test_fence_kept_together_when_it_fits():
    text = "Intro paragraph here.\n\n```\nline1\n\nline2\n```\n\nAfter."
    chunks = chunk_document(_doc(text), chunk_size=30, overlap=0)
    assert any("line1\n\nline2" in c.text for c in chunks)


def test_packing_multiple_paragraphs():
    paras = [f"Paragraph number {i} with a few words." for i in range(10)]
    doc = _doc("\n\n".join(paras))
    chunks = chunk_document(doc, chunk_size=100, overlap=0)
    _check_invariants(doc, chunks, 100)
    assert 1 < len(chunks) < 10
    assert any("\n\n" in c.text for c in chunks)


def test_long_paragraph_split_at_sentences():
    sentence = "This is a fairly ordinary sentence. "
    doc = _doc((sentence * 40).strip())
    chunks = chunk_document(doc, chunk_size=200, overlap=0)
    _check_invariants(doc, chunks, 200)
    assert len(chunks) > 5
    for c in chunks:
        assert c.text.endswith(".")


def test_long_paragraph_split_at_words():
    doc = _doc(" ".join(f"word{i}" for i in range(300)))
    chunks = chunk_document(doc, chunk_size=100, overlap=20)
    _check_invariants(doc, chunks, 100)
    for c in chunks:
        assert re.fullmatch(r"(word\d+ )*word\d+", c.text), c.text


def test_hard_cut_without_whitespace():
    doc = _doc("x" * 1000)
    chunks = chunk_document(doc, chunk_size=100, overlap=10)
    _check_invariants(doc, chunks, 100)
    assert sum(1 for _ in chunks) >= 10
    covered = set()
    for c in chunks:
        covered.update(range(c.start_char, c.end_char))
    assert covered == set(range(1000))


def test_overlap_behaviour():
    doc = _doc(" ".join(f"w{i:03d}" for i in range(200)))
    chunks = chunk_document(doc, chunk_size=100, overlap=30)
    _check_invariants(doc, chunks, 100)
    assert len(chunks) > 3
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        shared = prev.end_char - nxt.start_char
        assert 0 < shared <= 30
        assert nxt.start_char > prev.start_char
        # starts at a word boundary
        assert doc.text[nxt.start_char - 1] == " "
        assert prev.text.endswith(doc.text[nxt.start_char : prev.end_char])


def test_zero_overlap_means_no_shared_text():
    doc = _doc(" ".join(f"w{i:03d}" for i in range(200)))
    chunks = chunk_document(doc, chunk_size=100, overlap=0)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.start_char >= prev.end_char


def test_no_overlap_across_sections():
    doc = _doc("# A\n\nalpha beta gamma delta\n\n# B\n\nepsilon zeta")
    chunks = chunk_document(doc, chunk_size=100, overlap=20)
    assert [c.heading for c in chunks] == ["A", "B"]
    assert chunks[0].end_char <= chunks[1].start_char


def test_progress_with_tiny_chunk_size():
    doc = _doc("a b c d e f g h i j k l m n o p")
    chunks = chunk_document(doc, chunk_size=3, overlap=2)
    _check_invariants(doc, chunks, 3)
    assert len(chunks) <= len(doc.text)


def test_determinism():
    doc = load_file(FIX, "guide_with_code.md")
    a = chunk_document(doc, 150, 30)
    b = chunk_document(doc, 150, 30)
    assert a == b
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]


def test_pdf_and_txt_fixtures_chunk():
    for name in ("lighthouse.pdf", "plain_notes.txt", "trail_report.md"):
        doc = load_file(FIX, name)
        chunks = chunk_document(doc, 120, 20)
        assert chunks
        _check_invariants(doc, chunks, 120)


def test_real_corpus_deterministic_and_documented():
    data_dir = ROOT / "data" / "raw"
    files = list_supported_files(data_dir)
    assert files
    rows = {}
    for line in (ROOT / "data" / "README.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) >= 8:
            rows[cells[0]] = cells
    for rel, _path in files:
        assert rel in rows, f"{rel} missing from data/README.md"
        cells = rows[rel]
        doc_a = load_file(data_dir, rel)
        doc_b = load_file(data_dir, rel)
        assert doc_a.sha256 == cells[6], f"sha256 mismatch for {rel}"
        assert cells[3] == "MIT" and cells[3].strip()
        assert doc_a.sha256 == doc_b.sha256 and doc_a.text == doc_b.text
        first = chunk_document(doc_a)
        second = chunk_document(doc_b)
        assert first and [c.chunk_id for c in first] == [c.chunk_id for c in second]
        assert [c.text for c in first] == [c.text for c in second]
        _check_invariants(doc_a, first, 800)


def test_unclosed_fence_is_plain_text():
    text = "para\n\n```\ncode\n\n# not heading\n\n   "
    doc = _doc(text)
    chunks = chunk_document(doc)
    _check_invariants(doc, chunks, 800)
    assert [c.heading for c in chunks][-1] == "not heading"
    doc2 = _doc("```py\nx\n\n# Later\n\ntext")
    chunks2 = chunk_document(doc2, chunk_size=30, overlap=0)
    _check_invariants(doc2, chunks2, 30)
    assert "Later" in {c.heading for c in chunks2}


def test_tilde_does_not_close_backtick_fence():
    doc = _doc("```\na\n\n~~~\n\n# Inside\n\n```\n\n# Out")
    chunks = chunk_document(doc, chunk_size=15, overlap=0)
    _check_invariants(doc, chunks, 15)
    assert "Inside" not in {c.heading for c in chunks}
    assert chunks[-1].heading == "Out"


def test_only_headings_document():
    doc = _doc("# A\n## B\n### C\n")
    chunks = chunk_document(doc)
    _check_invariants(doc, chunks, 800)
    assert [c.heading for c in chunks] == ["A", "B", "C"]


def test_closing_hashes_and_anchor_stripped():
    doc = _doc("## Title ## \n\nbody\n\n# C# \n\nx\n\n#hashtag\n")
    chunks = chunk_document(doc, chunk_size=50, overlap=0)
    assert [c.heading for c in chunks][:2] == ["Title", "C#"]
    assert "hashtag" not in {c.heading for c in chunks}
    doc2 = _doc("# Name { #name-anchor }\n\nbody")
    assert chunk_document(doc2)[0].heading == "Name"


def test_long_heading_line_is_fast():
    doc = _doc("# a" + " " * 1_000_000 + "b\n\ntext")
    start = time.monotonic()
    chunks = chunk_document(doc)
    assert time.monotonic() - start < 2.0
    _check_invariants(doc, chunks, 800)


def test_many_unclosed_fences_is_fast():
    doc = _doc("```py\n" * 50_000)
    start = time.monotonic()
    chunks = chunk_document(doc)
    assert time.monotonic() - start < 5.0
    _check_invariants(doc, chunks, 800)


def _random_text(rng: random.Random) -> str:
    words = ["alpha", "beta", "gamma.", "delta", "x" * 30, "y" * 300, "é", "end!"]
    lines = []
    for _ in range(rng.randint(0, 40)):
        kind = rng.random()
        if kind < 0.15:
            lines.append("#" * rng.randint(1, 7) + rng.choice([" ", "", "\t"]) + rng.choice(words))
        elif kind < 0.3:
            lines.append(rng.choice(["```", "~~~", "````", "```py", "  ```", "    ```", "~~~~"]))
        elif kind < 0.5:
            lines.append(rng.choice(["", "   ", "\t"]))
        else:
            lines.append(" ".join(rng.choice(words) for _ in range(rng.randint(1, 30))))
    return "\n".join(lines)


def test_seeded_fuzz_chunk_invariants():
    rng = random.Random(0)
    for _ in range(200):
        doc = _doc(_random_text(rng))
        size = rng.choice([10, 40, 120, 800])
        overlap = rng.choice([0, size // 4])
        chunks = chunk_document(doc, size, overlap)
        _check_invariants(doc, chunks, size)
        if doc.text.strip():
            assert chunks
