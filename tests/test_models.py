from app.models import Chunk, Document


def _doc() -> Document:
    return Document("abc", "T", "a.md", "MIT", "ff", 5, "2026-01-01T00:00:00+00:00", "hello")


def test_document_dict_omits_text_by_default():
    d = _doc().to_dict()
    assert "text" not in d
    assert d["doc_id"] == "abc" and d["n_chars"] == 5


def test_document_roundtrip_with_text():
    doc = _doc()
    assert Document.from_dict(doc.to_dict(include_text=True)) == doc


def test_document_from_metadata_only_has_empty_text():
    doc = Document.from_dict(_doc().to_dict())
    assert doc.text == ""
    assert doc.title == "T"


def test_chunk_roundtrip():
    c = Chunk("abc:0", "abc", 0, "hello", "H", 0, 5)
    assert Chunk.from_dict(c.to_dict()) == c


def test_frozen():
    import dataclasses

    import pytest

    with pytest.raises(dataclasses.FrozenInstanceError):
        _doc().title = "x"  # type: ignore[misc]
