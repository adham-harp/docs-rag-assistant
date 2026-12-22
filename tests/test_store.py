import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.models import Chunk, Document
from app.retrieval import store as store_mod
from app.retrieval.embedders import HashEmbedder
from app.retrieval.store import NumpyVectorStore, StoreError, StoreMismatchError

EMB = HashEmbedder(64)


def make_doc(doc_id: str, texts: list[str]) -> tuple[Document, list[Chunk]]:
    doc = Document(doc_id, f"title {doc_id}", "inline", "CC0", "ab" * 32, 10, "2026-12-13T00:00:00")
    chunks = [Chunk(f"{doc_id}:{i}", doc_id, i, t, "", 0, len(t)) for i, t in enumerate(texts)]
    return doc, chunks


def new_store() -> NumpyVectorStore:
    return NumpyVectorStore(EMB.name, EMB.dim, EMB.config)


def put(store: NumpyVectorStore, doc_id: str, texts: list[str]) -> None:
    doc, chunks = make_doc(doc_id, texts)
    store.add(doc, chunks, EMB.embed(texts))


@pytest.fixture
def filled() -> NumpyVectorStore:
    s = new_store()
    put(s, "d1", ["python virtual environment with venv", "installing packages with pip"])
    put(s, "d2", ["baking bread needs flour and yeast", "sourdough starter care"])
    return s


def search(s, text, k=3):
    return s.search(EMB.embed([text])[0], k)


def load(path):
    return NumpyVectorStore.load(path, EMB.name, EMB.dim, EMB.config)


def test_search_ranks_relevant_first(filled):
    res = search(filled, "create a python virtual environment")
    assert res[0].chunk.chunk_id == "d1:0"
    assert [r.score for r in res] == sorted((r.score for r in res), reverse=True)
    assert filled.n_docs == 2 and filled.n_chunks == 4


def test_search_edge_cases(filled):
    assert search(filled, "x", k=0) == []
    assert len(search(filled, "flour", k=100)) == 4
    assert new_store().search(EMB.embed(["a"])[0], 3) == []
    with pytest.raises(ValueError):
        filled.search(np.zeros(5, dtype=np.float32), 1)


def test_ties_broken_by_chunk_id():
    s = new_store()
    put(s, "b", ["same text"])
    put(s, "a", ["same text"])
    put(s, "c", ["same text"])
    ids = [r.chunk.chunk_id for r in search(s, "same text")]
    assert ids == ["a:0", "b:0", "c:0"]


def test_replace_removes_old_chunks(filled):
    put(filled, "d1", ["completely new content about astronomy"])
    assert filled.n_docs == 2 and filled.n_chunks == 3
    assert [c.chunk_id for c in filled.chunks_of("d1")] == ["d1:0"]
    assert all("venv" not in r.chunk.text for r in search(filled, "venv", k=10))


def test_delete(filled):
    assert filled.delete("d1") is True
    assert filled.delete("d1") is False
    assert filled.n_docs == 1 and filled.n_chunks == 2
    assert {r.chunk.doc_id for r in search(filled, "python", k=10)} == {"d2"}


def test_add_validates_input():
    s = new_store()
    doc, chunks = make_doc("d", ["a b", "c d"])
    with pytest.raises(ValueError):
        s.add(doc, chunks, np.zeros((1, 64), dtype=np.float32))
    with pytest.raises(ValueError):
        s.add(doc, chunks, np.zeros((2, 8), dtype=np.float32))
    other, _ = make_doc("other", [])
    with pytest.raises(ValueError):
        s.add(other, chunks, EMB.embed(["a b", "c d"]))


def test_persist_reload_same_ids_and_scores(filled, tmp_path):
    filled.save(tmp_path / "idx")
    loaded = load(tmp_path / "idx")
    assert loaded.n_docs == 2 and loaded.n_chunks == 4
    assert loaded.documents() == filled.documents()
    for q in ["python venv", "bread flour", "unrelated zebra"]:
        a, b = search(filled, q, 4), search(loaded, q, 4)
        assert [r.chunk for r in a] == [r.chunk for r in b]
        assert [r.score for r in a] == [r.score for r in b]


def test_save_layout_and_old_versions_removed(filled, tmp_path):
    root = tmp_path / "idx"
    filled.save(root)
    assert (root / "CURRENT").read_text().strip() == "v1"
    files = {p.name for p in (root / "v1").iterdir()}
    assert files == {"meta.json", "documents.json", "chunks.jsonl", "vectors.npy"}
    meta = json.loads((root / "v1" / "meta.json").read_text())
    assert meta["embedder"] == "hash" and meta["dim"] == 64
    assert meta["n_docs"] == 2 and meta["n_chunks"] == 4 and meta["schema_version"] == 1
    assert "created_at" in meta and meta["embedder_config"] == EMB.config
    assert np.load(root / "v1" / "vectors.npy", allow_pickle=False).dtype == np.float32
    put(filled, "d3", ["more text"])
    filled.save(root)
    assert (root / "CURRENT").read_text().strip() == "v2"
    assert sorted(p.name for p in root.iterdir() if p.name.startswith("v")) == ["v2"]
    assert not any(".tmp" in p.name for p in root.iterdir())
    assert load(root).n_chunks == 5


def test_empty_store_roundtrip(tmp_path):
    new_store().save(tmp_path)
    loaded = load(tmp_path)
    assert loaded.n_chunks == 0 and search(loaded, "x") == []


def test_missing_index(tmp_path):
    with pytest.raises(StoreError, match="no index"):
        load(tmp_path / "nothing")


def test_embedder_mismatch(filled, tmp_path):
    filled.save(tmp_path)
    with pytest.raises(StoreMismatchError, match="rebuild"):
        NumpyVectorStore.load(tmp_path, "st", 64, EMB.config)
    with pytest.raises(StoreMismatchError, match="rebuild"):
        NumpyVectorStore.load(tmp_path, "hash", 128, {"dim": 128})
    with pytest.raises(StoreMismatchError):
        NumpyVectorStore.load(tmp_path, "hash", 64, {"dim": 64, "other": 1})


@pytest.mark.parametrize("victim", ["meta.json", "documents.json", "chunks.jsonl", "vectors.npy"])
def test_missing_file_is_clear_error(filled, tmp_path, victim):
    filled.save(tmp_path)
    (tmp_path / "v1" / victim).unlink()
    with pytest.raises(StoreError, match="rebuild"):
        load(tmp_path)


@pytest.mark.parametrize("victim", ["meta.json", "documents.json", "chunks.jsonl", "vectors.npy"])
def test_garbage_file_is_clear_error(filled, tmp_path, victim):
    filled.save(tmp_path)
    (tmp_path / "v1" / victim).write_bytes(b"\x00garbage{{")
    with pytest.raises(StoreError, match="rebuild"):
        load(tmp_path)


def test_row_count_mismatch_detected(filled, tmp_path):
    filled.save(tmp_path)
    np.save(tmp_path / "v1" / "vectors.npy", np.zeros((3, 64), dtype=np.float32))
    with pytest.raises(StoreError, match="corrupt"):
        load(tmp_path)


def test_wrong_dtype_detected(filled, tmp_path):
    filled.save(tmp_path)
    np.save(tmp_path / "v1" / "vectors.npy", np.zeros((4, 64), dtype=np.float64))
    with pytest.raises(StoreError, match="corrupt"):
        load(tmp_path)


def test_pickled_vectors_refused(filled, tmp_path):
    filled.save(tmp_path)
    np.save(tmp_path / "v1" / "vectors.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(StoreError, match="rebuild"):
        load(tmp_path)


def test_corrupt_pointer(filled, tmp_path):
    filled.save(tmp_path)
    (tmp_path / "CURRENT").write_text("../../etc\n")
    with pytest.raises(StoreError, match="pointer"):
        load(tmp_path)


def test_chunks_documents_disagree(filled, tmp_path):
    filled.save(tmp_path)
    (tmp_path / "v1" / "documents.json").write_text("[]")
    with pytest.raises(StoreError, match="corrupt"):
        load(tmp_path)


def test_failed_save_leaves_previous_version_intact(filled, tmp_path, monkeypatch):
    root = tmp_path / "idx"
    filled.save(root)
    before = search(filled, "python venv", 4)
    put(filled, "d3", ["new document text"])

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(store_mod.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        filled.save(root)
    monkeypatch.undo()

    assert (root / "CURRENT").read_text().strip() == "v1"
    assert sorted(p.name for p in root.iterdir() if p.name.startswith("v")) == ["v1"]
    assert not any("tmp" in p.name for p in root.iterdir())
    loaded = load(root)
    assert loaded.n_chunks == 4
    assert [r.chunk.chunk_id for r in search(loaded, "python venv", 4)] == [
        r.chunk.chunk_id for r in before
    ]


def test_failure_while_writing_files_keeps_previous(filled, tmp_path, monkeypatch):
    root = tmp_path / "idx"
    filled.save(root)

    def boom(*a, **k):
        raise RuntimeError("np.save failed")

    monkeypatch.setattr(store_mod.np, "save", boom)
    with pytest.raises(RuntimeError):
        filled.save(root)
    monkeypatch.undo()
    assert load(root).n_chunks == 4
    assert sorted(p.name for p in root.iterdir() if p.name.startswith("v")) == ["v1"]


def test_pointer_swap_is_single_os_replace_after_files_written(filled, tmp_path, monkeypatch):
    calls = []
    real = os.replace

    def spy(src, dst):
        version = Path(src).read_text(encoding="utf-8").strip()
        files = sorted(p.name for p in (tmp_path / version).iterdir())
        calls.append((Path(dst), files))
        real(src, dst)

    monkeypatch.setattr(store_mod.os, "replace", spy)
    filled.save(tmp_path)
    assert calls == [
        (tmp_path / "CURRENT", ["chunks.jsonl", "documents.json", "meta.json", "vectors.npy"])
    ]


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\u0085"])
def test_unicode_line_separators_roundtrip(tmp_path, sep):
    s = new_store()
    put(s, "u", [f"before{sep}after", "plain"])
    s.save(tmp_path)
    loaded = load(tmp_path)
    assert [c.text for c in loaded.chunks_of("u")] == [f"before{sep}after", "plain"]


def test_mkdir_failure_keeps_existing_dir(filled, tmp_path, monkeypatch):
    filled.save(tmp_path)
    real_mkdir = Path.mkdir

    def racing_mkdir(self, *args, **kwargs):
        if self.name == "v2":
            real_mkdir(self)
            (self / "other.txt").write_text("someone else's")
            raise FileExistsError(str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", racing_mkdir)
    with pytest.raises(FileExistsError):
        filled.save(tmp_path)
    assert (tmp_path / "v2" / "other.txt").read_text() == "someone else's"
    assert load(tmp_path).n_chunks == 4


def test_interrupt_after_swap_leaves_loadable_index(filled, tmp_path, monkeypatch):
    filled.save(tmp_path)
    put(filled, "d3", ["new document"])
    real = os.replace

    def swap_then_interrupt(src, dst):
        real(src, dst)
        raise KeyboardInterrupt

    monkeypatch.setattr(store_mod.os, "replace", swap_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        filled.save(tmp_path)
    monkeypatch.undo()
    assert (tmp_path / "CURRENT").read_text().strip() == "v2"
    assert load(tmp_path).n_chunks == 5


def test_cleanup_only_removes_older_index_dirs(filled, tmp_path):
    (tmp_path / "v0").mkdir()
    (tmp_path / "v0" / "mine.txt").write_text("keep")
    filled.save(tmp_path)
    filled.save(tmp_path)
    assert (tmp_path / "v0" / "mine.txt").read_text() == "keep"
    assert not (tmp_path / "v1").exists()


BAD_POINTERS = {
    "garbage": b"not-a-version\n",
    "non_utf8": b"\xff\xfe\x00",
    "huge_number": b"v" + b"9" * 5000,
}


@pytest.mark.parametrize("content", BAD_POINTERS.values(), ids=BAD_POINTERS.keys())
def test_bad_pointer_load_errors_and_save_recovers(filled, tmp_path, content):
    filled.save(tmp_path)
    (tmp_path / "CURRENT").write_bytes(content)
    with pytest.raises(StoreError, match="pointer"):
        load(tmp_path)
    filled.save(tmp_path)
    assert (tmp_path / "CURRENT").read_text().strip() == "v2"
    assert load(tmp_path).n_chunks == 4


def test_identical_rows_tie_on_chunk_id_with_rounded_scores():
    s = new_store()
    for i in reversed(range(100)):
        put(s, f"d{i:03d}", ["the same repeated text for every document"])
    res = search(s, "the same repeated text", k=100)
    assert [r.chunk.doc_id for r in res] == [f"d{i:03d}" for i in range(100)]
    assert len({r.score for r in res}) == 1
    assert res[0].score == round(res[0].score, 6)


def _write_empty(path):
    path.write_bytes(b"")


def _write_bad_zip(path):
    path.write_bytes(b"PK\x03\x04broken")


def _write_npz(path):
    with open(path, "wb") as fh:
        np.savez(fh, a=np.zeros((4, 64), dtype=np.float32))


def _write_nan(path):
    np.save(path, np.full((4, 64), np.nan, dtype=np.float32))


@pytest.mark.parametrize("writer", [_write_empty, _write_bad_zip, _write_npz, _write_nan])
def test_bad_vectors_file_is_store_error(filled, tmp_path, writer):
    filled.save(tmp_path)
    writer(tmp_path / "v1" / "vectors.npy")
    with pytest.raises(StoreError, match="rebuild"):
        load(tmp_path)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_add_rejects_non_finite_without_mutating(filled, bad):
    doc, chunks = make_doc("d1", ["replacement"])
    vectors = np.full((1, 64), bad, dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        filled.add(doc, chunks, vectors)
    assert filled.n_chunks == 4 and len(filled.chunks_of("d1")) == 2


def test_meta_is_written_last(filled, tmp_path, monkeypatch):
    written = []
    real = store_mod._write_text
    real_save = np.save
    monkeypatch.setattr(
        store_mod, "_write_text", lambda p, t: (written.append(p.name), real(p, t))[1]
    )
    monkeypatch.setattr(
        store_mod.np, "save", lambda f, a: (written.append("vectors.npy"), real_save(f, a))[1]
    )
    filled.save(tmp_path)
    assert written[-2] == "meta.json" and written[-1].startswith("CURRENT.tmp")
