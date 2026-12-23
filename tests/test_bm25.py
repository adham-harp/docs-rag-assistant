import math

import numpy as np
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models import Chunk, Document
from app.retrieval.bm25 import BM25, tokenize
from app.retrieval.embedders import HashEmbedder
from app.retrieval.retriever import Retriever
from app.retrieval.store import NumpyVectorStore

TEXTS = {
    "a": "Create a virtual environment with python -m venv. Activate the environment.",
    "b": "Bread needs flour, water and yeast. Knead the dough for ten minutes.",
    "c": "The lighthouse keeper climbed 200 steps every evening to light the lamp.",
    "d": "Trail report: the north ridge path is closed after heavy rain.",
}


def make_store(texts=TEXTS) -> NumpyVectorStore:
    emb = HashEmbedder(256)
    store = NumpyVectorStore(emb.name, emb.dim, emb.config)
    for doc_id, text in texts.items():
        doc = Document(doc_id, doc_id, doc_id, "", "0" * 64, len(text), "now", text)
        chunk = Chunk(f"{doc_id}:0", doc_id, 0, text, "", 0, len(text))
        store.add(doc, [chunk], emb.embed([text]))
    return store


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("The Cat, and the HAT_2!") == ["cat", "hat", "2"]


def test_bm25_hand_computed():
    bm = BM25(["apple banana", "apple cherry cherry", "date"])
    # N=3, n(apple)=2, avgdl=2, k1=1.5, b=0.75
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    s0 = idf * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / 2))
    s1 = idf * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 3 / 2))
    got = bm.scores("apple")
    assert got[0] == pytest.approx(s0, abs=1e-8)
    assert got[1] == pytest.approx(s1, abs=1e-8)
    assert got[2] == 0.0
    assert s0 > s1 > 0
    # repeated query terms count once, unknown terms add nothing
    assert bm.scores("apple apple zzz") == got


def test_bm25_ranking_sanity_rare_term_beats_common():
    bm = BM25(["python guide", "python python python", "rare gem python"])
    scores = bm.scores("rare python")
    assert scores.index(max(scores)) == 2


def test_bm25_deterministic_and_empty():
    texts = list(TEXTS.values())
    assert BM25(texts).scores("virtual environment") == BM25(texts).scores("virtual environment")
    assert BM25([]).scores("x") == []
    assert BM25(["a b"]).scores("the") == [0.0]  # only stopwords
    assert BM25(["the and"]).scores("bread") == [0.0]  # corpus tokenizes to nothing: avgdl == 0


def test_retriever_modes_rank_the_lexical_match_first():
    store = make_store()
    emb = HashEmbedder(256)
    for mode in ("dense", "bm25", "hybrid"):
        found = Retriever(emb, mode).retrieve(store, "How do I knead bread dough?", 3)
        assert found[0].chunk.doc_id == "b", mode


def test_scores_are_always_dense_cosine():
    store = make_store()
    emb = HashEmbedder(256)
    dense = {s.chunk.chunk_id: s.score for s in Retriever(emb).retrieve(store, "bread flour", 4)}
    for mode in ("bm25", "hybrid"):
        for s in Retriever(emb, mode).retrieve(store, "bread flour", 4):
            assert s.score == dense[s.chunk.chunk_id]


def test_bm25_returns_only_chunks_sharing_a_term():
    found = Retriever(HashEmbedder(256), "bm25").retrieve(make_store(), "lighthouse lamp", 4)
    assert [s.chunk.doc_id for s in found] == ["c"]
    assert Retriever(HashEmbedder(256), "bm25").retrieve(make_store(), "zzzz", 4) == []


class StubEmbedder:
    """Returns hand-set vectors, so the dense order does not depend on hashing."""

    name = "stub"
    dim = 4
    config: dict = {}

    def __init__(self, query_vec):
        self.query_vec = np.array([query_vec], dtype=np.float32)

    def embed(self, texts):
        return np.repeat(self.query_vec, len(texts), axis=0)


def stub_store(rows) -> NumpyVectorStore:
    """rows: (doc_id, text, dense score); the vector is [score, 0, 0, 0], the query [1, 0, 0, 0]."""
    store = NumpyVectorStore("stub", 4)
    for doc_id, text, score in rows:
        doc = Document(doc_id, doc_id, doc_id, "", "0" * 64, len(text), "now", text)
        chunk = Chunk(f"{doc_id}:0", doc_id, 0, text, "", 0, len(text))
        store.add(doc, [chunk], np.array([[score, 0, 0, 0]], dtype=np.float32))
    return store


def test_hybrid_fusion_matches_hand_computed_rrf():
    store = stub_store(
        [
            ("a", "alpha alpha alpha", 0.5),
            ("b", "alpha beta", 0.1),
            ("c", "gamma delta", 0.9),
            ("d", "beta", 0.7),
        ]
    )
    emb = StubEmbedder([1, 0, 0, 0])
    question = "alpha beta"
    # dense order: c (0.9), d (0.7), a (0.5), b (0.1)
    dense = [s.chunk.chunk_id for s in Retriever(emb).retrieve(store, question, 4)]
    assert dense == ["c:0", "d:0", "a:0", "b:0"]
    # bm25 order: b (both terms), then a, then d; c shares no term
    bm25 = [s.chunk.chunk_id for s in Retriever(emb, "bm25").retrieve(store, question, 4)]
    assert bm25 == ["b:0", "a:0", "d:0"]
    # RRF, k=60: dense ranks c1 d2 a3 b4, bm25 ranks b1 a2 d3
    #   c = 1/61                = 0.016393
    #   d = 1/62 + 1/63         = 0.032002
    #   a = 1/63 + 1/62         = 0.032002  (tie with d, broken by chunk_id: a before d)
    #   b = 1/64 + 1/61         = 0.032018
    hybrid = [s.chunk.chunk_id for s in Retriever(emb, "hybrid").retrieve(store, question, 4)]
    assert hybrid == ["b:0", "a:0", "d:0", "c:0"]
    assert len({tuple(dense), tuple(bm25), tuple(hybrid)}) == 3
    assert [s.chunk.chunk_id for s in Retriever(emb, "hybrid").retrieve(store, question, 2)] == [
        "b:0",
        "a:0",
    ]


def test_equal_rrf_scores_are_ordered_by_chunk_id():
    # q is first by dense, p first by bm25 (more occurrences): both fuse to 1/61 + 1/62.
    store = stub_store(
        [
            ("z", "gamma", 0.0),
            ("q", "alpha", 0.9),
            ("p", "alpha alpha", 0.5),
        ]
    )
    emb = StubEmbedder([1, 0, 0, 0])
    found = Retriever(emb, "bm25").retrieve(store, "alpha", 3)
    assert [s.chunk.chunk_id for s in found] == ["p:0", "q:0"]
    dense = Retriever(emb).retrieve(store, "alpha", 3)
    assert [s.chunk.chunk_id for s in dense] == ["q:0", "p:0", "z:0"]
    hybrid = Retriever(emb, "hybrid").retrieve(store, "alpha", 3)
    assert [s.chunk.chunk_id for s in hybrid] == ["p:0", "q:0", "z:0"]


def test_deterministic_across_calls():
    store, emb = make_store(), HashEmbedder(256)
    for mode in ("bm25", "hybrid"):
        r = Retriever(emb, mode)
        assert r.retrieve(store, "heavy rain path", 3) == r.retrieve(store, "heavy rain path", 3)


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_empty_store_and_non_positive_k(mode):
    emb = HashEmbedder(256)
    r = Retriever(emb, mode)
    assert r.retrieve(NumpyVectorStore(emb.name, emb.dim), "anything", 5) == []
    assert r.retrieve(make_store(), "bread", 0) == []
    assert r.retrieve(make_store(), "bread", -1) == []


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        Retriever(HashEmbedder(8), "fuzzy")


def test_config_parsing(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
    assert Settings(_env_file=None).retrieval_mode == "dense"
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    assert Settings(_env_file=None).retrieval_mode == "hybrid"
    monkeypatch.setenv("RETRIEVAL_MODE", "bogus")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_dense_scores_match_search():
    store, emb = make_store(), HashEmbedder(256)
    q = emb.embed(["bread"])[0]
    best = store.search(q, 1)[0]
    assert float(np.max(store.dense_scores(q))) == best.score
    scores = store.dense_scores(q)
    found = store.search(q, store.n_chunks)
    assert len(found) == store.n_chunks
    by_id = {c.chunk_id: float(scores[i]) for i, c in enumerate(store.chunks())}
    for hit in found:
        assert hit.score == by_id[hit.chunk.chunk_id]


# ---- degenerate corpora and ties ---------------------------------------------------------
def test_bm25_on_stopword_and_punctuation_only_corpus():
    bm = BM25(["the", "..."])
    assert bm.scores("x") == [0.0, 0.0]
    assert bm.scores("the") == [0.0, 0.0]


def test_retriever_on_stopword_only_store():
    store, emb = make_store({"a": "the and of", "b": "..."}), HashEmbedder(256)
    assert Retriever(emb, "bm25").retrieve(store, "the question", 3) == []
    hybrid = Retriever(emb, "hybrid").retrieve(store, "the question", 3)
    assert sorted(s.chunk.chunk_id for s in hybrid) == ["a:0", "b:0"]


def test_stopword_only_store_never_divides_by_zero_in_retriever():
    store, emb = make_store({"a": "the and of"}), HashEmbedder(256)
    for mode in ("bm25", "hybrid"):
        Retriever(emb, mode).retrieve(store, "bread", 3)


def test_equal_bm25_scores_are_ordered_by_chunk_id():
    store = make_store({"z": "alpha beta", "m": "alpha beta", "a": "alpha beta"})
    found = Retriever(HashEmbedder(256), "bm25").retrieve(store, "alpha", 3)
    assert [s.chunk.chunk_id for s in found] == ["a:0", "m:0", "z:0"]


# ---- BM25 cache on the store -------------------------------------------------------------
def test_bm25_is_cached_and_shared_by_calls():
    store = make_store()
    assert store.bm25() is store.bm25()


def test_add_and_delete_invalidate_the_cache():
    store, emb = make_store(), HashEmbedder(256)
    first = store.bm25()
    text = "A zeppelin drifted over the harbour."
    doc = Document("e", "e", "e", "", "0" * 64, len(text), "now", text)
    store.add(doc, [Chunk("e:0", "e", 0, text, "", 0, len(text))], emb.embed([text]))
    second = store.bm25()
    assert second is not first and second.n == 5
    found = Retriever(emb, "bm25").retrieve(store, "zeppelin", 3)
    assert [s.chunk.doc_id for s in found] == ["e"]

    assert store.delete("e") is True
    third = store.bm25()
    assert third is not second and third.n == 4
    assert Retriever(emb, "bm25").retrieve(store, "zeppelin", 3) == []
    assert store.delete("unknown") is False
    assert store.bm25() is third  # nothing changed, cache kept


def test_copy_and_load_do_not_share_the_cache(tmp_path):
    store = make_store()
    original = store.bm25()
    clone = store.copy()
    assert clone._bm25 is None and clone.bm25() is not original
    store.save(tmp_path)
    emb = HashEmbedder(256)
    loaded = NumpyVectorStore.load(tmp_path, emb.name, emb.dim, emb.config)
    assert loaded._bm25 is None


def test_concurrent_first_calls_build_once(monkeypatch):
    import threading

    from app.retrieval import store as store_module

    builds = []
    real = store_module.BM25

    def counting(*args, **kwargs):
        builds.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(store_module, "BM25", counting)
    store = make_store()
    results = []
    barrier = threading.Barrier(8)

    def work():
        barrier.wait()
        results.append(store.bm25())

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(builds) == 1
    assert len({id(r) for r in results}) == 1


def test_dense_retrieval_never_builds_bm25(monkeypatch):
    from app.retrieval import store as store_module

    def boom(*args, **kwargs):
        raise AssertionError("BM25 must not be built in dense mode")

    monkeypatch.setattr(store_module, "BM25", boom)
    store, emb = make_store(), HashEmbedder(256)
    assert Retriever(emb, "dense").retrieve(store, "bread flour", 2)
    assert store._bm25 is None


def test_stopwords_module_is_shared():
    from app import stopwords
    from app.llm import backends

    assert backends.STOPWORDS is stopwords.STOPWORDS
    assert "the" in stopwords.STOPWORDS


# ---- wiring: settings -> container -> eval -------------------------------------------------
@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_container_retriever_follows_the_setting(tmp_path, mode):
    from app.deps import build_container

    settings = Settings(
        _env_file=None,
        data_dir=str(tmp_path / "d"),
        index_dir=str(tmp_path / "i"),
        retrieval_mode=mode,
    )
    assert build_container(settings).retriever.mode == mode


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_run_eval_records_the_mode_and_is_repeatable(tmp_path, mode):
    import json
    import shutil
    from pathlib import Path

    from eval.run_eval import run_eval

    fixtures = Path(__file__).parent / "fixtures"
    smoke = Path(__file__).parent / "eval_smoke_questions.jsonl"
    data = tmp_path / "corpus"
    shutil.copytree(fixtures, data)
    kwargs = {"data_dir": data, "questions_path": smoke, "retrieval_mode": mode}
    first, second = run_eval(**kwargs), run_eval(**kwargs)
    assert first["settings"]["retrieval_mode"] == mode
    assert second["settings"]["retrieval_mode"] == mode
    assert json.dumps(first["metrics"], sort_keys=True) == json.dumps(
        second["metrics"], sort_keys=True
    )
    assert first["per_question"] == second["per_question"]
