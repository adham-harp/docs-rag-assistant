import asyncio
import os
import shutil
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.middleware import MAX_BODY_BYTES, BodySizeLimitMiddleware
from app.deps import build_container, get_container
from app.ingest import service
from app.ingest.loaders import LoaderReadError
from app.ingest.paths import is_gone, on_disk_spelling
from app.llm.backends import NOT_FOUND, OpenAICompatBackend
from app.main import app
from app.retrieval.embedders import EmbedderError
from app.retrieval.store import NumpyVectorStore, StoreError
from tests.conftest import make_settings


def ingest(client, **body):
    return client.post("/ingest", json=body)


def ask(client, question="How do I create a virtual environment?", **extra):
    return client.post("/ask", json={"question": question, **extra})


def doc(text="The lighthouse lamp is lit at dusk.", title="Note", **extra):
    return {"title": title, "text": text, **extra}


def reasons(response):
    return {s["path"]: s["reason"] for s in response.json()["skipped"]}


# ---- happy path ----------------------------------------------------------------------------
def test_ingest_all_then_ask(client):
    body = ingest(client, paths=["*"]).json()
    assert sorted(i["title"] for i in body["ingested"]) == ["Virtual environments", "bread"]
    assert body["skipped"] == [] and body["total_documents"] == 2
    result = ask(client).json()
    assert "python -m venv" in result["answer"] and "[1]" in result["answer"]
    first = result["sources"][0]
    assert first["rank"] == 1 and first["title"] == "Virtual environments"
    assert first["source"] == "data/venv.md"  # absolute DATA_DIR: folder name only
    assert first["chunk_id"] == f"{first['doc_id']}:0" and len(first["snippet"]) <= 300
    assert result["backend"] == {"embedder": "hash", "llm": "extractive", "fallback": False}
    assert client.get("/health").json()["documents"] == 2


def test_inline_top_k_and_abstain(client):
    ingest(client, documents=[doc(), doc("Another lighthouse stands on the hill.")])
    assert len(ask(client, "lighthouse", top_k=1).json()["sources"]) == 1
    result = ask(client, "zebra xylophone").json()
    assert result["answer"] == NOT_FOUND and result["sources"] == []


def test_idempotent_and_edited_file_is_replaced(client, data_dir):
    first = ingest(client, paths=["venv.md"]).json()
    again = ingest(client, paths=["venv.md", "./venv.md"]).json()
    assert again["ingested"] == [] and again["skipped"] == [
        {"path": "venv.md", "reason": "unchanged"}
    ]
    assert again["total_chunks"] == first["total_chunks"]
    (data_dir / "venv.md").write_text("# New\n\nAstronomy only.\n", encoding="utf-8")
    edited = ingest(client, paths=["venv.md"]).json()
    assert edited["total_documents"] == 1 and edited["ingested"][0]["title"] == "New"
    assert "venv" not in ask(client, "astronomy").text.split('"sources"')[0]
    (data_dir / "venv.md").write_text("  \n", encoding="utf-8")
    emptied = ingest(client, paths=["venv.md"])
    assert reasons(emptied) == {"venv.md": "no text"} and emptied.json()["total_documents"] == 0


def test_index_survives_restart(tmp_path, data_dir, use_container):
    client, _ = use_container(make_settings(tmp_path))
    ingest(client, paths=["*"])
    client, _ = use_container(make_settings(tmp_path))
    assert client.get("/health").json()["documents"] == 2
    assert ingest(client, documents=[doc()]).json()["total_documents"] == 3


def test_skipped_files(client, data_dir):
    (data_dir / "broken.pdf").write_bytes(b"not a pdf")
    response = ingest(client, paths=["image.png", "missing.md", "broken.pdf", "."])
    got = reasons(response)
    assert got["image.png"] == got["."] == "unsupported extension"
    assert "FileNotFoundError" in got["missing.md"]
    assert "failed to parse PDF" in got["broken.pdf"]


def test_chunk_cap(client, monkeypatch):
    monkeypatch.setattr(service, "MAX_CHUNKS_PER_DOC", 3)
    response = ingest(client, documents=[doc("# a\n" * 4)])
    assert reasons(response) == {"documents[0]": "too many chunks (4 > 3)"}
    assert response.json()["total_documents"] == 0


def test_very_long_path(client, tmp_path):
    response = ingest(client, paths=["a" * 5000])
    assert response.status_code != 500 and str(tmp_path) not in response.text


def test_path_length_limit(client):
    assert ingest(client, paths=["a" * 1024]).status_code != 422
    assert ingest(client, paths=["a" * 1025]).status_code == 422


# ---- path guard ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "C:/Windows/win.ini",
        "c:venv.md",
        "\\\\server\\share\\a.md",
        "//server/share/a.md",
        "\\venv.md",
        "..\\secret.md",
        "sub\\a.md",
        "a\x00.md",
        "../secret.md",
        "sub/../../secret.md",
        "",
    ],
)
def test_bad_paths_rejected(client, path):
    response = ingest(client, paths=["venv.md", path])
    assert response.status_code == 400
    assert response.json()["detail"].endswith(path)
    assert client.get("/health").json()["documents"] == 0  # nothing was ingested


def test_dotdot_inside_data_dir_is_allowed(client, data_dir):
    (data_dir / "sub").mkdir()
    assert ingest(client, paths=["sub/../venv.md"]).json()["total_documents"] == 1
    assert reasons(ingest(client, paths=["venv.md"])) == {"venv.md": "unchanged"}


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_symlinks(client, data_dir, tmp_path):
    (tmp_path / "secret.md").write_text("top secret", encoding="utf-8")
    (data_dir / "link.md").symlink_to(tmp_path / "secret.md")
    (data_dir / "out").symlink_to(tmp_path, target_is_directory=True)
    (data_dir / "loop.md").symlink_to(data_dir / "loop.md")
    for path in ("link.md", "out/secret.md"):
        response = ingest(client, paths=[path])
        assert response.status_code == 400 and str(tmp_path) not in response.text
    # A symlink loop fails in resolve() (400) or only when opened (200, skipped), depending on
    # the Python version.
    assert ingest(client, paths=["loop.md"]).status_code in (200, 400)
    assert ingest(client, paths=["*"]).json()["total_documents"] == 2


# ---- letter case ---------------------------------------------------------------------------
def test_paths_differing_only_in_case(client, data_dir):
    (data_dir / "VENV.md").write_text("# Other\n\nDifferent text.\n", encoding="utf-8")
    if len(list(data_dir.glob("*.md"))) != 2:
        pytest.skip("case-insensitive filesystem")
    response = ingest(client, paths=["VENV.md", "venv.md"])
    assert response.json()["total_documents"] == 1
    assert "letter case" in reasons(response)["venv.md"]
    assert "letter case" in reasons(ingest(client, paths=["*"]))["venv.md"]


def test_case_only_rename_replaces_the_document(client, data_dir):
    ingest(client, paths=["venv.md"])
    (data_dir / "venv.md").rename(data_dir / "Venv.md")
    body = ingest(client, paths=["Venv.md"]).json()
    assert body["total_documents"] == 1 and len(body["ingested"]) == 1


def test_on_disk_spelling(data_dir, monkeypatch):
    assert on_disk_spelling(data_dir, "venv.md") == "venv.md"
    assert on_disk_spelling(data_dir, "nothing.md") == "nothing.md"
    monkeypatch.setattr(os.path, "exists", lambda path: True)  # as on Windows
    assert on_disk_spelling(data_dir, "VENV.MD") == "venv.md"


# ---- limits and validation -----------------------------------------------------------------
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"paths": [], "documents": []},
        {"paths": ["a.md"] * 101},
        {"documents": [doc()] * 51},
        {"documents": [{"title": "x"}]},
        {"documents": [doc(text="")]},
        {"paths": "venv.md"},
    ],
)
def test_ingest_validation(client, body):
    response = client.post("/ingest", json=body)
    assert response.status_code == 422 and response.json()["detail"]


@pytest.mark.parametrize(
    "content",
    [
        b'{"question": "\\ud800"}',
        b'{"paths": ["\\ud800.md"]}',
        b'{"documents": [{"title": "t", "text": "\\ud800"}]}',
    ],
)
def test_lone_surrogates_are_422(client, content):
    url = "/ask" if b"question" in content else "/ingest"
    response = client.post(url, content=content, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_limits_at_the_boundary(client):
    assert ingest(client, paths=["venv.md"] * 100).status_code == 200
    assert ingest(client, documents=[doc()] * 50).status_code == 200
    big = "word " * 500_000  # 2.5 MB
    response = ingest(client, documents=[doc(big)])
    assert response.status_code == 413 and len(response.text) < 200
    assert ingest(client, documents=[doc("é" * (1024 * 1024 + 1))]).status_code == 413


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "   "},
        {"question": "x" * 1001},
        {"question": "x", "top_k": 0},
        {"question": "x", "top_k": 21},
    ],
)
def test_ask_validation(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_ask_boundaries_and_empty_index(client):
    response = ask(client, "  " + "x" * 1000 + "  ", top_k=20)
    assert response.status_code == 409
    assert response.json() == {"detail": "index is empty, call /ingest first"}


def test_body_too_large_by_content_length(client):
    response = client.post(
        "/ingest",
        content=b" " * (MAX_BODY_BYTES + 1),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413


def run_middleware(chunks, headers=(), max_bytes=10):
    seen, sent = [], []

    async def inner(scope, receive, send):
        seen.append((await receive())["body"])

    messages = [
        {"type": "http.request", "body": c, "more_body": i < len(chunks) - 1}
        for i, c in enumerate(chunks)
    ]

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "headers": list(headers)}
    asyncio.run(BodySizeLimitMiddleware(inner, max_bytes)(scope, receive, send))
    return seen, sent, messages


def test_body_limit_while_streaming():
    seen, sent, unread = run_middleware([b"123456", b"789012", b"never read"])
    assert seen == [] and sent[0]["status"] == 413 and len(unread) == 1
    seen, sent, _ = run_middleware([b"12345", b"67890"])
    assert seen == [b"1234567890"] and sent == []


@pytest.mark.parametrize("value,status", [(b"11", 413), (b"abc", 400), (b"-1", 400)])
def test_bad_content_length(value, status):
    seen, sent, unread = run_middleware([b"x"], [(b"content-length", value)])
    assert seen == [] and sent[0]["status"] == status and len(unread) == 1


# ---- failures ------------------------------------------------------------------------------
def test_failed_save_keeps_the_old_snapshot(tmp_path, data_dir, use_container, monkeypatch):
    client, container = use_container(make_settings(tmp_path))
    ingest(client, paths=["venv.md"])
    before = container.index.store

    def fail(self, index_dir):
        raise OSError(f"disk full: {tmp_path}")

    monkeypatch.setattr(NumpyVectorStore, "save", fail)
    response = ingest(client, paths=["bread.txt"])
    assert response.status_code == 500 and str(tmp_path) not in response.text
    assert container.index.store is before and before.n_docs == 1


@pytest.mark.parametrize("error", [StoreError, EmbedderError])
def test_error_messages_are_fixed(tmp_path, data_dir, use_container, monkeypatch, error):
    client, container = use_container(make_settings(tmp_path))
    ingest(client, paths=["venv.md"])

    def fail(*args):
        raise error(f"broken: {tmp_path}/index")

    monkeypatch.setattr(container.embedder, "embed", fail)
    for response in (ask(client), ingest(client, paths=["bread.txt"])):
        assert response.status_code == 500 and str(tmp_path) not in response.text
        assert "see the server log" in response.json()["detail"]


@pytest.mark.parametrize("damage", ["pointer", "file", "no_pointer", "mismatch"])
def test_load_failure_is_not_an_empty_index(tmp_path, data_dir, use_container, damage):
    client, _ = use_container(make_settings(tmp_path))
    ingest(client, paths=["venv.md"])
    index = tmp_path / "index"
    overrides = {}
    if damage == "pointer":
        (index / "CURRENT").write_text("junk", encoding="utf-8")
    elif damage == "file":
        (index / "v1" / "chunks.jsonl").write_text("{", encoding="utf-8")
    elif damage == "no_pointer":
        (index / "CURRENT").unlink()
    else:
        overrides = {"hash_dim": 64}
    before = sorted(str(p) for p in index.rglob("*"))
    client, _ = use_container(make_settings(tmp_path, **overrides))
    assert client.get("/health").json()["status"] == "degraded"
    for response in (ingest(client, paths=["bread.txt"]), ask(client)):
        assert response.status_code == 503 and str(tmp_path) not in response.text
    assert sorted(str(p) for p in index.rglob("*")) == before


def test_no_response_contains_absolute_paths(client, data_dir, tmp_path):
    (data_dir / "broken.pdf").write_bytes(b"%PDF-1.4 broken")
    (data_dir / "dir.md").mkdir()
    responses = [
        client.get("/health"),
        ask(client),
        ingest(client, paths=["*", "missing.md", "dir.md", "broken.pdf", "image.png"]),
        ingest(client, paths=["../x.md"]),
        ask(client),
    ]
    for response in responses:
        assert str(tmp_path) not in response.text and str(Path.cwd()) not in response.text


def test_api_key_never_returned(tmp_path, data_dir, use_container):
    key = "sk-test-do-not-leak"
    settings = make_settings(
        tmp_path,
        llm_provider="openai_compat",
        llm_api_key=key,
        llm_model="m",
        llm_base_url="http://llm.test",
    )
    client, container = use_container(settings)

    def handler(request):
        return httpx.Response(401, text=f"bad key {key}")

    container.backend = OpenAICompatBackend(
        "http://llm.test", "m", SecretStr(key), transport=httpx.MockTransport(handler)
    )
    ingest(client, paths=["venv.md"])
    response = ask(client)
    assert response.json()["backend"] == {
        "embedder": "hash",
        "llm": "openai_compat",
        "fallback": True,
    }
    for text in (response.text, client.get("/health").text, repr(settings)):
        assert key not in text


def test_concurrent_ingest(tmp_path, data_dir, use_container):
    client, container = use_container(make_settings(tmp_path))
    threads = [
        threading.Thread(
            target=service.ingest,
            args=(container, [], [{"title": str(i), "text": f"text number {i}"}]),
        )
        for i in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert container.index.store.n_docs == 8
    client, _ = use_container(make_settings(tmp_path))
    assert client.get("/health").json()["documents"] == 8


def test_store_copy_is_independent(tmp_path, data_dir, use_container):
    client, container = use_container(make_settings(tmp_path))
    ingest(client, paths=["*"])
    original = container.index.store
    clone = original.copy()
    clone.delete(clone.documents()[0].doc_id)
    assert original.n_docs == 2 and clone.n_docs == 1


# ---- stale chunks --------------------------------------------------------------------------
def test_unparseable_file_loses_its_old_chunks(client, data_dir):
    ingest(client, paths=["*"])
    (data_dir / "venv.md").write_text("x" * (3 * 1024 * 1024), encoding="utf-8")
    response = ingest(client, paths=["venv.md"])
    assert "text too large" in reasons(response)["venv.md"]
    assert response.json()["total_documents"] == 1


def test_missing_file_is_removed_but_read_error_keeps_it(client, data_dir, monkeypatch):
    ingest(client, paths=["*"])

    def denied(data_dir, rel):
        raise LoaderReadError(f"cannot read file: {rel} (PermissionError)")

    monkeypatch.setattr(service, "load_file", denied)
    assert ingest(client, paths=["venv.md"]).json()["total_documents"] == 2
    monkeypatch.undo()
    (data_dir / "venv.md").unlink()
    assert ingest(client, paths=["venv.md"]).json()["total_documents"] == 1


def test_star_prunes_deleted_files_but_not_inline(client, data_dir):
    ingest(client, paths=["*"], documents=[doc(source="data/venv.md")])
    (data_dir / "venv.md").unlink()
    response = ingest(client, paths=["*"])
    assert "no longer on disk" in reasons(response)["venv.md"]
    assert response.json()["total_documents"] == 2
    data_dir.rename(data_dir.with_name("moved"))
    assert ingest(client, paths=["*"]).json()["total_documents"] == 2  # no DATA_DIR: keep


def test_is_gone(data_dir, monkeypatch):
    assert not is_gone(data_dir, "venv.md")
    assert is_gone(data_dir, "nope.md") and is_gone(data_dir, "venv.md/x.md")

    def denied(path):
        raise PermissionError

    monkeypatch.setattr(os, "listdir", denied)
    assert not is_gone(data_dir, "venv.md")


def test_new_chunk_settings_rechunk(tmp_path, data_dir, use_container):
    client, _ = use_container(make_settings(tmp_path))
    ingest(client, paths=["venv.md"])
    client, container = use_container(make_settings(tmp_path, chunk_size=60, chunk_overlap=0))
    body = ingest(client, paths=["venv.md"]).json()
    assert body["skipped"] == [] and body["total_chunks"] > 1
    assert container.index.store.documents()[0].chunking == "60/0"
    assert reasons(ingest(client, paths=["venv.md"])) == {"venv.md": "unchanged"}


def test_total_chunk_cap(client, data_dir, monkeypatch):
    monkeypatch.setattr(service, "MAX_TOTAL_CHUNKS", 2)
    ingest(client, paths=["*"])
    response = ingest(client, documents=[doc()])
    assert reasons(response) == {"documents[0]": "index is full"}
    # Replacing a document does not count its old chunks.
    (data_dir / "venv.md").write_text("Changed text.", encoding="utf-8")
    assert len(ingest(client, paths=["venv.md"]).json()["ingested"]) == 1
    (data_dir / "venv.md").write_text("# a\n# b\n", encoding="utf-8")
    response = ingest(client, paths=["venv.md"])
    assert reasons(response) == {"venv.md": "index is full"}
    assert response.json()["total_documents"] == 1


def test_inline_text_cannot_take_a_file_id(client):
    ingest(client, paths=["venv.md"])
    assert ingest(client, documents=[doc("venv.md")]).json()["total_documents"] == 2


def test_name_that_opens_but_is_not_listed(client, monkeypatch):
    monkeypatch.setattr(service, "is_listed", lambda data_dir, rel: False)
    assert reasons(ingest(client, paths=["venv.md"])) == {"venv.md": "use the exact file name"}


@pytest.mark.parametrize("field,limit", [("title", 300), ("source", 500), ("license", 100)])
def test_inline_field_lengths(client, field, limit):
    assert ingest(client, documents=[doc(**{field: "x" * limit})]).status_code == 200
    assert ingest(client, documents=[doc(**{field: "x" * (limit + 1)})]).status_code == 422


def test_long_file_heading_is_truncated(client, data_dir):
    (data_dir / "long.md").write_text("# " + "t" * 1000 + "\n\nbody\n", encoding="utf-8")
    assert len(ingest(client, paths=["long.md"]).json()["ingested"][0]["title"]) == 300


# ---- host, content type, startup -----------------------------------------------------------
def test_foreign_host_rejected(client):
    for host in ("evil.example", "localhost.evil.example"):
        response = client.post("/ingest", json={"paths": ["*"]}, headers={"Host": host})
        assert response.status_code == 400
    assert client.get("/health").json()["documents"] == 0
    assert client.get("/health", headers={"Host": "127.0.0.1:8000"}).status_code == 200


@pytest.mark.parametrize("headers", [{"Content-Type": "text/plain"}, {}])
def test_non_json_content_type_rejected(client, headers):
    response = client.post("/ingest", content=b'{"paths": ["*"]}', headers=headers)
    assert response.status_code == 422
    assert client.get("/health").json()["documents"] == 0


def test_lifespan_builds_the_components(tmp_path, data_dir):
    built = []

    def factory():
        built.append(build_container(make_settings(tmp_path)))
        return built[-1]

    app.dependency_overrides[get_container] = factory
    try:
        with TestClient(app, base_url="http://localhost"):
            assert len(built) == 1  # before any request
    finally:
        app.dependency_overrides.clear()


def test_deleting_a_corrupt_index_recovers(tmp_path, data_dir, use_container):
    client, _ = use_container(make_settings(tmp_path))
    ingest(client, paths=["venv.md"])
    (tmp_path / "index" / "CURRENT").write_text("junk", encoding="utf-8")
    client, _ = use_container(make_settings(tmp_path))
    assert client.get("/health").json()["status"] == "degraded"

    shutil.rmtree(tmp_path / "index")
    client, _ = use_container(make_settings(tmp_path))
    assert client.get("/health").json()["status"] == "ok"
    assert ingest(client, paths=["venv.md"]).status_code == 200


def test_a_second_process_does_not_see_later_ingests(tmp_path, data_dir, use_container):
    """Why only one worker is supported: every process keeps its own snapshot of the index."""
    other = build_container(make_settings(tmp_path))
    client, _ = use_container(make_settings(tmp_path))
    ingest(client, paths=["venv.md"])

    assert other.index.store.n_docs == 0


# ---- bm25 and hybrid retrieval through the API ---------------------------------------------
@pytest.fixture(params=["bm25", "hybrid"])
def lexical_client(request, tmp_path, data_dir, use_container):
    return use_container(make_settings(tmp_path, retrieval_mode=request.param))[0]


def test_lexical_ingest_then_ask(lexical_client):
    ingest(lexical_client, paths=["*"])
    result = ask(lexical_client)
    assert result.status_code == 200
    body = result.json()
    assert "python -m venv" in body["answer"]
    assert body["sources"][0]["title"] == "Virtual environments"


def test_lexical_document_ingested_after_a_first_ask_is_found(lexical_client):
    ingest(lexical_client, paths=["*"])
    assert ask(lexical_client, "zeppelin harbour").json()["answer"] == NOT_FOUND
    ingest(lexical_client, documents=[doc("A zeppelin drifted over the harbour at dawn.")])
    body = ask(lexical_client, "zeppelin harbour").json()
    assert body["answer"] != NOT_FOUND
    assert body["sources"][0]["title"] == "Note"


def test_lexical_stopword_only_corpus_gives_not_found(lexical_client):
    ingest(lexical_client, documents=[doc("the and of to"), doc("...", title="Dots")])
    response = ask(lexical_client, "what is the")
    assert response.status_code == 200
    assert response.json()["answer"] == NOT_FOUND and response.json()["sources"] == []


def test_min_score_still_filters_lexically_ranked_chunks(tmp_path, use_container):
    from app.llm.backends import ExtractiveBackend
    from eval.run_eval import run_question

    client, container = use_container(make_settings(tmp_path, retrieval_mode="bm25"))
    ingest(
        client,
        documents=[
            doc("Zeppelin harbour zeppelin lamp. A zeppelin docks at the harbour.", title="Strong"),
            doc("Filler about gardens and soil. One zeppelin passed once.", title="Weak"),
        ],
    )
    question = "zeppelin harbour"
    found = container.retriever.retrieve(container.index.store, question, 5)
    assert [s.chunk.doc_id for s in found] and len(found) == 2  # both ranked by BM25
    scores = sorted(s.score for s in found)
    assert scores[0] < scores[1]
    threshold = (scores[0] + scores[1]) / 2
    container.settings.min_score = threshold
    container.backend = ExtractiveBackend(threshold)
    weak = next(s for s in found if s.score == scores[0])

    body = ask(client, question).json()
    assert weak.chunk.chunk_id not in {s["chunk_id"] for s in body["sources"]}
    assert len(body["sources"]) <= 1

    names = {s.chunk.doc_id: s.chunk.doc_id for s in found}
    result = run_question(
        container,
        names,
        {"id": "q", "type": "factual", "question": question, "expected_sources": []},
    )
    assert weak.chunk.doc_id not in result.ask_documents
    assert result.ask_documents == tuple(s.chunk.doc_id for s in found if s.score > threshold)


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_ask_works_in_every_retrieval_mode(tmp_path, data_dir, use_container, mode):
    client = use_container(make_settings(tmp_path, retrieval_mode=mode))[0]
    ingest(client, paths=["*"])
    response = ask(client)
    assert response.status_code == 200
    assert "python -m venv" in response.json()["answer"]


@pytest.mark.parametrize("mode", ["bm25", "hybrid"])
def test_ask_on_an_inline_stopword_only_text_is_not_a_server_error(tmp_path, use_container, mode):
    client = use_container(make_settings(tmp_path, retrieval_mode=mode))[0]
    assert ingest(client, documents=[doc("This is it.")]).status_code == 200
    response = ask(client, "What about bread?")
    assert response.status_code == 200
    assert response.json()["answer"] == NOT_FOUND
