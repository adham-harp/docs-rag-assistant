import json
import logging

import httpx
import pytest
from pydantic import SecretStr

from app.llm.backends import NOT_FOUND, ExtractiveBackend, OpenAICompatBackend, _sentences
from app.models import Chunk, ScoredChunk
from app.retrieval.embedders import HashEmbedder
from app.retrieval.retriever import Retriever
from app.retrieval.store import NumpyVectorStore

KEY = "sk-very-secret-123"
QUESTION = "How do I create a virtual environment?"


def scored(text: str, score: float = 0.5, i: int = 0) -> ScoredChunk:
    return ScoredChunk(Chunk(f"d:{i}", "d", i, text, "", 0, len(text)), score)


CHUNKS = [
    scored("# Setup\n\nCreate a virtual environment with venv. Bread is tasty.", 0.6, 0),
    scored(
        "A virtual environment isolates packages.\n\n```\ncreate virtual environment\n```", 0.4, 1
    ),
]


def test_extractive_cites_ranks_and_skips_code_and_headings():
    answer = ExtractiveBackend().answer(QUESTION, CHUNKS)
    assert answer.text == (
        "Create a virtual environment with venv. [1] A virtual environment isolates packages. [2]"
    )
    assert answer.sources == CHUNKS and not answer.fallback
    assert ExtractiveBackend().answer(QUESTION, CHUNKS) == answer


def test_extractive_at_most_three_sentences_without_repeats():
    text = "Virtual one. Virtual two. Virtual three. Virtual four."
    answer = ExtractiveBackend().answer("virtual", [scored(text), scored(text, i=1)])
    assert answer.text == "Virtual one. [1] Virtual two. [1] Virtual three. [1]"


@pytest.mark.parametrize(
    "question,chunks",
    [
        (QUESTION, []),
        (QUESTION, [scored("Create a virtual environment.", score=0.05)]),
        ("quantum chromodynamics", CHUNKS),
        # Only the heading matches: headings are never quoted, so nothing answers.
        ("quantum chromodynamics", [scored("# Quantum chromodynamics\n\nBread is tasty.")]),
    ],
)
def test_extractive_abstains(question, chunks):
    answer = ExtractiveBackend(min_score=0.05).answer(question, chunks)
    assert answer.text == NOT_FOUND and answer.sources == []


def test_retriever():
    embedder = HashEmbedder(64)
    store = NumpyVectorStore(embedder.name, embedder.dim)
    assert Retriever(embedder).retrieve(store, "x", 3) == []


def llm(handler, key: str = KEY) -> OpenAICompatBackend:
    return OpenAICompatBackend(
        "http://llm.test/v1/", "m", SecretStr(key), transport=httpx.MockTransport(handler)
    )


def ok(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_openai_success():
    seen = []

    def handler(request):
        seen.append(request)
        return ok("Use venv [1]")

    answer = llm(handler).answer(QUESTION, CHUNKS)
    assert answer.text == "Use venv [1]" and not answer.fallback and answer.sources == CHUNKS
    assert str(seen[0].url) == "http://llm.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(seen[0].content)
    assert body["model"] == "m" and "[2]\nA virtual" in body["messages"][1]["content"]


def test_openai_no_key_sends_no_header_and_retries_once():
    calls = []

    def handler(request):
        calls.append(request)
        assert "authorization" not in request.headers
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return ok("second try [1]")

    assert llm(handler, key="").answer(QUESTION, CHUNKS).text == "second try [1]"
    assert len(calls) == 2


def timeout(request):
    raise httpx.ReadTimeout(f"header was Bearer {KEY}", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        timeout,
        lambda request: httpx.Response(500, text=KEY),
        lambda request: httpx.Response(200, text="not json"),
        lambda request: httpx.Response(200, json={"choices": []}),
        lambda request: ok("   "),
    ],
)
def test_openai_failure_falls_back_without_leaking_the_key(handler, caplog):
    with caplog.at_level(logging.DEBUG):
        answer = llm(handler).answer(QUESTION, CHUNKS)
    assert answer.fallback
    assert answer.text == ExtractiveBackend().answer(QUESTION, CHUNKS).text
    assert KEY not in caplog.text and KEY not in answer.text
    assert "LLM request 2 failed" in caplog.text


def test_openai_bad_header_value_and_echoed_key(caplog):
    bad = llm(lambda request: ok("x"), key="bad\nkéy-secret")
    assert bad.answer(QUESTION, CHUNKS).fallback
    assert "secret" not in caplog.text
    echoed = llm(lambda request: ok(f"your key is {KEY}")).answer(QUESTION, CHUNKS)
    assert KEY not in echoed.text


def test_hard_wrapped_paragraph_is_one_sentence():
    text = (
        "Create a virtual\nenvironment with venv.\n- virtual item\n  continued here\n"
        "1. environment step\n| virtual | cell |\n| environment | cell |\n\nLast virtual\n"
        "# Head\nenvironment tail"
    )
    assert _sentences(text) == [
        "Create a virtual environment with venv.",
        "- virtual item continued here",
        "1.",
        "environment step",
        "| virtual | cell |",
        "| environment | cell |",
        "Last virtual",
        "environment tail",
    ]


@pytest.mark.parametrize(
    "status,calls", [(400, 1), (401, 1), (404, 1), (408, 2), (429, 2), (503, 2)]
)
def test_openai_retry_by_status(status, calls):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status)

    assert llm(handler).answer(QUESTION, CHUNKS).fallback
    assert len(seen) == calls


def test_openai_surrogate_answer_falls_back():
    body = b'{"choices": [{"message": {"content": "bad \\ud800"}}]}'
    answer = llm(lambda request: httpx.Response(200, content=body)).answer(QUESTION, CHUNKS)
    assert answer.fallback


def test_openai_short_key_is_not_redacted():
    answer = llm(lambda request: ok("a cat [1]"), key="a").answer(QUESTION, CHUNKS)
    assert answer.text == "a cat [1]"


def test_openai_abstains_without_calling_the_model():
    def handler(request):
        raise AssertionError("must not be called")

    assert llm(handler).answer(QUESTION, []).text == NOT_FOUND
