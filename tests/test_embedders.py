import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.retrieval.embedders import Embedder, EmbedderError, HashEmbedder, build_embedder

ROOT = Path(__file__).resolve().parent.parent
HAS_ST = importlib.util.find_spec("sentence_transformers") is not None


def test_shape_dtype_and_norm():
    emb = HashEmbedder(256)
    out = emb.embed(["alpha beta gamma", "one two", "Python virtual environments"])
    assert out.shape == (3, 256) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_protocol_and_config():
    emb = HashEmbedder(64)
    assert isinstance(emb, Embedder)
    assert emb.name == "hash" and emb.dim == 64 and emb.config["dim"] == 64


def test_empty_list_and_empty_text_have_no_nan():
    emb = HashEmbedder(32)
    assert emb.embed([]).shape == (0, 32)
    out = emb.embed(["", "   ", "!!! ???", "real words"])
    assert not np.isnan(out).any()
    assert np.all(out[:3] == 0)
    assert np.isclose(np.linalg.norm(out[3]), 1.0, atol=1e-5)


def test_deterministic_and_case_insensitive():
    a = HashEmbedder(128).embed(["Hello World again"])
    b = HashEmbedder(128).embed(["hello world AGAIN"])
    assert np.array_equal(a, b)


def test_batch_matches_single():
    emb = HashEmbedder(128)
    texts = ["first text here", "second one"]
    batch = emb.embed(texts)
    assert np.array_equal(batch[1], emb.embed([texts[1]])[0])


def test_similar_closer_than_unrelated():
    emb = HashEmbedder(1024)
    q, near, far = emb.embed(
        [
            "how to create a python virtual environment",
            "create a virtual environment in python with venv",
            "the recipe needs two cups of flour and sugar",
        ]
    )
    assert float(q @ near) > float(q @ far) + 0.2


def test_bigrams_matter():
    emb = HashEmbedder(1024)
    q, same_order, swapped = emb.embed(["red fox jumps", "red fox jumps", "jumps fox red"])
    assert float(q @ same_order) > float(q @ swapped)


def test_invalid_dim():
    with pytest.raises(ValueError):
        HashEmbedder(0)


def test_deterministic_across_processes_with_different_hashseed():
    code = (
        "import sys; from app.retrieval.embedders import HashEmbedder; "
        "v = HashEmbedder(64).embed(['stable text, with bigrams']); "
        "sys.stdout.write(','.join(repr(float(x)) for x in v[0]))"
    )
    outputs = []
    for seed in ("1", "98765"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        res = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True
        )
        assert res.returncode == 0, res.stderr
        outputs.append(res.stdout)
    assert outputs[0] == outputs[1]
    local = HashEmbedder(64).embed(["stable text, with bigrams"])[0]
    assert outputs[0] == ",".join(repr(float(x)) for x in local)


def test_build_embedder_hash():
    emb = build_embedder(Settings(embedding_backend="hash", hash_dim=48, _env_file=None))
    assert isinstance(emb, HashEmbedder) and emb.dim == 48


@pytest.mark.skipif(HAS_ST, reason="only checks the error when the package is absent")
def test_st_missing_package_gives_clear_error():
    s = Settings(embedding_backend="st", _env_file=None)
    with pytest.raises(EmbedderError, match="sentence-transformers"):
        build_embedder(s)


def _fake_st(monkeypatch, fail: bool = False) -> dict:
    seen: dict = {}

    class FakeModel:
        def __init__(self, name, **kwargs):
            if fail:
                raise OSError("offline")
            seen.update(name=name, **kwargs)

        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, texts, **kwargs):
            return np.full((len(texts), 4), 0.5, dtype=np.float64)

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return seen


def test_st_with_fake_module(monkeypatch):
    seen = _fake_st(monkeypatch)
    emb = build_embedder(Settings(embedding_backend="st", _env_file=None))
    assert seen["trust_remote_code"] is False
    assert emb.name == "st" and emb.dim == 4 and emb.config["model"] == seen["name"]
    out = emb.embed(["a", "b"])
    assert out.shape == (2, 4) and out.dtype == np.float32
    empty = emb.embed([])
    assert empty.shape == (0, 4) and empty.dtype == np.float32


def test_st_fake_load_failure(monkeypatch):
    _fake_st(monkeypatch, fail=True)
    with pytest.raises(EmbedderError, match="could not load"):
        build_embedder(Settings(embedding_backend="st", _env_file=None))


@pytest.mark.slow
@pytest.mark.skipif(not HAS_ST, reason="sentence_transformers is not installed")
def test_st_embedder_shape_and_norm():
    s = Settings(embedding_backend="st", _env_file=None)
    emb = build_embedder(s)
    out = emb.embed(["hello world", "another sentence"])
    assert out.shape == (2, emb.dim) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-4)


@pytest.mark.slow
@pytest.mark.skipif(not HAS_ST, reason="sentence_transformers is not installed")
def test_st_missing_model_gives_clear_error():
    from app.retrieval.embedders import SentenceTransformerEmbedder

    with pytest.raises(EmbedderError, match="could not load"):
        SentenceTransformerEmbedder("definitely/not-a-real-model-xyz")
