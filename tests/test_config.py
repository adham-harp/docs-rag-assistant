import pytest
from pydantic import ValidationError

from app.config import Settings


def make(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_defaults(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    s = make()
    assert s.embedding_backend == "hash"
    assert s.llm_provider == "extractive"
    assert s.hash_dim == 1024
    assert s.chunk_size == 800
    assert s.chunk_overlap == 120
    assert s.top_k == 5
    assert s.min_score == 0.05
    assert s.data_dir == "data/raw"
    assert s.index_dir == ".index"


def test_env_override(monkeypatch):
    monkeypatch.setenv("TOP_K", "9")
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    s = make()
    assert s.top_k == 9
    assert s.llm_provider == "openai_compat"


def test_api_key_is_secret(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "dummy-key-123")
    s = make()
    assert s.llm_api_key.get_secret_value() == "dummy-key-123"
    assert "dummy-key-123" not in repr(s)
    assert "dummy-key-123" not in str(s)


def test_invalid_backend_rejected(monkeypatch):
    monkeypatch.setenv("EMBEDDING_BACKEND", "nope")
    with pytest.raises(ValidationError):
        make()


def test_local_provider_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    with pytest.raises(ValidationError):
        make()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 0},
        {"chunk_size": -1},
        {"chunk_overlap": -1},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"chunk_size": 100, "chunk_overlap": 150},
        {"top_k": 0},
        {"top_k": 21},
        {"hash_dim": 0},
        {"min_score": -0.1},
        {"min_score": 1.1},
    ],
)
def test_out_of_range_rejected(kwargs):
    with pytest.raises(ValidationError):
        make(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 1, "chunk_overlap": 0},
        {"chunk_size": 100, "chunk_overlap": 99},
        {"top_k": 1},
        {"top_k": 20},
        {"hash_dim": 1},
        {"min_score": 0},
        {"min_score": 1},
    ],
)
def test_boundary_values_accepted(kwargs):
    make(**kwargs)


def llm(**kwargs) -> Settings:
    values = {"llm_provider": "openai_compat", "llm_model": "m", "llm_base_url": "http://h/v1"}
    return make(**(values | kwargs))


@pytest.mark.parametrize("url", ["http://localhost:11434/v1", "https://api.example.com"])
def test_llm_url_accepted(url):
    llm(llm_base_url=url)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"llm_model": ""},
        {"llm_model": "  "},
        {"llm_base_url": ""},
        {"llm_base_url": "localhost:11434"},
        {"llm_base_url": "ftp://h"},
        {"llm_base_url": "http://"},
        {"llm_base_url": "http://user:pw@h/v1"},
        {"llm_base_url": "http://h/v1?key=1"},
        {"llm_base_url": "http://h/v1#x"},
        {"llm_base_url": "http://h:notaport/v1"},
    ],
)
def test_llm_settings_rejected(kwargs):
    with pytest.raises(ValidationError):
        llm(**kwargs)


def test_validation_errors_hide_the_input():
    key = "sk-must-not-appear-123456"
    for kwargs in ({"llm_model": ""}, {"top_k": 99}, {"llm_base_url": f"http://u:{key}@h"}):
        with pytest.raises(ValidationError) as exc:
            llm(llm_api_key=key, **kwargs)
        assert key not in str(exc.value) and "input_value" not in str(exc.value)


def test_dotenv_file_in_the_working_directory_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("TOP_K", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("TOP_K=7\n", encoding="utf-8")
    assert Settings().top_k == 7
