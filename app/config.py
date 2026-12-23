"""Application settings, read from environment variables and an optional .env file."""

from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,  # the input holds the API key
    )

    embedding_backend: Literal["hash", "st"] = "hash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hash_dim: int = Field(default=1024, gt=0)

    llm_provider: Literal["extractive", "openai_compat"] = "extractive"
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: SecretStr = SecretStr("")

    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "dense"

    data_dir: str = "data/raw"
    index_dir: str = ".index"

    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.05, ge=0, le=1)

    @model_validator(mode="after")
    def _check_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @model_validator(mode="after")
    def _check_llm(self) -> "Settings":
        if self.llm_provider != "openai_compat":
            return self
        if not self.llm_model.strip():
            raise ValueError("LLM_MODEL is required with LLM_PROVIDER=openai_compat")
        # Messages never quote the URL: it may hold a password.
        message = (
            "LLM_BASE_URL must be an http(s) URL with a host and without user info, "
            "query or fragment"
        )
        try:
            url = urlsplit(self.llm_base_url)
            _ = url.port  # raises on an invalid port
        except ValueError:
            raise ValueError(message) from None
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or "@" in url.netloc
            or "?" in self.llm_base_url
            or "#" in self.llm_base_url
        ):
            raise ValueError(message)
        return self


def get_settings() -> Settings:
    return Settings()
