"""Application settings, read from environment variables and an optional .env file."""

from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    embedding_backend: Literal["hash", "st"] = "hash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hash_dim: int = Field(default=1024, gt=0)

    llm_provider: Literal["extractive", "openai_compat"] = "extractive"
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: SecretStr = SecretStr("")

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


def get_settings() -> Settings:
    return Settings()
