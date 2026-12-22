"""Request and response bodies of the API (docs/PLAN.md section 4)."""

from __future__ import annotations

from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field, StringConstraints, model_validator

from app.ingest.loaders import MAX_TITLE_CHARS

MAX_PATHS = 100
MAX_PATH_CHARS = 1024
MAX_DOCUMENTS = 50
MAX_QUESTION_CHARS = 1000


def _valid_unicode(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("string is not valid Unicode") from None
    return value


Text = Annotated[str, AfterValidator(_valid_unicode)]


class InlineDocument(BaseModel):
    title: Annotated[Text, Field(min_length=1, max_length=MAX_TITLE_CHARS)]
    text: Annotated[Text, Field(min_length=1)]
    source: Annotated[Text, Field(max_length=500)] = "inline"
    license: Annotated[Text, Field(max_length=100)] = ""


class IngestRequest(BaseModel):
    paths: list[Annotated[Text, Field(max_length=MAX_PATH_CHARS)]] = Field(
        default_factory=list, max_length=MAX_PATHS
    )
    documents: list[InlineDocument] = Field(default_factory=list, max_length=MAX_DOCUMENTS)

    @model_validator(mode="after")
    def _not_empty(self) -> IngestRequest:
        if not self.paths and not self.documents:
            raise ValueError("give at least one of 'paths' or 'documents'")
        return self


class IngestedItem(BaseModel):
    doc_id: str
    title: str
    chunks: int


class SkippedItem(BaseModel):
    path: str
    reason: str


class IngestResponse(BaseModel):
    ingested: list[IngestedItem]
    skipped: list[SkippedItem]
    total_documents: int
    total_chunks: int


class AskRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS),
        AfterValidator(_valid_unicode),
    ]
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    rank: int
    doc_id: str
    title: str
    source: str
    chunk_id: str
    score: float
    snippet: str


class BackendInfo(BaseModel):
    embedder: str
    llm: str
    fallback: bool


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    backend: BackendInfo


class HealthResponse(BaseModel):
    status: str
    embedder: str
    llm: str
    documents: int
    chunks: int
