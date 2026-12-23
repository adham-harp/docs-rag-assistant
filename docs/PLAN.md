# Build plan: docs-rag-assistant

Written 2026-12-11 (day 1). Owner: Adham Harp. This file is the source of truth for the daily loop in `CLAUDE.md`.
Change it only with a note in that day's report saying what changed and why.

## 1. Goals

1. Answer questions about a small document collection through a FastAPI service, always returning the sources used.
2. Measure retrieval quality with a re-runnable script (`eval/`) and publish only those numbers.
3. Run fully offline with no paid keys and no model downloads: default embedder and answer backend are deterministic and dependency-light.
4. Ship as a clean portfolio project: tests, ruff, Docker image, GitHub Actions CI, honest README.

## 2. Scope and non-goals

In scope:
- Ingest `.md`, `.txt` and text-based `.pdf` (via `pypdf`) from `data/raw/`, plus inline text through the API.
- Deterministic chunking, pluggable embedder, local persisted vector index, top-k retrieval.
- Pluggable answer backend: extractive (default) and an optional OpenAI-compatible HTTP backend (works with a local Ollama / llama.cpp server or a hosted API).
- Endpoints `/ingest`, `/ask`, `/health`.
- Retrieval evaluation (hit-rate@k, MRR) with results committed as JSON.

Added 2026-12-23 (scope deviation, owner to confirm): opt-in retrieval modes `RETRIEVAL_MODE=dense|bm25|hybrid`
(default `dense`; hybrid = dense plus bm25 with reciprocal rank fusion), `python -m eval.run_eval --retrieval-mode <mode>`,
and result files with a `_bm25` / `_hybrid` suffix (`dense` keeps the original name). Reason: weak dense paraphrase
results (1/8 at rank 1). This goes beyond the plan's "no hybrid search beyond what eval shows is needed" and has not
been confirmed by the owner. See `docs/reports/2026-12-23.md` and `docs/reviews/2026-12-23.md`.

Non-goals (this week):
- No UI, auth, multi-tenant or user accounts.
- No OCR, scanned PDFs, HTML crawling, DOCX.
- No distributed or hosted vector DB (Chroma server, Pinecone, etc.).
- No fine-tuning or re-rankers. Hybrid search exists only as the opt-in mode noted above (2026-12-23, owner to confirm); the default stays dense.
- No claims about answer quality (faithfulness, LLM-judge scores) unless measured by a committed script.
- No deployment to a public host; no demo links.

Note (2026-12-23): BM25 and hybrid retrieval (`RETRIEVAL_MODE=bm25|hybrid`, reciprocal rank fusion with k=60 of
dense and BM25) were added later as an opt-in, evaluated mode, so the "no hybrid search" non-goal above is no longer
literally true. Dense stays the default. Results are in `eval/results/2026-12-23_hash_c800_o120{,_bm25,_hybrid}.json`
and the README mode table; the evidence is small (same 30 questions, no held-out set). The original wording is kept.

## 3. Architecture

```
data/raw/*  or  POST /ingest (inline text)
      |
  [ingest]     app/ingest/loaders.py   -> Document(text, metadata)
      |
  [chunk]      app/ingest/chunker.py   -> Chunk[] (heading-aware, char windows + overlap)
      |
  [embed]      app/retrieval/embedders.py  (Embedder protocol: "hash" default, "st" optional)
      |
  [store]      app/retrieval/store.py  (NumpyVectorStore, persisted to INDEX_DIR)
      |
  [retrieve]   app/retrieval/retriever.py  -> top-k ScoredChunk (cosine)
      |
  [answer]     app/llm/backends.py  (AnswerBackend protocol: "extractive" default, "openai_compat" optional)
      |
  POST /ask -> {answer, sources[]}       app/api/routes.py, app/main.py
```

Configuration lives in `app/config.py` (pydantic-settings, reads env / `.env`). All components are built once by a
small factory (`app/deps.py`) and injected via FastAPI dependencies so tests can swap them.

### 3.1 Embedding model

| Backend | Name | When | Notes |
|---|---|---|---|
| Hashing embedder | `hash` (default) | tests, CI, eval baseline, offline | Stateless feature hashing of lowercased word unigrams + bigrams into `HASH_DIM=1024` dims, signed buckets, sublinear tf, L2-normalised. Uses `hashlib.blake2b` (not Python `hash()`, which is salted per process) so vectors are identical across runs and machines. No fitting step, so incremental ingest needs no re-fit (the reason we prefer it over TF-IDF, whose IDF changes with the corpus). |
| sentence-transformers | `st` (optional) | real semantic quality | Model from `EMBEDDING_MODEL`, default `sentence-transformers/all-MiniLM-L6-v2` (384 dims, small, CPU-friendly, Apache-2.0). Imported lazily; if the package or model is missing the app fails fast with a clear error rather than silently falling back. |

Why this split: the dev shell is Python 3.10 with limited network/pip, while `sentence-transformers` pulls `torch`
(hundreds of MB). Tests, CI and the baseline eval must never depend on downloading a model. The real backend is an
extra, not a requirement.

### 3.2 Vector store

`NumpyVectorStore`: a float32 matrix plus a JSONL metadata file, brute-force cosine via one matrix product.
Justification: the corpus is tens of documents / a few thousand chunks, where exact search is milliseconds,
has zero install risk, and is exactly reproducible. FAISS (`faiss-cpu`) adds a native wheel for no measurable gain
at this size, so it is dropped from `requirements.txt`; the `VectorStore` protocol keeps the door open. README tech
stack is updated to match (honesty rule).

### 3.3 Answer backend (LLM)

- `extractive` (default, no keys): split the top-k chunks into sentences, score each by token overlap with the
  question (ties broken by retrieval rank, then position), return the top 2-3 sentences verbatim with `[n]`
  citation markers pointing at `sources`. Deterministic. If no chunk scores above `MIN_SCORE`, answer
  "I could not find this in the indexed documents." with empty sources.
- `openai_compat` (optional): `POST {LLM_BASE_URL}/chat/completions` via `httpx` with model `LLM_MODEL` and key
  `LLM_API_KEY` (may be empty for local servers). Prompt tells the model to answer only from the numbered context
  and cite `[n]`. Timeout + one retry; on failure return the extractive answer and set `backend.fallback=true`.
  Tests mock the HTTP call; no network in tests.
- `LLM_API_KEY` is a pydantic `SecretStr`: never in logs, `/health`, error messages or eval result files. With a
  hosted API the retrieved chunks leave the machine (README says so). Document text is untrusted prompt input
  (prompt injection); answers are only displayed with their sources, never executed.
- Added day 4: the extractive backend also abstains unless some sentence of a chunk above `MIN_SCORE` shares a
  non-stopword token with the question.

### 3.4 Python version policy

- Code must run on Python 3.10+ (dev shell) and 3.12 (Docker, CI). Set `requires-python = ">=3.10"` and change
  ruff `target-version` to `"py310"` so the `UP` rules never rewrite code into 3.12-only syntax.
- CI runs a matrix of 3.10 and 3.12. Docker stays on `python:3.12-slim`. Python 3.10 is end-of-life since
  October 2026; it is kept only because the dev shell has it, and README lists 3.12 as the supported version.
- `pyproject.toml` needs a `[project]` table (name, version, `requires-python`) for that field to mean anything,
  and `[tool.pytest.ini_options] pythonpath = ["."]` so `app` and `eval` import the same way everywhere.

### 3.5 Dependencies

- `requirements.txt` (runtime, light): fastapi, uvicorn[standard], pydantic-settings, numpy, pypdf, httpx.
- `requirements-ml.txt` (optional): sentence-transformers.
- `requirements-dev.txt`: `-r requirements.txt` + pytest, ruff.
  CI installs `requirements-dev.txt`, which includes the runtime deps via `-r requirements.txt`.
- Pin exact versions (`==`) in every requirements file so CI, Docker and eval runs use the same packages; eval
  result files log the installed numpy/pypdf versions.

### 3.6 Settings (env, mirrored in `.env.example`)

`EMBEDDING_BACKEND=hash|st` (default `hash`), `EMBEDDING_MODEL` (for `st`), `HASH_DIM=1024`,
`LLM_PROVIDER=extractive|openai_compat` (default `extractive`; replaces today's `local`), `LLM_BASE_URL`,
`LLM_MODEL`, `LLM_API_KEY` (empty by default), `DATA_DIR=data/raw`, `INDEX_DIR=.index`, `CHUNK_SIZE=800`,
`CHUNK_OVERLAP=120`, `TOP_K=5`, `MIN_SCORE=0.05`.

Added 2026-12-23: `RETRIEVAL_MODE=dense|bm25|hybrid` (default `dense`). Changing it needs a restart but no
re-ingest. The BM25 index is built lazily on the first question after a start or an index change, cached per store
snapshot and kept in memory.

## 4. API

All bodies are JSON, validated with pydantic. Errors use FastAPI's `{"detail": ...}` shape.
No authentication (non-goal): the service is for localhost only. `/ingest` writes to disk, so README and the Docker
example publish the port on `127.0.0.1` only (`-p 127.0.0.1:8000:8000`) and README lists this under limitations.

Added day 4:
- Inline `doc_id = sha256("inline\0" + text)[:16]`, a namespace of its own so inline text never takes a file's id
  (this replaces the formula under `/ingest`). The stored `sha256` is that of the text.
- If an existing index cannot be loaded at startup, `/health` answers `"status": "degraded"` and `/ingest` and `/ask`
  answer 503 until the index is deleted or rebuilt.
- Chunk caps: 5,000 per document and 20,000 in the whole index; a document over a cap is reported in `skipped`.

### GET /health
200: `{"status": "ok", "embedder": "hash", "llm": "extractive", "documents": 12, "chunks": 340}`

### POST /ingest
Request (one of the two fields must be non-empty):
```json
{
  "paths": ["python_tutorial.md"],
  "documents": [{"title": "Note", "text": "...", "source": "inline", "license": "CC-BY-4.0"}]
}
```
- `paths` are resolved against `DATA_DIR.resolve()` (default `data/raw`). 400 if a path is absolute, has a drive
  letter or UNC prefix (the owner runs Windows), contains NUL, or if `Path.resolve()` of the result is not inside
  `DATA_DIR` (`is_relative_to`; covers `..` and symlinks). Errors echo the path as given, never the resolved
  absolute path. Unsupported extensions, files above 20 MB, PDFs above 500 pages, and files that fail to parse are
  reported in `skipped` with a reason, never a 500.
- `paths: ["*"]` ingests every supported file in `DATA_DIR`.
- Limits: max 100 `paths`, max 50 inline documents (422 above), max 2 MB text per document and max 10 MB request
  body (413 above; body size checked by a small middleware from `Content-Length` and while reading, since FastAPI
  has no body limit of its own).
- Added day 7: each path string is at most 1024 characters (422 above).
- Idempotent: for files `doc_id = sha256(path relative to DATA_DIR, POSIX form)[:16]`, for inline documents
  `doc_id = sha256(text)[:16]`. Re-ingesting a file replaces its chunks, so an edited file never leaves stale chunks;
  if its content `sha256` is unchanged it is reported as `unchanged` and not re-embedded.

200:
```json
{"ingested": [{"doc_id": "a1b2...", "title": "python_tutorial", "chunks": 42}],
 "skipped": [{"path": "img.png", "reason": "unsupported extension"}],
 "total_documents": 12, "total_chunks": 340}
```

### POST /ask
Request: `{"question": "How do I create a virtual environment?", "top_k": 5}`
(`question` 1-1000 chars after strip, `top_k` 1-20, default `TOP_K=5`).

200:
```json
{
  "answer": "Use python -m venv ... [1]",
  "sources": [
    {"rank": 1, "doc_id": "a1b2...", "title": "python_tutorial", "source": "data/raw/python_tutorial.md",
     "chunk_id": "a1b2...:7", "score": 0.61, "snippet": "first 300 chars of the chunk"}
  ],
  "backend": {"embedder": "hash", "llm": "extractive", "fallback": false}
}
```
409 if the index is empty (`"detail": "index is empty, call /ingest first"`). 422 on validation errors.

## 5. Data model

```
Document: doc_id (str, 16 hex, see section 4 /ingest), title, source (path or "inline"), license, sha256, n_chars, ingested_at (ISO)
Chunk:    chunk_id ("{doc_id}:{i}"), doc_id, index, text, heading (nearest md heading or ""), start_char, end_char
Index on disk (INDEX_DIR, default .index/, git-ignored):
  meta.json      {schema_version, embedder, dim, embedder_config, created_at, n_docs, n_chunks}
  documents.json [Document]
  chunks.jsonl   one Chunk per line, row order == vectors row order
  vectors.npy    float32 [n_chunks, dim], L2-normalised
```
On load, if `meta.embedder`/`dim` differ from the configured embedder, refuse with a clear error ("rebuild the index").
Writes go to a new dir `INDEX_DIR/v{n}/`; then the one-line pointer file `INDEX_DIR/CURRENT` is swapped with
`os.replace` (atomic on Windows and POSIX, unlike renaming a directory over an existing one on Windows), and old
versions are removed. A process-wide lock serialises `/ingest`; `/ask` reads an immutable in-memory snapshot that
is swapped in only after a successful write.

Chunking defaults: `CHUNK_SIZE=800` chars, `CHUNK_OVERLAP=120`, split on markdown headings and blank lines first,
then pack paragraphs into windows; a single over-long paragraph is cut at sentence then word boundaries.
Char-based on purpose: no tokenizer dependency, fully deterministic.

## 6. Evaluation

Files:
- `eval/questions.jsonl`: 30 questions, each `{"id", "question", "expected_sources": [file names relative to data/raw], "expected_heading" (optional, logged for per-question analysis only), "type": "factual|paraphrase|multi-doc|unanswerable"}`. Exactly 12 factual, 8 paraphrase, 5 multi-doc, 5 unanswerable (excluded from hit-rate, used only for the abstain rate). File names, not `doc_id`s, so the set survives re-hashing.
- Added 2026-12-23: `--retrieval-mode dense|bm25|hybrid` (default `dense`); non-dense results go to
  `{date}_{embedder}_c{chunk}_o{overlap}_{mode}.json`, and the settings block records `retrieval_mode`.
- `eval/run_eval.py`: builds a fresh index from `data/raw/` in a temp dir with the given settings, runs every question, and writes `eval/results/{YYYY-MM-DD}_{embedder}_c{chunk}_o{overlap}.json`.
- CLI: `python -m eval.run_eval --embedder hash --k 1 3 5 [--chunk-size 800 --overlap 120]` (`eval/__init__.py`
  exists; `python eval/run_eval.py` would not find `app`).
- Added 2026-12-23: the CLI takes `--retrieval-mode dense|bm25|hybrid` (default `dense`). For a non-dense mode the
  results file name gets a `_{mode}` suffix, for example `2026-12-23_hash_c800_o120_hybrid.json`; dense keeps the
  original name. `ask_top_k_hit` counts only chunks above `MIN_SCORE` (it previously could count chunks `/ask` would
  not use).
- Retrieval for eval takes the top 50 chunks and collapses them to a unique-document ranking, so @5 is defined even
  when one document fills the top chunks. Ties are broken by `chunk_id` so float noise cannot reorder results.

Metrics (computed on unique source documents in rank order, k = 1, 3, 5):
- hit-rate@k = share of answerable questions with at least one expected source in the top k.
- MRR@k = mean of 1/rank of the first expected source in the top k (0 if absent).
- recall@k for multi-doc questions = share of their expected sources found in the top k (hit-rate alone would
  count a multi-doc question as solved after one source).
- Abstain: unanswerable questions correctly abstained (reported as a count, e.g. "4/5") and answerable questions
  wrongly abstained (count out of 25). `MIN_SCORE` is fixed before the first eval run and is not tuned on these
  questions; its scale differs per embedder, so each results file records the value used.
- Also logged: metrics per question type, per-question ranks, corpus fingerprint (sha256 of sorted file hashes), questions file hash, git commit, settings, Python version, wall time.

Rules:
- The question set is written on day 5 *before* any tuning and frozen; later edits require a new file version
  (`questions_v2.jsonl`) and a note in the report. It is written from the documents by an agent run that has not
  seen any retrieval output for them; paraphrase questions must avoid the key words of their target passage
  (otherwise the lexical hash embedder is flattered).
- Same settings + same corpus => identical `metrics` block (a test checks this for the hash embedder). The whole
  file differs by design (wall time, commit).
- Leakage: the day 7 ablation picks defaults on the same 25 answerable questions (no held-out set at this size).
  README shows every ablation row and labels the chosen setting "selected on this question set (optimistic)".
- If the corpus is generated for this repo (section 7 fallback), the same project wrote documents and questions;
  README states this as a caveat next to the numbers.
- README numbers are copied only from a committed `eval/results/*.json`, with the file name next to the table.
  `st` numbers appear only if a result file for `st` exists.
- With 25 answerable questions one question = 4 points (5 multi-doc and 5 unanswerable: 20 points each); README
  states the sample sizes, reports counts next to percentages, and does not claim differences of 1-2 questions.

## 7. Data policy

- Only documents that are free to redistribute: public domain, CC0, CC BY, CC BY-SA, or permissive open-source
  docs (e.g. MIT / Apache-2.0 / PSF licensed documentation), or text written by the owner for this repo.
- Target corpus: 10-15 files, 200 KB-2 MB total, on a coherent topic so questions are meaningful. Preferred:
  a subset of open-licensed technical documentation (e.g. Python docs, PSF-2.0 license) or CC BY-SA Wikipedia
  articles exported as plain text. If network fetch fails on day 2, fall back to owner-written markdown docs
  (licensed CC BY 4.0) and say so in `data/README.md`, labelled "generated for this repo", not as third-party
  or hand-written text.
- Data files keep their own licenses; the repo's MIT `LICENSE` covers code only. README and `data/README.md` say so.
- `data/README.md` lists for each file: file name, title, source URL, license (SPDX id), author/attribution,
  retrieval date, sha256, modifications. CC BY-SA content keeps its license and attribution.
- No personal data, no copyrighted books or paywalled content, nothing scraped against a site's terms.
- Test fixtures in `tests/fixtures/` are small owner-written texts (and one tiny generated PDF).

## 8. Test strategy

- Framework: pytest; no network, no model downloads, no API keys in any test.
- Unit: loaders (md/txt/pdf, encoding errors), chunker (sizes, overlap, headings, determinism, edge cases: empty,
  one huge paragraph), hash embedder (shape, norm, determinism, similar texts closer than unrelated), store
  (add/replace/search/persist/reload/embedder mismatch), extractive backend (citations, abstain), openai_compat
  backend (mocked httpx: success, timeout -> fallback).
- API: `TestClient` for `/health`, `/ingest` (inline, paths, path traversal rejected, limits), `/ask` (empty index
  409, validation 422, answer has sources). Each test uses a `tmp_path` index via dependency override.
- Eval: `tests/test_eval.py` runs `run_eval` on the fixture corpus with a 3-question set and asserts metric
  math on a hand-computed example and identical output across two runs.
- `st` tests are marked `@pytest.mark.slow` and skipped when `sentence_transformers` is not importable.
- Gate every day: `ruff check .`, `ruff format --check .`, `pytest -q` all pass on Python 3.10 locally.

## 9. Definition of done (by 2026-12-18)

- [ ] `/ingest`, `/ask`, `/health` work as specified in section 4, covered by tests.
- [ ] `pytest -q` green, `ruff check .` and `ruff format --check .` clean, locally on 3.10.
- [ ] `docker build` succeeds and the container answers `/health` and `/ask` (verified on the owner's machine or a
      CI docker job; the dev shell has no Docker).
- [ ] GitHub Actions CI (3.10 + 3.12 matrix, plus docker build job) green on the owner's push. Agents never push,
      so this item is confirmed by the owner and noted in the report.
- [ ] `eval/results/*.json` committed for at least the `hash` embedder; README metrics table copied from it.
- [ ] `data/README.md` complete for every file in `data/raw/`.
- [ ] README: what it does, quickstart (local + Docker), config table, API examples, eval table with result file
      name, limitations. Every listed feature exists and is tested. Tech stack matches `requirements*.txt`.
- [ ] Daily reports and reviews present for each day in `docs/reports/` and `docs/reviews/`.
- [ ] No AI attribution: grep over `git log --format=%B` and over tracked files (excluding `CLAUDE.md`,
      `docs/PLAN.md` and `docs/reviews/`) finds no `Co-Authored-By`, "Generated with" or session links; all commits are local, by the owner identity.
- [ ] All requirements pinned; README states "no auth, localhost only" and that data has its own licenses.

## 10. Daily schedule (one run per day)

Every day ends with the `CLAUDE.md` loop: tests + ruff, Opus review in `docs/reviews/`, report in `docs/reports/`,
local commit. A day's tasks that do not finish move to the next day's report as "not done", never silently.
Days 4 and 6 are the heaviest. If a day slips, cut in this order (and drop the item from README):
1) `st` runs, 2) CI eval smoke job, 3) ablation beyond two chunk sizes, 4) `openai_compat` backend.
Never cut: path guard, size limits, tests, the hash eval, data licenses.

### Day 1 - Fri 2026-12-11: plan
- Write this plan. Opus plan review saved to `docs/reviews/2026-12-11.md`; apply accepted fixes to the plan.
- Only if the review is finished: minimal scaffolding:
  `requirements.txt` / `requirements-ml.txt` / `requirements-dev.txt` split (3.5); pyproject `requires-python>=3.10`,
  ruff `py310`; `.env.example` with all settings (section 3 / 5 names); `app/config.py`; `.index/` in `.gitignore`;
  `data/README.md` skeleton; CI installs dev deps and runs on 3.10 + 3.12; pyproject `[project]` table and pytest
  `pythonpath` (3.4); README tech stack corrected now (it currently claims sentence-transformers and FAISS/Chroma).
- Note in today's report that this plan was changed by the review (header rule).
- Accept: plan has every required section; review file exists; if scaffolding done, `ruff check .` and `pytest -q` pass.

### Day 2 - Sat 2026-12-12: data + ingest + chunking
- Choose and fetch corpus (section 7) into `data/raw/`; fill `data/README.md` with licenses and sha256.
- `app/ingest/loaders.py` (md, txt, pdf), `app/ingest/chunker.py`, `Document`/`Chunk` models (`app/models.py`).
- Fixtures in `tests/fixtures/` (2 md, 1 txt, 1 tiny PDF).
- Accept: loader + chunker tests pass; chunking the corpus twice gives identical chunk ids; every file in `data/raw/`
  has a license row.

### Day 3 - Sun 2026-12-13: embeddings + vector store
- `Embedder` protocol, `HashEmbedder`, lazy `SentenceTransformerEmbedder`, factory from `EMBEDDING_BACKEND`.
- `NumpyVectorStore` with add/replace by `doc_id`, search, atomic save/load, embedder mismatch check.
- Accept: embedder and store tests pass; save -> load -> search returns the same ids and scores; `st` tests skip
  cleanly when the package is absent.

### Day 4 - Mon 2026-12-14: retrieval, answer backends, API
- `Retriever`, `ExtractiveBackend`, `OpenAICompatBackend` (mocked tests), `app/deps.py` wiring.
- Routes `/ingest`, `/ask`, `/health` per section 4, including path-traversal guard (incl. Windows-style paths),
  body-size middleware and limits. Update `tests/test_health.py` to the new `/health` shape.
- Accept: API tests pass (incl. 409, 422, traversal 400); manual run `uvicorn app.main:app` + curl of ingest/ask on
  the real corpus returns an answer with sources (paste the output in the report).

### Day 5 - Tue 2026-12-15: evaluation
- Write and freeze `eval/questions.jsonl` (30 questions) before looking at retrieval results.
- `eval/run_eval.py` + `eval/metrics.py`; metric unit tests on a hand-computed example; determinism test.
- First run with `hash` defaults -> `eval/results/2026-12-15_hash_c800_o120.json`. Try `st` only if it installs
  within the session; if not, record that in the report.
- Accept: results JSON committed; rerun produces identical metrics; report quotes the numbers from the file.

### Day 6 - Wed 2026-12-16: Docker, CI, hardening, security review
- Dockerfile: install light requirements, copy `data/raw/` (always exists via `.gitkeep`; `COPY` cannot be
  optional), non-root user owning a writable `INDEX_DIR` (README shows a `-v` volume for persistence),
  `HEALTHCHECK` via `python -c "import urllib.request..."` (slim image has no curl); `.dockerignore` excludes `.git`,
  `.env`, `.index`, `.venv`, caches, `notebooks/`, `eval/results/`.
- CI: matrix 3.10/3.12, `ruff format --check`, a job that runs `docker build`, and a job running the eval on the
  fixture corpus (smoke, not the README numbers).
- Opus security review (path handling, input limits, secrets, error messages leaking paths) -> fix findings.
- Accept: CI YAML valid (checked with a YAML parse + review); all local gates pass; security review file has no
  open high findings.

### Day 7 - Thu 2026-12-17: tuning + README draft
- Small, recorded ablation: chunk size {500, 800, 1200} with the hash embedder (one results file each) and `st`
  if available. Pick defaults from the numbers; do not edit the frozen question set; report all rows (6).
- Opus code review of the whole codebase; fix accepted findings.
- Draft README (features, quickstart, config, API examples, eval table + result file names, limitations).
- Accept: every README number matches a committed results file; all gates pass.

### Day 8 - Fri 2026-12-18: README honesty check + buffer
- No new features. Finish anything moved from earlier days, otherwise only fixes.
- Honesty check: for each README claim, point to the test or results file that proves it (list in the report);
  remove anything unproven. Check tech stack vs requirements, data licenses vs `data/README.md`.
- Ask owner to push and confirm CI and Docker green; note the result in the report.
- Accept: definition of done checklist (section 9) ticked or each open item explained in the final report.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Python 3.10 dev shell vs 3.12 target: 3.12-only syntax breaks locally | ruff `py310`, CI matrix 3.10 + 3.12. |
| pip/network limited; torch too big for the dev shell | Hash embedder default; `st` optional and lazily imported; nothing in tests needs it. |
| Hash embedder gives weak retrieval on paraphrases | Expected; report it honestly; `st` numbers when available; eval set includes paraphrase questions to show the gap. |
| Corpus licence unclear or fetch blocked | Only sources from section 7; fallback to owner-written docs; every file recorded in `data/README.md`. |
| Eval overfitting (tuning on the same 30 questions) | Freeze questions before tuning; only 3-point ablation; all rows reported; chosen setting labelled optimistic; sample size in README. |
| Lexical leakage: questions copy document wording, flattering the hash embedder | Questions written without seeing retrieval output; paraphrase questions avoid target key words; per-type results reported. |
| Unauthenticated `/ingest` writes to disk | Localhost-only by design; Docker port bound to `127.0.0.1`; path guard, size/count limits, per-file parse errors contained. |
| Index swap not atomic on Windows | Versioned dirs + `CURRENT` pointer replaced with `os.replace` (section 5). |
| Python 3.10 is EOL (Oct 2026) | Supported only for the dev shell; 3.12 is the documented target. |
| CI/Docker cannot be verified by agents (no push, no Docker in shell) | Run the CI steps locally; owner confirms GitHub Actions and docker build; DoD notes who verified. |
| Index format drift breaks old indexes | `schema_version` + embedder check in `meta.json`; index is a cache, rebuild from `data/raw/`. |
| Scope creep (UI, rerankers, hybrid search) | Non-goals list; anything new goes to "Future work" in README, not the code. Hybrid/BM25 was added later as an opt-in mode (2026-12-23): see the note in section 2. |
| Schedule slip | Day 8 is buffer; unfinished items are reported, not hidden. |
