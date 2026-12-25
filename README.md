# docs-rag-assistant

[![CI](https://github.com/adham-harp/docs-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/adham-harp/docs-rag-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Question answering over your own documents, served by FastAPI. It splits `.md`, `.txt` and
text-based `.pdf` files (or inline text) into chunks, keeps a local vector index, and answers a
question with sentences quoted from the best matching chunks, together with their sources.

It runs without API keys or model downloads. The default embedder is a hashing embedder that
matches words, not meaning, and the default answer backend quotes text instead of writing new
text. Both have clear limits: see [Evaluation](#evaluation) and [Limitations](#limitations).

The repository includes a sample corpus: 15 pages of the FastAPI tutorial in `data/raw/`.

## What it does

- `POST /ingest`: add files from the data directory, or inline text. Unchanged files are skipped,
  edited files are re-chunked, and the index is saved to disk.
- `POST /ask`: retrieve the top chunks and answer with `[n]` citations that point into `sources`,
  or reply "I could not find this in the indexed documents."
- `GET /health`: status, backends and index size.
- Optional: `RETRIEVAL_MODE=bm25` or `hybrid` instead of the default dense (vector) search; see
  [Evaluation](#evaluation) for what was measured.
- Optional: an OpenAI-compatible chat backend, which falls back to the quoting backend on failure.
- Optional: a sentence-transformers embedder (never run against the real library, see
  [Limitations](#limitations)).
- A re-runnable retrieval evaluation in `eval/`.

## Quickstart

Python 3.12 is the target version; the CI test job runs on 3.10 and 3.12 (reported green by the
owner on 2026-12-25). The committed results here were produced with Python 3.10, which also works
but is end-of-life. Run every command from the repository root.

### Try it

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/adham-harp/docs-rag-assistant)

- **GitHub Codespaces** (configuration in `.devcontainer/`, not verified yet: the Codespace has not
  been opened). The repository is private, so the badge works only for people with access to the
  repository. In the Codespace terminal, start the server, then call it from a second terminal.
  The API has no authentication. Codespaces forwards ports as private by default; do not change it.
  The server also only accepts `localhost` and `127.0.0.1` as `Host`, but that is not a protection
  for forwarded ports, so call it from inside the Codespace as below.

  ```bash
  uvicorn app.main:app --host 127.0.0.1 --port 8000
  curl -X POST http://127.0.0.1:8000/ingest -H 'Content-Type: application/json' -d '{"paths": ["*"]}'
  curl -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"question": "How do I declare a request body with a Pydantic model?"}'
  ```

- **Docker image from GHCR**: `ghcr.io/adham-harp/docs-rag-assistant`, published by the release
  workflow for tags after v0.1.0 (v0.1.1 and later); not verified yet. The package is private by
  default, so pulling it needs `docker login ghcr.io` with a token that has the `read:packages`
  scope, unless the owner makes the package public. Run it with the `docker run` command in
  [Docker](#docker) after replacing the image name.
- **There is no public hosted demo**, because the service has no authentication.

### Linux and macOS

Checked on Linux with Python 3.10; not run on macOS.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' -d '{"paths": ["*"]}'
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How do I declare a request body with a Pydantic model?"}'
```

### Windows (PowerShell)

Not verified on Windows.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ingest `
  -ContentType 'application/json' -Body '{"paths": ["*"]}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType 'application/json' `
  -Body '{"question": "How do I declare a request body with a Pydantic model?"}'
```

### Docker

The CI `docker` job builds this image, waits for its healthcheck and smoke-tests `/health`,
`/ingest` and `/ask` (reported green by the owner on 2026-12-25). The `docker run` options below,
including the volume, were not run separately.

```bash
docker build -t docs-rag-assistant .
docker run --rm -p 127.0.0.1:8000:8000 -v rag-index:/var/lib/rag-index docs-rag-assistant
```

Then call `/ingest` and `/ask` as above. **Always publish the port on `127.0.0.1`**: inside the
container the server listens on `0.0.0.0` and it has no authentication. The image holds the sample
corpus, runs as a non-root user and reports unhealthy unless `/health` says `"ok"`. The `-v` volume
keeps the index between runs.

The following notes are **unverified**:

- To pass settings from `.env`, add `--env-file .env -e INDEX_DIR=/var/lib/rag-index`. The `-e`
  is needed because `.env.example` sets `INDEX_DIR=.index`, which the image user cannot write to.
- To use your own files, add `-v "$PWD/data/raw:/code/data/raw:ro"`. They must be readable by
  uid 10001.
- To delete the saved index, run `docker volume rm rag-index`.
- Inside the container, `localhost` in `LLM_BASE_URL` means the container, not your machine.
- The image contains everything in `data/`. Do not share an image built with private documents.

### Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python -m pytest -q
```

## Configuration

Set environment variables, or copy `.env.example` to `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `EMBEDDING_BACKEND` | `hash` | `hash`, or `st` for sentence-transformers |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | model used by `st` |
| `HASH_DIM` | `1024` | vector size of the hashing embedder |
| `LLM_PROVIDER` | `extractive` | `extractive`, or `openai_compat` |
| `LLM_BASE_URL` | empty | required for `openai_compat`, for example `http://localhost:11434/v1` |
| `LLM_MODEL` | empty | required for `openai_compat` |
| `LLM_API_KEY` | empty | sent as a bearer token if set |
| `DATA_DIR` | `data/raw` | the only directory `/ingest` reads files from |
| `INDEX_DIR` | `.index` (the image sets `/var/lib/rag-index`) | where the index is saved |
| `CHUNK_SIZE` | `800` | characters per chunk |
| `CHUNK_OVERLAP` | `120` | characters of overlap, smaller than `CHUNK_SIZE` |
| `TOP_K` | `5` | chunks used by `/ask` (1-20) |
| `MIN_SCORE` | `0.05` | chunks at or below this similarity are ignored (0-1) |
| `RETRIEVAL_MODE` | `dense` | `dense` (default), `bm25` (lexical) or `hybrid` (dense plus bm25, reciprocal rank fusion); see [Evaluation](#evaluation) and [Limitations](#limitations) |

- After changing `CHUNK_SIZE` or `CHUNK_OVERLAP`, ingest again; affected documents are re-chunked.
  Inline documents have to be sent again.
- After changing `RETRIEVAL_MODE`, restart the server; no re-ingest is needed.
- After changing `EMBEDDING_BACKEND`, `EMBEDDING_MODEL` or `HASH_DIM`, delete `INDEX_DIR`; an index
  built with another embedder is refused.
- With `openai_compat`, the question and the retrieved chunks are sent to `LLM_BASE_URL`. With a
  hosted API they leave your machine, so use `https` for a remote `LLM_BASE_URL`. This backend is
  tested only with a mocked HTTP server.

To use your own documents, put them in `data/raw/` (or point `DATA_DIR` elsewhere) and ingest
them, or send their text inline.

## API

Output below is from a local run with the default settings, after `{"paths": ["*"]}` had ingested
the 15 sample pages (333 chunks). A longer run is recorded in `docs/reports/day4_smoke.txt`.

Add an inline document:

```
POST /ingest
{"documents":[{"title":"Note","text":"The staging server restarts every Sunday night."}]}

200
{"ingested":[{"doc_id":"ab8a5a9250c36b26","title":"Note","chunks":1}],"skipped":[],"total_documents":16,"total_chunks":334}
```

Ask a question:

```
POST /ask
{"question":"When does the staging server restart?","top_k":1}

200
{"answer":"The staging server restarts every Sunday night. [1]","sources":[{"rank":1,"doc_id":"ab8a5a9250c36b26","title":"Note","source":"inline","chunk_id":"ab8a5a9250c36b26:0","score":0.4181,"snippet":"The staging server restarts every Sunday night."}],"backend":{"embedder":"hash","llm":"extractive","fallback":false}}
```

A question the sample pages do not cover:

```
POST /ask
{"question":"How do I enable GZip compression for large responses?"}

200
{"answer":"I could not find this in the indexed documents.","sources":[],"backend":{"embedder":"hash","llm":"extractive","fallback":false}}
```

Do not rely on this: in the evaluation only 1 of 5 such questions was refused (dense mode).

```
GET /health

200
{"status":"ok","embedder":"hash","llm":"extractive","documents":16,"chunks":334}
```

`/ask` on an empty index returns 409 `{"detail":"index is empty, call /ingest first"}`.

Limits: 100 paths and 50 inline documents per request, 2 MB of text per document, 10 MB per request
body, 20 MB per file, 500 pages per PDF, 5,000 chunks per document, 20,000 chunks in the index,
1,000 characters per question, 1,024 characters per path. Paths that leave `DATA_DIR` are
rejected.

## Evaluation

30 questions on the sample corpus (`eval/questions.jsonl`): 12 factual, 8 paraphrase,
5 multi-document and 5 unanswerable. Ranking metrics cover the 25 answerable questions, at
**document level**: did an expected file appear among the first k different files in the top 50
chunks?

Dense retrieval (the default mode), `hash` embedder, overlap 120:

| Chunk size | Chunks | hit@1 | hit@3 | hit@5 | MRR@5 | In the 5 chunks `/ask` uses | Multi-doc sources found @5 | Result file in `eval/results/` |
|---|---|---|---|---|---|---|---|---|
| 500 | 495 | 14/25 (56%) | 16/25 (64%) | 19/25 (76%) | 0.630 | 19/25 | 7/10 | `2026-12-22_hash_c500_o120.json` |
| **800** (default) | 333 | 15/25 (60%) | 19/25 (76%) | 19/25 (76%) | 0.673 | 18/25 | 7/10 | `2026-12-22_hash_c800_o120.json` |
| 1200 | 277 | 12/25 (48%) | 16/25 (64%) | 20/25 (80%) | 0.592 | 17/25 | 8/10 | `2026-12-22_hash_c1200_o120.json` |

The default of 800 was **selected on this question set (optimistic)**: there is no held-out set.
With 25 questions, one question is 4 points, and gaps of 1-2 questions (such as 1200 at hit@5, or
500 on the `/ask` chunks) mean nothing. 800 was kept because no other size is clearly better.

By question type at chunk size 800, dense mode:

| Type | Questions | hit@1 | hit@5 |
|---|---|---|---|
| factual | 12 | 10 | 11 |
| paraphrase | 8 | 1 | 4 |
| multi-doc (at least one expected file) | 5 | 4 | 4 |

- **Paraphrased questions are the weak point.** A word-matching embedder struggles when the
  question uses other words than the page: 1/8 at rank 1 in dense mode (bm25 2/8, hybrid 0/8).
- **Abstaining is weak.** 1/5 unanswerable questions were refused in dense mode at all three chunk sizes;
  0/5 in bm25 and hybrid at 800.
  None of the 25 answerable questions was refused, which does not mean they were answered correctly.
- **Answer correctness is not measured.** These numbers only say whether the right file was
  retrieved.
- Two labels are ambiguous: q14 and q16 could each list one more source. The question set was
  frozen, so it was not changed.
- There are no results for the `st` embedder.

### Retrieval modes

`RETRIEVAL_MODE` selects how chunks are ranked: `dense` (the default, cosine similarity of the
embedder vectors), `bm25` (lexical scoring only), or `hybrid` (dense and bm25 rankings combined
with reciprocal rank fusion). The modes were added after the weak paraphrase results above. All
three were run on the same 25 answerable and 5 unanswerable questions, `hash` embedder, chunk
size 800, overlap 120, on a clean git tree (commit 380480c, `git_dirty` false in each file):

| Mode | hit@1 | hit@3 | hit@5 | MRR@5 | Paraphrase hit@1 / @3 / @5 (of 8) | In the 5 chunks `/ask` uses | Multi-doc sources found @5 | Unanswerable abstained | Result file in `eval/results/` |
|---|---|---|---|---|---|---|---|---|---|
| dense (default) | 15/25 | 19/25 | 19/25 | 0.673 | 1 / 4 / 4 | 18/25 | 7/10 | 1/5 | `2026-12-23_hash_c800_o120.json` |
| bm25 | 18/25 | 19/25 | 21/25 | 0.751 | 2 / 2 / 4 | 19/25 | 10/10 | 0/5 | `2026-12-23_hash_c800_o120_bm25.json` |
| hybrid | 14/25 | 22/25 | 22/25 | 0.687 | 0 / 6 / 6 | 22/25 | 9/10 | 0/5 | `2026-12-23_hash_c800_o120_hybrid.json` |

How to read this:

- It is the same small question set as above, with no held-out set. One question is 4 points, so
  differences of 1-2 questions are not meaningful.
- Hybrid is lower than dense at hit@1 (14/25 against 15/25) and at paraphrase hit@1 (0/8 against
  1/8); it is higher at hit@3 and hit@5 (22/25 against 19/25). bm25 is higher than dense at hit@1
  and hit@5 but lower at paraphrase hit@3 (2/8 against 4/8). None of this shows that one mode is
  better.
- bm25 and hybrid abstained on 0 of the 5 unanswerable questions, dense on 1 of 5. That is a
  weakness, not a gain.
- Nothing was tuned on this set: no parameter was changed after seeing these numbers. The default
  stays `dense`.
- `hybrid` fuses two word-matching methods (hashed words and BM25); it is not semantic search.
  `hybrid` with the `st` embedder is not measured.
- Answer correctness is still not measured.

Re-run a mode (writes a file with a `_bm25` or `_hybrid` suffix; `dense` keeps the plain name):

```bash
.venv/bin/python -m eval.run_eval --retrieval-mode <mode>
```

Run the default (dense) again (this writes a dated file to `eval/results/`, replacing one of the
same name):

```bash
.venv/bin/python -m eval.run_eval --embedder hash --k 1 3 5 --chunk-size 800 --overlap 120
```

## Limitations

- **No authentication.** For localhost use only: anyone who can reach the port can read and write
  the index. Requests whose `Host` is not `localhost` or `127.0.0.1` are rejected.
- **One worker only.** Each process holds its own copy of the index and does not see documents
  ingested by another. Do not use `--workers` or run two servers on one `INDEX_DIR`.
- If the index is corrupt, `/health` reports `"degraded"` and `/ingest` and `/ask` return 503.
  Delete `INDEX_DIR`, restart and ingest again.
- The default backend quotes sentences; some may be off topic. Headings and fenced code blocks are
  skipped when quoting, but a code block split across two chunks may not be recognised, so a line
  of code can be quoted. A question that matches only headings or code usually gets no answer.
- With `openai_compat`, neither the answer nor its `[n]` citations are checked against the sources,
  and text in a document can try to steer the model (prompt injection).
- **`bm25` and `hybrid` build a lexical index in memory.** It is built on the first question after
  a start or an index change and kept until the chunks change. Build time and memory use were not
  measured, and both grow with the index size. Do not use these modes with large indexes or on a
  server that others can reach. `dense` has no such cost.
- In `bm25` mode fewer than `TOP_K` chunks may be used: chunks that share no query term are not
  returned, and `MIN_SCORE` is applied to the dense score after the top `TOP_K` cut, so a chunk
  with a tiny dense score can take a slot and then be dropped.
- In `bm25` and `hybrid` mode the `score` in `sources` is still the dense cosine, so the sources
  may not be in descending `score` order. `/health` does not report the retrieval mode.
- The bm25 tokenizer splits `snake_case` words; the extractive answer backend does not, so the
  two can disagree on which words match.
- The index stores document text unencrypted in `INDEX_DIR`.
- A path in `/ingest` is limited to 1,024 characters.
- PDFs must contain text; there is no OCR.
- The `st` embedder has not been run against the real sentence-transformers library; its tests use
  a stand-in, and the tests that need the library are skipped.
- Python 3.12 is the target version; it is covered by the CI test job only (reported green by the
  owner on 2026-12-25), not by the committed evaluation results, which used Python 3.10.
- **Not verified:** Windows, macOS, and the Docker run options other than the CI smoke test.

## Future work

- Track code fence state across chunks.
- Add a lock file and run `pip-audit`.
- Pin GitHub Actions by commit SHA and the base image by digest.
- Measure the build time and memory of the BM25 index, and build it at ingest time instead of on the first question.
- Evaluate the `st` embedder with a pinned model revision, and the retrieval modes with it.

## Tech stack

Direct dependencies are pinned to exact versions; transitive dependencies are not locked.

- Runtime (`requirements.txt`): FastAPI, uvicorn, pydantic-settings, numpy, pypdf, httpx
- Optional (`requirements-ml.txt`): sentence-transformers
- Development (`requirements-dev.txt`): pytest, ruff
- Docker (`python:3.12-slim`), GitHub Actions

The vector store is a numpy matrix with exact cosine search (used by `dense` and `hybrid`; `bm25` and `hybrid` add an in-memory BM25 index). See `docs/PLAN.md` for the design.

## Licenses

The code is MIT, see [LICENSE](LICENSE). **The documents in `data/raw/` are not covered by it.**
They are FastAPI documentation pages, MIT licensed, Copyright (c) 2018 Sebastián Ramírez, see
[data/FASTAPI_LICENSE.txt](data/FASTAPI_LICENSE.txt). Source, commit and checksum of every file are
in [data/README.md](data/README.md).

## Contributing, security and changelog

- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Changelog](CHANGELOG.md)
