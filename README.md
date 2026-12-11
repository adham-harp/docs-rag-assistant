# docs-rag-assistant

Ask questions about your own documents: ingest, retrieve, answer with sources, and measure the quality.

> **Status: in progress.** This README is filled in as features land. Only finished, tested features are listed below.

## Tech stack
Dependencies are pinned in `requirements*.txt`.
- Python 3.12 (supported target), FastAPI, uvicorn
- CI is configured for Python 3.10 and 3.12 but not yet verified on GitHub. Python 3.10 is end-of-life and is kept only because the dev shell uses it.
- pydantic-settings, numpy, pypdf, httpx
- pytest, ruff, Docker, GitHub Actions
- Optional (`requirements-ml.txt`): sentence-transformers

The embedder, vector store and answer backend are being built; see `docs/PLAN.md`.

## Features
_Coming soon._

## Getting started
_Coming soon._

## Project structure
See `docs/PLAN.md` for the architecture and the build plan.

## License
MIT - see [LICENSE](LICENSE).

Code is MIT; documents in data/raw/ keep their own licenses, see data/README.md
