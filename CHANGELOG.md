# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Version 0.1.0 was
tagged (`v0.1.0`, commit 54c6d4e) and released manually in the GitHub web interface on 2026-12-25;
its entries are taken from the commit history up to 2026-12-23.

## [Unreleased]

### Added

- GitHub Codespaces configuration in `.devcontainer/` (not verified until first opened).
- Release workflow `.github/workflows/release.yml` for future tags (v0.1.1 and later): on a
  `v*.*.*` tag it checks that the commit is on `main`, runs ruff and pytest, pushes the image to
  GHCR and creates a GitHub Release from the matching changelog section (marked as a pre-release
  when the tag contains `-`). Not verified until the first run.
- Repository setup scripts `scripts/github_setup.sh` and `scripts/github_setup.ps1` with a dry-run
  option (not run yet).
- "Try it" section in the README.

## [0.1.0] - 2026-12-25

### Added

- Document models, loaders for `.md`, `.txt` and text-based `.pdf`, and a deterministic chunker.
- Hashing embedder and an optional sentence-transformers embedder.
- Persisted numpy vector store.
- Retrieval, extractive and optional OpenAI-compatible answer backends, and the `/ingest`, `/ask`
  and `/health` API.
- Optional `bm25` and `hybrid` retrieval modes.
- Re-runnable retrieval evaluation harness in `eval/`, a frozen 30-question evaluation set, and the
  option to evaluate another corpus and question set.
- Dockerfile that runs the container as a non-root user, with a healthcheck and the sample corpus.
- GitHub Actions workflow with test, Docker smoke and evaluation smoke jobs, with job timeouts and
  concurrency control.

### Fixed

- Limit the length of each path accepted by `/ingest`.

### Tests

- Tests for reading settings from a `.env` file.
- Tests for heading-only abstention, index recovery and per-process snapshots.

### Documentation

- README, build plan (`docs/PLAN.md`), daily reports and reviews in `docs/`.
- Evaluation results for chunk size and for the retrieval modes.
- Note that a code block split across chunks can be quoted.
- Removed duplicate retrieval mode sections and unmeasured timings from the README.

### Build

- `.dockerignore` ignores nested `.env` files in images.

### Notes

- The owner reported the first GitHub Actions run (Python 3.10 and 3.12 tests, Docker smoke test and
  evaluation smoke run) green on 2026-12-25. Windows and macOS are not verified.
