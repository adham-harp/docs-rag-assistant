# Contributing

Thanks for your interest. This is a small project, so the process is short. Please read the rules
at the end: they matter more than the mechanics.

## Development setup

Python 3.10 or newer is required (`requires-python = ">=3.10"`). Run every command from the
repository root.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes the runtime requirements, pytest and ruff. The optional
sentence-transformers embedder needs `requirements-ml.txt`; tests that need it are skipped when it
is not installed.

On Windows use `.\.venv\Scripts\python.exe -m ...` in place of `.venv/bin/python -m ...`.

## Checks

These are the same checks that CI runs. Run them before opening a pull request.

```bash
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m pytest -q
```

To apply formatting, run `.venv/bin/python -m ruff format .`.

### Re-running the evaluation

If your change can affect retrieval (chunking, embedding, scoring, retrieval modes), re-run the
evaluation and compare with the committed results in `eval/results/`:

```bash
.venv/bin/python -m eval.run_eval --embedder hash --k 1 3 5 --chunk-size 800 --overlap 120
.venv/bin/python -m eval.run_eval --retrieval-mode <mode>
```

See the Evaluation section of the [README](README.md) for what each option does.

## Commits and pull requests

- Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `test:`,
  `docs:`, `ci:`, `build:`, `chore:`.
- Keep commits small and focused. One logical change per commit.
- Fork the repository, create a branch, and open a pull request against `main`. Fill in the pull
  request template.
- Add or update tests for behavior changes. A bug fix should come with a test that fails without
  the fix.
- Do not commit secrets. Use `.env.example` for documented settings; real `.env` files are ignored.

## Project rules

1. **Quality claims need a number.** Any statement about retrieval or answer quality (better,
   faster, more accurate) must be backed by a result from `eval/` that anyone can re-run. Commit the
   result file under `eval/results/` and cite it.
2. **README claims must be tested.** Describe only features that exist and are covered by tests or
   by a documented, re-runnable check. If something is not verified, say so in the README, as the
   Limitations section already does.
3. **Documents must be redistributable.** Only add documents to `data/` that you own or that have
   an open license that allows redistribution. Record the source, the license and a checksum in
   [data/README.md](data/README.md), and include the license text if the license requires it.
4. **Local use only.** The service has no authentication and is meant for localhost. Changes should
   not suggest otherwise.

## Reporting problems

Use the issue templates for bugs and feature requests. For security problems, do not open a public
issue: see [SECURITY.md](SECURITY.md).

By contributing you agree that your contribution is licensed under the [MIT License](LICENSE) of
this repository. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).
