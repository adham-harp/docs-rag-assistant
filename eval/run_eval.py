"""Build a fresh index from a corpus, run the question set and write a results file.

    python -m eval.run_eval --embedder hash --k 1 3 5 [--chunk-size 800 --overlap 120]
    [--retrieval-mode dense|bm25|hybrid]

Every setting is passed explicitly, so neither a local ``.env`` nor environment variables can
change a run. Result files hold no secrets and no absolute paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from app.config import Settings
from app.deps import Container, build_container
from app.ingest.loaders import list_supported_files
from app.ingest.service import ingest
from app.llm.backends import NOT_FOUND
from app.retrieval.embedders import EmbedderError
from eval.metrics import (
    UNANSWERABLE,
    Result,
    ask_hit,
    compute_metrics,
    expected_ranks,
    first_rank,
    unique_documents,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw"
QUESTIONS = REPO_ROOT / "eval" / "questions.jsonl"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
RETRIEVE_CHUNKS = 50  # collapsed to unique documents, so @5 is defined
QUESTION_TYPES = ("factual", "paraphrase", "multi-doc", UNANSWERABLE)
REQUIRED_KEYS = ("id", "question", "type", "expected_sources")


class EvalError(RuntimeError):
    """The run cannot produce trustworthy numbers."""


def make_settings(
    embedder: str,
    chunk_size: int,
    overlap: int,
    data_dir: Path,
    index_dir: Path,
    retrieval_mode: str = "dense",
) -> Settings:
    """Settings with every field given; defaults are read from the class, never from ``.env``."""
    defaults = {name: field.default for name, field in Settings.model_fields.items()}
    values = defaults | {
        "embedding_backend": embedder,
        "llm_provider": "extractive",
        "llm_api_key": SecretStr(""),
        "data_dir": str(data_dir),
        "index_dir": str(index_dir),
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "retrieval_mode": retrieval_mode,
    }
    return Settings(_env_file=None, **values)


def load_questions(path: Path) -> tuple[list[dict[str, Any]], str]:
    """The questions and the sha256 of the file (with LF line ends, so checkouts agree)."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    questions = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]
    for number, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            raise EvalError(f"question {number}: not a JSON object")
        missing = [key for key in REQUIRED_KEYS if key not in q]
        if missing:
            raise EvalError(f"question {number}: missing {', '.join(missing)}")
    if not questions:
        raise EvalError("the question set is empty")
    if len({q["id"] for q in questions}) != len(questions):
        raise EvalError("question ids are not unique")
    for q in questions:
        if q["type"] not in QUESTION_TYPES:
            raise EvalError(f"{q['id']}: unknown type {q['type']!r}")
        if bool(q["expected_sources"]) == (q["type"] == UNANSWERABLE):
            raise EvalError(f"{q['id']}: expected_sources do not fit type {q['type']!r}")
    return questions, hashlib.sha256(raw).hexdigest()


def build_index(container: Container) -> dict[str, str]:
    """Ingest the whole corpus and return ``{doc_id: file name relative to the data dir}``."""
    report = ingest(container, ["*"], [])
    if report["skipped"]:
        reasons = "; ".join(f"{s['path']}: {s['reason']}" for s in report["skipped"])
        raise EvalError(f"files were skipped during ingest: {reasons}")
    if not report["ingested"]:
        raise EvalError("no documents to evaluate")
    files = list_supported_files(Path(container.settings.data_dir))
    # Same id rule as load_file: the sha256 of the relative POSIX path.
    return {hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16]: rel for rel, _ in files}


def run_question(container: Container, names: dict[str, str], question: dict[str, Any]) -> Result:
    store = container.index.store
    text = question["question"].strip()  # as the API does
    ranked = container.retriever.retrieve(store, text, RETRIEVE_CHUNKS)
    # The same call as POST /ask with the default top_k.
    found = container.retriever.retrieve(store, text, container.settings.top_k)
    answer = container.backend.answer(text, found)
    # The backend only uses chunks above min_score; answer.sources is empty on abstain.
    used = [s for s in found if s.score > container.settings.min_score]
    return Result(
        qid=question["id"],
        type=question["type"],
        expected=tuple(question["expected_sources"]),
        ranking=tuple(unique_documents(names[s.chunk.doc_id] for s in ranked)),
        abstained=answer.text == NOT_FOUND,
        ask_documents=tuple(unique_documents(names[s.chunk.doc_id] for s in used)),
    )


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _label(path: Path) -> str:
    """Repo-relative POSIX path, or only the name for a path outside the repo."""
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return resolved.name


def run_eval(
    embedder: str = "hash",
    ks: Sequence[int] = (1, 3, 5),
    chunk_size: int = 800,
    overlap: int = 120,
    data_dir: Path = DATA_DIR,
    questions_path: Path = QUESTIONS,
    retrieval_mode: str = "dense",
) -> dict[str, Any]:
    """Run the evaluation on a fresh temporary index and return the results document."""
    started = time.perf_counter()
    ks = sorted(set(ks))
    if not ks or ks[0] < 1 or ks[-1] > RETRIEVE_CHUNKS:
        raise EvalError(f"k values must be between 1 and {RETRIEVE_CHUNKS}")
    data_dir = Path(data_dir).resolve()
    questions, questions_hash = load_questions(Path(questions_path))

    with tempfile.TemporaryDirectory(prefix="rag-eval-") as tmp:
        settings = make_settings(
            embedder, chunk_size, overlap, data_dir, Path(tmp) / "index", retrieval_mode
        )
        container = build_container(settings)
        names = build_index(container)
        unknown = sorted(
            {s for q in questions for s in q["expected_sources"]} - set(names.values())
        )
        if unknown:
            raise EvalError(f"expected sources are not in the corpus: {', '.join(unknown)}")
        results = [run_question(container, names, q) for q in questions]
        store = container.index.store
        file_hashes = sorted(d.sha256 for d in store.documents())
        corpus = {
            "data_dir": _label(data_dir),
            "documents": store.n_docs,
            "chunks": store.n_chunks,
            "fingerprint_sha256": hashlib.sha256("\n".join(file_hashes).encode()).hexdigest(),
        }
        embedder_config = container.embedder.config

    # Result files do not count as changes; --no-optional-locks keeps git from writing.
    status = _git(
        "--no-optional-locks", "status", "--porcelain", "--", ".", ":(exclude)eval/results"
    )
    per_question = []
    for question, result in zip(questions, results, strict=True):
        per_question.append(
            {
                "id": result.qid,
                "type": result.type,
                "expected_sources": list(result.expected),
                "expected_heading": question.get("expected_heading"),
                "ranks": expected_ranks(result.ranking, result.expected),
                "first_rank": first_rank(result.ranking, result.expected),
                "top_documents": list(result.ranking[: ks[-1]]),
                "abstained": result.abstained,
                "ask_top_k_documents": list(result.ask_documents),
                "ask_top_k_hit": ask_hit(result),
            }
        )
    return {
        "schema_version": 1,
        "date": date.today().isoformat(),
        "git_commit": _git("rev-parse", "HEAD"),
        # True: the code that ran differs from git_commit (or has untracked files).
        "git_dirty": None if status is None else bool(status),
        "settings": {
            "embedder": embedder,
            "embedder_config": embedder_config,
            "retrieval_mode": settings.retrieval_mode,
            "llm": settings.llm_provider,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": settings.top_k,
            "min_score": settings.min_score,
            "k": ks,
            "retrieve_chunks": RETRIEVE_CHUNKS,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "pypdf": version("pypdf"),
        },
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "corpus": corpus,
        "questions": {
            "file": _label(Path(questions_path)),
            "sha256": questions_hash,
            "total": len(questions),
            "by_type": dict(sorted(Counter(q["type"] for q in questions).items())),
        },
        "wall_time_seconds": round(time.perf_counter() - started, 3),
        "metrics": {
            "ranking": f"unique documents from the top {RETRIEVE_CHUNKS} chunks",
            **compute_metrics(results, ks),
        },
        "per_question": per_question,
    }


def results_name(report: dict[str, Any]) -> str:
    s = report["settings"]
    mode = s.get("retrieval_mode", "dense")
    # The default mode keeps the original name, so existing result files stay valid.
    suffix = "" if mode == "dense" else f"_{mode}"
    return f"{report['date']}_{s['embedder']}_c{s['chunk_size']}_o{s['chunk_overlap']}{suffix}.json"


def write_results(report: dict[str, Any], output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / results_name(report)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=2) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_eval", description=__doc__)
    parser.add_argument("--embedder", choices=("hash", "st"), default="hash")
    parser.add_argument("--retrieval-mode", choices=("dense", "bm25", "hybrid"), default="dense")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument(
        "--chunk-size", type=int, default=Settings.model_fields["chunk_size"].default
    )
    parser.add_argument(
        "--overlap", type=int, default=Settings.model_fields["chunk_overlap"].default
    )
    parser.add_argument("--data-dir", type=Path, help="default: data/raw")
    parser.add_argument("--questions", type=Path, help="default: eval/questions.jsonl")
    parser.add_argument("--output-dir", type=Path, help="default: eval/results")
    args = parser.parse_args(argv)
    # The file name does not say which corpus ran: never overwrite real results with another.
    if (args.data_dir or args.questions) and not args.output_dir:
        parser.error("--data-dir and --questions need --output-dir")
    try:
        report = run_eval(
            args.embedder,
            args.k,
            args.chunk_size,
            args.overlap,
            args.data_dir or DATA_DIR,
            args.questions or QUESTIONS,
            args.retrieval_mode,
        )
    # ValueError covers invalid settings (pydantic) and malformed question lines.
    except (EvalError, EmbedderError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    path = write_results(report, args.output_dir or RESULTS_DIR)
    print(json.dumps(report["metrics"], indent=2))
    print(f"written: {_label(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
