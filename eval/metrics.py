"""Retrieval metrics on rankings of unique source documents (docs/PLAN.md section 6).

A "ranking" is a list of file names, best first, without repeats. Ranks are 1-based.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

UNANSWERABLE = "unanswerable"
MULTI_DOC = "multi-doc"


@dataclass(frozen=True)
class Result:
    """What one question produced."""

    qid: str
    type: str
    expected: tuple[str, ...]
    ranking: tuple[str, ...]
    abstained: bool
    # Unique documents of the top_k chunks above min_score, which is what /ask can use.
    ask_documents: tuple[str, ...] = ()


def unique_documents(chunk_sources: Iterable[str]) -> list[str]:
    """Collapse the sources of ranked chunks to documents, keeping each one's best position."""
    return list(dict.fromkeys(chunk_sources))


def expected_ranks(ranking: Sequence[str], expected: Sequence[str]) -> dict[str, int | None]:
    """Rank of every expected source, ``None`` if it is not in the ranking."""
    positions = {name: rank for rank, name in enumerate(ranking, start=1)}
    return {name: positions.get(name) for name in expected}


def first_rank(ranking: Sequence[str], expected: Sequence[str]) -> int | None:
    """Rank of the best ranked expected source, ``None`` if none is in the ranking."""
    found = [rank for rank in expected_ranks(ranking, expected).values() if rank is not None]
    return min(found, default=None)


def ask_hit(result: Result) -> bool:
    """True if an expected source is among the documents of the top_k chunks above min_score."""
    return bool(set(result.ask_documents) & set(result.expected))


def hit_rate(results: Sequence[Result], k: int) -> dict[str, Any]:
    """Questions with at least one expected source in the top ``k``."""
    ranks = [first_rank(r.ranking, r.expected) for r in results]
    count = sum(1 for rank in ranks if rank is not None and rank <= k)
    return {"count": count, "total": len(results), "rate": _mean(count, len(results))}


def mrr(results: Sequence[Result], k: int) -> float | None:
    """Mean of 1/rank of the first expected source within the top ``k`` (0 if absent)."""
    ranks = [first_rank(r.ranking, r.expected) for r in results]
    total = sum(1.0 / rank for rank in ranks if rank is not None and rank <= k)
    return _mean(total, len(results))


def recall(results: Sequence[Result], k: int) -> dict[str, Any]:
    """Mean over questions of the share of expected sources in the top ``k``.

    ``found`` and ``expected`` are the pooled source counts behind it.
    """
    found = expected = 0
    shares = 0.0
    for r in results:
        hits = len(set(r.ranking[:k]) & set(r.expected))
        found += hits
        expected += len(set(r.expected))
        shares += hits / len(set(r.expected))
    return {"found": found, "expected": expected, "mean": _mean(shares, len(results))}


def compute_metrics(results: Sequence[Result], ks: Sequence[int]) -> dict[str, Any]:
    """The ``metrics`` block of a results file.

    Unanswerable questions count only towards the abstain numbers. A metric over no questions
    is ``None``.
    """
    answerable = [r for r in results if r.type != UNANSWERABLE]
    unanswerable = [r for r in results if r.type == UNANSWERABLE]

    def ranking_metrics(group: Sequence[Result]) -> dict[str, Any]:
        return {
            "hit_rate": {f"@{k}": hit_rate(group, k) for k in ks},
            "mrr": {f"@{k}": mrr(group, k) for k in ks},
        }

    by_type: dict[str, Any] = {}
    for kind in sorted({r.type for r in results}):
        group = [r for r in results if r.type == kind]
        entry: dict[str, Any] = {"questions": len(group)}
        if kind != UNANSWERABLE:
            entry |= ranking_metrics(group)
        entry["abstained"] = sum(r.abstained for r in group)
        by_type[kind] = entry

    multi = [r for r in results if r.type == MULTI_DOC]
    return {
        "answerable_questions": len(answerable),
        **ranking_metrics(answerable),
        "multi_doc_recall": {f"@{k}": recall(multi, k) for k in ks},
        "ask_top_k_hit": {
            "count": sum(ask_hit(r) for r in answerable),
            "total": len(answerable),
        },
        "abstain": {
            "unanswerable_abstained": sum(r.abstained for r in unanswerable),
            "unanswerable_total": len(unanswerable),
            "answerable_wrongly_abstained": sum(r.abstained for r in answerable),
            "answerable_total": len(answerable),
        },
        "by_type": by_type,
    }


def _mean(total: float, count: int) -> float | None:
    return round(total / count, 6) if count else None
