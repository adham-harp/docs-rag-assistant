import json
import shutil
from pathlib import Path

import pytest

from eval.metrics import Result, compute_metrics, first_rank, unique_documents
from eval.run_eval import (
    EvalError,
    load_questions,
    main,
    results_name,
    run_eval,
    write_results,
)

FIXTURES = Path(__file__).parent / "fixtures"

SMOKE_QUESTIONS = Path(__file__).parent / "eval_smoke_questions.jsonl"  # also used by CI
QUESTIONS = [json.loads(line) for line in SMOKE_QUESTIONS.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def corpus(tmp_path) -> dict:
    data = tmp_path / "corpus"
    shutil.copytree(FIXTURES, data)
    questions = tmp_path / "questions.jsonl"
    questions.write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS), encoding="utf-8")
    return {"data_dir": data, "questions_path": questions}


def test_unique_documents_keeps_best_position():
    assert unique_documents(["b", "b", "a", "b", "c", "a"]) == ["b", "a", "c"]
    assert first_rank(["a", "b"], ["z", "b"]) == 2
    assert first_rank(["a"], ["z"]) is None


def test_metrics_on_hand_computed_example():
    results = [
        Result("q1", "factual", ("a",), ("a", "b", "c"), False, ask_documents=("a", "b")),
        Result("q2", "paraphrase", ("c",), ("a", "b", "c"), abstained=True),
        Result("q3", "multi-doc", ("b", "d"), ("a", "b", "c"), abstained=False),
        Result("q4", "unanswerable", (), ("a",), abstained=True),
        Result("q5", "unanswerable", (), ("b",), abstained=False),
        Result("q6", "factual", ("z",), ("a", "b", "c"), False, ask_documents=("a",)),
    ]
    metrics = compute_metrics(results, [1, 3])

    assert metrics["answerable_questions"] == 4
    # first ranks: q1 = 1, q2 = 3, q3 = 2, q6 = absent
    assert metrics["hit_rate"]["@1"] == {"count": 1, "total": 4, "rate": 0.25}
    assert metrics["hit_rate"]["@3"] == {"count": 3, "total": 4, "rate": 0.75}
    assert metrics["mrr"]["@1"] == pytest.approx(1 / 4, abs=1e-6)
    assert metrics["mrr"]["@3"] == pytest.approx((1 + 1 / 3 + 1 / 2) / 4, abs=1e-6)
    # q3 finds b of {b, d} within three documents
    assert metrics["multi_doc_recall"]["@1"] == {"found": 0, "expected": 2, "mean": 0.0}
    assert metrics["multi_doc_recall"]["@3"] == {"found": 1, "expected": 2, "mean": 0.5}
    assert metrics["abstain"] == {
        "unanswerable_abstained": 1,
        "unanswerable_total": 2,
        "answerable_wrongly_abstained": 1,
        "answerable_total": 4,
    }
    assert metrics["ask_top_k_hit"] == {"count": 1, "total": 4}
    assert metrics["by_type"]["paraphrase"]["mrr"]["@3"] == pytest.approx(1 / 3, abs=1e-6)
    assert "hit_rate" not in metrics["by_type"]["unanswerable"]


def test_two_runs_give_identical_metrics(corpus):
    first = run_eval(**corpus)
    second = run_eval(**corpus)

    assert first["metrics"] == second["metrics"]
    assert first["per_question"] == second["per_question"]
    assert first["corpus"] == second["corpus"]
    assert first["corpus"]["documents"] == 4
    assert first["metrics"]["answerable_questions"] == 2
    assert first["metrics"]["ranking"] == "unique documents from the top 50 chunks"
    assert first["metrics"]["ask_top_k_hit"] == {"count": 2, "total": 2}
    assert [q["ask_top_k_hit"] for q in first["per_question"]] == [True, True, False]
    assert first["metrics"]["hit_rate"]["@5"]["count"] == 2
    assert first["metrics"]["multi_doc_recall"]["@5"]["mean"] == 1.0
    assert first["metrics"]["abstain"]["unanswerable_abstained"] == 1


def test_environment_does_not_change_settings(corpus, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("TOP_K=1\nHASH_DIM=8\n", encoding="utf-8")
    monkeypatch.setenv("MIN_SCORE", "0.9")
    monkeypatch.setenv("CHUNK_SIZE", "100")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-not-a-real-key")

    report = run_eval(**corpus)

    settings = report["settings"]
    assert (settings["top_k"], settings["min_score"], settings["chunk_size"]) == (5, 0.05, 800)
    assert settings["embedder_config"]["dim"] == 1024
    text = json.dumps(report)
    assert "sk-test" not in text
    assert json.dumps(str(tmp_path))[1:-1] not in text
    assert tmp_path.as_posix() not in text


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("[1, 2]", "question 1: not a JSON object"),
        ('{"question": "x", "type": "factual", "expected_sources": ["a"]}', "missing id"),
        ('{"id": "a", "type": "factual", "expected_sources": ["a"]}', "missing question"),
        ('{"id": "a", "question": "x", "expected_sources": ["a"]}', "missing type"),
        ('{"id": "a", "question": "x", "type": "factual"}', "missing expected_sources"),
    ],
)
def test_malformed_question_line(tmp_path, line, message):
    path = tmp_path / "bad.jsonl"
    path.write_text(line + "\n", encoding="utf-8")

    with pytest.raises(EvalError, match=message):
        load_questions(path)


def test_results_file_and_unknown_source(corpus, tmp_path):
    report = run_eval(**corpus, chunk_size=500, overlap=50)
    path = write_results(report, tmp_path / "out")

    assert path.name == results_name(report) == f"{report['date']}_hash_c500_o50.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report

    (corpus["data_dir"] / "trail_report.md").unlink()
    with pytest.raises(EvalError, match="not in the corpus: trail_report.md"):
        run_eval(**corpus)


def test_cli_with_another_corpus(corpus, tmp_path, capsys):
    args = ["--data-dir", str(corpus["data_dir"])]
    args += ["--questions", str(corpus["questions_path"])]
    out = tmp_path / "out"

    assert main([*args, "--output-dir", str(out)]) == 0
    (path,) = out.glob("*.json")
    assert json.loads(path.read_text(encoding="utf-8"))["corpus"]["documents"] == 4


@pytest.mark.parametrize("option", ["--data-dir", "--questions"])
def test_cli_keeps_other_corpora_out_of_the_committed_results(option, capsys):
    with pytest.raises(SystemExit) as exc:
        main([option, "x"])

    assert exc.value.code == 2 and "--output-dir" in capsys.readouterr().err


def test_results_name_includes_non_default_retrieval_mode():
    base = {"date": "2026-01-01", "settings": {"embedder": "hash", "chunk_size": 800}}
    base["settings"]["chunk_overlap"] = 120
    assert results_name(base) == "2026-01-01_hash_c800_o120.json"
    base["settings"]["retrieval_mode"] = "dense"
    assert results_name(base) == "2026-01-01_hash_c800_o120.json"
    base["settings"]["retrieval_mode"] = "bm25"
    assert results_name(base) == "2026-01-01_hash_c800_o120_bm25.json"


def test_run_eval_records_the_retrieval_mode(corpus):
    report = run_eval(**corpus, retrieval_mode="bm25")
    assert report["settings"]["retrieval_mode"] == "bm25"
    assert run_eval(**corpus)["settings"]["retrieval_mode"] == "dense"
    assert results_name(report).endswith("_c800_o120_bm25.json")
