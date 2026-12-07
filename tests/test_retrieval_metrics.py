import pytest

from app.evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision() -> None:
    assert precision_at_k(
        ["A", "B", "C"],
        {"A", "C"},
        3,
    ) == pytest.approx(2 / 3)


def test_recall() -> None:
    assert (
        recall_at_k(
            ["A", "B"],
            {"A", "C"},
            2,
        )
        == 0.5
    )


def test_reciprocal_rank() -> None:
    assert (
        reciprocal_rank(
            ["A", "B", "C"],
            {"B"},
        )
        == 0.5
    )


def test_hit() -> None:
    assert (
        hit_at_k(
            ["A", "B"],
            {"B"},
            2,
        )
        == 1.0
    )


def test_perfect_ndcg() -> None:
    assert ndcg_at_k(
        ["A", "B"],
        {"A": 2, "B": 1},
        2,
    ) == pytest.approx(1.0)


def test_no_relevant_documents() -> None:
    assert (
        recall_at_k(
            ["A"],
            set(),
            1,
        )
        == 0.0
    )


def test_duplicate_results() -> None:
    assert (
        recall_at_k(
            ["A", "A", "B"],
            {"A", "B"},
            2,
        )
        == 1.0
    )
