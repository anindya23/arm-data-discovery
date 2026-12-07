import pytest

from app.models.retrieval import RankedCandidate
from app.retrieval.fusion import reciprocal_rank_fusion


def candidate(
    record_id: str,
) -> RankedCandidate:
    return RankedCandidate(
        record_id=record_id,
        score=1.0,
    )


def test_empty_rankings() -> None:
    assert reciprocal_rank_fusion([]) == []


def test_single_ranking() -> None:
    results = reciprocal_rank_fusion([[candidate("A"), candidate("B")]])

    assert results[0].record_id == "A"


def test_multiple_rankings() -> None:
    results = reciprocal_rank_fusion(
        [
            [candidate("A"), candidate("B")],
            [candidate("B"), candidate("C")],
        ]
    )

    assert results[0].record_id == "B"


def test_rrf_score() -> None:
    results = reciprocal_rank_fusion(
        [
            [candidate("A")],
            [candidate("A")],
        ],
        k=60,
    )

    assert results[0].score == pytest.approx(2 / 61)


def test_duplicate_candidates() -> None:
    results = reciprocal_rank_fusion([[candidate("A"), candidate("A")]])

    assert results[0].score == pytest.approx(1 / 61)


def test_invalid_k() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=0)
