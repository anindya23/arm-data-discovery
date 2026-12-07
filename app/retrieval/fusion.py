from collections import defaultdict

from app.models.retrieval import RankedCandidate


def reciprocal_rank_fusion(
    rankings: list[list[RankedCandidate]],
    k: int = 60,
) -> list[RankedCandidate]:
    if k <= 0:
        raise ValueError("RRF constant must be positive")

    scores: dict[str, float] = defaultdict(float)

    for ranking in rankings:
        seen: set[str] = set()

        for rank, candidate in enumerate(
            ranking,
            start=1,
        ):
            if candidate.record_id in seen:
                continue

            seen.add(candidate.record_id)

            scores[candidate.record_id] += 1.0 / (k + rank)

    results = [
        RankedCandidate(
            record_id=record_id,
            score=score,
        )
        for record_id, score in scores.items()
    ]

    results.sort(
        key=lambda item: (
            -item.score,
            item.record_id,
        )
    )

    return results
