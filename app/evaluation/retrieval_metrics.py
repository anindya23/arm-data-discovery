import math


def unique_top_k(
    retrieved: list[str],
    k: int,
) -> list[str]:
    if k <= 0:
        raise ValueError("k must be positive")

    return list(dict.fromkeys(retrieved))[:k]


def precision_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:
    top = unique_top_k(retrieved, k)

    return len(set(top).intersection(relevant)) / k


def recall_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:
    top = unique_top_k(retrieved, k)

    if not relevant:
        return 0.0

    return len(set(top).intersection(relevant)) / len(relevant)


def hit_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:
    top = unique_top_k(retrieved, k)

    return float(bool(set(top).intersection(relevant)))


def reciprocal_rank(
    retrieved: list[str],
    relevant: set[str],
) -> float:
    for rank, document_id in enumerate(
        dict.fromkeys(retrieved),
        start=1,
    ):
        if document_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved: list[str],
    relevance: dict[str, int],
    k: int,
) -> float:
    top = unique_top_k(retrieved, k)

    dcg = sum(
        (2 ** relevance.get(document_id, 0) - 1) / math.log2(rank + 1)
        for rank, document_id in enumerate(
            top,
            start=1,
        )
    )

    ideal = sorted(
        relevance.values(),
        reverse=True,
    )[:k]

    idcg = sum(
        (2**score - 1) / math.log2(rank + 1)
        for rank, score in enumerate(
            ideal,
            start=1,
        )
    )

    return dcg / idcg if idcg else 0.0
