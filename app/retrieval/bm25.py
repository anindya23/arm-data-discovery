from rank_bm25 import BM25Okapi

from app.models.retrieval import RankedCandidate
from app.retrieval.tokenizer import tokenize


class BM25Index:
    def __init__(
        self,
        documents: dict[str, str],
    ) -> None:
        self.record_ids = list(documents)

        self.tokenized_documents = [
            tokenize(documents[record_id]) for record_id in self.record_ids
        ]

        self.token_sets = [set(tokens) for tokens in self.tokenized_documents]

        self.index = (
            BM25Okapi(
                self.tokenized_documents,
                k1=1.5,
                b=0.75,
            )
            if any(self.tokenized_documents)
            else None
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
        eligible_ids: set[str] | None = None,
    ) -> list[RankedCandidate]:
        if self.index is None or top_k <= 0:
            return []

        tokens = tokenize(query)

        if not tokens:
            return []

        query_terms = set(tokens)

        scores = self.index.get_scores(tokens)

        candidates: list[RankedCandidate] = []

        for index, record_id in enumerate(self.record_ids):
            if eligible_ids is not None and record_id not in eligible_ids:
                continue

            if not query_terms.intersection(self.token_sets[index]):
                continue

            candidates.append(
                RankedCandidate(
                    record_id=record_id,
                    score=float(scores[index]),
                )
            )

        candidates.sort(
            key=lambda item: (
                -item.score,
                item.record_id,
            )
        )

        return candidates[:top_k]
