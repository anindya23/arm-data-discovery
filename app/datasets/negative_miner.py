import hashlib
import random
import re
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.models.training import (
    DatasetConfig,
    RelevanceCandidate,
    ScientificDocument,
    ScientificQuery,
)


def tokenize(text: str) -> list[str]:
    return re.findall(
        r"[a-z0-9]+",
        text.lower(),
    )


class CandidateRetriever(Protocol):
    def search(
        self,
        query: str,
        top_k: int,
    ) -> list[tuple[str, float]]: ...


class HybridMiningIndex:
    def __init__(
        self,
        documents: list[ScientificDocument],
        model: SentenceTransformer,
        rrf_k: int = 60,
    ) -> None:
        if not documents:
            raise ValueError("Empty mining corpus")

        self.documents = documents

        self.model = model

        self.rrf_k = rrf_k

        self.document_ids = [document.document_id for document in documents]

        self.bm25 = BM25Okapi([tokenize(document.text) for document in documents])

        self.embeddings = np.asarray(
            self.model.encode(
                [document.text for document in documents],
                batch_size=8,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
    ) -> list[tuple[str, float]]:
        limit = min(
            top_k,
            len(self.documents),
        )

        query_text = "Represent this sentence for searching relevant passages: " + query

        query_embedding = np.asarray(
            self.model.encode(
                query_text,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        )

        dense_scores = self.embeddings @ query_embedding

        lexical_scores = np.asarray(self.bm25.get_scores(tokenize(query)))

        dense_order = np.argsort(
            -dense_scores,
            kind="stable",
        )[:limit]

        lexical_order = np.argsort(
            -lexical_scores,
            kind="stable",
        )[:limit]

        fused: dict[str, float] = {}

        for ranking in (dense_order, lexical_order):
            for rank, index in enumerate(
                ranking,
                start=1,
            ):
                document_id = self.document_ids[int(index)]

                fused[document_id] = fused.get(document_id, 0.0) + 1.0 / (
                    self.rrf_k + rank
                )

        return sorted(
            fused.items(),
            key=lambda item: (-item[1], item[0]),
        )[:limit]


def mine_candidates(
    query: ScientificQuery,
    documents: list[ScientificDocument],
    retriever: CandidateRetriever,
    config: DatasetConfig,
) -> list[RelevanceCandidate]:
    document_map = {document.document_id: document for document in documents}

    if query.source_document_id not in document_map:
        raise ValueError("Missing source document")

    excluded = {
        document.document_id
        for document in documents
        if document.product_id == query.source_product_id
    }

    results = [
        RelevanceCandidate(
            query_id=query.query_id,
            document_id=query.source_document_id,
            candidate_type="source_positive",
            suggested_label=2,
        )
    ]

    selected = set(excluded)

    hard_count = 0

    if config.hard_negatives_per_query > 0:
        hits = retriever.search(
            query.query,
            top_k=config.retrieval_top_k,
        )

        for rank, (document_id, score) in enumerate(
            hits,
            start=1,
        ):
            if document_id not in document_map:
                raise ValueError("Retriever returned an unknown document")

            if document_id in selected:
                continue

            results.append(
                RelevanceCandidate(
                    query_id=query.query_id,
                    document_id=document_id,
                    candidate_type="hard_negative_candidate",
                    retrieval_rank=rank,
                    retrieval_score=score,
                )
            )

            selected.add(document_id)

            hard_count += 1

            if hard_count >= config.hard_negatives_per_query:
                break

    remaining = sorted(set(document_map) - selected)

    seed_material = f"{config.random_seed}:{query.query_id}"

    seed = int(
        hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16],
        16,
    )

    generator = random.Random(seed)

    random_ids = generator.sample(
        remaining,
        k=min(
            config.random_negatives_per_query,
            len(remaining),
        ),
    )

    for document_id in random_ids:
        results.append(
            RelevanceCandidate(
                query_id=query.query_id,
                document_id=document_id,
                candidate_type="random_negative_candidate",
            )
        )

    return results
