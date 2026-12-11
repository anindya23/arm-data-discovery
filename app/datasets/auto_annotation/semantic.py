import math

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.datasets.auto_annotation.rules import normalize
from app.models.annotation import (
    AnnotationDecision,
    AutoAnnotationConfig,
    SemanticScores,
)
from app.models.training import (
    RelevanceCandidate,
    ScientificDocument,
    ScientificQuery,
)


class SemanticScorer:
    """Calculate semantic relevance scores using CPU-based models."""

    def __init__(
        self,
        config: AutoAnnotationConfig,
    ) -> None:
        self.config = config

        torch.set_num_threads(config.cpu_threads)

        self.encoder = SentenceTransformer(
            config.embedding_model,
            device="cpu",
        )

        self.cross_encoder = CrossEncoder(
            config.cross_encoder_model,
            device="cpu",
            max_length=512,
        )

    def score(
        self,
        queries: list[ScientificQuery],
        documents: list[ScientificDocument],
        candidates: list[RelevanceCandidate],
    ) -> dict[tuple[str, str], SemanticScores]:
        """Calculate semantic scores for query-document pairs."""

        if not candidates:
            return {}

        # Build query lookup dictionary.
        query_map = {query.query_id: query for query in queries}

        # Build document lookup dictionary.
        document_map = {document.document_id: document for document in documents}

        # Identify unique queries.
        query_ids = sorted({candidate.query_id for candidate in candidates})

        # Identify unique documents.
        document_ids = sorted({candidate.document_id for candidate in candidates})

        # Add the BGE retrieval instruction to queries.
        query_texts = [
            "Represent this sentence for searching "
            "relevant passages: " + query_map[query_id].query
            for query_id in query_ids
        ]

        document_texts = [
            document_map[document_id].text for document_id in document_ids
        ]

        # Generate normalized query embeddings.
        query_vectors = np.asarray(
            self.encoder.encode(
                query_texts,
                batch_size=self.config.embedding_batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
        )

        # Generate normalized document embeddings.
        document_vectors = np.asarray(
            self.encoder.encode(
                document_texts,
                batch_size=self.config.embedding_batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
        )

        # Cache query embeddings.
        query_cache = dict(zip(query_ids, query_vectors, strict=True))

        # Cache document embeddings.
        document_cache = dict(zip(document_ids, document_vectors, strict=True))

        # Prepare query-document pairs for cross-encoder.
        text_pairs = [
            (
                query_map[candidate.query_id].query,
                document_map[candidate.document_id].text,
            )
            for candidate in candidates
        ]

        # Calculate cross-encoder scores.
        cross_scores = np.asarray(
            self.cross_encoder.predict(
                text_pairs,
                batch_size=self.config.cross_encoder_batch_size,
                activation_fn=torch.nn.Sigmoid(),
                show_progress_bar=True,
            )
        ).reshape(-1)

        results: dict[
            tuple[str, str],
            SemanticScores,
        ] = {}

        # Combine bi-encoder and cross-encoder scores.
        for candidate, cross_score in zip(
            candidates,
            cross_scores,
            strict=True,
        ):
            query_vector = query_cache[candidate.query_id]

            document_vector = document_cache[candidate.document_id]

            # Normalized vectors allow cosine similarity
            # to be calculated using a dot product.
            cosine = float(np.dot(query_vector, document_vector))

            cross_score_value = float(cross_score)

            # Reject invalid numerical model outputs.
            if not math.isfinite(cosine):
                raise ValueError(
                    "Non-finite cosine similarity for "
                    f"{candidate.query_id}, "
                    f"{candidate.document_id}"
                )

            if not math.isfinite(cross_score_value):
                raise ValueError(
                    "Non-finite cross-encoder score for "
                    f"{candidate.query_id}, "
                    f"{candidate.document_id}"
                )

            # Protect against floating-point rounding errors.
            cosine = max(-1.0, min(1.0, cosine))

            key = (
                candidate.query_id,
                candidate.document_id,
            )

            results[key] = SemanticScores(
                cosine_similarity=cosine,
                cross_encoder_score=cross_score_value,
            )

        return results


def semantic_decision(
    query: ScientificQuery,
    document: ScientificDocument,
    scores: SemanticScores,
    config: AutoAnnotationConfig,
) -> AnnotationDecision | None:
    """
    Assign a relevance label when strong semantic scores
    are supported by explicit scientific metadata evidence.

    Return None when the evidence is insufficient.
    """

    # Reject invalid numerical scores.
    if not math.isfinite(scores.cosine_similarity):
        return None

    if not math.isfinite(scores.cross_encoder_score):
        return None

    # Require sufficiently high cosine similarity.
    if scores.cosine_similarity < config.semantic_high_similarity:
        return None

    # Require sufficiently high cross-encoder score.
    if scores.cross_encoder_score < config.cross_encoder_high_score:
        return None

    # Restrict semantic early exit to keyword discovery.
    if query.query_type != "keyword_discovery":
        return None

    prefix = "Metadata keyword: "

    # Require explicit keyword evidence.
    if not query.evidence.startswith(prefix):
        return None

    requested_keyword = query.evidence.removeprefix(prefix)

    # Reject empty keyword evidence.
    if not normalize(requested_keyword):
        return None

    # Verify that the requested keyword exists
    # in the document's metadata.
    for keyword in document.keywords:
        if normalize(keyword) != normalize(requested_keyword):
            continue

        # Require the keyword to appear in the
        # actual document text.
        if keyword not in document.text:
            continue

        # Accept a supported positive annotation.
        return AnnotationDecision(
            query_id=query.query_id,
            document_id=document.document_id,
            label=2,
            method="semantic",
            confidence=None,
            reason=(
                "High semantic relevance supported "
                "by an explicit matching metadata keyword"
            ),
            evidence=[keyword],
            evidence_verified=True,
            semantic_scores=scores,
        )

    # Insufficient evidence: forward to the next stage.
    return None
