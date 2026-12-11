from app.datasets.query_generator import normalize_query
from app.models.training import (
    DatasetSplit,
    RelevanceCandidate,
    ScientificDocument,
    ScientificQuery,
    TrainingPair,
    TrainingTriplet,
)


def validate_candidates(
    documents: list[ScientificDocument],
    queries: list[ScientificQuery],
    candidates: list[RelevanceCandidate],
    assignments: dict[str, DatasetSplit],
) -> None:
    document_map = {document.document_id: document for document in documents}

    query_map = {query.query_id: query for query in queries}

    if len(document_map) != len(documents):
        raise ValueError("Duplicate document IDs")

    if len(query_map) != len(queries):
        raise ValueError("Duplicate query IDs")

    normalized_queries = [normalize_query(query.query) for query in queries]

    if len(normalized_queries) != len(set(normalized_queries)):
        raise ValueError("Duplicate normalized queries")

    for query in queries:
        source = document_map[query.source_document_id]

        if source.product_id != query.source_product_id:
            raise ValueError("Source product mismatch")

        if assignments[source.product_id] != query.split:
            raise ValueError("Query split mismatch")

    seen: set[tuple[str, str]] = set()

    for candidate in candidates:
        if candidate.query_id not in query_map:
            raise ValueError("Unknown query")

        if candidate.document_id not in document_map:
            raise ValueError("Unknown document")

        key = (
            candidate.query_id,
            candidate.document_id,
        )

        if key in seen:
            raise ValueError("Duplicate relevance candidate")

        seen.add(key)

        query = query_map[candidate.query_id]

        document = document_map[candidate.document_id]

        if assignments[document.product_id] != query.split:
            raise ValueError("Cross-split document leakage")

        if candidate.candidate_type == "source_positive":
            if candidate.document_id != query.source_document_id:
                raise ValueError("Invalid source candidate")

        elif document.product_id == query.source_product_id:
            raise ValueError("Negative candidate belongs to source product")


def validate_training_examples(
    pairs: list[TrainingPair],
    triplets: list[TrainingTriplet],
    candidates: list[RelevanceCandidate],
) -> None:
    reviewed = {
        (
            candidate.query_id,
            candidate.document_id,
        ): candidate.relevance_label
        for candidate in candidates
        if candidate.annotation_status == "reviewed"
    }

    pair_map = {
        (
            pair.query_id,
            pair.document_id,
        ): pair
        for pair in pairs
    }

    if len(pair_map) != len(pairs):
        raise ValueError("Duplicate training pairs")

    for pair in pairs:
        pair_key = (
            pair.query_id,
            pair.document_id,
        )

        if reviewed.get(pair_key) != pair.label:
            raise ValueError("Training pair lacks matching reviewed label")

    seen_triplets: set[tuple[str, str, str]] = set()

    for triplet in triplets:
        positive_key = (
            triplet.query_id,
            triplet.positive_document_id,
        )

        negative_key = (
            triplet.query_id,
            triplet.negative_document_id,
        )

        triplet_key = (
            triplet.query_id,
            triplet.positive_document_id,
            triplet.negative_document_id,
        )

        if triplet_key in seen_triplets:
            raise ValueError("Duplicate triplet")

        seen_triplets.add(triplet_key)

        positive = pair_map[positive_key]

        negative = pair_map[negative_key]

        if positive.label != 2:
            raise ValueError("Invalid triplet positive")

        if negative.label != 0:
            raise ValueError("Invalid triplet negative")

        if positive.split != triplet.split:
            raise ValueError("Positive split mismatch")

        if negative.split != triplet.split:
            raise ValueError("Negative split mismatch")

        if triplet.anchor != positive.query:
            raise ValueError("Triplet query mismatch")

        if triplet.positive != positive.document:
            raise ValueError("Positive text mismatch")

        if triplet.negative != negative.document:
            raise ValueError("Negative text mismatch")
