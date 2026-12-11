from collections import defaultdict

from app.models.training import (
    RelevanceCandidate,
    ScientificDocument,
    ScientificQuery,
    TrainingPair,
    TrainingTriplet,
)


def build_training_pairs(
    queries: list[ScientificQuery],
    documents: list[ScientificDocument],
    candidates: list[RelevanceCandidate],
) -> list[TrainingPair]:
    query_map = {query.query_id: query for query in queries}

    document_map = {document.document_id: document for document in documents}

    pairs = []

    for candidate in candidates:
        if candidate.annotation_status != "reviewed":
            continue

        if candidate.relevance_label is None:
            continue

        query = query_map[candidate.query_id]

        document = document_map[candidate.document_id]

        pairs.append(
            TrainingPair(
                query_id=query.query_id,
                document_id=document.document_id,
                query=query.query,
                document=document.text,
                label=candidate.relevance_label,
                split=query.split,
            )
        )

    return pairs


def build_training_triplets(
    pairs: list[TrainingPair],
) -> list[TrainingTriplet]:
    grouped: dict[
        str,
        list[TrainingPair],
    ] = defaultdict(list)

    for pair in pairs:
        grouped[pair.query_id].append(pair)

    triplets = []

    for query_pairs in grouped.values():
        positives = [pair for pair in query_pairs if pair.label == 2]

        negatives = [pair for pair in query_pairs if pair.label == 0]

        for positive in positives:
            for negative in negatives:
                triplets.append(
                    TrainingTriplet(
                        query_id=positive.query_id,
                        anchor=positive.query,
                        positive_document_id=(positive.document_id),
                        negative_document_id=(negative.document_id),
                        positive=positive.document,
                        negative=negative.document,
                        split=positive.split,
                    )
                )

    return triplets
