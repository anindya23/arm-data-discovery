import csv
from pathlib import Path

from app.models.training import (
    RelevanceCandidate,
    ScientificDocument,
    ScientificQuery,
)


def export_annotations(
    queries: list[ScientificQuery],
    documents: list[ScientificDocument],
    candidates: list[RelevanceCandidate],
    path: Path,
) -> None:
    query_map = {query.query_id: query for query in queries}

    document_map = {document.document_id: document for document in documents}

    fields = [
        "query_id",
        "query",
        "split",
        "query_evidence",
        "document_id",
        "product_id",
        "document_title",
        "document_text",
        "source_url",
        "candidate_type",
        "retrieval_rank",
        "retrieval_score",
        "suggested_label",
        "relevance_label",
        "annotation_reason",
        "reviewer",
    ]

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for candidate in candidates:
            query = query_map[candidate.query_id]

            document = document_map[candidate.document_id]

            writer.writerow(
                {
                    "query_id": query.query_id,
                    "query": query.query,
                    "split": query.split,
                    "query_evidence": query.evidence,
                    "document_id": document.document_id,
                    "product_id": document.product_id,
                    "document_title": document.title,
                    "document_text": document.text,
                    "source_url": document.source_url,
                    "candidate_type": candidate.candidate_type,
                    "retrieval_rank": candidate.retrieval_rank,
                    "retrieval_score": candidate.retrieval_score,
                    "suggested_label": candidate.suggested_label,
                    "relevance_label": candidate.relevance_label,
                    "annotation_reason": candidate.annotation_reason,
                    "reviewer": candidate.reviewer,
                }
            )


def import_annotations(
    candidates: list[RelevanceCandidate],
    path: Path,
) -> list[RelevanceCandidate]:
    candidate_map = {
        (
            candidate.query_id,
            candidate.document_id,
        ): candidate
        for candidate in candidates
    }

    seen: set[tuple[str, str]] = set()

    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            key = (
                row["query_id"],
                row["document_id"],
            )

            if key not in candidate_map:
                raise ValueError(f"Unknown annotation candidate: {key}")

            if key in seen:
                raise ValueError(f"Duplicate annotation: {key}")

            seen.add(key)

            raw_label = row["relevance_label"].strip()

            if not raw_label:
                continue

            if raw_label not in {"0", "1", "2"}:
                raise ValueError(f"Invalid relevance label: {raw_label}")

            payload = candidate_map[key].model_dump()

            payload.update(
                {
                    "relevance_label": int(raw_label),
                    "annotation_status": "reviewed",
                    "annotation_reason": (row["annotation_reason"].strip()),
                    "reviewer": row["reviewer"].strip(),
                }
            )

            candidate_map[key] = RelevanceCandidate.model_validate(payload)

    return list(candidate_map.values())
