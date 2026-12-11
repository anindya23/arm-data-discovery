import hashlib

from app.models.training import (
    DatasetSplit,
    QueryType,
    ScientificDocument,
    ScientificQuery,
)


def normalize_query(text: str) -> str:
    return " ".join(text.lower().split())


def make_query_id(
    document_id: str,
    query: str,
) -> str:
    content = f"{document_id}|{normalize_query(query)}"

    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()

    return f"q-{digest[:24]}"


def generate_queries(
    document: ScientificDocument,
    split: DatasetSplit,
    max_queries: int = 3,
) -> list[ScientificQuery]:
    candidates: list[tuple[str, QueryType, str]] = []

    candidates.append(
        (
            f"Find scientific data for {document.title}",
            "product_discovery",
            f"Product title: {document.title}",
        )
    )

    if document.variables:
        variable = document.variables[0]

        readable_variable = variable.replace("_", " ")

        candidates.append(
            (
                f"Which ARM datasets contain {readable_variable} measurements?",
                "variable_discovery",
                f"Scientific variable: {variable}",
            )
        )

    if document.keywords:
        keyword = document.keywords[0]

        candidates.append(
            (
                f"Find ARM scientific observations related to {keyword}",
                "keyword_discovery",
                f"Metadata keyword: {keyword}",
            )
        )

    if document.instrument:
        candidates.append(
            (
                f"Find measurements collected using {document.instrument}",
                "instrument_discovery",
                f"Instrument: {document.instrument}",
            )
        )

    if document.sites:
        site = document.sites[0]

        candidates.append(
            (
                f"Find {document.title} at {site}",
                "site_discovery",
                f"Title: {document.title}; site: {site}",
            )
        )

    candidates.append(
        (
            f"Where can I discover ARM product {document.product_id}?",
            "product_discovery",
            f"Product ID: {document.product_id}",
        )
    )

    candidates.append(
        (
            f"What scientific observations are available for {document.title}?",
            "product_discovery",
            f"Product title: {document.title}",
        )
    )

    results = []

    seen: set[str] = set()

    for text, query_type, evidence in candidates:
        normalized = normalize_query(text)

        if normalized in seen:
            continue

        seen.add(normalized)

        results.append(
            ScientificQuery(
                query_id=make_query_id(
                    document.document_id,
                    text,
                ),
                query=text,
                query_type=query_type,
                source_document_id=document.document_id,
                source_product_id=document.product_id,
                split=split,
                evidence=evidence,
            )
        )

        if len(results) >= max_queries:
            break

    return results


def generate_corpus_queries(
    documents: list[ScientificDocument],
    assignments: dict[str, DatasetSplit],
    max_queries: int = 3,
) -> list[ScientificQuery]:
    results = []

    seen_queries: set[str] = set()

    for document in documents:
        generated = generate_queries(
            document=document,
            split=assignments[document.product_id],
            max_queries=max_queries,
        )

        for query in generated:
            normalized = normalize_query(query.query)

            if normalized in seen_queries:
                continue

            seen_queries.add(normalized)

            results.append(query)

    return results
