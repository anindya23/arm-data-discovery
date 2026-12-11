from app.datasets.auto_annotation.rules import (
    ScientificRuleEngine,
)
from app.models.training import (
    ScientificDocument,
    ScientificQuery,
)


def make_document() -> ScientificDocument:
    return ScientificDocument(
        document_id="doc-met",
        product_id="met",
        title="Surface Meteorological Measurements",
        text=(
            "Product identifier: met\n"
            "Title: Surface Meteorological Measurements\n"
            "Scientific variables: air_temperature"
        ),
        variables=["air_temperature"],
        source_url="https://example.org/met",
        content_sha256="a" * 64,
    )


def make_query(
    product_id: str,
) -> ScientificQuery:

    return ScientificQuery(
        query_id="query-1",
        query=(f"Where can I discover ARM product {product_id}?"),
        query_type="product_discovery",
        source_document_id="doc-met",
        source_product_id=product_id,
        split="train",
        evidence=f"Product ID: {product_id}",
    )


def test_exact_product_match() -> None:
    result = ScientificRuleEngine().annotate(
        make_query("met"),
        make_document(),
    )

    assert result is not None
    assert result.label == 2
    assert result.method == "rule"


def test_exact_product_mismatch() -> None:
    result = ScientificRuleEngine().annotate(
        make_query("30ecor"),
        make_document(),
    )

    assert result is not None
    assert result.label == 0


def test_missing_variable_is_not_negative() -> None:
    query = ScientificQuery(
        query_id="query-2",
        query="Which ARM datasets contain humidity measurements?",
        query_type="variable_discovery",
        source_document_id="doc-other",
        source_product_id="other",
        split="train",
        evidence="Scientific variable: relative_humidity",
    )

    result = ScientificRuleEngine().annotate(
        query,
        make_document(),
    )

    assert result is None
