from datetime import UTC, datetime

from pydantic import HttpUrl

from app.models.metadata import (
    ARMMetadata,
    ScientificVariable,
    SourceProvenance,
)
from app.retrieval.document_builder import build_document


def make_product() -> ARMMetadata:
    return ARMMetadata(
        record_id="demo-record",
        source_identifier="demo-product",
        title="Atmospheric heat flux",
        record_type="product",
        keywords=["turbulence", "heat flux"],
        variables=[
            ScientificVariable(
                name="sensible_heat_flux",
                units="W m-2",
                evidence="netcdf",
            )
        ],
        provenance=SourceProvenance(
            source_url=HttpUrl("https://example.org/metadata.xml"),
            retrieved_at=datetime.now(UTC),
            content_sha256="a" * 64,
            raw_file="sample.xml",
        ),
    )


def test_document_title() -> None:
    document = build_document(make_product())

    assert "Atmospheric heat flux" in document.text


def test_document_variable() -> None:
    document = build_document(make_product())

    assert "sensible_heat_flux" in document.text
    assert "W m-2" in document.text


def test_stable_hash() -> None:
    product = make_product()

    first = build_document(product)
    second = build_document(product)

    assert first.content_sha256 == second.content_sha256


def test_preserve_record_identity() -> None:
    product = make_product()

    document = build_document(product)

    assert document.record_id == product.record_id


def test_missing_description() -> None:
    product = make_product()

    product.description = ""

    document = build_document(product)

    assert "Description:" not in document.text
