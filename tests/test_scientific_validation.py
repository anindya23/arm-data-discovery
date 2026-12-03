from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import HttpUrl

from app.models.metadata import (
    ARMMetadata,
    SourceProvenance,
)
from app.models.scientific import ScientificFileMetadata
from app.scientific.netcdf_reader import NetCDFReader
from app.scientific.validation import (
    validate_product_associations,
)


def make_product() -> ARMMetadata:

    return ARMMetadata(
        record_id="test-product",
        source_identifier="30ecor",
        title="Test product",
        record_type="product",
        provenance=SourceProvenance(
            source_url=HttpUrl("https://example.org/metadata.xml"),
            retrieved_at=datetime.now(UTC),
            content_sha256="a" * 64,
            raw_file="test.xml",
        ),
    )


def make_verified_file(
    path: Path,
    product_id: str,
) -> ScientificFileMetadata:

    record = NetCDFReader().read(path)

    payload = record.model_dump()

    payload.update(
        {
            "source_kind": "arm",
            "product_id": product_id,
            "association_verified": True,
            "association_evidence": ("Mock association for unit testing"),
        }
    )

    return ScientificFileMetadata.model_validate(payload)


def test_valid_association(
    sample_netcdf: Path,
) -> None:

    product = make_product()

    record = make_verified_file(
        sample_netcdf,
        "30ecor",
    )

    validate_product_associations(
        [product],
        [record],
    )


def test_unknown_product(
    sample_netcdf: Path,
) -> None:

    record = make_verified_file(
        sample_netcdf,
        "unknown-product",
    )

    with pytest.raises(
        ValueError,
        match="Unknown scientific product",
    ):
        validate_product_associations(
            [make_product()],
            [record],
        )


def test_unverified_file(
    sample_netcdf: Path,
) -> None:

    record = NetCDFReader().read(sample_netcdf)

    validate_product_associations(
        [make_product()],
        [record],
    )
