from datetime import UTC, datetime
from pathlib import Path

from pydantic import HttpUrl

from app.models.metadata import (
    ARMMetadata,
    SourceProvenance,
)
from app.models.scientific import (
    ScientificFileMetadata,
)
from app.scientific.enrichment import (
    enrich_metadata,
)
from app.scientific.netcdf_reader import NetCDFReader


def make_product() -> ARMMetadata:

    return ARMMetadata(
        record_id="demo-product",
        source_identifier="demo-met",
        title="Example meteorological product",
        record_type="product",
        provenance=SourceProvenance(
            source_url=HttpUrl("https://example.org/metadata.xml"),
            retrieved_at=datetime.now(UTC),
            content_sha256="a" * 64,
            raw_file="example.xml",
        ),
    )


def make_mock_verified_file(
    sample_netcdf: Path,
) -> ScientificFileMetadata:

    record = NetCDFReader().read(sample_netcdf)

    # Mock a verified source only inside this unit test.
    payload = record.model_dump()

    payload.update(
        {
            "source_kind": "arm",
            "association_verified": True,
            "association_evidence": ("Mock association for unit testing"),
        }
    )

    return ScientificFileMetadata.model_validate(payload)


def test_enrich_verified_product(
    sample_netcdf: Path,
) -> None:

    product = make_product()

    record = make_mock_verified_file(sample_netcdf)

    output = enrich_metadata(
        [product],
        [record],
    )

    assert len(output) == 1

    assert len(output[0].variables) == 5

    assert all(variable.evidence == "netcdf" for variable in output[0].variables)

    assert product.variables == []


def test_reject_synthetic_enrichment(
    sample_netcdf: Path,
) -> None:

    product = make_product()

    record = NetCDFReader().read(sample_netcdf)

    output = enrich_metadata(
        [product],
        [record],
    )

    assert output[0].variables == []


def test_reject_unverified_association(
    sample_netcdf: Path,
) -> None:

    product = make_product()

    record = make_mock_verified_file(sample_netcdf)

    record.association_verified = False

    output = enrich_metadata(
        [product],
        [record],
    )

    assert output[0].variables == []


def test_enrichment_idempotency(
    sample_netcdf: Path,
) -> None:

    product = make_product()

    record = make_mock_verified_file(sample_netcdf)

    first = enrich_metadata(
        [product],
        [record],
    )

    second = enrich_metadata(
        first,
        [record],
    )

    assert first == second


def test_preserve_product_temporal_coverage(
    sample_netcdf: Path,
) -> None:

    product = make_product()

    record = make_mock_verified_file(sample_netcdf)

    output = enrich_metadata(
        [product],
        [record],
    )

    assert record.temporal_coverage is not None

    assert output[0].temporal_extents == []
