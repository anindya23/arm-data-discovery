from datetime import UTC, datetime

from pydantic import HttpUrl

from app.ingestion.deduplicator import MetadataDeduplicator
from app.models.metadata import ARMMetadata, SourceProvenance


def make_record(
    record_id: str,
    product: str,
    source_url: str,
    content_hash: str,
) -> ARMMetadata:

    return ARMMetadata(
        record_id=record_id,
        source_identifier=product,
        title=f"Scientific product {product}",
        record_type="product",
        provenance=SourceProvenance(
            source_url=HttpUrl(source_url),
            retrieved_at=datetime.now(UTC),
            content_sha256=content_hash,
            raw_file=f"data/raw/{content_hash}.xml",
        ),
    )


def test_empty_input():

    result = MetadataDeduplicator().deduplicate([])

    assert result.records == []
    assert result.input_count == 0
    assert result.duplicate_count == 0


def test_unique_records():

    records = [
        make_record(
            "record-1",
            "30ecor",
            "https://example.org/a.xml",
            "a" * 64,
        ),
        make_record(
            "record-2",
            "30qcecor",
            "https://example.org/b.xml",
            "b" * 64,
        ),
    ]

    result = MetadataDeduplicator().deduplicate(records)

    assert len(result.records) == 2
    assert result.duplicate_count == 0
    assert result.unique_product_count == 2


def test_identical_content():

    records = [
        make_record(
            "record-1",
            "30ecor",
            "https://example.org/a.xml",
            "a" * 64,
        ),
        make_record(
            "record-2",
            "30ecor",
            "https://example.org/b.xml",
            "a" * 64,
        ),
    ]

    result = MetadataDeduplicator().deduplicate(records)

    assert len(result.records) == 1
    assert result.duplicate_count == 1

    assert len(result.records[0].additional_sources) == 1

    assert (
        str(result.records[0].additional_sources[0].source_url)
        == "https://example.org/b.xml"
    )


def test_same_product_different_content():

    records = [
        make_record(
            "record-1",
            "30ecor",
            "https://example.org/a.xml",
            "a" * 64,
        ),
        make_record(
            "record-2",
            "30ecor",
            "https://example.org/b.xml",
            "b" * 64,
        ),
    ]

    result = MetadataDeduplicator().deduplicate(records)

    assert len(result.records) == 2
    assert result.duplicate_count == 0
    assert result.unique_product_count == 1


def test_duplicate_source_url():

    record = make_record(
        "record-1",
        "30ecor",
        "https://example.org/a.xml",
        "a" * 64,
    )

    result = MetadataDeduplicator().deduplicate([record, record])

    assert len(result.records) == 1
    assert result.duplicate_count == 1
    assert result.records[0].additional_sources == []


def test_original_record_not_modified():

    first = make_record(
        "record-1",
        "30ecor",
        "https://example.org/a.xml",
        "a" * 64,
    )

    second = make_record(
        "record-2",
        "30ecor",
        "https://example.org/b.xml",
        "a" * 64,
    )

    result = MetadataDeduplicator().deduplicate([first, second])

    assert first.additional_sources == []

    assert len(result.records[0].additional_sources) == 1


def test_deduplication_is_idempotent():

    records = [
        make_record(
            "record-1",
            "30ecor",
            "https://example.org/a.xml",
            "a" * 64,
        ),
        make_record(
            "record-2",
            "30ecor",
            "https://example.org/b.xml",
            "a" * 64,
        ),
    ]

    deduplicator = MetadataDeduplicator()

    first = deduplicator.deduplicate(records)

    second = deduplicator.deduplicate(first.records)

    assert first.records == second.records
    assert second.duplicate_count == 0
