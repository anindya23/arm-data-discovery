from pathlib import Path

from app.ingestion.metadata_parser import MetadataParser
from app.ingestion.normalizer import normalize_metadata
from app.ingestion.storage import (
    load_jsonl,
    save_jsonl,
    save_raw_metadata,
)


def test_raw_storage(tmp_path):
    content = b"<metadata>test</metadata>"

    first = save_raw_metadata(
        content,
        tmp_path,
    )

    second = save_raw_metadata(
        content,
        tmp_path,
    )

    assert first == second

    assert first.read_bytes() == content

    assert len(list(tmp_path.glob("*.xml"))) == 1


def test_jsonl_roundtrip(tmp_path):
    fixture = Path("tests/fixtures/sample_metadata.xml")

    content = fixture.read_bytes()

    parsed = MetadataParser().parse(content)

    record = normalize_metadata(
        parsed=parsed,
        content=content,
        source_url=("https://adc.arm.gov/example.xml"),
        raw_file=fixture,
    )

    output = tmp_path / "records.jsonl"

    save_jsonl(
        [record],
        output,
    )

    loaded = load_jsonl(output)

    assert len(loaded) == 1

    assert loaded[0].model_dump() == record.model_dump()
