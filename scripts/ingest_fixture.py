from pathlib import Path

from app.ingestion.metadata_parser import MetadataParser
from app.ingestion.normalizer import normalize_metadata
from app.ingestion.storage import (
    save_jsonl,
    save_raw_metadata,
)


def main() -> None:
    fixture = Path("tests/fixtures/sample_metadata.xml")

    content = fixture.read_bytes()

    directory = Path("data/fixtures")

    raw_path = save_raw_metadata(
        content,
        directory / "raw",
    )

    parsed = MetadataParser().parse(content)

    record = normalize_metadata(
        parsed=parsed,
        content=content,
        source_url=("https://example.invalid/synthetic-fixture.xml"),
        raw_file=raw_path,
    )

    record.warnings.append("Synthetic educational fixture; not real ARM data")

    save_jsonl(
        [record],
        directory / "metadata.jsonl",
    )

    print(record.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
