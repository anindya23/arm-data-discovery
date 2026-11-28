from app.core.config import get_settings
from app.ingestion.deduplicator import MetadataDeduplicator
from app.ingestion.storage import load_jsonl, save_jsonl


def main() -> None:

    settings = get_settings()

    input_path = settings.processed_data_dir / "metadata.jsonl"

    output_path = settings.processed_data_dir / "metadata_deduplicated.jsonl"

    records = load_jsonl(input_path)

    deduplicator = MetadataDeduplicator()

    result = deduplicator.deduplicate(records)

    save_jsonl(result.records, output_path)

    print("\n=== DEDUPLICATION REPORT ===")

    print("Input records:", result.input_count)

    print("Unique records:", len(result.records))

    print("Duplicate records:", result.duplicate_count)

    print(
        "Unique scientific products:",
        result.unique_product_count,
    )

    print("\n=== PRESERVED PROVENANCE ===")

    for record in result.records:
        print(
            record.source_identifier,
            "| primary source:",
            record.provenance.source_url,
        )

        for source in record.additional_sources:
            print(
                "  Additional source:",
                source.source_url,
            )

    print("\nOutput:", output_path)


if __name__ == "__main__":
    main()
