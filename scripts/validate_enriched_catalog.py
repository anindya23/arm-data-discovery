from app.core.config import get_settings
from app.ingestion.storage import load_jsonl
from app.scientific.pipeline import (
    load_scientific_jsonl,
)


def main() -> None:

    settings = get_settings()

    original = load_jsonl(settings.product_catalog_path)

    enriched = load_jsonl(settings.processed_data_dir / "metadata_enriched.jsonl")

    scientific_files = load_scientific_jsonl(
        settings.processed_data_dir / "scientific_files.jsonl"
    )

    original_by_id = {record.record_id: record for record in original}

    enriched_by_id = {record.record_id: record for record in enriched}

    print("\n=== CATALOG VALIDATION ===")

    print("Original products:", len(original))
    print("Enriched products:", len(enriched))
    print("Scientific files:", len(scientific_files))

    if len(original) != len(enriched):
        raise ValueError("Product count changed during enrichment")

    if len(enriched_by_id) != len(enriched):
        raise ValueError("Duplicate enriched record IDs")

    if original_by_id.keys() != enriched_by_id.keys():
        raise ValueError("Product identities changed")

    original_variables = 0
    enriched_variables = 0

    for record_id, record in enriched_by_id.items():
        previous = original_by_id[record_id]

        original_variables += len(previous.variables)

        enriched_variables += len(record.variables)

        if record.temporal_extents != previous.temporal_extents:
            raise ValueError("Product temporal coverage was modified")

        if record.provenance != previous.provenance:
            raise ValueError("Original provenance was modified")

        if record.title != previous.title:
            raise ValueError("Original product title was modified")

        print(f"\nProduct: {record.source_identifier}")

        print(
            "Original variables:",
            len(previous.variables),
        )

        print(
            "Enriched variables:",
            len(record.variables),
        )

        for variable in record.variables:
            print(
                variable.name,
                "|",
                variable.standard_name,
                "|",
                variable.units,
                "|",
                variable.evidence,
            )

    if any(record.source_kind == "synthetic" for record in scientific_files):
        raise ValueError("Synthetic data found in real catalog")

    print("\n=== ENRICHMENT SUMMARY ===")

    print("Original variables:", original_variables)

    print("Enriched variables:", enriched_variables)

    print(
        "Added variables:",
        enriched_variables - original_variables,
    )

    print(
        "Verified file associations:",
        sum(record.association_verified for record in scientific_files),
    )

    print("\nCatalog integrity validation passed.")


if __name__ == "__main__":
    main()
