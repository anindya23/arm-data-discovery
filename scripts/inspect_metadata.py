from collections import Counter

import pandas as pd

from app.core.config import get_settings
from app.ingestion.storage import load_jsonl


def is_missing(value: object) -> bool:
    if value is None:
        return True

    if isinstance(value, str):
        return not value.strip()

    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0

    if isinstance(value, float):
        return bool(pd.isna(value))

    return False


def main() -> None:
    settings = get_settings()

    path = settings.processed_data_dir / "metadata.jsonl"

    records = load_jsonl(path)

    if not records:
        raise RuntimeError("Metadata catalog is empty")

    df = pd.DataFrame([record.model_dump(mode="json") for record in records])

    print("\n=== DATASET OVERVIEW ===")

    print(f"Total records: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\n=== SAMPLE RECORDS ===")

    print(
        df[
            [
                "source_identifier",
                "title",
                "record_type",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("\n=== SEMANTICALLY MISSING VALUES ===")

    missing_counts = df.apply(lambda column: column.map(is_missing).sum())

    print(missing_counts.to_string())

    print("\n=== RECORD TYPES ===")

    print(df["record_type"].value_counts().to_string())

    site_counts = Counter(site for record in records for site in record.sites)

    print("\n=== SITE DISTRIBUTION ===")

    print(site_counts)

    keyword_counts = Counter(
        keyword for record in records for keyword in record.keywords
    )

    print("\n=== TOP 20 KEYWORDS ===")

    for keyword, count in keyword_counts.most_common(20):
        print(f"{keyword}: {count}")

    print("\n=== METADATA COMPLETENESS ===")

    total = len(records)

    fields = (
        "title",
        "description",
        "keywords",
        "sites",
        "doi",
        "temporal_extents",
        "geographic_extents",
        "variables",
        "datastream",
        "instrument",
        "processing_level",
    )
    completeness = {name: total - int(missing_counts[name]) for name in fields}

    for name, count in completeness.items():
        percent = 100 * count / total

        print(f"{name}: {count}/{total} ({percent:.2f}%)")

    print("\n=== DUPLICATE RECORD IDs ===")
    print(df["record_id"].duplicated().sum())

    print("\n=== DUPLICATE SCIENTIFIC PRODUCTS ===")

    identified = df[
        df["record_type"].eq("product") & ~df["source_identifier"].map(is_missing)
    ]

    product_counts = identified["source_identifier"].value_counts()

    duplicate_products = product_counts[product_counts > 1]

    print(
        "Unique scientific products:",
        len(product_counts),
    )

    print(
        "Duplicate product records:",
        int((duplicate_products - 1).sum()),
    )

    print("\nProducts appearing multiple times:")

    print(duplicate_products.to_string() if not duplicate_products.empty else "None")

    print("\n=== RAW CONTENT DUPLICATES ===")

    content_hashes = df["provenance"].map(lambda value: value["content_sha256"])

    print(
        "Unique raw documents:",
        content_hashes.nunique(),
    )

    print(
        "Duplicate raw content:",
        content_hashes.duplicated().sum(),
    )

    print("\n=== SOURCE PROVENANCE ===")

    additional_count = sum(len(record.additional_sources) for record in records)
    source_urls = {
        str(source.source_url)
        for record in records
        for source in [record.provenance, *record.additional_sources]
    }
    print("Primary sources:", len(records))
    print("Additional sources:", additional_count)
    print("Unique source URLs:", len(source_urls))

    print("\n=== TOP WARNINGS ===")

    warning_counts = Counter(
        warning for record in records for warning in record.warnings
    )

    for warning, count in warning_counts.most_common(10):
        print(f"{warning}: {count}")


if __name__ == "__main__":
    main()
