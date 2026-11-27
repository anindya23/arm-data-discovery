from collections import Counter

import pandas as pd

from app.core.config import get_settings
from app.ingestion.storage import load_jsonl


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

    print("\n=== MISSING VALUES ===")

    print(df.isna().sum().to_string())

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

    completeness = {
        "title": sum(bool(record.title) for record in records),
        "description": sum(bool(record.description) for record in records),
        "keywords": sum(bool(record.keywords) for record in records),
        "sites": sum(bool(record.sites) for record in records),
        "doi": sum(bool(record.doi) for record in records),
        "temporal_extents": sum(bool(record.temporal_extents) for record in records),
    }

    for name, count in completeness.items():
        percent = 100 * count / total

        print(f"{name}: {count}/{total} ({percent:.2f}%)")

    print("\n=== DUPLICATE RECORD IDs ===")

    print(df["record_id"].duplicated().sum())

    print("\n=== TOP WARNINGS ===")

    warning_counts = Counter(
        warning for record in records for warning in record.warnings
    )

    for warning, count in warning_counts.most_common(10):
        print(f"{warning}: {count}")


if __name__ == "__main__":
    main()
