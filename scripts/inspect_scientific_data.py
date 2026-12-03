import argparse
from collections import Counter

import pandas as pd

from app.core.config import get_settings
from app.scientific.pipeline import (
    load_scientific_jsonl,
)


def main() -> None:
    settings = get_settings()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fixture",
        action="store_true",
    )

    args = parser.parse_args()

    directory = (
        settings.scientific_fixture_dir if args.fixture else settings.processed_data_dir
    )

    records = load_scientific_jsonl(directory / "scientific_files.jsonl")

    if not records:
        raise RuntimeError("Scientific catalog is empty")

    print("\n=== SCIENTIFIC CATALOG ===")

    print("Total files:", len(records))

    print("\n=== SOURCE DISTRIBUTION ===")

    print(Counter(record.source_kind for record in records))

    rows = []

    for record in records:
        print("\nFile:", record.filename)

        print("Product:", record.product_id)

        print("Datastream:", record.datastream)

        print("Site:", record.site)

        print("Dimensions:", record.dimensions)

        print(
            "Temporal coverage:",
            record.temporal_coverage,
        )

        for variable in record.variables:
            stats = variable.statistics

            rows.append(
                {
                    "file": record.filename,
                    "variable": variable.name,
                    "role": variable.role,
                    "units": variable.units,
                    "standard_name": variable.standard_name,
                    "statistics_status": (variable.statistics_status),
                    "mean": stats.mean if stats else None,
                    "missing_fraction": (stats.missing_fraction if stats else None),
                }
            )

    df = pd.DataFrame(rows)

    print("\n=== SCIENTIFIC VARIABLES ===")

    if not df.empty:
        print(
            df[
                [
                    "variable",
                    "role",
                    "units",
                    "mean",
                    "missing_fraction",
                ]
            ].to_string(index=False)
        )

        print("\n=== VARIABLE ROLES ===")

        print(df["role"].value_counts().to_string())

        print("\n=== STATISTICS STATUS ===")

        print(df["statistics_status"].value_counts().to_string())

    print("\n=== WARNINGS ===")

    warnings = Counter(warning for record in records for warning in record.warnings)

    for warning, count in warnings.most_common():
        print(warning, ":", count)


if __name__ == "__main__":
    main()
