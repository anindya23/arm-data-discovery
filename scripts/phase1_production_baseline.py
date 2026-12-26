import hashlib
import json
from collections import Counter
from pathlib import Path

from app.models.metadata import ARMMetadata

CATALOG_PATH = Path(
    "data/processed/metadata_deduplicated.jsonl"
)


def inspect_catalog(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)

    records = [
        ARMMetadata.model_validate_json(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    record_ids = [
        record.record_id
        for record in records
    ]

    record_types = Counter(
        record.record_type
        for record in records
    )

    id_counts = Counter(record_ids)

    duplicate_ids = {
        record_id: count
        for record_id, count in id_counts.items()
        if count > 1
    }

    checksum = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    return {
        "catalog_path": str(path),
        "total_records": len(records),
        "unique_record_ids": len(set(record_ids)),
        "duplicate_record_ids": duplicate_ids,
        "record_types": dict(record_types),
        "file_size_bytes": path.stat().st_size,
        "sha256": checksum,
    }


def main() -> None:
    report = inspect_catalog(CATALOG_PATH)

    print(json.dumps(report, indent=2))

    if report["duplicate_record_ids"]:
        raise SystemExit(
            "Baseline validation failed: duplicate IDs"
        )


if __name__ == "__main__":
    main()
