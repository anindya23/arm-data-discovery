import csv
import hashlib
import json
from pathlib import Path

from app.models.metadata import ARMMetadata


def save_raw_metadata(
    content: bytes,
    directory: Path,
) -> Path:

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    digest = hashlib.sha256(content).hexdigest()

    path = directory / f"{digest}.xml"

    if not path.exists():
        temporary = path.with_suffix(".tmp")

        temporary.write_bytes(content)

        temporary.replace(path)

    return path


def save_jsonl(
    records: list[ARMMetadata],
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            file.write(record.model_dump_json() + "\n")

    temporary.replace(path)


def load_jsonl(
    path: Path,
) -> list[ARMMetadata]:

    records = []

    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(ARMMetadata.model_validate_json(line))

    return records


def save_csv(
    records: list[ARMMetadata],
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "record_id",
        "source_identifier",
        "title",
        "record_type",
        "sites",
        "keywords",
        "doi",
        "source_url",
        "warning_count",
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for record in records:
            writer.writerow(
                {
                    "record_id": record.record_id,
                    "source_identifier": (record.source_identifier),
                    "title": record.title,
                    "record_type": record.record_type,
                    "sites": "|".join(record.sites),
                    "keywords": "|".join(record.keywords),
                    "doi": record.doi,
                    "source_url": str(record.provenance.source_url),
                    "warning_count": len(record.warnings),
                }
            )


def save_report(
    report: dict,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
