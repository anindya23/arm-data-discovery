import json
from pathlib import Path

from app.core.config import Settings
from app.core.logging import get_logger
from app.ingestion.storage import (
    load_jsonl,
    save_jsonl,
    save_report,
)
from app.models.scientific import (
    ScientificFileMetadata,
    ScientificManifest,
)
from app.scientific.enrichment import enrich_metadata
from app.scientific.netcdf_reader import NetCDFReader
from app.scientific.validation import (
    validate_product_associations,
)

logger = get_logger(__name__)


def save_scientific_jsonl(
    records: list[ScientificFileMetadata],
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
            file.write(record.model_dump_json())
            file.write("\n")

    temporary.replace(path)


def load_scientific_jsonl(
    path: Path,
) -> list[ScientificFileMetadata]:

    records = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            if line.strip():
                records.append(ScientificFileMetadata.model_validate_json(line))

    return records


class ScientificPipeline:
    def __init__(
        self,
        settings: Settings,
    ) -> None:

        self.settings = settings

        self.reader = NetCDFReader(
            engine=settings.netcdf_engine,
            max_file_bytes=(settings.max_netcdf_file_bytes),
            max_statistics_elements=(settings.max_statistics_elements),
        )

    def run(
        self,
        manifest_path: Path,
        fixture_mode: bool = False,
    ) -> dict:

        manifest = ScientificManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )

        records: dict[
            str,
            ScientificFileMetadata,
        ] = {}

        failures = []

        duplicate_files = 0

        for entry in manifest.files:
            path = Path(entry.path)

            try:
                if fixture_mode:
                    if entry.source_kind != "synthetic":
                        raise ValueError("Fixture mode requires synthetic data")
                elif entry.source_kind == "synthetic":
                    raise ValueError("Synthetic data requires fixture mode")

                record = self.reader.read(path)

                if (
                    record.source_kind == "synthetic"
                    and entry.source_kind != "synthetic"
                ):
                    raise ValueError("Synthetic file cannot be labeled as ARM data")

                if (
                    record.product_id
                    and entry.product_id
                    and record.product_id != entry.product_id
                ):
                    raise ValueError("Manifest product conflicts with file metadata")

                updated = record.model_dump()

                updated.update(
                    {
                        "source_kind": entry.source_kind,
                        "source_reference": (entry.source_reference),
                        "product_id": (entry.product_id or record.product_id),
                        "association_verified": (entry.association_verified),
                        "association_evidence": (entry.association_evidence),
                    }
                )

                record = ScientificFileMetadata.model_validate(updated)

                existing = records.get(record.content_sha256)

                if existing is not None:
                    if (
                        existing.product_id != record.product_id
                        or existing.source_kind != record.source_kind
                        or existing.association_verified != record.association_verified
                    ):
                        raise ValueError("Duplicate file has conflicting associations")

                    duplicate_files += 1
                    continue

                records[record.content_sha256] = record

                logger.info(
                    "Processed scientific file: %s",
                    path,
                )

            except Exception as error:
                failures.append(
                    {
                        "path": str(path),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )

                logger.exception(
                    "Scientific file processing failed: %s",
                    path,
                )

        output = list(records.values())

        report = {
            "fixture_mode": fixture_mode,
            "selected_files": len(manifest.files),
            "successful_files": (len(output) + duplicate_files),
            "unique_files": len(output),
            "duplicate_files": duplicate_files,
            "failed_files": len(failures),
            "measurement_variables": sum(
                variable.role == "measurement"
                for record in output
                for variable in record.variables
            ),
            "quality_control_variables": sum(
                variable.role == "quality_control"
                for record in output
                for variable in record.variables
            ),
            "files_with_temporal_coverage": sum(
                record.temporal_coverage is not None for record in output
            ),
            "verified_product_associations": sum(
                record.association_verified for record in output
            ),
            "failures": failures,
        }

        report_name = (
            "scientific_fixture_report.json"
            if fixture_mode
            else "scientific_report.json"
        )

        save_report(
            report,
            self.settings.reports_dir / report_name,
        )

        if not output:
            raise RuntimeError("No scientific files processed successfully")

        if fixture_mode:
            output_path = (
                self.settings.scientific_fixture_dir / "scientific_files.jsonl"
            )

            save_scientific_jsonl(
                output,
                output_path,
            )

        else:
            output_path = self.settings.processed_data_dir / "scientific_files.jsonl"

            products = load_jsonl(self.settings.product_catalog_path)

            validate_product_associations(
                products,
                output,
            )

            enriched = enrich_metadata(
                products,
                output,
            )

            save_scientific_jsonl(
                output,
                output_path,
            )

            save_jsonl(
                enriched,
                self.settings.processed_data_dir / "metadata_enriched.jsonl",
            )

        logger.info(
            "Scientific processing report:\n%s",
            json.dumps(report, indent=2),
        )

        return report
