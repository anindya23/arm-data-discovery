import json
import time
from datetime import UTC, datetime

from app.core.config import Settings
from app.core.logging import get_logger
from app.ingestion.deduplicator import MetadataDeduplicator
from app.ingestion.metadata_loader import MetadataLoader
from app.ingestion.metadata_parser import MetadataParser
from app.ingestion.normalizer import normalize_metadata
from app.ingestion.storage import (
    save_csv,
    save_jsonl,
    save_raw_metadata,
    save_report,
)
from app.models.metadata import ARMMetadata

logger = get_logger(__name__)


class IngestionPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.parser = MetadataParser()
        self.deduplicator = MetadataDeduplicator()

    def run(
        self,
        urls: list[str] | None = None,
        limit: int | None = None,
    ) -> dict:

        started_at = datetime.now(UTC)
        timer = time.perf_counter()

        records: dict[str, ARMMetadata] = {}
        failures = []
        duplicates = 0

        maximum = limit if limit is not None else self.settings.max_metadata_records

        if not 1 <= maximum <= 1000:
            raise ValueError("Ingestion limit must be 1-1000")

        with MetadataLoader(self.settings) as loader:
            discovered = (
                loader.discover_urls() if urls is None else list(dict.fromkeys(urls))
            )

            selected = discovered[:maximum]

            logger.info(
                "Starting ingestion of %d records",
                len(selected),
            )

            for index, url in enumerate(
                selected,
                start=1,
            ):
                logger.info(
                    "[%d/%d] Fetching %s",
                    index,
                    len(selected),
                    url,
                )

                raw_path = None

                try:
                    content = loader.fetch(url)

                    retrieved_at = datetime.now(UTC)

                    raw_path = save_raw_metadata(
                        content,
                        self.settings.raw_metadata_dir,
                    )

                    parsed = self.parser.parse(content)

                    record = normalize_metadata(
                        parsed=parsed,
                        content=content,
                        source_url=url,
                        raw_file=raw_path,
                        retrieved_at=retrieved_at,
                    )

                    if record.record_id in records:
                        duplicates += 1
                        continue

                    records[record.record_id] = record

                    logger.info(
                        "Processed: %s",
                        record.title,
                    )

                except Exception as error:
                    failures.append(
                        {
                            "source_url": url,
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "raw_file": (str(raw_path) if raw_path else None),
                        }
                    )

                    logger.exception(
                        "Failed processing %s",
                        url,
                    )

        all_records = list(records.values())
        deduplication_result = self.deduplicator.deduplicate(all_records)
        output_records = deduplication_result.records

        report = {
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "duration_seconds": round(
                time.perf_counter() - timer,
                2,
            ),
            "discovered_urls": len(discovered),
            "selected_urls": len(selected),
            "successful_records": len(all_records) + duplicates,
            "failed_records": len(failures),
            "duplicate_records": duplicates,
            "records_with_doi": sum(bool(record.doi) for record in output_records),
            "records_with_sites": sum(bool(record.sites) for record in output_records),
            "records_with_description": sum(
                bool(record.description) for record in output_records
            ),
            "failures": failures,
            "normalized_records_before_deduplication": (
                deduplication_result.input_count
            ),
            "unique_metadata_records": len(output_records),
            "duplicate_content_records": deduplication_result.duplicate_count,
            "unique_scientific_products": deduplication_result.unique_product_count,
        }

        run_id = started_at.strftime("%Y%m%dT%H%M%S%fZ")

        save_report(
            report,
            self.settings.reports_dir / f"ingestion-{run_id}.json",
        )

        save_report(
            report,
            self.settings.reports_dir / "ingestion_report.json",
        )

        if not output_records:
            raise RuntimeError(
                "No records were successfully ingested. "
                "Existing catalog has not been replaced."
            )

        save_jsonl(
            output_records,
            self.settings.processed_data_dir / "metadata.jsonl",
        )

        save_csv(
            output_records,
            self.settings.processed_data_dir / "metadata.csv",
        )

        save_jsonl(
            output_records,
            self.settings.processed_data_dir / "snapshots" / f"metadata-{run_id}.jsonl",
        )

        logger.info(
            "Ingestion report:\n%s",
            json.dumps(report, indent=2),
        )

        return report
