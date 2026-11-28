from dataclasses import dataclass

from app.models.metadata import ARMMetadata


@dataclass
class DeduplicationResult:
    records: list[ARMMetadata]
    input_count: int
    duplicate_count: int
    unique_product_count: int


class MetadataDeduplicator:
    """Deduplicate identical metadata documents."""

    def deduplicate(
        self,
        records: list[ARMMetadata],
    ) -> DeduplicationResult:

        unique_records: dict[str, ARMMetadata] = {}

        duplicate_count = 0

        for record in records:
            content_hash = record.provenance.content_sha256

            if content_hash not in unique_records:
                unique_records[content_hash] = record.model_copy(deep=True)

                continue

            duplicate_count += 1

            existing = unique_records[content_hash]

            known_urls = {
                str(existing.provenance.source_url),
                *(str(source.source_url) for source in existing.additional_sources),
            }

            incoming_sources = [
                record.provenance,
                *record.additional_sources,
            ]

            for source in incoming_sources:
                source_url = str(source.source_url)

                if source_url not in known_urls:
                    existing.additional_sources.append(source.model_copy(deep=True))

                    known_urls.add(source_url)

        output = list(unique_records.values())

        unique_products = {
            record.source_identifier for record in output if record.source_identifier
        }

        return DeduplicationResult(
            records=output,
            input_count=len(records),
            duplicate_count=duplicate_count,
            unique_product_count=len(unique_products),
        )
