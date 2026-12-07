import hashlib

from app.models.metadata import ARMMetadata
from app.models.retrieval import SearchDocument


def build_document(
    record: ARMMetadata,
) -> SearchDocument:
    sections: list[str] = []

    sections.append(f"Title: {record.title}")

    if record.source_identifier:
        sections.append(f"Product: {record.source_identifier}")

    if record.description:
        sections.append(f"Description: {record.description}")

    if record.instrument:
        sections.append(f"Instrument: {record.instrument}")

    if record.datastream:
        sections.append(f"Datastream: {record.datastream}")

    if record.sites:
        sections.append(f"Sites: {', '.join(record.sites)}")

    if record.keywords:
        sections.append(f"Keywords: {', '.join(record.keywords)}")

    for variable in record.variables:
        parts = [variable.name]

        if variable.standard_name:
            parts.append(variable.standard_name)

        if variable.description:
            parts.append(variable.description)

        if variable.units:
            parts.append(f"Units: {variable.units}")

        sections.append("Variable: " + " | ".join(parts))

    if record.formats:
        sections.append(f"Formats: {', '.join(record.formats)}")

    text = "\n".join(sections)

    content_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return SearchDocument(
        record_id=record.record_id,
        product_id=record.source_identifier,
        title=record.title,
        text=text,
        content_sha256=content_sha256,
    )


def build_documents(
    records: list[ARMMetadata],
) -> list[SearchDocument]:
    return [build_document(record) for record in records]
