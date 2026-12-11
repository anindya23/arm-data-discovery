from app.models.metadata import ARMMetadata
from app.models.training import ScientificDocument


def build_document(
    product: ARMMetadata,
) -> ScientificDocument:
    if product.record_type != "product":
        raise ValueError("Expected a scientific product")

    if not product.source_identifier:
        raise ValueError("Product identifier is required")

    variable_names = sorted(
        {variable.standard_name or variable.name for variable in product.variables}
    )

    variable_descriptions = []

    for variable in product.variables:
        parts = [variable.name]

        if variable.standard_name:
            parts.append(variable.standard_name)

        if variable.description:
            parts.append(variable.description)

        if variable.units:
            parts.append(f"Units: {variable.units}")

        variable_descriptions.append(" | ".join(parts))

    sections = [
        f"Product identifier: {product.source_identifier}",
        f"Title: {product.title}",
    ]

    if product.description:
        sections.append(f"Description: {product.description}")

    if product.keywords:
        sections.append("Keywords: " + ", ".join(product.keywords))

    if product.instrument:
        sections.append(f"Instrument: {product.instrument}")

    if product.sites:
        sections.append("Sites: " + ", ".join(product.sites))

    if variable_descriptions:
        sections.append("Scientific variables: " + "; ".join(variable_descriptions))

    if product.formats:
        sections.append("Formats: " + ", ".join(product.formats))

    return ScientificDocument(
        document_id=product.record_id,
        product_id=product.source_identifier,
        title=product.title,
        text="\n".join(sections),
        keywords=product.keywords,
        variables=variable_names,
        sites=product.sites,
        instrument=product.instrument,
        source_url=str(product.provenance.source_url),
        content_sha256=product.provenance.content_sha256,
    )


def build_corpus(
    products: list[ARMMetadata],
) -> list[ScientificDocument]:
    documents = []

    for product in products:
        if product.record_type != "product":
            continue

        if not product.source_identifier:
            continue

        documents.append(build_document(product))

    documents.sort(key=lambda document: document.document_id)

    document_ids = [document.document_id for document in documents]

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Duplicate document identifiers")

    return documents
