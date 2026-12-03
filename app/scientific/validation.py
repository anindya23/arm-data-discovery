from app.models.metadata import ARMMetadata
from app.models.scientific import ScientificFileMetadata


def validate_product_associations(
    products: list[ARMMetadata],
    scientific_files: list[ScientificFileMetadata],
) -> None:

    product_ids = {
        product.source_identifier
        for product in products
        if product.record_type == "product" and product.source_identifier
    }

    for record in scientific_files:
        if not record.association_verified:
            continue

        if record.source_kind != "arm":
            raise ValueError("Verified ARM association requires ARM data")

        if record.product_id not in product_ids:
            raise ValueError(f"Unknown scientific product: {record.product_id}")

        if not record.association_evidence:
            raise ValueError(f"Missing association evidence: {record.filename}")
