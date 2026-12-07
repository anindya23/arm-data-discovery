from sqlalchemy import delete, exists, func, select
from sqlalchemy.orm import Session

from app.db.models import (
    RetrievalDocument,
    ScientificFileRow,
    ScientificProduct,
    ScientificVariableRow,
)
from app.models.metadata import ARMMetadata
from app.models.retrieval import SearchDocument, SearchFilters
from app.models.scientific import ScientificFileMetadata


class CatalogRepository:
    def replace_catalog(
        self,
        session: Session,
        products: list[ARMMetadata],
        scientific_files: list[ScientificFileMetadata],
        documents: list[SearchDocument],
        embeddings: list[list[float]],
        embedding_model: str,
    ) -> None:
        if not products:
            raise ValueError("Empty product catalog")

        product_ids = [record.record_id for record in products]

        document_ids = [document.record_id for document in documents]

        if len(set(product_ids)) != len(product_ids):
            raise ValueError("Duplicate product record IDs")

        if product_ids != document_ids:
            raise ValueError("Product and document ordering mismatch")

        if len(documents) != len(embeddings):
            raise ValueError("Document and embedding counts differ")

        if any(record.source_kind == "synthetic" for record in scientific_files):
            raise ValueError("Synthetic files cannot enter real catalog")

        # Replace the existing snapshot in one transaction.
        session.execute(delete(RetrievalDocument))
        session.execute(delete(ScientificVariableRow))
        session.execute(delete(ScientificFileRow))
        session.execute(delete(ScientificProduct))

        for product in products:
            session.add(
                ScientificProduct(
                    record_id=product.record_id,
                    product_id=product.source_identifier,
                    title=product.title,
                    description=product.description,
                    sites=product.sites,
                    keywords=product.keywords,
                    record_type=product.record_type,
                    instrument=product.instrument,
                    metadata_payload=product.model_dump(mode="json"),
                )
            )

        session.flush()

        for product in products:
            for variable in product.variables:
                session.add(
                    ScientificVariableRow(
                        record_id=product.record_id,
                        name=variable.name,
                        standard_name=variable.standard_name,
                        units=variable.units,
                        description=variable.description,
                        evidence=variable.evidence,
                    )
                )

        for record in scientific_files:
            session.add(
                ScientificFileRow(
                    file_id=record.file_id,
                    filename=record.filename,
                    product_id=record.product_id,
                    association_verified=(record.association_verified),
                    source_kind=record.source_kind,
                    file_payload=record.model_dump(mode="json"),
                )
            )

        for document, embedding in zip(
            documents,
            embeddings,
            strict=True,
        ):
            session.add(
                RetrievalDocument(
                    record_id=document.record_id,
                    document_text=document.text,
                    document_sha256=(document.content_sha256),
                    embedding=embedding,
                    embedding_model=embedding_model,
                )
            )

        session.flush()

    def eligible_record_ids(
        self,
        session: Session,
        filters: SearchFilters,
    ) -> set[str]:
        statement = select(ScientificProduct.record_id)

        if filters.product_id:
            statement = statement.where(
                func.lower(ScientificProduct.product_id) == filters.product_id.lower()
            )

        if filters.site:
            statement = statement.where(
                ScientificProduct.sites.contains([filters.site.upper()])
            )

        if filters.variable or filters.units:
            conditions = [
                ScientificVariableRow.record_id == ScientificProduct.record_id
            ]

            if filters.variable:
                value = filters.variable.lower()

                conditions.append(
                    (func.lower(ScientificVariableRow.name) == value)
                    | (func.lower(ScientificVariableRow.standard_name) == value)
                )

            if filters.units:
                conditions.append(ScientificVariableRow.units == filters.units)

            statement = statement.where(exists().where(*conditions))

        if filters.require_verified_file:
            statement = statement.where(
                exists().where(
                    ScientificFileRow.product_id == ScientificProduct.product_id,
                    ScientificFileRow.association_verified.is_(True),
                    ScientificFileRow.source_kind == "arm",
                )
            )

        return set(session.scalars(statement).all())
