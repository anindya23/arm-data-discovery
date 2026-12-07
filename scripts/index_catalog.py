import json
import time

from app.core.config import get_settings
from app.db.repository import CatalogRepository
from app.db.session import session_scope
from app.ingestion.storage import load_jsonl
from app.retrieval.document_builder import build_documents
from app.retrieval.embeddings import EmbeddingService
from app.scientific.pipeline import load_scientific_jsonl
from app.scientific.validation import (
    validate_product_associations,
)


def main() -> None:
    settings = get_settings()

    started = time.perf_counter()

    products = load_jsonl(settings.retrieval_catalog_path)

    scientific_files = load_scientific_jsonl(settings.scientific_catalog_path)

    if not products:
        raise RuntimeError("Empty retrieval catalog")

    validate_product_associations(
        products,
        scientific_files,
    )

    print("Products:", len(products))
    print("Scientific files:", len(scientific_files))

    documents = build_documents(products)

    embedding_service = EmbeddingService(settings)

    embedding_started = time.perf_counter()

    embeddings = embedding_service.encode_documents(
        [document.text for document in documents]
    )

    embedding_seconds = time.perf_counter() - embedding_started

    repository = CatalogRepository()

    with session_scope() as session:
        repository.replace_catalog(
            session=session,
            products=products,
            scientific_files=scientific_files,
            documents=documents,
            embeddings=embeddings,
            embedding_model=(settings.embedding_model_name),
        )

    report = {
        "products": len(products),
        "scientific_files": len(scientific_files),
        "variables": sum(len(product.variables) for product in products),
        "documents": len(documents),
        "embeddings": len(embeddings),
        "embedding_dimension": (settings.embedding_dimension),
        "embedding_model": (settings.embedding_model_name),
        "embedding_seconds": embedding_seconds,
        "total_seconds": (time.perf_counter() - started),
    }

    report_path = settings.reports_dir / "retrieval" / "indexing_report.json"

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
