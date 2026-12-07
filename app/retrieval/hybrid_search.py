import time

from sqlalchemy import select

from app.core.config import Settings
from app.db.models import (
    RetrievalDocument,
    ScientificProduct,
)
from app.db.repository import CatalogRepository
from app.db.session import session_scope
from app.models.retrieval import (
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.retrieval.bm25 import BM25Index
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore


class HybridSearchService:
    def __init__(
        self,
        settings: Settings,
    ) -> None:
        self.settings = settings

        self.repository = CatalogRepository()

        self.vector_store = VectorStore()

        self.embedding_service = EmbeddingService(settings)

        self.reranker: Reranker | None = None

        with session_scope() as session:
            rows = session.execute(
                select(
                    RetrievalDocument.record_id,
                    RetrievalDocument.document_text,
                    RetrievalDocument.embedding_model,
                )
            ).all()

        if not rows:
            raise RuntimeError("Retrieval catalog has not been indexed")

        if any(row.embedding_model != settings.embedding_model_name for row in rows):
            raise RuntimeError("Embedding model mismatch; reindex catalog")

        self.documents = {row.record_id: row.document_text for row in rows}

        self.bm25 = BM25Index(self.documents)

    def search(
        self,
        request: SearchRequest,
    ) -> SearchResponse:
        started = time.perf_counter()

        query = request.query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        with session_scope() as session:
            eligible_ids = self.repository.eligible_record_ids(
                session,
                request.filters,
            )

            eligible_ids.intersection_update(self.documents)

            if not eligible_ids:
                return SearchResponse(
                    query=query,
                    total_eligible_documents=0,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    results=[],
                )

            bm25_results = self.bm25.search(
                query=query,
                top_k=max(
                    self.settings.bm25_top_k,
                    request.top_k,
                ),
                eligible_ids=eligible_ids,
            )

            query_embedding = self.embedding_service.encode_query(query)

            dense_results = self.vector_store.search(
                session=session,
                query_embedding=query_embedding,
                embedding_model=(self.settings.embedding_model_name),
                top_k=max(
                    self.settings.dense_top_k,
                    request.top_k,
                ),
                eligible_ids=eligible_ids,
            )

            fused = reciprocal_rank_fusion(
                [bm25_results, dense_results],
                k=self.settings.rrf_k,
            )

            bm25_scores = {item.record_id: item.score for item in bm25_results}

            dense_scores = {item.record_id: item.score for item in dense_results}

            rrf_scores = {item.record_id: item.score for item in fused}

            reranker_scores: dict[str, float] = {}

            use_reranker = request.rerank and self.settings.enable_reranker

            if use_reranker and fused:
                if self.reranker is None:
                    self.reranker = Reranker(self.settings)

                candidates = fused[
                    : max(
                        self.settings.rerank_top_k,
                        request.top_k,
                    )
                ]

                candidate_documents = {
                    item.record_id: (self.documents[item.record_id])
                    for item in candidates
                }

                reranked = self.reranker.rerank(
                    query=query,
                    documents=candidate_documents,
                    top_k=request.top_k,
                )

                ranked_ids = [item.record_id for item in reranked]

                reranker_scores = {item.record_id: item.score for item in reranked}

            else:
                ranked_ids = [item.record_id for item in fused[: request.top_k]]

            products = session.scalars(
                select(ScientificProduct).where(
                    ScientificProduct.record_id.in_(ranked_ids)
                )
            ).all()

            products_by_id = {product.record_id: product for product in products}

            results: list[SearchResult] = []

            for record_id in ranked_ids:
                product = products_by_id[record_id]

                provenance = product.metadata_payload["provenance"]

                results.append(
                    SearchResult(
                        record_id=record_id,
                        product_id=product.product_id,
                        title=product.title,
                        description=product.description,
                        source_url=str(provenance["source_url"]),
                        document_text=(self.documents[record_id]),
                        bm25_score=bm25_scores.get(record_id),
                        dense_score=dense_scores.get(record_id),
                        rrf_score=rrf_scores[record_id],
                        reranker_score=(reranker_scores.get(record_id)),
                    )
                )

        return SearchResponse(
            query=query,
            total_eligible_documents=len(eligible_ids),
            latency_ms=(time.perf_counter() - started) * 1000,
            results=results,
        )
