import argparse

from app.core.config import get_settings
from app.models.retrieval import (
    SearchFilters,
    SearchRequest,
)
from app.retrieval.hybrid_search import (
    HybridSearchService,
)


def main() -> None:
    settings = get_settings()

    parser = argparse.ArgumentParser()

    parser.add_argument("query")

    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.final_top_k,
    )

    parser.add_argument("--product-id")

    parser.add_argument("--site")

    parser.add_argument("--variable")

    parser.add_argument("--units")

    parser.add_argument(
        "--verified-file",
        action="store_true",
    )

    parser.add_argument(
        "--no-rerank",
        action="store_true",
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    args = parser.parse_args()

    service = HybridSearchService(settings)

    request = SearchRequest(
        query=args.query,
        top_k=args.top_k,
        rerank=not args.no_rerank,
        filters=SearchFilters(
            product_id=args.product_id,
            site=args.site,
            variable=args.variable,
            units=args.units,
            require_verified_file=args.verified_file,
        ),
    )

    response = service.search(request)

    if args.json:
        print(response.model_dump_json(indent=2))
        return

    print("\n=== SCIENTIFIC SEARCH ===")

    print("Query:", response.query)

    print(
        "Eligible documents:",
        response.total_eligible_documents,
    )

    print(f"Latency: {response.latency_ms:.2f} ms")

    for rank, result in enumerate(
        response.results,
        start=1,
    ):
        print("\n" + "=" * 60)

        print(f"Rank: {rank}")
        print("Product:", result.product_id)
        print("Title:", result.title)
        print("BM25:", result.bm25_score)
        print("Dense:", result.dense_score)
        print("RRF:", result.rrf_score)
        print("Reranker:", result.reranker_score)
        print("Source:", result.source_url)

        print("\nDocument:")

        print(result.document_text[:800])


if __name__ == "__main__":
    main()
