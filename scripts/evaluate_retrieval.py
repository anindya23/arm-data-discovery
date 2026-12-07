import argparse
import json
from pathlib import Path
from statistics import mean

from app.core.config import get_settings
from app.evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.models.retrieval import SearchRequest
from app.retrieval.hybrid_search import (
    HybridSearchService,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/retrieval_dev.jsonl"),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--no-rerank",
        action="store_true",
    )

    args = parser.parse_args()

    settings = get_settings()

    service = HybridSearchService(settings)

    examples = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not examples:
        raise ValueError("Evaluation dataset is empty")

    reports = []

    for example in examples:
        query = example["query"]

        relevant = set(example["relevant_product_ids"])

        response = service.search(
            SearchRequest(
                query=query,
                top_k=args.top_k,
                rerank=not args.no_rerank,
            )
        )

        retrieved = [
            result.product_id for result in response.results if result.product_id
        ]

        report = {
            "query": query,
            "retrieved": retrieved,
            "relevant": sorted(relevant),
            "precision": precision_at_k(
                retrieved,
                relevant,
                args.top_k,
            ),
            "recall": recall_at_k(
                retrieved,
                relevant,
                args.top_k,
            ),
            "hit": hit_at_k(
                retrieved,
                relevant,
                args.top_k,
            ),
            "rr": reciprocal_rank(
                retrieved,
                relevant,
            ),
            "ndcg": ndcg_at_k(
                retrieved,
                {product_id: 1 for product_id in relevant},
                args.top_k,
            ),
            "latency_ms": response.latency_ms,
        }

        reports.append(report)

        print(json.dumps(report, indent=2))

    metrics = [
        "precision",
        "recall",
        "hit",
        "rr",
        "ndcg",
        "latency_ms",
    ]

    summary = {metric: mean(report[metric] for report in reports) for metric in metrics}

    output = {
        "queries": len(examples),
        "top_k": args.top_k,
        "rerank": (not args.no_rerank and settings.enable_reranker),
        "summary": summary,
        "details": reports,
    }

    mode = "hybrid" if args.no_rerank else "reranked"

    path = settings.reports_dir / "retrieval" / f"evaluation_{mode}.json"

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\n=== EVALUATION SUMMARY ===")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
