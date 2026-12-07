import argparse
import json
import time

import numpy as np

from app.core.config import get_settings
from app.models.retrieval import SearchRequest
from app.retrieval.hybrid_search import (
    HybridSearchService,
)

QUERIES = [
    "Find sensible and latent heat flux measurements",
    "Find atmospheric turbulence observations",
    "Find radar precipitation measurements",
    "Find micropulse lidar cloud detection",
    "Find atmospheric temperature measurements",
]


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--no-rerank",
        action="store_true",
    )

    args = parser.parse_args()

    if args.repeats <= 0:
        raise ValueError("Repeats must be positive")

    settings = get_settings()

    started = time.perf_counter()

    service = HybridSearchService(settings)

    startup_seconds = time.perf_counter() - started

    # Warm-up, including lazy reranker initialization.
    warmup = service.search(
        SearchRequest(
            query=QUERIES[0],
            rerank=not args.no_rerank,
        )
    )

    latencies: list[float] = []

    for _ in range(args.repeats):
        for query in QUERIES:
            response = service.search(
                SearchRequest(
                    query=query,
                    rerank=not args.no_rerank,
                )
            )

            latencies.append(response.latency_ms)

    values = np.asarray(
        latencies,
        dtype=np.float64,
    )

    report = {
        "queries": len(latencies),
        "startup_seconds": startup_seconds,
        "warmup_ms": warmup.latency_ms,
        "rerank": (not args.no_rerank and settings.enable_reranker),
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "sequential_queries_per_second": (len(values) * 1000 / float(np.sum(values))),
    }

    mode = "hybrid" if args.no_rerank else "reranked"

    path = settings.reports_dir / "retrieval" / f"benchmark_{mode}.json"

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
