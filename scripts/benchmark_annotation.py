import argparse
import json
import time
from pathlib import Path

from app.core.config import get_settings
from app.datasets.auto_annotation.pipeline import (
    AutoAnnotationPipeline,
)
from app.datasets.auto_annotation.reporting import (
    build_annotation_report,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=50,
    )

    args = parser.parse_args()

    pipeline = AutoAnnotationPipeline(get_settings())

    started = time.perf_counter()

    _, decisions = pipeline.run(
        args.run_dir,
        limit=args.limit,
    )

    elapsed = time.perf_counter() - started

    report = build_annotation_report(decisions)

    report["invocation_seconds"] = elapsed

    report["effective_candidates_per_minute"] = (
        len(decisions) * 60 / elapsed if elapsed else 0
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
