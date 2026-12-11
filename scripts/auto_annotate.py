import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import mlflow

from app.core.config import get_settings
from app.datasets.auto_annotation.exporter import (
    export_automated_dataset,
)
from app.datasets.auto_annotation.pipeline import (
    AutoAnnotationPipeline,
)
from app.datasets.auto_annotation.reporting import (
    build_annotation_report,
)
from app.datasets.storage import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated scientific annotation")

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--no-mlflow",
        action="store_true",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    settings = get_settings()

    if not settings.annotation_enabled:
        raise RuntimeError("Automated annotation disabled")

    pipeline = AutoAnnotationPipeline(settings)

    started = time.perf_counter()

    run_key, decisions = pipeline.run(
        run_dir=args.run_dir,
        limit=args.limit,
    )

    elapsed = time.perf_counter() - started

    export_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    output_dir = args.run_dir / "auto_annotations" / run_key / "exports" / export_id

    report = build_annotation_report(decisions)

    report["invocation_seconds"] = elapsed

    report["run_key"] = run_key

    report["pilot_limit"] = args.limit

    report["output_directory"] = str(output_dir)

    export_report = export_automated_dataset(
        args.run_dir,
        output_dir,
        decisions,
    )

    report["pairs"] = export_report["pairs"]

    report["triplets"] = export_report["triplets"]

    report_path = output_dir / "annotation_report.json"

    write_json(report, report_path)

    if not args.no_mlflow:
        mlflow.set_tracking_uri(settings.annotation_mlflow_uri)

        mlflow.set_experiment(settings.annotation_experiment)

        with mlflow.start_run():
            mlflow.log_params(
                {
                    "run_key": run_key,
                    "embedding_model": (pipeline.config.embedding_model),
                    "cross_encoder_model": (pipeline.config.cross_encoder_model),
                    "llm_model": settings.llm_model,
                    "cpu_threads": (pipeline.config.cpu_threads),
                    "llm_min_confidence": (pipeline.config.llm_min_confidence),
                    "label_origin": "automated",
                }
            )

            mlflow.log_metrics(
                {
                    "total_candidates": len(decisions),
                    "annotation_coverage": (report["annotation_coverage"]),
                    "abstention_rate": (report["abstention_rate"]),
                    "evidence_verification_rate": (
                        report["evidence_verification_rate"]
                    ),
                    "pairs": report["pairs"],
                    "triplets": report["triplets"],
                    "invocation_seconds": elapsed,
                }
            )

            mlflow.log_artifact(str(report_path))

            mlflow.log_artifact(str(output_dir / "export_report.json"))

            mlflow.log_artifact(str(settings.annotation_config_path))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
