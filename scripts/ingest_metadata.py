import argparse
import json

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.ingestion.pipeline import IngestionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest ARM scientific metadata")

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum metadata records to process",
    )

    parser.add_argument(
        "--url",
        action="append",
        help="Process a specific metadata XML URL",
    )

    args = parser.parse_args()

    settings = get_settings()

    configure_logging(settings.log_level)

    pipeline = IngestionPipeline(settings)

    report = pipeline.run(
        urls=args.url,
        limit=args.limit,
    )

    print(
        json.dumps(
            report,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
