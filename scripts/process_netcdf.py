import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.scientific.pipeline import ScientificPipeline


def main() -> None:
    settings = get_settings()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.scientific_manifest_path,
    )

    parser.add_argument(
        "--fixture",
        action="store_true",
        help="Process synthetic test files only",
    )

    args = parser.parse_args()

    configure_logging(settings.log_level)

    pipeline = ScientificPipeline(settings)

    report = pipeline.run(
        manifest_path=args.manifest,
        fixture_mode=args.fixture,
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
