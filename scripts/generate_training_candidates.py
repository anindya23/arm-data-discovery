import argparse
import json

import torch

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.datasets.pipeline import TrainingDatasetPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate scientific training candidates"
    )

    parser.add_argument(
        "--max-products",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")

    torch.set_num_threads(args.cpu_threads)

    settings = get_settings()

    configure_logging(settings.log_level)

    pipeline = TrainingDatasetPipeline(settings)

    report = pipeline.run(max_products=args.max_products)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
