import random

from app.models.training import (
    DatasetConfig,
    DatasetSplit,
    ScientificDocument,
)


def split_products(
    documents: list[ScientificDocument],
    config: DatasetConfig,
) -> dict[str, DatasetSplit]:
    product_ids = sorted({document.product_id for document in documents})

    if len(product_ids) < 3:
        raise ValueError("At least three product groups are required")

    generator = random.Random(config.random_seed)

    generator.shuffle(product_ids)

    total = len(product_ids)

    train_count = min(
        total - 2,
        max(1, int(total * config.train_ratio)),
    )

    validation_count = min(
        total - train_count - 1,
        max(1, int(total * config.validation_ratio)),
    )

    train_ids = product_ids[:train_count]

    validation_ids = product_ids[train_count : train_count + validation_count]

    test_ids = product_ids[train_count + validation_count :]

    assignments: dict[str, DatasetSplit] = {}

    for product_id in train_ids:
        assignments[product_id] = "train"

    for product_id in validation_ids:
        assignments[product_id] = "validation"

    for product_id in test_ids:
        assignments[product_id] = "test"

    return assignments


def validate_split_isolation(
    documents: list[ScientificDocument],
    assignments: dict[str, DatasetSplit],
) -> None:
    expected_ids = {document.product_id for document in documents}

    if expected_ids != set(assignments):
        raise ValueError("Split assignments do not match corpus products")

    groups = {
        split: {
            product_id
            for product_id, assigned_split in assignments.items()
            if assigned_split == split
        }
        for split in ("train", "validation", "test")
    }

    if not all(groups.values()):
        raise ValueError("Every split must contain products")

    if groups["train"] & groups["validation"]:
        raise ValueError("Train-validation leakage")

    if groups["train"] & groups["test"]:
        raise ValueError("Train-test leakage")

    if groups["validation"] & groups["test"]:
        raise ValueError("Validation-test leakage")
