from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from app.datasets.builder import build_training_triplets
from app.datasets.storage import (
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from app.models.annotation import AnnotationDecision
from app.models.training import (
    ScientificDocument,
    ScientificQuery,
    TrainingPair,
)


def export_automated_dataset(
    run_dir: Path,
    output_dir: Path,
    decisions: list[AnnotationDecision],
) -> dict[str, Any]:

    documents = read_jsonl(
        run_dir / "corpus.jsonl",
        ScientificDocument,
    )

    queries = read_jsonl(
        run_dir / "queries.jsonl",
        ScientificQuery,
    )

    document_map = {document.document_id: document for document in documents}

    query_map = {query.query_id: query for query in queries}

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pairs: list[TrainingPair] = []

    rows: list[dict[str, Any]] = []

    seen: set[tuple[str, str]] = set()

    for decision in decisions:
        key = (
            decision.query_id,
            decision.document_id,
        )

        if key in seen:
            raise ValueError("Duplicate annotation decision")

        seen.add(key)

        query = query_map[decision.query_id]

        document = document_map[decision.document_id]

        rows.append(
            {
                **decision.model_dump(mode="json"),
                "query": query.query,
                "document": document.text,
                "product_id": document.product_id,
                "split": query.split,
                "source_url": document.source_url,
            }
        )

        if decision.label is None:
            continue

        if not decision.evidence_verified:
            raise ValueError("Unverified label cannot enter dataset")

        pairs.append(
            TrainingPair(
                query_id=query.query_id,
                document_id=document.document_id,
                query=query.query,
                document=document.text,
                label=decision.label,
                split=query.split,
            )
        )

    frame = pd.DataFrame(rows)

    frame.to_csv(
        output_dir / "annotations.csv",
        index=False,
    )

    frame.to_parquet(
        output_dir / "annotations.parquet",
        index=False,
    )

    write_jsonl(
        decisions,
        output_dir / "decisions.jsonl",
    )

    triplets = build_training_triplets(pairs)

    split_report = {}

    for split in ("train", "validation", "test"):
        split_dir = output_dir / split

        split_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        split_pairs = [pair for pair in pairs if pair.split == split]

        split_triplets = [triplet for triplet in triplets if triplet.split == split]

        write_jsonl(
            split_pairs,
            split_dir / "pairs.jsonl",
        )

        write_jsonl(
            split_triplets,
            split_dir / "triplets.jsonl",
        )

        with (split_dir / "qrels.tsv").open(
            "w",
            encoding="utf-8",
        ) as file:
            for pair in split_pairs:
                file.write(f"{pair.query_id}\t0\t{pair.document_id}\t{pair.label}\n")

        split_report[split] = {
            "pairs": len(split_pairs),
            "triplets": len(split_triplets),
            "labels": dict(Counter(str(pair.label) for pair in split_pairs)),
        }

    report = {
        "label_origin": "automated",
        "ground_truth_verified": False,
        "pairs": len(pairs),
        "triplets": len(triplets),
        "splits": split_report,
        "artifacts": {
            str(path.relative_to(output_dir)): sha256_file(path)
            for path in sorted(output_dir.rglob("*"))
            if path.is_file() and path.name != "export_report.json"
        },
    }

    write_json(
        report,
        output_dir / "export_report.json",
    )

    return report
