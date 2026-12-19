import argparse
from pathlib import Path

import pandas as pd

from app.datasets.storage import read_jsonl
from app.models.training import (
    RelevanceCandidate,
    ScientificDocument,
    ScientificQuery,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    documents = read_jsonl(
        args.run_dir / "corpus.jsonl",
        ScientificDocument,
    )

    queries = read_jsonl(
        args.run_dir / "queries.jsonl",
        ScientificQuery,
    )

    candidates = read_jsonl(
        args.run_dir / "candidates.jsonl",
        RelevanceCandidate,
    )

    document_frame = pd.DataFrame([document.model_dump() for document in documents])

    query_frame = pd.DataFrame([query.model_dump() for query in queries])

    candidate_frame = pd.DataFrame([candidate.model_dump() for candidate in candidates])

    print("\n=== SCIENTIFIC TRAINING CORPUS ===")

    print(f"Documents: {len(document_frame)}")

    print(
        "Unique products:",
        document_frame["product_id"].nunique(),
    )

    print("\n=== QUERY DISTRIBUTION ===")

    print(query_frame["query_type"].value_counts())

    print("\n=== QUERY SPLITS ===")

    print(query_frame["split"].value_counts())

    print("\n=== CANDIDATE DISTRIBUTION ===")

    print(candidate_frame["candidate_type"].value_counts())

    print("\n=== CANDIDATES PER QUERY ===")

    print(candidate_frame.groupby("query_id").size().describe())

    print("\n=== QUERY LENGTH ===")

    print(query_frame["query"].str.split().map(len, na_action="ignore").describe())

    print("\n=== DOCUMENT LENGTH ===")

    print(document_frame["text"].str.split().map(len, na_action="ignore").describe())

    print("\n=== ANNOTATION STATUS ===")

    print(candidate_frame["annotation_status"].value_counts())

    print("\n=== SAMPLE QUERIES ===")

    print(
        query_frame[
            [
                "query",
                "query_type",
                "split",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
