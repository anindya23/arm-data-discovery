import argparse
import json
from pathlib import Path

from app.datasets.storage import (
    read_jsonl,
    sha256_file,
)
from app.models.annotation import AnnotationDecision
from app.models.training import (
    RelevanceCandidate,
    ScientificDocument,
    ScientificQuery,
    TrainingPair,
    TrainingTriplet,
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--export-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    documents = {
        document.document_id: document
        for document in read_jsonl(
            args.run_dir / "corpus.jsonl",
            ScientificDocument,
        )
    }

    queries = {
        query.query_id: query
        for query in read_jsonl(
            args.run_dir / "queries.jsonl",
            ScientificQuery,
        )
    }

    assignments = json.loads((args.run_dir / "splits.json").read_text())

    candidates = read_jsonl(
        args.run_dir / "candidates.jsonl",
        RelevanceCandidate,
    )

    expected_keys = {
        (candidate.query_id, candidate.document_id) for candidate in candidates
    }

    decisions = read_jsonl(
        args.export_dir / "decisions.jsonl",
        AnnotationDecision,
    )

    decision_map = {
        (decision.query_id, decision.document_id): decision for decision in decisions
    }

    if len(decision_map) != len(decisions):
        raise ValueError("Duplicate decisions")

    if set(decision_map) != expected_keys:
        raise ValueError("Export does not cover the complete candidate set")

    report = json.loads((args.export_dir / "export_report.json").read_text())

    for filename, expected in report["artifacts"].items():
        if sha256_file(args.export_dir / filename) != expected:
            raise ValueError(f"Checksum mismatch: {filename}")

    total_pairs = 0
    total_triplets = 0

    for split in ("train", "validation", "test"):
        split_dir = args.export_dir / split

        pairs = read_jsonl(
            split_dir / "pairs.jsonl",
            TrainingPair,
        )

        triplets = read_jsonl(
            split_dir / "triplets.jsonl",
            TrainingTriplet,
        )

        pair_map = {(pair.query_id, pair.document_id): pair for pair in pairs}

        if len(pair_map) != len(pairs):
            raise ValueError("Duplicate training pairs")

        expected_pairs = {
            key
            for key, decision in decision_map.items()
            if decision.label is not None and queries[key[0]].split == split
        }

        if set(pair_map) != expected_pairs:
            raise ValueError("Missing or unexpected pairs")

        for pair in pairs:
            key = (
                pair.query_id,
                pair.document_id,
            )

            decision = decision_map[key]

            query = queries[pair.query_id]

            document = documents[pair.document_id]

            if decision.label != pair.label:
                raise ValueError("Label mismatch")

            if not decision.evidence_verified:
                raise ValueError("Unverified label")

            if (
                pair.split != split
                or query.split != split
                or assignments[document.product_id] != split
            ):
                raise ValueError("Cross-split leakage")

            if pair.query != query.query or pair.document != document.text:
                raise ValueError("Training text mismatch")

        seen_triplets: set[tuple[str, str, str]] = set()

        for triplet in triplets:
            positive = pair_map[
                (
                    triplet.query_id,
                    triplet.positive_document_id,
                )
            ]

            negative = pair_map[
                (
                    triplet.query_id,
                    triplet.negative_document_id,
                )
            ]

            triplet_key = (
                triplet.query_id,
                triplet.positive_document_id,
                triplet.negative_document_id,
            )

            if triplet_key in seen_triplets:
                raise ValueError("Duplicate triplet")

            seen_triplets.add(triplet_key)

            if positive.label != 2 or negative.label != 0:
                raise ValueError("Invalid triplet labels")

            if (
                triplet.split != split
                or triplet.anchor != positive.query
                or triplet.positive != positive.document
                or triplet.negative != negative.document
            ):
                raise ValueError("Invalid triplet content")

        total_pairs += len(pairs)
        total_triplets += len(triplets)

        print(f"{split}: {len(pairs)} pairs, {len(triplets)} triplets")

        if not pairs or not triplets:
            print(
                f"WARNING: {split} has insufficient "
                "training examples for some objectives"
            )

    print("\n=== VALIDATION PASSED ===")
    print(f"Pairs: {total_pairs}")
    print(f"Triplets: {total_triplets}")
    print("No product-level cross-split leakage detected")
    print("Labels are automated, not scientific ground truth")


if __name__ == "__main__":
    main()
