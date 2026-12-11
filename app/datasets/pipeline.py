import shutil
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from sentence_transformers import SentenceTransformer

from app.core.config import Settings
from app.core.logging import get_logger
from app.datasets.annotation import export_annotations
from app.datasets.corpus import build_corpus
from app.datasets.negative_miner import (
    HybridMiningIndex,
    mine_candidates,
)
from app.datasets.query_generator import (
    generate_corpus_queries,
)
from app.datasets.splitter import (
    split_products,
    validate_split_isolation,
)
from app.datasets.storage import (
    sha256_file,
    write_json,
    write_jsonl,
)
from app.datasets.validator import validate_candidates
from app.ingestion.storage import load_jsonl
from app.models.training import DatasetConfig

logger = get_logger(__name__)


class TrainingDatasetPipeline:
    def __init__(
        self,
        settings: Settings,
    ) -> None:
        self.settings = settings

        self.config = DatasetConfig.model_validate_json(
            settings.training_config_path.read_text(encoding="utf-8")
        )

    def run(
        self,
        max_products: int | None = None,
    ) -> dict[str, Any]:
        products = load_jsonl(self.settings.training_catalog_path)

        documents = build_corpus(products)

        if max_products is not None:
            if max_products < 3:
                raise ValueError("At least three products are required")

            selected_products = sorted({document.product_id for document in documents})[
                :max_products
            ]

            selected = set(selected_products)

            documents = [
                document for document in documents if document.product_id in selected
            ]

        assignments = split_products(
            documents,
            self.config,
        )

        validate_split_isolation(
            documents,
            assignments,
        )

        queries = generate_corpus_queries(
            documents,
            assignments,
            self.config.queries_per_product,
        )

        model = SentenceTransformer(
            "BAAI/bge-small-en-v1.5",
            device="cpu",
        )

        candidates = []

        for split in ("train", "validation", "test"):
            split_documents = [
                document
                for document in documents
                if assignments[document.product_id] == split
            ]

            split_queries = [query for query in queries if query.split == split]

            logger.info(
                "Mining split=%s documents=%d queries=%d",
                split,
                len(split_documents),
                len(split_queries),
            )

            index = HybridMiningIndex(
                split_documents,
                model,
            )

            for query in split_queries:
                candidates.extend(
                    mine_candidates(
                        query,
                        split_documents,
                        index,
                        self.config,
                    )
                )

        validate_candidates(
            documents,
            queries,
            candidates,
            assignments,
        )

        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

        output_dir = self.settings.training_data_dir / run_id

        output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        corpus_path = output_dir / "corpus.jsonl"

        queries_path = output_dir / "queries.jsonl"

        candidates_path = output_dir / "candidates.jsonl"

        write_jsonl(documents, corpus_path)

        write_jsonl(queries, queries_path)

        write_jsonl(candidates, candidates_path)

        write_json(
            dict(assignments),
            output_dir / "splits.json",
        )

        shutil.copy2(
            self.settings.training_config_path,
            output_dir / "config.json",
        )

        annotation_path = self.settings.annotation_data_dir / run_id / "annotations.csv"

        export_annotations(
            queries,
            documents,
            candidates,
            annotation_path,
        )

        artifact_paths = [
            corpus_path,
            queries_path,
            candidates_path,
            output_dir / "splits.json",
            output_dir / "config.json",
        ]

        report: dict[str, Any] = {
            "run_id": run_id,
            "dataset_version": self.config.dataset_version,
            "random_seed": self.config.random_seed,
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "mining_method": "dense_bm25_rrf",
            "catalog_sha256": sha256_file(self.settings.training_catalog_path),
            "documents": len(documents),
            "unique_products": len(assignments),
            "queries": len(queries),
            "candidates": len(candidates),
            "product_splits": dict(Counter(assignments.values())),
            "query_splits": dict(Counter(query.split for query in queries)),
            "query_types": dict(Counter(query.query_type for query in queries)),
            "candidate_types": dict(
                Counter(candidate.candidate_type for candidate in candidates)
            ),
            "annotation_status": dict(
                Counter(candidate.annotation_status for candidate in candidates)
            ),
            "artifacts": {path.name: sha256_file(path) for path in artifact_paths},
            "annotation_file": str(annotation_path),
            "output_directory": str(output_dir),
        }

        write_json(
            report,
            output_dir / "manifest.json",
        )

        write_json(
            report,
            self.settings.dataset_reports_dir / f"generation-{run_id}.json",
        )

        return report
