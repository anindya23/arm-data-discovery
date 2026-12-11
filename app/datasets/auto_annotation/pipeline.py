import gc
import hashlib
import json
import logging
import time
from pathlib import Path

from app.core.config import Settings
from app.datasets.auto_annotation.checkpoint import (
    AnnotationCheckpoint,
)
from app.datasets.auto_annotation.evidence import (
    abstain,
    validate_llm_judgment,
)
from app.datasets.auto_annotation.llm_judge import LLMJudge
from app.datasets.auto_annotation.rules import (
    ScientificRuleEngine,
)
from app.datasets.auto_annotation.semantic import (
    SemanticScorer,
    semantic_decision,
)
from app.datasets.storage import (
    read_jsonl,
    sha256_file,
    write_jsonl,
)
from app.datasets.validator import validate_candidates
from app.models.annotation import (
    AnnotationDecision,
    AutoAnnotationConfig,
)
from app.models.training import (
    DatasetSplit,
    RelevanceCandidate,
    ScientificDocument,
    ScientificQuery,
)

logger = logging.getLogger(__name__)


class AutoAnnotationPipeline:
    def __init__(
        self,
        settings: Settings,
    ) -> None:
        self.settings = settings

        self.config = AutoAnnotationConfig.model_validate_json(
            settings.annotation_config_path.read_text(encoding="utf-8")
        )

        self.rules = ScientificRuleEngine()

    def make_run_key(
        self,
        run_dir: Path,
    ) -> str:

        artifacts = [
            run_dir / "corpus.jsonl",
            run_dir / "queries.jsonl",
            run_dir / "candidates.jsonl",
            run_dir / "splits.json",
            self.settings.annotation_config_path,
        ]

        fingerprints = [sha256_file(path) for path in artifacts]

        fingerprints.append(self.settings.llm_model)

        payload = "|".join(fingerprints)

        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def run(
        self,
        run_dir: Path,
        limit: int | None = None,
    ) -> tuple[str, list[AnnotationDecision]]:

        documents = read_jsonl(
            run_dir / "corpus.jsonl",
            ScientificDocument,
        )

        queries = read_jsonl(
            run_dir / "queries.jsonl",
            ScientificQuery,
        )

        candidates = read_jsonl(
            run_dir / "candidates.jsonl",
            RelevanceCandidate,
        )

        assignments: dict[str, DatasetSplit] = json.loads(
            (run_dir / "splits.json").read_text(encoding="utf-8")
        )

        validate_candidates(
            documents,
            queries,
            candidates,
            assignments,
        )

        if limit is not None:
            if limit < 1:
                raise ValueError("Limit must be positive")

            candidates = candidates[:limit]

        query_map = {query.query_id: query for query in queries}

        document_map = {document.document_id: document for document in documents}

        run_key = self.make_run_key(run_dir)

        checkpoint = AnnotationCheckpoint(
            self.settings.annotation_checkpoint_dir / "annotations.db",
            run_key,
        )

        try:
            decisions = checkpoint.load_decisions()

            logger.info(
                "Loaded %d existing decisions",
                len(decisions),
            )

            unresolved = []

            # Stage 1: Deterministic rules
            for candidate in candidates:
                key = (
                    candidate.query_id,
                    candidate.document_id,
                )

                if key in decisions:
                    continue

                query = query_map[candidate.query_id]

                document = document_map[candidate.document_id]

                started = time.perf_counter()

                decision = self.rules.annotate(
                    query,
                    document,
                )

                if decision is None:
                    unresolved.append(candidate)
                    continue

                decision.latency_seconds = time.perf_counter() - started

                checkpoint.save_decision(decision)

                decisions[key] = decision

            logger.info(
                "Candidates requiring semantic scoring: %d",
                len(unresolved),
            )

            # Stage 2: Semantic scoring
            scores = checkpoint.load_scores()

            missing_scores = [
                candidate
                for candidate in unresolved
                if (
                    candidate.query_id,
                    candidate.document_id,
                )
                not in scores
            ]

            if missing_scores:
                scorer = SemanticScorer(self.config)

                # Persist scores in manageable chunks.
                for start in range(0, len(missing_scores), 128):
                    chunk = missing_scores[start : start + 128]

                    new_scores = scorer.score(
                        queries,
                        documents,
                        chunk,
                    )

                    checkpoint.save_scores(new_scores)

                    scores.update(new_scores)

                del scorer

                gc.collect()

            llm_candidates = []

            for candidate in unresolved:
                key = (
                    candidate.query_id,
                    candidate.document_id,
                )

                decision = semantic_decision(
                    query_map[candidate.query_id],
                    document_map[candidate.document_id],
                    scores[key],
                    self.config,
                )

                if decision is None:
                    llm_candidates.append(candidate)
                    continue

                checkpoint.save_decision(decision)

                decisions[key] = decision

            logger.info(
                "Candidates requiring LLM judgment: %d",
                len(llm_candidates),
            )

            # Stage 3: LLM judgment and validation
            judge = None

            if llm_candidates and self.config.llm_enabled:
                judge = LLMJudge(
                    base_url=self.settings.llm_base_url,
                    model=self.settings.llm_model,
                    timeout_seconds=(self.settings.llm_timeout_seconds),
                    config=self.config,
                )

            try:
                for index, candidate in enumerate(
                    llm_candidates,
                    start=1,
                ):
                    key = (
                        candidate.query_id,
                        candidate.document_id,
                    )

                    query = query_map[candidate.query_id]

                    document = document_map[candidate.document_id]

                    started = time.perf_counter()

                    if judge is None:
                        decision = abstain(
                            query,
                            document,
                            "LLM annotation disabled",
                            scores[key],
                        )

                    else:
                        # Infrastructure errors deliberately
                        # interrupt the run instead of being
                        # recorded as scientific abstentions.
                        judgment = judge.judge(
                            query,
                            document,
                        )

                        decision = validate_llm_judgment(
                            query,
                            document,
                            judgment,
                            scores[key],
                            self.config,
                        )

                    decision.latency_seconds = time.perf_counter() - started

                    checkpoint.save_decision(decision)

                    decisions[key] = decision

                    logger.info(
                        "LLM stage %d/%d label=%s method=%s",
                        index,
                        len(llm_candidates),
                        decision.label,
                        decision.method,
                    )

            finally:
                if judge is not None:
                    judge.close()

            ordered = [
                decisions[
                    (
                        candidate.query_id,
                        candidate.document_id,
                    )
                ]
                for candidate in candidates
            ]

            output_dir = run_dir / "auto_annotations" / run_key

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path = (
                output_dir / "decisions.jsonl"
                if limit is None
                else output_dir / f"pilot-{limit}.jsonl"
            )

            write_jsonl(
                ordered,
                output_path,
            )

            return run_key, ordered

        finally:
            checkpoint.close()
