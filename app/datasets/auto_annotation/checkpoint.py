import sqlite3
from pathlib import Path

from app.models.annotation import (
    AnnotationDecision,
    SemanticScores,
)


class AnnotationCheckpoint:
    def __init__(
        self,
        path: Path,
        run_key: str,
    ) -> None:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.run_key = run_key

        self.connection = sqlite3.connect(path)

        self.connection.execute("PRAGMA journal_mode=WAL")

        self.connection.execute("PRAGMA synchronous=FULL")

        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS annotation_decisions (
                run_key TEXT NOT NULL,
                query_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                decision_json TEXT NOT NULL,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (
                    run_key, query_id, document_id
                )
            );

            CREATE TABLE IF NOT EXISTS semantic_scores (
                run_key TEXT NOT NULL,
                query_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (
                    run_key, query_id, document_id
                )
            );
            """
        )

        self.connection.commit()

    def save_decision(
        self,
        decision: AnnotationDecision,
    ) -> None:

        with self.connection:
            self.connection.execute(
                """
                INSERT OR REPLACE INTO annotation_decisions
                (
                    run_key,
                    query_id,
                    document_id,
                    decision_json
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    self.run_key,
                    decision.query_id,
                    decision.document_id,
                    decision.model_dump_json(),
                ),
            )

    def load_decisions(
        self,
    ) -> dict[tuple[str, str], AnnotationDecision]:

        rows = self.connection.execute(
            """
            SELECT query_id, document_id, decision_json
            FROM annotation_decisions
            WHERE run_key = ?
            """,
            (self.run_key,),
        ).fetchall()

        return {
            (query_id, document_id): AnnotationDecision.model_validate_json(payload)
            for query_id, document_id, payload in rows
        }

    def save_scores(
        self,
        scores: dict[tuple[str, str], SemanticScores],
    ) -> None:

        rows = [
            (
                self.run_key,
                query_id,
                document_id,
                score.model_dump_json(),
            )
            for (query_id, document_id), score in scores.items()
        ]

        with self.connection:
            self.connection.executemany(
                """
                INSERT OR REPLACE INTO semantic_scores
                (
                    run_key,
                    query_id,
                    document_id,
                    scores_json
                )
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )

    def load_scores(
        self,
    ) -> dict[tuple[str, str], SemanticScores]:

        rows = self.connection.execute(
            """
            SELECT query_id, document_id, scores_json
            FROM semantic_scores
            WHERE run_key = ?
            """,
            (self.run_key,),
        ).fetchall()

        return {
            (query_id, document_id): SemanticScores.model_validate_json(payload)
            for query_id, document_id, payload in rows
        }

    def close(self) -> None:
        self.connection.close()
