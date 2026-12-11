from pathlib import Path

from app.datasets.auto_annotation.checkpoint import (
    AnnotationCheckpoint,
)
from app.models.annotation import AnnotationDecision


def test_checkpoint_resume(
    tmp_path: Path,
) -> None:

    path = tmp_path / "annotations.db"

    checkpoint = AnnotationCheckpoint(
        path,
        "run-1",
    )

    decision = AnnotationDecision(
        query_id="q1",
        document_id="d1",
        label=2,
        method="rule",
        reason="Exact identifier match",
        evidence=["Product identifier: met"],
        evidence_verified=True,
    )

    checkpoint.save_decision(decision)

    checkpoint.close()

    restored = AnnotationCheckpoint(
        path,
        "run-1",
    )

    try:
        decisions = restored.load_decisions()

        assert decisions[("q1", "d1")] == decision

    finally:
        restored.close()


def test_checkpoint_run_isolation(
    tmp_path: Path,
) -> None:

    path = tmp_path / "annotations.db"

    first = AnnotationCheckpoint(path, "run-1")

    first.save_decision(
        AnnotationDecision(
            query_id="q1",
            document_id="d1",
            method="abstain",
            reason="Insufficient evidence",
        )
    )

    first.close()

    second = AnnotationCheckpoint(path, "run-2")

    try:
        assert second.load_decisions() == {}

    finally:
        second.close()
