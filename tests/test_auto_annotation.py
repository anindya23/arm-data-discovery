import pytest
from pydantic import ValidationError

from app.datasets.auto_annotation.reporting import (
    build_annotation_report,
)
from app.models.annotation import AnnotationDecision


def test_reject_unverified_label() -> None:
    with pytest.raises(ValidationError):
        AnnotationDecision(
            query_id="q1",
            document_id="d1",
            label=2,
            method="llm",
            reason="Relevant",
            evidence=["temperature"],
            evidence_verified=False,
        )


def test_abstention() -> None:
    decision = AnnotationDecision(
        query_id="q1",
        document_id="d1",
        method="abstain",
        reason="Insufficient evidence",
    )

    assert decision.label is None


def test_annotation_report() -> None:
    decisions = [
        AnnotationDecision(
            query_id="q1",
            document_id="d1",
            label=2,
            method="rule",
            reason="Exact match",
            evidence=["temperature"],
            evidence_verified=True,
        ),
        AnnotationDecision(
            query_id="q1",
            document_id="d2",
            method="abstain",
            reason="Insufficient evidence",
        ),
    ]

    report = build_annotation_report(decisions)

    assert report["total_candidates"] == 2

    assert report["accepted_labels"] == 1

    assert report["annotation_coverage"] == 0.5

    assert report["abstention_rate"] == 0.5

    assert report["ground_truth_verified"] is False
