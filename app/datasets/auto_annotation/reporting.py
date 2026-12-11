from collections import Counter
from typing import Any

from app.models.annotation import AnnotationDecision


def build_annotation_report(
    decisions: list[AnnotationDecision],
) -> dict[str, Any]:

    total = len(decisions)

    accepted = [decision for decision in decisions if decision.label is not None]

    abstained = [decision for decision in decisions if decision.label is None]

    methods = Counter(decision.method for decision in decisions)

    labels = Counter(str(decision.label) for decision in accepted)

    verified = sum(decision.evidence_verified for decision in accepted)

    llm_decisions = [decision for decision in decisions if decision.method == "llm"]

    return {
        "total_candidates": total,
        "accepted_labels": len(accepted),
        "abstained_candidates": len(abstained),
        "annotation_coverage": (len(accepted) / total if total else 0.0),
        "abstention_rate": (len(abstained) / total if total else 0.0),
        "method_distribution": dict(methods),
        "label_distribution": dict(labels),
        "evidence_verification_rate": (verified / len(accepted) if accepted else 0.0),
        "accepted_llm_labels": len(llm_decisions),
        "recorded_decision_latency_seconds": sum(
            decision.latency_seconds for decision in decisions
        ),
        "abstention_reasons": dict(Counter(decision.reason for decision in abstained)),
        "label_origin": "automated",
        "ground_truth_verified": False,
    }
