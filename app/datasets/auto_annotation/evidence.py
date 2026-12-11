from app.datasets.auto_annotation.rules import (
    ScientificRuleEngine,
    normalize,
)
from app.models.annotation import (
    AnnotationDecision,
    AutoAnnotationConfig,
    LLMJudgment,
    SemanticScores,
)
from app.models.training import (
    ScientificDocument,
    ScientificQuery,
)


def verify_quotes(
    evidence: list[str],
    document_text: str,
) -> bool:

    if not evidence:
        return False

    return all(bool(quote.strip()) and quote in document_text for quote in evidence)


def abstain(
    query: ScientificQuery,
    document: ScientificDocument,
    reason: str,
    scores: SemanticScores | None = None,
) -> AnnotationDecision:

    return AnnotationDecision(
        query_id=query.query_id,
        document_id=document.document_id,
        label=None,
        method="abstain",
        reason=reason,
        semantic_scores=scores,
    )


def validate_llm_judgment(
    query: ScientificQuery,
    document: ScientificDocument,
    judgment: LLMJudgment,
    scores: SemanticScores,
    config: AutoAnnotationConfig,
) -> AnnotationDecision:

    def reject(reason: str) -> AnnotationDecision:
        return abstain(
            query,
            document,
            reason,
            scores,
        )

    if judgment.label is None:
        return reject(f"LLM abstained: {judgment.reason}")

    if judgment.confidence < config.llm_min_confidence:
        return reject("LLM confidence below configured threshold")

    visible_document = document.text[: config.llm_max_document_chars]

    if not verify_quotes(
        judgment.evidence,
        visible_document,
    ):
        return reject("LLM evidence quotation verification failed")

    rule = ScientificRuleEngine().annotate(
        query,
        document,
    )

    if rule is not None:
        if rule.label != judgment.label:
            return reject("LLM judgment contradicts scientific rule")

    # Negative labels require explicit incompatibility.
    # Low semantic scores and missing metadata are insufficient.
    if judgment.label == 0:
        if rule is None or rule.label != 0:
            return reject("Negative label lacks deterministic incompatibility evidence")

    # Positive variable judgments require an explicit
    # scientific variable match.
    if judgment.label == 2 and query.query_type == "variable_discovery":
        requested = query.evidence.removeprefix("Scientific variable: ")

        known_variables = {normalize(variable) for variable in document.variables}

        if normalize(requested) not in known_variables:
            return reject("Requested variable is not explicitly supported")

    # Site and instrument judgments require corroboration.
    if (
        judgment.label == 2
        and query.query_type
        in {
            "site_discovery",
            "instrument_discovery",
        }
        and rule is None
    ):
        return reject("Site or instrument constraint is not verified")

    return AnnotationDecision(
        query_id=query.query_id,
        document_id=document.document_id,
        label=judgment.label,
        method="llm",
        confidence=judgment.confidence,
        reason=judgment.reason,
        evidence=judgment.evidence,
        evidence_verified=True,
        semantic_scores=scores,
    )
