import re

from app.models.annotation import AnnotationDecision
from app.models.training import (
    ScientificDocument,
    ScientificQuery,
)


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").split())


def contains_phrase(text: str, phrase: str) -> bool:
    pattern = r"(?<!\w)" + re.escape(normalize(phrase)) + r"(?!\w)"

    return bool(re.search(pattern, normalize(text)))


class ScientificRuleEngine:
    def annotate(
        self,
        query: ScientificQuery,
        document: ScientificDocument,
    ) -> AnnotationDecision | None:

        def accept(
            label: int,
            reason: str,
            evidence: str,
        ) -> AnnotationDecision:
            return AnnotationDecision.model_validate(
                {
                    "query_id": query.query_id,
                    "document_id": document.document_id,
                    "label": label,
                    "method": "rule",
                    "confidence": None,
                    "reason": reason,
                    "evidence": [evidence],
                    "evidence_verified": True,
                }
            )

        # Rule 1: Exact product identifier lookup
        prefix = "Where can I discover ARM product "

        if query.query.startswith(prefix):
            requested_id = query.query.removeprefix(prefix).rstrip("?").strip()

            evidence = f"Product identifier: {document.product_id}"

            if evidence not in document.text:
                return None

            if requested_id == document.product_id:
                return accept(
                    2,
                    "Exact scientific product identifier match",
                    evidence,
                )

            return accept(
                0,
                "Document has a different product identifier",
                evidence,
            )

        # Rule 2: Explicit scientific variable
        if query.query_type == "variable_discovery":
            prefix = "Scientific variable: "

            if query.evidence.startswith(prefix):
                requested_variable = query.evidence.removeprefix(prefix)

                for variable in document.variables:
                    if normalize(variable) != normalize(requested_variable):
                        continue

                    if variable in document.text:
                        return accept(
                            2,
                            "Explicit scientific variable match",
                            variable,
                        )

        # Rule 3: Exact title-based discovery
        if query.query_type == "product_discovery":
            supported_queries = {
                normalize(f"Find scientific data for {document.title}"),
                normalize(
                    f"What scientific observations are available for {document.title}?"
                ),
            }

            if normalize(query.query) in supported_queries:
                evidence = f"Title: {document.title}"

                if evidence in document.text:
                    return accept(
                        2,
                        "Exact scientific product title match",
                        evidence,
                    )

        # Rule 4: Instrument discovery
        if query.query_type == "instrument_discovery" and document.instrument:
            expected_query = f"Find measurements collected using {document.instrument}"

            evidence = f"Instrument: {document.instrument}"

            if (
                normalize(query.query) == normalize(expected_query)
                and evidence in document.text
            ):
                return accept(
                    2,
                    "Explicit instrument match",
                    evidence,
                )

        # Rule 5: Site-specific product discovery
        if query.query_type == "site_discovery":
            for site in document.sites:
                expected_query = f"Find {document.title} at {site}"

                if (
                    normalize(query.query) == normalize(expected_query)
                    and site in document.text
                ):
                    return accept(
                        2,
                        "Explicit product and site match",
                        site,
                    )

        # No scientifically decisive rule.
        return None
