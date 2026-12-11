from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

RelevanceLabel = Literal[0, 1, 2]

AnnotationMethod = Literal[
    "rule",
    "semantic",
    "llm",
    "abstain",
]


class AutoAnnotationConfig(BaseModel):
    version: str = "1.0.0"

    random_seed: int = 42

    embedding_model: str = "BAAI/bge-small-en-v1.5"

    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    embedding_batch_size: int = Field(default=8, ge=1)

    cross_encoder_batch_size: int = Field(default=4, ge=1)

    cpu_threads: int = Field(default=2, ge=1)

    llm_enabled: bool = True

    llm_temperature: float = Field(default=0.0, ge=0, le=1)

    llm_max_tokens: int = Field(default=512, ge=64)

    llm_max_retry_tokens: int = Field(default=2048, ge=64)

    llm_max_document_chars: int = Field(default=6000, ge=500)

    llm_retries: int = Field(default=2, ge=0, le=5)

    llm_min_confidence: float = Field(default=0.85, ge=0, le=1)

    semantic_high_similarity: float = Field(default=0.85, ge=-1, le=1)

    cross_encoder_high_score: float = Field(default=0.90, ge=0, le=1)

    allow_abstention: Literal[True] = True


class SemanticScores(BaseModel):
    cosine_similarity: float = Field(ge=-1, le=1)

    cross_encoder_score: float = Field(ge=0, le=1)


class LLMJudgment(BaseModel):
    label: RelevanceLabel | None

    confidence: float = Field(ge=0, le=1)

    reason: str = Field(min_length=1)

    evidence: list[str] = Field(default_factory=list)


class AnnotationDecision(BaseModel):
    query_id: str

    document_id: str

    label: RelevanceLabel | None = None

    method: AnnotationMethod

    confidence: float | None = Field(default=None, ge=0, le=1)

    reason: str

    evidence: list[str] = Field(default_factory=list)

    semantic_scores: SemanticScores | None = None

    evidence_verified: bool = False

    label_origin: Literal["automated"] = "automated"

    latency_seconds: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.method == "abstain":
            if self.label is not None:
                raise ValueError("Abstention cannot have a label")

        elif self.label is None:
            raise ValueError("Accepted decision requires a label")

        if self.label is not None:
            if not self.evidence_verified:
                raise ValueError("Accepted label requires evidence validation")

            if not self.evidence:
                raise ValueError("Accepted label requires evidence")

        return self
