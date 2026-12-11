from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

DatasetSplit = Literal["train", "validation", "test"]

QueryType = Literal[
    "product_discovery",
    "variable_discovery",
    "keyword_discovery",
    "instrument_discovery",
    "site_discovery",
]

CandidateType = Literal[
    "source_positive",
    "hard_negative_candidate",
    "random_negative_candidate",
]


class DatasetConfig(BaseModel):
    dataset_version: str = "0.4.0"

    random_seed: int = 42

    queries_per_product: int = Field(default=3, ge=1, le=20)

    hard_negatives_per_query: int = Field(default=3, ge=0)

    random_negatives_per_query: int = Field(default=1, ge=0)

    retrieval_top_k: int = Field(default=20, ge=1)

    train_ratio: float = Field(default=0.70, gt=0, lt=1)

    validation_ratio: float = Field(default=0.15, gt=0, lt=1)

    test_ratio: float = Field(default=0.15, gt=0, lt=1)

    @model_validator(mode="after")
    def validate_ratios(self) -> Self:
        total = self.train_ratio + self.validation_ratio + self.test_ratio

        if abs(total - 1.0) > 1e-8:
            raise ValueError("Dataset ratios must sum to 1")

        return self


class ScientificDocument(BaseModel):
    document_id: str
    product_id: str
    title: str
    text: str

    keywords: list[str] = Field(default_factory=list)

    variables: list[str] = Field(default_factory=list)

    sites: list[str] = Field(default_factory=list)

    instrument: str | None = None

    source_url: str

    content_sha256: str


class ScientificQuery(BaseModel):
    query_id: str

    query: str = Field(min_length=5)

    query_type: QueryType

    source_document_id: str

    source_product_id: str

    split: DatasetSplit

    generation_method: Literal["template", "human"] = "template"

    evidence: str


class RelevanceCandidate(BaseModel):
    query_id: str

    document_id: str

    candidate_type: CandidateType

    retrieval_rank: int | None = None

    retrieval_score: float | None = None

    suggested_label: Literal[0, 1, 2] | None = None

    relevance_label: Literal[0, 1, 2] | None = None

    annotation_status: Literal[
        "pending",
        "reviewed",
    ] = "pending"

    annotation_reason: str | None = None

    reviewer: str | None = None

    @model_validator(mode="after")
    def validate_annotation(self) -> Self:
        if self.annotation_status == "reviewed":
            if self.relevance_label is None:
                raise ValueError("Reviewed candidate requires a label")

            if not self.annotation_reason:
                raise ValueError("Reviewed candidate requires a reason")

            if not self.reviewer:
                raise ValueError("Reviewed candidate requires a reviewer")

        elif self.relevance_label is not None:
            raise ValueError("Pending candidate cannot have a final label")

        return self


class TrainingPair(BaseModel):
    query_id: str

    document_id: str

    query: str

    document: str

    label: Literal[0, 1, 2]

    split: DatasetSplit


class TrainingTriplet(BaseModel):
    query_id: str

    anchor: str

    positive_document_id: str

    negative_document_id: str

    positive: str

    negative: str

    split: DatasetSplit

    @model_validator(mode="after")
    def validate_documents(self) -> Self:
        if self.positive_document_id == self.negative_document_id:
            raise ValueError("Positive and negative documents must differ")

        return self
