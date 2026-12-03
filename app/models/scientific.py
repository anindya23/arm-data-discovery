from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class VariableStatistics(BaseModel):
    total_elements: int = Field(ge=0)

    valid_elements: int = Field(ge=0)

    missing_elements: int = Field(ge=0)

    missing_fraction: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    minimum: float | None = None

    maximum: float | None = None

    mean: float | None = None

    standard_deviation: float | None = None

    method: Literal["full_scan"] = "full_scan"

    qc_applied: bool = False

    @model_validator(mode="after")
    def validate_counts(self) -> "VariableStatistics":
        if (
            self.valid_elements
            + self.missing_elements
            != self.total_elements
        ):
            raise ValueError(
                "Inconsistent observation counts"
            )

        return self


class ScientificVariableMetadata(BaseModel):
    name: str = Field(min_length=1)

    role: Literal[
        "measurement",
        "coordinate",
        "quality_control",
        "auxiliary",
    ] = "measurement"

    standard_name: str | None = None

    long_name: str | None = None

    units: str | None = None

    dimensions: list[str] = Field(
        default_factory=list
    )

    shape: list[int] = Field(
        default_factory=list
    )

    dtype: str

    attributes: dict[str, Any] = Field(
        default_factory=dict
    )

    encoding: dict[str, Any] = Field(
        default_factory=dict
    )

    statistics: VariableStatistics | None = None

    statistics_status: Literal[
        "computed",
        "skipped_size_limit",
        "skipped_dtype",
        "skipped_role",
        "not_requested",
    ] = "not_requested"


class FileTemporalCoverage(BaseModel):
    start: str

    end: str

    calendar: str | None = None

    coordinate_name: str

    observation_count: int = Field(ge=1)

    evidence: Literal[
        "decoded_file_coordinate"
    ] = "decoded_file_coordinate"


class ScientificFileMetadata(BaseModel):
    schema_version: str = "1.0.0"

    file_id: str

    filename: str

    local_path: str

    content_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    file_size_bytes: int = Field(ge=0)

    inspected_at: datetime

    source_kind: Literal[
        "synthetic",
        "arm",
        "unknown",
    ] = "unknown"

    source_reference: str | None = None

    product_id: str | None = None

    association_verified: bool = False

    association_evidence: str | None = None

    datastream: str | None = None

    site: str | None = None

    title: str | None = None

    dimensions: dict[str, int] = Field(
        default_factory=dict
    )

    coordinates: list[
        ScientificVariableMetadata
    ] = Field(default_factory=list)

    variables: list[
        ScientificVariableMetadata
    ] = Field(default_factory=list)

    global_attributes: dict[str, Any] = Field(
        default_factory=dict
    )

    temporal_coverage: FileTemporalCoverage | None = None

    warnings: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_association(
        self,
    ) -> "ScientificFileMetadata":
        if self.association_verified:
            if not self.product_id:
                raise ValueError(
                    "Verified association requires a product ID"
                )

            if not self.association_evidence:
                raise ValueError(
                    "Verified association requires evidence"
                )

        return self


class ScientificFileEntry(BaseModel):
    path: str

    source_kind: Literal[
        "synthetic",
        "arm",
        "unknown",
    ] = "unknown"

    source_reference: str | None = None

    product_id: str | None = None

    association_verified: bool = False

    association_evidence: str | None = None


class ScientificManifest(BaseModel):
    files: list[ScientificFileEntry] = Field(
        default_factory=list
    )