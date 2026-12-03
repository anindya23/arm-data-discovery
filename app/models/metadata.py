from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    HttpUrl,
    model_validator,
)


class TemporalExtent(BaseModel):
    start: str | None = None
    end: str | None = None


class GeographicExtent(BaseModel):
    west: float = Field(ge=-180, le=180)
    east: float = Field(ge=-180, le=180)
    south: float = Field(ge=-90, le=90)
    north: float = Field(ge=-90, le=90)

    @model_validator(mode="after")
    def validate_latitudes(self) -> "GeographicExtent":
        if self.south > self.north:
            raise ValueError("Southern latitude exceeds northern latitude")
        return self


class ScientificVariable(BaseModel):
    name: str = Field(min_length=1)
    standard_name: str | None = None
    description: str | None = None
    units: str | None = None

    evidence: Literal[
        "metadata",
        "netcdf",
        "inferred",
    ] = "metadata"


class SourceProvenance(BaseModel):
    source_url: HttpUrl
    retrieved_at: datetime

    content_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    raw_file: str

    parser_version: str = "1.0.0"


class ARMMetadata(BaseModel):
    schema_version: str = "1.0.0"

    record_id: str = Field(min_length=1)
    source_identifier: str | None = None

    title: str = Field(min_length=1)
    description: str = ""

    record_type: Literal[
        "product",
        "datastream",
        "campaign",
        "unknown",
    ] = "unknown"

    datastream: str | None = None

    instrument: str | None = None

    sites: list[str] = Field(default_factory=list)

    keywords: list[str] = Field(default_factory=list)

    variables: list[ScientificVariable] = Field(default_factory=list)

    temporal_extents: list[TemporalExtent] = Field(default_factory=list)

    geographic_extents: list[GeographicExtent] = Field(default_factory=list)

    processing_level: str | None = None

    formats: list[str] = Field(default_factory=list)

    doi: str | None = None

    access_urls: list[str] = Field(default_factory=list)

    warnings: list[str] = Field(default_factory=list)

    provenance: SourceProvenance

    additional_sources: list[SourceProvenance] = Field(
        default_factory=list
    )
    
    @property
    def searchable_text(self) -> str:
        parts = [
            self.title,
            self.description,
            self.instrument or "",
            " ".join(self.sites),
            " ".join(self.keywords),
            " ".join(variable.name for variable in self.variables),
        ]

        return "\n".join(part for part in parts if part)
