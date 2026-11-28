import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import HttpUrl

from app.models.metadata import (
    ARMMetadata,
    GeographicExtent,
    SourceProvenance,
)

SITE_ALIASES = {
    "SGP": [
        "southern great plains",
        "sgp",
    ],
    "NSA": [
        "north slope of alaska",
        "nsa",
    ],
    "ENA": [
        "eastern north atlantic",
        "ena",
    ],
}

FORMAT_ALIASES = {
    "netcdf": "NetCDF",
    "netcdf4": "NetCDF",
    "netcdf-4": "NetCDF",
    "cdf": "NetCDF",
    "csv": "CSV",
    "ascii": "ASCII",
    "hdf5": "HDF5",
}


def normalize_keywords(
    keywords: list[str],
) -> list[str]:

    return sorted(
        {" ".join(keyword.lower().split()) for keyword in keywords if keyword.strip()}
    )


def normalize_formats(
    formats: list[str],
) -> list[str]:

    return sorted(
        {
            FORMAT_ALIASES.get(
                value.strip().lower(),
                value.strip(),
            )
            for value in formats
            if value.strip()
        }
    )


def detect_sites(
    keywords: list[str],
) -> list[str]:

    detected = set()

    for keyword in keywords:
        text = keyword.lower()

        for site, aliases in SITE_ALIASES.items():
            for alias in aliases:
                pattern = rf"\b{re.escape(alias)}\b"

                if re.search(pattern, text):
                    detected.add(site)

    return sorted(detected)


def make_record_id(source_url: str) -> str:
    source_key = hashlib.sha256(source_url.encode("utf-8")).hexdigest()

    return "arm-" + source_key[:24]


def normalize_metadata(
    parsed: dict,
    content: bytes,
    source_url: str,
    raw_file: Path,
    retrieved_at: datetime | None = None,
) -> ARMMetadata:

    keywords = normalize_keywords(parsed.get("keywords", []))

    warnings = list(parsed.get("warnings", []))

    record_id = make_record_id(source_url)

    source_identifier = parsed.get("source_identifier")

    if not source_identifier:
        warnings.append("Explicit source identifier is missing")

    sites = detect_sites(keywords)

    if not sites:
        warnings.append("Site code not established from metadata keywords")

    if not parsed.get("description"):
        warnings.append("Dataset abstract is missing")

    valid_extents = []

    for extent in parsed.get("geographic_extents", []):
        try:
            valid_extents.append(GeographicExtent.model_validate(extent))
        except ValueError:
            warnings.append("Invalid geographic extent omitted")

    url_path = urlsplit(source_url).path

    record_type: Literal[
        "product",
        "datastream",
        "campaign",
        "unknown",
    ] = "product" if "/metadata/guc/xml/" in url_path else "unknown"

    return ARMMetadata(
        record_id=record_id,
        source_identifier=source_identifier,
        title=parsed["title"],
        description=parsed.get("description", ""),
        record_type=record_type,
        sites=sites,
        keywords=keywords,
        temporal_extents=parsed.get("temporal_extents", []),
        geographic_extents=valid_extents,
        formats=normalize_formats(parsed.get("formats", [])),
        doi=parsed.get("doi"),
        access_urls=parsed.get("access_urls", []),
        warnings=warnings,
        provenance=SourceProvenance(
            source_url=HttpUrl(source_url),
            retrieved_at=(retrieved_at or datetime.now(UTC)),
            content_sha256=hashlib.sha256(content).hexdigest(),
            raw_file=str(raw_file),
            parser_version="1.0.0",
        ),
    )
