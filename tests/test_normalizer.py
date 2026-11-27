from pathlib import Path

from app.ingestion.metadata_parser import MetadataParser
from app.ingestion.normalizer import (
    detect_sites,
    make_record_id,
    normalize_formats,
    normalize_keywords,
    normalize_metadata,
)


def test_keyword_normalization():
    result = normalize_keywords(
        [
            " Temperature ",
            "temperature",
            "HUMIDITY",
        ]
    )

    assert result == [
        "humidity",
        "temperature",
    ]


def test_detect_sites():
    result = detect_sites(
        [
            "southern great plains",
            "north slope of alaska",
        ]
    )

    assert result == [
        "NSA",
        "SGP",
    ]


def test_normalize_formats():
    result = normalize_formats(
        [
            "netcdf",
            "CDF",
            "CSV",
        ]
    )

    assert result == [
        "CSV",
        "NetCDF",
    ]


def test_stable_record_id():
    url = "https://adc.arm.gov/example.xml"

    assert make_record_id(url) == make_record_id(url)


def test_metadata_normalization():
    path = Path("tests/fixtures/sample_metadata.xml")

    content = path.read_bytes()

    parsed = MetadataParser().parse(content)

    record = normalize_metadata(
        parsed=parsed,
        content=content,
        source_url=("https://adc.arm.gov/example.xml"),
        raw_file=path,
    )

    assert record.sites == ["SGP"]

    assert record.datastream is None

    assert record.variables == []

    assert len(record.provenance.content_sha256) == 64
