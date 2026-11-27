from pathlib import Path

import pytest

from app.ingestion.metadata_parser import MetadataParser

FIXTURE = Path("tests/fixtures/sample_metadata.xml")


def test_parse_metadata():
    parser = MetadataParser()

    result = parser.parse(FIXTURE.read_bytes())

    assert result["title"] == ("Surface Meteorological Measurements")

    assert result["source_identifier"] == ("demo-met-001")

    assert "Temperature" in result["keywords"]


def test_temporal_coverage():
    parser = MetadataParser()

    result = parser.parse(FIXTURE.read_bytes())

    assert result["temporal_extents"] == [
        {
            "start": "2020-01-01",
            "end": "2025-12-31",
        }
    ]


def test_reject_html():
    parser = MetadataParser()

    with pytest.raises(ValueError):
        parser.parse(b"<html><body>Error</body></html>")


def test_missing_identification():
    parser = MetadataParser()

    with pytest.raises(ValueError):
        parser.parse(b"<MD_Metadata/>")


def test_reject_external_entity():
    content = b"""
    <!DOCTYPE MD_Metadata [
        <!ENTITY external SYSTEM "file:///etc/passwd">
    ]>
    <MD_Metadata>&external;</MD_Metadata>
    """

    parser = MetadataParser()

    with pytest.raises(ValueError):
        parser.parse(content)
