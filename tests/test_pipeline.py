from pathlib import Path

from app.core.config import Settings
from app.ingestion.metadata_loader import MetadataLoader
from app.ingestion.pipeline import IngestionPipeline


def test_ingestion_pipeline(
    tmp_path,
    monkeypatch,
):
    content = Path("tests/fixtures/sample_metadata.xml").read_bytes()

    settings = Settings(
        raw_metadata_dir=(tmp_path / "raw"),
        processed_data_dir=(tmp_path / "processed"),
        reports_dir=(tmp_path / "reports"),
    )

    monkeypatch.setattr(
        MetadataLoader,
        "fetch",
        lambda self, url: content,
    )

    pipeline = IngestionPipeline(settings)

    report = pipeline.run(
        urls=["https://adc.arm.gov/test.xml"],
        limit=1,
    )

    assert report["successful_records"] == 1

    assert report["failed_records"] == 0

    assert (settings.processed_data_dir / "metadata.jsonl").exists()

    assert (settings.reports_dir / "ingestion_report.json").exists()
