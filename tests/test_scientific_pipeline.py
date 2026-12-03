import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.scientific.pipeline import (
    ScientificPipeline,
    load_scientific_jsonl,
)


def make_settings(tmp_path: Path) -> Settings:

    return Settings(
        _env_file=None,
        processed_data_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
        scientific_fixture_dir=tmp_path / "fixtures",
    )


def make_manifest(
    tmp_path: Path,
    sample_netcdf: Path,
    source_kind: str = "synthetic",
) -> Path:

    path = tmp_path / "manifest.json"

    path.write_text(
        json.dumps(
            {
                "files": [
                    {
                        "path": str(sample_netcdf),
                        "source_kind": source_kind,
                        "product_id": "demo-met",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    return path


def test_fixture_pipeline(
    tmp_path: Path,
    sample_netcdf: Path,
) -> None:

    settings = make_settings(tmp_path)

    manifest = make_manifest(
        tmp_path,
        sample_netcdf,
    )

    report = ScientificPipeline(settings).run(
        manifest,
        fixture_mode=True,
    )

    assert report["successful_files"] == 1

    assert report["failed_files"] == 0

    assert report["measurement_variables"] == 5

    output_path = settings.scientific_fixture_dir / "scientific_files.jsonl"

    records = load_scientific_jsonl(output_path)

    assert len(records) == 1

    assert records[0].source_kind == "synthetic"

    assert not (settings.processed_data_dir / "metadata_enriched.jsonl").exists()


def test_reject_synthetic_in_real_mode(
    tmp_path: Path,
    sample_netcdf: Path,
) -> None:

    settings = make_settings(tmp_path)

    manifest = make_manifest(
        tmp_path,
        sample_netcdf,
    )

    with pytest.raises(RuntimeError):
        ScientificPipeline(settings).run(
            manifest,
            fixture_mode=False,
        )


def test_reject_mislabeled_synthetic_file(
    tmp_path: Path,
    sample_netcdf: Path,
) -> None:

    settings = make_settings(tmp_path)

    manifest = make_manifest(
        tmp_path,
        sample_netcdf,
        source_kind="arm",
    )

    with pytest.raises(RuntimeError):
        ScientificPipeline(settings).run(
            manifest,
            fixture_mode=False,
        )
