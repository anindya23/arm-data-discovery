from pathlib import Path

import pytest

from app.scientific.netcdf_reader import NetCDFReader


def test_read_dimensions(
    sample_netcdf: Path,
) -> None:

    record = NetCDFReader().read(sample_netcdf)

    assert record.dimensions["time"] == 48
    assert record.dimensions["height"] == 3


def test_extract_global_attributes(
    sample_netcdf: Path,
) -> None:

    record = NetCDFReader().read(sample_netcdf)

    assert record.product_id == "demo-met"
    assert record.source_kind == "synthetic"

    assert record.global_attributes["Conventions"] == "CF-1.8"


def test_extract_variables(
    sample_netcdf: Path,
) -> None:

    record = NetCDFReader().read(sample_netcdf)

    variables = {variable.name: variable for variable in record.variables}

    temperature = variables["air_temperature"]

    assert temperature.units == "K"

    assert temperature.standard_name == "air_temperature"

    assert temperature.shape == [48, 3]

    assert temperature.statistics is not None

    assert temperature.statistics.total_elements == 144

    assert temperature.statistics.missing_elements == 1


def test_quality_control_classification(
    sample_netcdf: Path,
) -> None:

    record = NetCDFReader().read(sample_netcdf)

    qc = next(
        variable
        for variable in record.variables
        if variable.name == "qc_air_temperature"
    )

    assert qc.role == "quality_control"
    assert qc.statistics is None


def test_temporal_coverage(
    sample_netcdf: Path,
) -> None:

    record = NetCDFReader().read(sample_netcdf)

    coverage = record.temporal_coverage

    assert coverage is not None

    assert coverage.start.startswith("2026-01-01T00:00")

    assert coverage.end.startswith("2026-01-01T23:30")

    assert coverage.observation_count == 48


def test_file_hash(
    sample_netcdf: Path,
) -> None:

    reader = NetCDFReader()

    first = reader.read(sample_netcdf)

    second = reader.read(sample_netcdf)

    assert len(first.content_sha256) == 64

    assert first.file_id == second.file_id


def test_file_size_limit(
    sample_netcdf: Path,
) -> None:

    reader = NetCDFReader(max_file_bytes=1)

    with pytest.raises(ValueError):
        reader.read(sample_netcdf)


def test_missing_file(
    tmp_path: Path,
) -> None:

    with pytest.raises(FileNotFoundError):
        NetCDFReader().read(tmp_path / "missing.nc")


def test_statistics_limit(
    sample_netcdf: Path,
) -> None:

    reader = NetCDFReader(max_statistics_elements=10)

    record = reader.read(sample_netcdf)

    temperature = next(
        variable for variable in record.variables if variable.name == "air_temperature"
    )

    assert temperature.statistics is None

    assert temperature.statistics_status == "skipped_size_limit"
