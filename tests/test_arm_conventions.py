import xarray as xr

from app.scientific.netcdf_reader import (
    classify_variable,
)


def test_base_time_is_auxiliary() -> None:

    variable = xr.DataArray(1500000000)

    assert (
        classify_variable(
            "base_time",
            variable,
            set(),
            set(),
        )
        == "auxiliary"
    )


def test_time_offset_is_auxiliary() -> None:

    variable = xr.DataArray(
        [0, 1800, 3600],
        dims=["time"],
    )

    assert (
        classify_variable(
            "time_offset",
            variable,
            set(),
            set(),
        )
        == "auxiliary"
    )


def test_latitude_is_coordinate() -> None:

    variable = xr.DataArray(
        36.605,
        attrs={
            "standard_name": "latitude",
            "units": "degrees_north",
        },
    )

    assert (
        classify_variable(
            "lat",
            variable,
            set(),
            set(),
        )
        == "coordinate"
    )


def test_qc_suffix() -> None:

    variable = xr.DataArray(
        [0, 1, 0],
        dims=["time"],
    )

    assert (
        classify_variable(
            "temperature_qc",
            variable,
            set(),
            set(),
        )
        == "quality_control"
    )


def test_scientific_measurement() -> None:

    variable = xr.DataArray(
        [288.0, 289.0, 290.0],
        dims=["time"],
        attrs={
            "standard_name": "air_temperature",
            "units": "K",
        },
    )

    assert (
        classify_variable(
            "temperature",
            variable,
            set(),
            set(),
        )
        == "measurement"
    )


def test_declared_auxiliary_variable() -> None:

    variable = xr.DataArray(
        [1, 2, 3],
        dims=["time"],
    )

    assert (
        classify_variable(
            "instrument_status",
            variable,
            set(),
            {"instrument_status"},
        )
        == "auxiliary"
    )
