import numpy as np
import pytest
import xarray as xr

from app.scientific.statistics import (
    calculate_statistics,
)


def test_basic_statistics() -> None:

    variable = xr.DataArray([10.0, 20.0, 30.0, 40.0])

    stats = calculate_statistics(variable)

    assert stats is not None

    assert stats.total_elements == 4
    assert stats.valid_elements == 4
    assert stats.missing_elements == 0
    assert stats.mean == 25.0
    assert stats.minimum == 10.0
    assert stats.maximum == 40.0

    assert stats.standard_deviation == pytest.approx(np.sqrt(125))


def test_missing_values() -> None:

    variable = xr.DataArray([10.0, np.nan, 30.0])

    stats = calculate_statistics(variable)

    assert stats is not None

    assert stats.total_elements == 3
    assert stats.valid_elements == 2
    assert stats.missing_elements == 1
    assert stats.mean == 20.0


def test_all_missing_values() -> None:

    variable = xr.DataArray([np.nan, np.nan])

    stats = calculate_statistics(variable)

    assert stats is not None

    assert stats.valid_elements == 0
    assert stats.missing_elements == 2
    assert stats.mean is None
    assert stats.missing_fraction == 1.0


def test_infinite_values() -> None:

    variable = xr.DataArray([10.0, np.inf, -np.inf])

    stats = calculate_statistics(variable)

    assert stats is not None

    assert stats.valid_elements == 1
    assert stats.missing_elements == 2


def test_skip_large_variable() -> None:

    variable = xr.DataArray(np.arange(100))

    stats = calculate_statistics(
        variable,
        max_elements=10,
    )

    assert stats is None


def test_skip_string_variable() -> None:

    variable = xr.DataArray(["A", "B", "C"])

    assert calculate_statistics(variable) is None


def test_empty_variable() -> None:

    variable = xr.DataArray(np.array([], dtype=np.float64))

    stats = calculate_statistics(variable)

    assert stats is not None

    assert stats.total_elements == 0
    assert stats.mean is None
    assert stats.missing_fraction is None
