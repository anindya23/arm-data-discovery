from pathlib import Path

import pytest

from scripts.create_sample_netcdf import (
    write_sample_netcdf,
)


@pytest.fixture
def sample_netcdf(tmp_path: Path) -> Path:

    return write_sample_netcdf(tmp_path / "sample.nc")
