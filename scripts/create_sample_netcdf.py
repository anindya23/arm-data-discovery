from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from app.core.config import get_settings


def create_sample_dataset() -> xr.Dataset:
    rng = np.random.default_rng(42)

    times = pd.date_range(
        start="2026-01-01",
        periods=48,
        freq="30min",
    )

    heights = np.array(
        [10.0, 20.0, 30.0],
        dtype=np.float32,
    )

    phase = np.arange(48) * 2 * np.pi / 48

    daily_cycle = 288.15 + 5 * np.sin(phase - np.pi / 2)

    temperature = (
        daily_cycle[:, None]
        - 0.0065 * heights[None, :]
        + rng.normal(0, 0.3, size=(48, 3))
    ).astype(np.float32)

    humidity = (65 - 15 * np.sin(phase - np.pi / 2))[:, None] + rng.normal(
        0, 2, size=(48, 3)
    )

    humidity = np.clip(humidity, 0, 100).astype(np.float32)

    wind_speed = rng.uniform(1, 8, size=48).astype(np.float32)

    sensible_heat_flux = (150 * np.maximum(0, np.sin(phase))).astype(np.float32)

    latent_heat_flux = (100 * np.maximum(0, np.sin(phase))).astype(np.float32)

    qc_temperature = np.zeros(
        (48, 3),
        dtype=np.int16,
    )

    # Introduce one missing observation.
    temperature[5, 1] = np.nan
    qc_temperature[5, 1] = 1

    # Introduce one suspect observation.
    temperature[20, 2] = 310.0
    qc_temperature[20, 2] = 2

    dataset = xr.Dataset(
        data_vars={
            "air_temperature": (
                ("time", "height"),
                temperature,
                {
                    "standard_name": "air_temperature",
                    "long_name": "Air temperature",
                    "units": "K",
                    "ancillary_variables": ("qc_air_temperature"),
                },
            ),
            "relative_humidity": (
                ("time", "height"),
                humidity,
                {
                    "standard_name": ("relative_humidity"),
                    "long_name": "Relative humidity",
                    "units": "%",
                },
            ),
            "wind_speed": (
                ("time",),
                wind_speed,
                {
                    "standard_name": "wind_speed",
                    "long_name": "Wind speed",
                    "units": "m s-1",
                },
            ),
            "sensible_heat_flux": (
                ("time",),
                sensible_heat_flux,
                {
                    "standard_name": ("surface_upward_sensible_heat_flux"),
                    "long_name": "Sensible heat flux",
                    "units": "W m-2",
                },
            ),
            "latent_heat_flux": (
                ("time",),
                latent_heat_flux,
                {
                    "standard_name": ("surface_upward_latent_heat_flux"),
                    "long_name": "Latent heat flux",
                    "units": "W m-2",
                },
            ),
            "qc_air_temperature": (
                ("time", "height"),
                qc_temperature,
                {
                    "long_name": ("Air temperature quality flags"),
                    "flag_masks": np.array(
                        [1, 2],
                        dtype=np.int16,
                    ),
                    "flag_meanings": ("missing_data suspect_value"),
                },
            ),
        },
        coords={
            "time": (
                "time",
                times,
                {
                    "standard_name": "time",
                    "axis": "T",
                },
            ),
            "height": (
                "height",
                heights,
                {
                    "standard_name": "height",
                    "units": "m",
                    "positive": "up",
                    "axis": "Z",
                },
            ),
            "latitude": (
                (),
                36.605,
                {
                    "standard_name": "latitude",
                    "units": "degrees_north",
                },
            ),
            "longitude": (
                (),
                -97.485,
                {
                    "standard_name": "longitude",
                    "units": "degrees_east",
                },
            ),
        },
        attrs={
            "title": "Synthetic atmospheric observations",
            "institution": "Educational example",
            "Conventions": "CF-1.8",
            "source": "Synthetic data generator",
            "product_id": "demo-met",
            "datastream": "demo_met_30min",
            "site": "DEMO",
            "synthetic": "true",
        },
    )

    return dataset


def write_sample_netcdf(path: Path) -> Path:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = create_sample_dataset()

    encoding: dict[str, dict[str, Any]] = {
        "air_temperature": {
            "zlib": True,
            "complevel": 4,
            "_FillValue": np.float32(-9999),
        },
        "relative_humidity": {
            "zlib": True,
            "complevel": 4,
        },
    }

    try:
        dataset.to_netcdf(
            path,
            engine="netcdf4",
            format="NETCDF4",
            encoding=encoding,
        )
    finally:
        dataset.close()

    return path


def main() -> None:
    settings = get_settings()

    path = settings.scientific_fixture_dir / "demo_met_20260101.nc"

    write_sample_netcdf(path)

    print("Created synthetic NetCDF file:")
    print(path)
    print("File size:", path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
