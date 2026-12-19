import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import xarray as xr

from app.core.config import get_settings


def main() -> None:
    settings = get_settings()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "path",
        type=Path,
    )

    args = parser.parse_args()

    output_dir = settings.reports_dir / "scientific_plots"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with xr.open_dataset(args.path) as dataset:
        temperature = dataset["air_temperature"]

        temperature_c = temperature - 273.15

        temperature_c.attrs["units"] = "degC"

        fig, ax = plt.subplots(figsize=(10, 5))

        temperature_c.plot.line(
            x="time",
            hue="height",
            ax=ax,
        )

        ax.set_title("Synthetic Air Temperature")

        ax.set_ylabel("Temperature (°C)")

        fig.tight_layout()

        fig.savefig(
            output_dir / "temperature.png",
            dpi=150,
        )

        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))

        dataset["sensible_heat_flux"].plot.line(
            ax=ax,
            label="Sensible heat flux",
        )

        dataset["latent_heat_flux"].plot.line(
            ax=ax,
            label="Latent heat flux",
        )

        ax.set_title("Synthetic Surface Heat Flux")

        ax.set_ylabel("Heat flux (W/m²)")

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            output_dir / "heat_flux.png",
            dpi=150,
        )

        plt.close(fig)

        qc = dataset["qc_air_temperature"]

        clean_temperature = temperature_c.where(qc == 0)

        fig, ax = plt.subplots(figsize=(10, 5))

        temperature_c.sel(height=30).plot.line(
            ax=ax,
            label="Original",
        )

        clean_temperature.sel(height=30).plot.line(
            ax=ax,
            label="QC filtered",
        )

        ax.set_title("Temperature Before and After QC")

        ax.set_ylabel("Temperature (°C)")

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            output_dir / "quality_control.png",
            dpi=150,
        )

        plt.close(fig)

    print("Plots saved to:", output_dir)


if __name__ == "__main__":
    main()
