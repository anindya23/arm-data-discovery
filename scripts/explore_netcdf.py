import argparse
from pathlib import Path

import xarray as xr


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "path",
        type=Path,
    )

    args = parser.parse_args()

    with xr.open_dataset(
        args.path,
        engine="netcdf4",
        decode_cf=True,
    ) as dataset:
        print("\n=== DATASET ===")
        print(dataset)

        print("\n=== DIMENSIONS ===")

        for name, size in dataset.sizes.items():
            print(name, size)

        print("\n=== GLOBAL ATTRIBUTES ===")

        for name, value in dataset.attrs.items():
            print(name, ":", value)

        print("\n=== COORDINATES ===")

        for name, coordinate in dataset.coords.items():
            print(name, coordinate.shape)

        print("\n=== DATA VARIABLES ===")

        for name, variable in dataset.data_vars.items():
            print("\nVariable:", name)
            print("Dimensions:", variable.dims)
            print("Shape:", variable.shape)
            print("Data type:", variable.dtype)
            print("Attributes:", variable.attrs)

        if "air_temperature" in dataset:
            temperature = dataset["air_temperature"]

            print("\n=== FIRST MEASUREMENT ===")
            print(temperature.isel(time=0))

            print("\n=== TEMPERATURE IN CELSIUS ===")
            print(temperature.isel(time=0) - 273.15)

            print("\n=== MEAN TEMPERATURE ===")
            print(temperature.mean(skipna=True))

            print("\n=== MEAN BY HEIGHT ===")
            print(
                temperature.mean(
                    dim="time",
                    skipna=True,
                )
            )


if __name__ == "__main__":
    main()
