import argparse
from pathlib import Path

from app.core.config import get_settings
from app.scientific.netcdf_reader import NetCDFReader


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "path",
        type=Path,
    )

    args = parser.parse_args()

    settings = get_settings()

    reader = NetCDFReader(
        engine=settings.netcdf_engine,
        max_file_bytes=(settings.max_netcdf_file_bytes),
        max_statistics_elements=(settings.max_statistics_elements),
    )

    record = reader.read(args.path)

    if record.source_kind == "synthetic":
        raise ValueError("Expected real scientific data")

    print("\n=== FILE IDENTITY ===")

    print("Filename:", record.filename)
    print("File ID:", record.file_id)
    print("SHA-256:", record.content_sha256)
    print("File size:", record.file_size_bytes)

    print("\n=== GLOBAL ATTRIBUTES ===")

    for key, value in record.global_attributes.items():
        print(f"{key}: {value}")

    print("\n=== DIMENSIONS ===")

    for name, size in record.dimensions.items():
        print(f"{name}: {size}")

    print("\n=== TEMPORAL COVERAGE ===")

    if record.temporal_coverage:
        print(
            "Start:",
            record.temporal_coverage.start,
        )

        print(
            "End:",
            record.temporal_coverage.end,
        )

        print(
            "Observations:",
            record.temporal_coverage.observation_count,
        )

        print(
            "Calendar:",
            record.temporal_coverage.calendar,
        )

    else:
        print("No decoded temporal coverage")

    print("\n=== COORDINATES ===")

    for variable in record.coordinates:
        print(
            variable.name,
            variable.shape,
            variable.units,
        )

    print("\n=== SCIENTIFIC VARIABLES ===")

    measurement_count = 0
    qc_count = 0

    for variable in record.variables:
        print("\nVariable:", variable.name)
        print("Role:", variable.role)
        print("Units:", variable.units)
        print("Dimensions:", variable.dimensions)
        print("Shape:", variable.shape)
        print("Standard name:", variable.standard_name)
        print("Description:", variable.long_name)

        if variable.role == "measurement":
            measurement_count += 1

        if variable.role == "quality_control":
            qc_count += 1

            print(
                "Flag masks:",
                variable.attributes.get("flag_masks"),
            )

            print(
                "Flag values:",
                variable.attributes.get("flag_values"),
            )

            print(
                "Flag meanings:",
                variable.attributes.get("flag_meanings"),
            )

        if variable.statistics:
            print(
                "Missing fraction:",
                variable.statistics.missing_fraction,
            )

            print(
                "Minimum:",
                variable.statistics.minimum,
            )

            print(
                "Maximum:",
                variable.statistics.maximum,
            )

            print(
                "Mean:",
                variable.statistics.mean,
            )

            print(
                "QC applied:",
                variable.statistics.qc_applied,
            )

    print("\n=== WARNINGS ===")

    for warning in record.warnings:
        print(warning)

    print("\n=== VALIDATION SUMMARY ===")

    print("Measurements:", measurement_count)
    print("QC variables:", qc_count)
    print("Dimensions:", len(record.dimensions))
    print("Warnings:", len(record.warnings))

    print(
        "Temporal coverage available:",
        record.temporal_coverage is not None,
    )

    if measurement_count == 0:
        raise RuntimeError("No scientific measurements identified")

    print(
        "\nStructural validation passed. "
        "Scientific interpretation and source "
        "association require separate verification."
    )


if __name__ == "__main__":
    main()
