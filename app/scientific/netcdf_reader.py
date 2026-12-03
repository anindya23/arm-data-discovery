import hashlib
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import xarray as xr

from app.models.scientific import (
    FileTemporalCoverage,
    ScientificFileMetadata,
    ScientificVariableMetadata,
)
from app.scientific.statistics import (
    calculate_statistics,
)

VariableRole = Literal[
    "measurement",
    "coordinate",
    "quality_control",
    "auxiliary",
]


def json_safe(value: Any) -> Any:
    """Convert scientific attributes to JSON-safe values."""

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="replace",
        )

    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if value is None or isinstance(value, (str, int, bool)):
        return value

    return str(value)


def optional_text(value: Any) -> str | None:
    if value is None:
        return None

    text = str(value).strip()

    return text or None


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def classify_variable(
    name: str,
    variable: xr.DataArray,
    coordinate_names: set[str],
    auxiliary_names: set[str],
) -> VariableRole:

    normalized_name = name.lower()

    standard_name = str(variable.attrs.get("standard_name", "")).lower()

    axis = str(variable.attrs.get("axis", "")).upper()

    if name in coordinate_names:
        return "coordinate"

    if (
        normalized_name.startswith("qc_")
        or normalized_name.endswith("_qc")
        or "flag_masks" in variable.attrs
        or "flag_values" in variable.attrs
    ):
        return "quality_control"

    if normalized_name in {
        "base_time",
        "time_offset",
        "time_bounds",
        "time_bnds",
    }:
        return "auxiliary"

    if name in auxiliary_names:
        return "auxiliary"

    if standard_name in {
        "time",
        "latitude",
        "longitude",
        "altitude",
        "height",
    }:
        return "coordinate"

    if axis in {"T", "X", "Y", "Z"}:
        return "coordinate"

    if variable.ndim == 0 and normalized_name in {
        "lat",
        "lon",
        "alt",
        "latitude",
        "longitude",
        "altitude",
    }:
        return "coordinate"

    return "measurement"


class NetCDFReader:
    def __init__(
        self,
        engine: str = "netcdf4",
        max_file_bytes: int = 268435456,
        max_statistics_elements: int = 100000,
    ) -> None:

        self.engine = engine
        self.max_file_bytes = max_file_bytes
        self.max_statistics_elements = max_statistics_elements

    def validate_file(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(path)

        if path.suffix.lower() not in {
            ".nc",
            ".nc4",
            ".cdf",
        }:
            raise ValueError(f"Unsupported scientific file: {path}")

        if path.stat().st_size > self.max_file_bytes:
            raise ValueError(f"Scientific file exceeds size limit: {path}")

    def extract_variable(
        self,
        name: str,
        variable: xr.DataArray,
        role: VariableRole,
    ) -> ScientificVariableMetadata:

        encoding_keys = {
            "_FillValue",
            "missing_value",
            "scale_factor",
            "add_offset",
            "dtype",
            "units",
            "calendar",
            "chunksizes",
        }

        metadata = ScientificVariableMetadata(
            name=name,
            role=role,
            standard_name=optional_text(variable.attrs.get("standard_name")),
            long_name=optional_text(variable.attrs.get("long_name")),
            units=optional_text(
                variable.attrs.get("units") or variable.encoding.get("units")
            ),
            dimensions=[str(dim) for dim in variable.dims],
            shape=list(variable.shape),
            dtype=str(variable.dtype),
            attributes=json_safe(dict(variable.attrs)),
            encoding=json_safe(
                {
                    key: value
                    for key, value in variable.encoding.items()
                    if key in encoding_keys
                }
            ),
        )

        if role != "measurement":
            metadata.statistics_status = "skipped_role"

        elif variable.size > self.max_statistics_elements:
            metadata.statistics_status = "skipped_size_limit"

        else:
            metadata.statistics = calculate_statistics(
                variable,
                max_elements=self.max_statistics_elements,
            )

            metadata.statistics_status = (
                "computed" if metadata.statistics is not None else "skipped_dtype"
            )

        return metadata

    def extract_temporal_coverage(
        self,
        dataset: xr.Dataset,
        warnings: list[str],
    ) -> FileTemporalCoverage | None:

        time_name: str | None = None

        for name, coordinate in dataset.coords.items():
            if (
                str(name).lower() == "time"
                or coordinate.attrs.get("standard_name") == "time"
                or coordinate.attrs.get("axis") == "T"
            ):
                time_name = str(name)
                break

        if time_name is None:
            warnings.append("No time coordinate identified")
            return None

        coordinate = dataset[time_name]

        if coordinate.size == 0:
            warnings.append("Time coordinate is empty")
            return None

        if coordinate.size > self.max_statistics_elements:
            warnings.append("Time coordinate exceeds inspection limit")
            return None

        values = np.asarray(coordinate.values).reshape(-1)

        calendar = optional_text(
            coordinate.encoding.get(
                "calendar",
                coordinate.attrs.get("calendar"),
            )
        )

        if np.issubdtype(
            values.dtype,
            np.datetime64,
        ):
            valid = values[~np.isnat(values)]

            if valid.size == 0:
                warnings.append("Time coordinate contains no valid dates")
                return None

            start = str(np.min(valid))
            end = str(np.max(valid))

            count = int(valid.size)

        elif values.dtype == object:
            valid_dates = [
                value
                for value in values
                if value is not None and callable(getattr(value, "isoformat", None))
            ]

            if not valid_dates:
                warnings.append("Unsupported object time coordinate")
                return None

            try:
                start = min(valid_dates).isoformat()
                end = max(valid_dates).isoformat()
            except (TypeError, ValueError):
                warnings.append("Time values could not be compared")
                return None

            count = len(valid_dates)

        else:
            warnings.append("Time coordinate is not decoded as dates")
            return None

        return FileTemporalCoverage(
            start=start,
            end=end,
            calendar=calendar,
            coordinate_name=time_name,
            observation_count=count,
        )

    def read(
        self,
        path: Path,
    ) -> ScientificFileMetadata:

        self.validate_file(path)

        content_hash = hash_file(path)

        warnings: list[str] = []

        with xr.open_dataset(
            path,
            engine=self.engine,
            decode_cf=True,
            mask_and_scale=True,
            cache=False,
        ) as dataset:
            coordinate_names = {str(name) for name in dataset.coords}

            auxiliary_names: set[str] = set()

            for raw_variable in dataset.variables.values():
                for attr_name in (
                    "bounds",
                    "grid_mapping",
                    "ancillary_variables",
                ):
                    value = raw_variable.attrs.get(attr_name)

                    if isinstance(value, str):
                        auxiliary_names.update(value.split())

            coordinates = [
                self.extract_variable(
                    str(name),
                    variable,
                    "coordinate",
                )
                for name, variable in dataset.coords.items()
            ]

            variables = []

            for name, data_array in dataset.data_vars.items():
                role = classify_variable(
                    str(name),
                    data_array,
                    coordinate_names,
                    auxiliary_names,
                )

                metadata = self.extract_variable(
                    str(name),
                    data_array,
                    role,
                )

                variables.append(metadata)

                if role == "measurement" and not metadata.units:
                    warnings.append(f"Variable has no units: {name}")

            coverage = self.extract_temporal_coverage(
                dataset,
                warnings,
            )

            attrs = dict(dataset.attrs)

            synthetic = str(attrs.get("synthetic", "")).lower() == "true"

            return ScientificFileMetadata(
                file_id=f"nc-{content_hash[:32]}",
                filename=path.name,
                local_path=str(path),
                content_sha256=content_hash,
                file_size_bytes=path.stat().st_size,
                inspected_at=datetime.now(UTC),
                source_kind=("synthetic" if synthetic else "unknown"),
                product_id=optional_text(attrs.get("product_id")),
                datastream=optional_text(
                    attrs.get("datastream") or attrs.get("datastream_id")
                ),
                site=optional_text(attrs.get("site")),
                title=optional_text(attrs.get("title")),
                dimensions={
                    str(name): int(size) for name, size in dataset.sizes.items()
                },
                coordinates=coordinates,
                variables=variables,
                global_attributes=json_safe(attrs),
                temporal_coverage=coverage,
                warnings=warnings,
            )
