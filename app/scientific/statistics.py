import numpy as np
import xarray as xr

from app.models.scientific import VariableStatistics


def calculate_statistics(
    variable: xr.DataArray,
    max_elements: int = 100000,
) -> VariableStatistics | None:

    if max_elements <= 0:
        raise ValueError("max_elements must be positive")

    if variable.size > max_elements:
        return None

    dtype = np.dtype(variable.dtype)

    is_integer = np.issubdtype(
        dtype,
        np.integer,
    )

    is_float = np.issubdtype(
        dtype,
        np.floating,
    )

    if not (is_integer or is_float):
        return None

    values = np.asarray(
        variable.values,
        dtype=np.float64,
    )

    total = int(values.size)

    valid_mask = np.isfinite(values)

    valid_values = values[valid_mask]

    valid_count = int(valid_values.size)

    missing_count = total - valid_count

    missing_fraction = missing_count / total if total > 0 else None

    if valid_count == 0:
        return VariableStatistics(
            total_elements=total,
            valid_elements=0,
            missing_elements=missing_count,
            missing_fraction=missing_fraction,
        )

    return VariableStatistics(
        total_elements=total,
        valid_elements=valid_count,
        missing_elements=missing_count,
        missing_fraction=missing_fraction,
        minimum=float(np.min(valid_values)),
        maximum=float(np.max(valid_values)),
        mean=float(np.mean(valid_values)),
        standard_deviation=float(np.std(valid_values)),
    )
