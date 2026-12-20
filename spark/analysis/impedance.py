"""Pure NumPy calculations for impedance Z(f) and admittance Y(f)."""

from __future__ import annotations

import numpy as np

from spark.analysis.s11 import complex_view_arrays

_SINGULARITY_TOL = 1e-12


def validate_z0(z0_ohm: float) -> float:
    """Validate that reference impedance Z0 is finite and strictly positive."""
    z0 = float(z0_ohm)
    if not np.isfinite(z0) or z0 <= 0.0:
        raise ValueError(f"Reference impedance Z0 must be > 0 Ω, got {z0_ohm!r}.")
    return z0


def calculate_impedance(
    s11: np.ndarray,
    z0_ohm: float = 50.0,
) -> tuple[np.ndarray, int]:
    """Calculate complex impedance Z = Z0 * (1 + S11) / (1 - S11) in Ohms.

    Points where ``1 - S11`` is zero (open circuit) or non-finite are masked as
    ``NaN + NaN*j``. Returns ``(z_ohm, masked_count)``.
    """
    z0 = validate_z0(z0_ohm)
    s11_arr = np.asarray(s11, dtype=np.complex128)
    denom = 1.0 - s11_arr
    valid = np.isfinite(s11_arr) & (np.abs(denom) > _SINGULARITY_TOL)

    z_ohm = np.full(s11_arr.shape, np.nan + 1j * np.nan, dtype=np.complex128)
    z_ohm[valid] = z0 * (1.0 + s11_arr[valid]) / denom[valid]

    finite_out = np.isfinite(z_ohm)
    z_ohm[~finite_out] = np.nan + 1j * np.nan
    masked_count = int(np.count_nonzero(~finite_out))
    return z_ohm, masked_count


def calculate_admittance(z_ohm: np.ndarray) -> tuple[np.ndarray, int]:
    """Calculate complex admittance Y = 1 / Z in Siemens.

    Points where ``Z`` is zero (short circuit) or non-finite are masked as
    ``NaN + NaN*j``. Returns ``(y_siemens, masked_count)``.
    """
    z_arr = np.asarray(z_ohm, dtype=np.complex128)
    valid = np.isfinite(z_arr) & (np.abs(z_arr) > _SINGULARITY_TOL)

    y_s = np.full(z_arr.shape, np.nan + 1j * np.nan, dtype=np.complex128)
    y_s[valid] = 1.0 / z_arr[valid]

    finite_out = np.isfinite(y_s)
    y_s[~finite_out] = np.nan + 1j * np.nan
    masked_count = int(np.count_nonzero(~finite_out))
    return y_s, masked_count


def s11_to_admittance(
    s11: np.ndarray,
    z0_ohm: float = 50.0,
) -> tuple[np.ndarray, int]:
    """Calculate complex admittance Y = 1 / Z directly from S11 and Z0."""
    z_ohm, _ = calculate_impedance(s11, z0_ohm=z0_ohm)
    return calculate_admittance(z_ohm)


def quantity_view_arrays(values: np.ndarray, view: str) -> dict[str, np.ndarray]:
    """Extract complex quantity components for 're_im', 'mag', 're', or 'im'."""
    return complex_view_arrays(values, view)
