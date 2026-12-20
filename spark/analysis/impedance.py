"""Pure NumPy calculations for impedance Z(f) and admittance Y(f)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from spark.analysis.s11 import complex_view_arrays

_SINGULARITY_TOL = 1e-12


@dataclass(frozen=True, slots=True)
class ComplexPlaneCurve:
    """Finite-masked complex-plane trajectory with min/max frequency endpoints."""

    re: np.ndarray
    im: np.ndarray
    freq_hz: np.ndarray
    start_re: float
    start_im: float
    start_freq_hz: float
    end_re: float
    end_im: float
    end_freq_hz: float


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


def admittance_display_scale(series_list: Sequence[np.ndarray]) -> tuple[float, str]:
    """Return ``(scale_factor, unit_label)`` using mS when peak |Y| < 0.1 S."""
    finite_mags = [
        float(np.nanmax(np.abs(arr)))
        for arr in series_list
        if np.any(np.isfinite(arr))
    ]
    peak_mag = max(finite_mags) if finite_mags else 0.0
    if 0.0 < peak_mag < 0.1:
        return 1e3, "mS"
    return 1.0, "S"


def complex_plane_points(
    values: np.ndarray,
    freq_hz: np.ndarray,
) -> ComplexPlaneCurve | None:
    """Prepare real/imaginary arrays and min/max frequency endpoints for complex-plane plots.

    Non-finite entries remain ``NaN`` so plotted lines break cleanly across masked gaps.
    Returns ``None`` if no finite points exist.
    """
    val_arr = np.asarray(values, dtype=np.complex128)
    freq_arr = np.asarray(freq_hz, dtype=np.float64)
    if val_arr.shape != freq_arr.shape:
        raise ValueError(
            f"values and freq_hz must have the same shape, got {val_arr.shape} and {freq_arr.shape}."
        )

    valid = np.isfinite(val_arr) & np.isfinite(freq_arr)
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        return None

    re = np.where(valid, np.real(val_arr), np.nan)
    im = np.where(valid, np.imag(val_arr), np.nan)

    valid_freqs = freq_arr[valid_indices]
    start_idx = int(valid_indices[int(np.argmin(valid_freqs))])
    end_idx = int(valid_indices[int(np.argmax(valid_freqs))])

    return ComplexPlaneCurve(
        re=re,
        im=im,
        freq_hz=freq_arr,
        start_re=float(re[start_idx]),
        start_im=float(im[start_idx]),
        start_freq_hz=float(freq_arr[start_idx]),
        end_re=float(re[end_idx]),
        end_im=float(im[end_idx]),
        end_freq_hz=float(freq_arr[end_idx]),
    )


def quantity_view_arrays(values: np.ndarray, view: str) -> dict[str, np.ndarray]:
    """Extract complex quantity components for 're_im', 'mag', 're', or 'im'."""
    return complex_view_arrays(values, view)
