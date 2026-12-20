"""Pure NumPy analysis functions (no Qt dependencies)."""

from spark.analysis.impedance import (
    ComplexPlaneCurve,
    admittance_display_scale,
    calculate_admittance,
    calculate_impedance,
    complex_plane_points,
    quantity_view_arrays,
    s11_to_admittance,
    validate_z0,
)
from spark.analysis.s11 import (
    complex_view_arrays,
    has_non_positive,
    hz_to_ghz,
    normalized_impedance_to_gamma,
    s11_view_arrays,
    smith_reactance_circle,
    smith_resistance_circle,
)
from spark.analysis.s21 import (
    BANDWIDTH_DROP_DB,
    DEFAULT_REFERENCE_POINTS,
    low_frequency_reference_db,
    minus_3db_level_db,
    normalize_s21_db,
    s21_magnitude_db,
    validate_reference_points,
)

__all__ = [
    "BANDWIDTH_DROP_DB",
    "ComplexPlaneCurve",
    "DEFAULT_REFERENCE_POINTS",
    "admittance_display_scale",
    "calculate_admittance",
    "calculate_impedance",
    "complex_plane_points",
    "complex_view_arrays",
    "has_non_positive",
    "hz_to_ghz",
    "low_frequency_reference_db",
    "minus_3db_level_db",
    "normalize_s21_db",
    "normalized_impedance_to_gamma",
    "quantity_view_arrays",
    "s11_to_admittance",
    "s11_view_arrays",
    "s21_magnitude_db",
    "smith_reactance_circle",
    "smith_resistance_circle",
    "validate_reference_points",
    "validate_z0",
]
