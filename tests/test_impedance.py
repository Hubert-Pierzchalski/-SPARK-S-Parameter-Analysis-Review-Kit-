"""Unit tests for impedance Z(f) and admittance Y(f) calculations (SPEC.md section 3.1)."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest

from spark.analysis.impedance import (
    calculate_admittance,
    calculate_impedance,
    quantity_view_arrays,
    s11_to_admittance,
)
from spark.io.vna_loader import load_vna_file


def _data_root() -> Path:
    env_dir = os.environ.get("SPARK_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[1]


def test_spec_test_vectors_synthetic_and_sample() -> None:
    s11_20mhz = np.array([0.80813056 - 0.0016774666j])
    z_20mhz, masked_z = calculate_impedance(s11_20mhz, z0_ohm=50.0)
    y_20mhz, masked_y = calculate_admittance(z_20mhz)

    assert masked_z == 0
    assert masked_y == 0
    assert z_20mhz[0].real == pytest.approx(471.148, abs=1e-3)
    assert z_20mhz[0].imag == pytest.approx(-4.556, abs=1e-3)
    assert y_20mhz[0].real == pytest.approx(2.1223e-3, rel=1e-4)
    assert y_20mhz[0].imag == pytest.approx(2.052e-5, rel=1e-3)

    s11_40ghz = np.array([0.049768388 - 0.50972235j])
    z_40ghz, _ = calculate_impedance(s11_40ghz, z0_ohm=50.0)
    assert z_40ghz[0].real == pytest.approx(31.722, abs=1e-3)
    assert z_40ghz[0].imag == pytest.approx(-43.837, abs=1e-3)


def test_sample_file_impedance_and_admittance() -> None:
    sample = _data_root() / "set_1" / "5534_0_MB3_A_33_5S_0.7mA_20oC_-15dBm.csv"
    if not sample.is_file():
        pytest.skip("set_1/ sample file not present")

    meas = load_vna_file(sample)
    z, masked_z = calculate_impedance(meas.s11, z0_ohm=50.0)
    y, masked_y = s11_to_admittance(meas.s11, z0_ohm=50.0)

    assert masked_z == 0
    assert masked_y == 0
    assert z[0].real == pytest.approx(471.148, abs=1e-3)
    assert z[0].imag == pytest.approx(-4.556, abs=1e-3)
    assert y[0].real == pytest.approx(2.1223e-3, rel=1e-4)
    assert y[0].imag == pytest.approx(2.052e-5, rel=1e-3)
    assert z[-1].real == pytest.approx(31.722, abs=1e-3)
    assert z[-1].imag == pytest.approx(-43.837, abs=1e-3)


def test_custom_z0_and_invalid_z0() -> None:
    s11 = np.array([0.0 + 0.0j, 0.5 + 0.0j])
    z75, masked = calculate_impedance(s11, z0_ohm=75.0)
    assert masked == 0
    assert z75 == pytest.approx([75.0 + 0.0j, 225.0 + 0.0j])

    for bad_z0 in (0.0, -50.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Z0"):
            calculate_impedance(s11, z0_ohm=bad_z0)


def test_open_and_short_circuit_masking() -> None:
    # 1 + 0j -> 1 - S11 = 0 (open circuit); -1 + 0j -> Z = 0 (short circuit)
    s11 = np.array([0.0 + 0.0j, 1.0 + 0.0j, -1.0 + 0.0j])
    z, masked_z = calculate_impedance(s11, z0_ohm=50.0)
    assert masked_z == 1
    assert z[0] == pytest.approx(50.0 + 0.0j)
    assert np.isnan(z[1].real) and np.isnan(z[1].imag)
    assert z[2] == pytest.approx(0.0 + 0.0j)

    y, masked_y = s11_to_admittance(s11, z0_ohm=50.0)
    assert masked_y == 2
    assert y[0] == pytest.approx(0.02 + 0.0j)
    assert np.isnan(y[1].real) and np.isnan(y[1].imag)
    assert np.isnan(y[2].real) and np.isnan(y[2].imag)


def test_quantity_view_arrays() -> None:
    vals = np.array([3.0 - 4.0j])
    assert quantity_view_arrays(vals, "mag")["Mag"] == pytest.approx([5.0])
    assert quantity_view_arrays(vals, "re")["Re"] == pytest.approx([3.0])
    assert quantity_view_arrays(vals, "im")["Im"] == pytest.approx([-4.0])
