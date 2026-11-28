"""VNA file loader tests (SPEC.md section 3.1 + format/error variants)."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest

from spark.io.vna_loader import VnaLoadError, load_vna_file


def _data_root() -> Path:
    env_dir = os.environ.get("SPARK_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[1]


def test_sample_file_test_vectors() -> None:
    sample = _data_root() / "set_1" / "5534_0_MB3_A_33_5S_0.7mA_20oC_-15dBm.csv"
    if not sample.is_file():
        pytest.skip("set_1/ sample file not present")

    meas = load_vna_file(sample)
    assert len(meas.freq_hz) == 1601
    assert meas.freq_hz[0] == pytest.approx(20_000_000.0)
    assert meas.freq_hz[-1] == pytest.approx(40_000_000_000.0)

    assert meas.s11[0] == pytest.approx(0.80813056 - 0.0016774666j)
    assert meas.s11[-1] == pytest.approx(0.049768388 - 0.50972235j)

    s11_mag = np.abs(meas.s11)
    assert s11_mag.min() == pytest.approx(0.477, abs=2e-3)
    assert s11_mag.max() == pytest.approx(0.80813, abs=1e-3)

    s21_mag = np.abs(meas.s21)
    assert s21_mag.max() == pytest.approx(0.0088, abs=1e-4)
    assert s21_mag.max() < 0.009

    assert meas.prefix == "5534_0_MB3_A_33_5S"
    assert meas.current_ma == pytest.approx(0.7)
    assert meas.temp_c == pytest.approx(20.0)
    assert meas.suffix == "-15dBm"


def test_load_mag_phase_ghz_semicolon_and_reordered_columns(tmp_path: Path) -> None:
    file_path = tmp_path / "device 1_2.5mA_25oC_zażółć.txt"
    content = (
        "# comment line\n"
        "S21(MAG);S21(PHASE);Freq(GHz);S11(PHASE);S11(MAG)\n"
        "0.5;90.0;1.0;-180.0;0.8\n"
        "0.25;0.0;2.0;0.0;0.4\n"
    )
    file_path.write_text(content, encoding="utf-8")

    meas = load_vna_file(file_path)
    assert meas.freq_hz == pytest.approx([1e9, 2e9])
    assert meas.s11[0] == pytest.approx(-0.8 + 0.0j, abs=1e-12)
    assert meas.s11[1] == pytest.approx(0.4 + 0.0j, abs=1e-12)
    assert meas.s21[0] == pytest.approx(0.0 + 0.5j, abs=1e-12)
    assert meas.s21[1] == pytest.approx(0.25 + 0.0j, abs=1e-12)
    assert meas.suffix == "zażółć"


def test_load_db_rad_mhz_tab_and_unmatched_filename(tmp_path: Path) -> None:
    file_path = tmp_path / "custom_measurement.csv"
    content = (
        "Freq(MHz)\tS11(DB)\tS11(RAD)\tS21(DB)\tS21(RAD)\n"
        "100\t0.0\t0.0\t-20.0\t0.0\n"
        "200\t-6.020599913279624\t1.5707963267948966\t0.0\t3.141592653589793\n"
    )
    file_path.write_text(content, encoding="utf-8")

    meas = load_vna_file(file_path)
    assert meas.filename_matched is False
    assert meas.current_ma is None
    assert meas.temp_c is None
    assert meas.freq_hz == pytest.approx([1e8, 2e8])
    assert meas.s11[0] == pytest.approx(1.0 + 0.0j, abs=1e-12)
    assert meas.s11[1] == pytest.approx(0.0 + 0.5j, abs=1e-6)
    assert meas.s21[0] == pytest.approx(0.1 + 0.0j, abs=1e-12)
    assert meas.s21[1] == pytest.approx(-1.0 + 0.0j, abs=1e-12)


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("empty.csv", ""),
        ("missing_end.csv", "BEGIN CH1_DATA\nFreq(Hz),S11(REAL),S11(IMAG),S21(REAL),S21(IMAG)\n1,0,0,0,0\n"),
        ("wrong_cols.csv", "Freq(Hz),S11(REAL),S11(IMAG)\n1,0,0\n2,0,0\n"),
        ("non_numeric.csv", "Freq(Hz),S11(REAL),S11(IMAG),S21(REAL),S21(IMAG)\n1,0,0,0,0\n2,bad,0,0,0\n"),
        ("too_few.csv", "Freq(Hz),S11(REAL),S11(IMAG),S21(REAL),S21(IMAG)\n1,0,0,0,0\n"),
        ("nan_value.csv", "Freq(Hz),S11(REAL),S11(IMAG),S21(REAL),S21(IMAG)\n1,0,0,0,0\n2,nan,0,0,0\n"),
    ],
)
def test_invalid_files_raise_clear_error(tmp_path: Path, name: str, body: str) -> None:
    bad_file = tmp_path / name
    bad_file.write_text(body, encoding="utf-8")
    with pytest.raises(VnaLoadError) as exc_info:
        load_vna_file(bad_file)
    assert name in str(exc_info.value)
