"""File-name parsing tests (SPEC.md section 3.2)."""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import pytest

from spark.io.filenames import (
    compute_measurement_label,
    default_group_name,
    format_legend_label,
    parse_filename,
)


def _data_root() -> Path:
    env_dir = os.environ.get("SPARK_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("filename", "prefix", "current", "temp", "suffix"),
    [
        ("5534_0_MB3_A_33_5S_0.7mA_20oC_-15dBm.csv", "5534_0_MB3_A_33_5S", 0.7, 20.0, "-15dBm"),
        ("5534_0_MB3_A_33_5S_2.5mA_20oC_-15dBm_2.csv", "5534_0_MB3_A_33_5S", 2.5, 20.0, "-15dBm_2"),
        ("3592_4_VG2_44_71_0.3mA_20oC.csv", "3592_4_VG2_44_71", 0.3, 20.0, ""),
        ("3592_4_VG2_44_B2_10.0mA_20oC.csv", "3592_4_VG2_44_B2", 10.0, 20.0, ""),
        ("3592_4_VG2_44_G2_17.0mA_20oC.csv", "3592_4_VG2_44_G2", 17.0, 20.0, ""),
    ],
)
def test_spec_example_filenames(
    filename: str,
    prefix: str,
    current: float,
    temp: float,
    suffix: str,
) -> None:
    parsed = parse_filename(filename)
    assert parsed.matched is True
    assert parsed.prefix == prefix
    assert parsed.current_ma == pytest.approx(current)
    assert parsed.temp_c == pytest.approx(temp)
    assert parsed.suffix == suffix
    assert parsed.rebuild() == filename


def test_unmatched_filename_and_label_helpers() -> None:
    parsed = parse_filename("mystery_sweep_run1.csv")
    assert parsed.matched is False
    assert parsed.current_ma is None
    assert parsed.temp_c is None
    assert parsed.prefix == "mystery_sweep_run1"

    assert default_group_name("5534_0_MB3_A_33_5S", "-15dBm", include_suffix=False) == "5534_0_MB3_A_33_5S"
    assert default_group_name("5534_0_MB3_A_33_5S", "-15dBm", include_suffix=True) == "5534_0_MB3_A_33_5S_-15dBm"

    assert compute_measurement_label(0.7, 20.0, "-15dBm", current_raw="0.7", temp_raw="20") == "0.7 mA, 20 °C"
    assert (
        compute_measurement_label(
            1.5,
            20.0,
            "-15dBm_1",
            include_suffix_in_label=True,
            current_raw="1.5",
            temp_raw="20",
        )
        == "1.5 mA, 20 °C [-15dBm_1]"
    )
    assert (
        format_legend_label("0.5 mA, 40 °C", "3592_4_VG2_44_82", multiple_groups=True)
        == "3592_4_VG2_44_82: 0.5 mA, 40 °C"
    )


def test_set1_filenames() -> None:
    set1_dir = _data_root() / "set_1"
    if not set1_dir.is_dir():
        pytest.skip("set_1/ folder not present")

    files = sorted(set1_dir.glob("*.csv"))
    assert len(files) == 55

    parsed_list = [parse_filename(p) for p in files]
    for p, parsed in zip(files, parsed_list):
        assert parsed.matched is True, f"Failed regex: {p.name}"
        assert parsed.rebuild() == p.name

    prefixes = {p.prefix for p in parsed_list}
    temps = {p.temp_c for p in parsed_list}
    currents = {p.current_ma for p in parsed_list}
    suffix_counts = Counter(p.suffix for p in parsed_list)
    keys = [(p.prefix, p.current_ma, p.temp_c, p.suffix) for p in parsed_list]

    assert len(prefixes) == 1
    assert temps == {20.0}
    assert len(currents) == 44
    assert suffix_counts == {"-15dBm": 44, "-15dBm_1": 10, "-15dBm_2": 1}
    assert len(set(keys)) == len(files)


def test_set2_filenames() -> None:
    set2_dir = _data_root() / "set_2"
    if not set2_dir.is_dir():
        pytest.skip("set_2/ folder not present")

    files = sorted(set2_dir.glob("*.csv"))
    assert len(files) == 319

    parsed_list = [parse_filename(p) for p in files]
    for p, parsed in zip(files, parsed_list):
        assert parsed.matched is True, f"Failed regex: {p.name}"
        assert parsed.rebuild() == p.name

    prefixes = {p.prefix for p in parsed_list}
    temps = {p.temp_c for p in parsed_list}
    suffixes = {p.suffix for p in parsed_list}
    combos = {(p.prefix, p.temp_c) for p in parsed_list}
    currents = [p.current_ma for p in parsed_list if p.current_ma is not None]
    keys = [(p.prefix, p.current_ma, p.temp_c, p.suffix) for p in parsed_list]

    assert len(prefixes) == 10
    assert temps == {20.0, 40.0, 60.0, 80.0}
    assert suffixes == {""}
    assert len(combos) == 40
    assert min(currents) == pytest.approx(0.2)
    assert max(currents) == pytest.approx(17.0)
    assert len(set(keys)) == len(files)
