"""Parse VNA measurement file names and format group/measurement labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

# Regex from SPEC.md section 2.2 (case-insensitive).
FILENAME_PATTERN = (
    r"^(?P<prefix>.+?)_(?P<current>\d+(?:\.\d+)?)mA_"
    r"(?P<temp>-?\d+(?:\.\d+)?)oC(?:_(?P<suffix>.*?))?\.(?P<ext>csv|txt)$"
)
FILENAME_REGEX: re.Pattern[str] = re.compile(FILENAME_PATTERN, re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ParsedFilename:
    """Structured result of parsing a measurement filename."""

    original_name: str
    matched: bool
    prefix: str
    current_raw: str
    temp_raw: str
    suffix: str
    ext: str
    current_ma: float | None
    temp_c: float | None

    def rebuild(self) -> str:
        """Rebuild the filename from captured parts when matched."""
        if not self.matched:
            return self.original_name
        suffix_part = f"_{self.suffix}" if self.suffix else ""
        return (
            f"{self.prefix}_{self.current_raw}mA_{self.temp_raw}oC"
            f"{suffix_part}.{self.ext}"
        )


def parse_filename(path_or_name: str | Path) -> ParsedFilename:
    """Parse `<prefix>_<current>mA_<temp>oC[_<suffix>].<ext>` into plain fields."""
    name = Path(path_or_name).name
    match = FILENAME_REGEX.match(name)
    if match is None:
        stem = Path(name).stem
        ext = Path(name).suffix.lstrip(".")
        return ParsedFilename(
            original_name=name,
            matched=False,
            prefix=stem,
            current_raw="",
            temp_raw="",
            suffix="",
            ext=ext,
            current_ma=None,
            temp_c=None,
        )

    current_raw = match.group("current")
    temp_raw = match.group("temp")
    suffix = match.group("suffix") or ""
    return ParsedFilename(
        original_name=name,
        matched=True,
        prefix=match.group("prefix"),
        current_raw=current_raw,
        temp_raw=temp_raw,
        suffix=suffix,
        ext=match.group("ext"),
        current_ma=float(current_raw),
        temp_c=float(temp_raw),
    )


def default_group_name(
    prefix: str,
    suffix: str = "",
    *,
    include_suffix: bool = False,
) -> str:
    """Build the default group name from opaque prefix (and optionally suffix)."""
    if include_suffix and suffix:
        return f"{prefix}_{suffix}" if prefix else suffix
    return prefix


def format_numeric_value(value: float, raw_text: str = "") -> str:
    """Format current/temperature preserving raw text when value matches."""
    if raw_text:
        try:
            if float(raw_text) == value:
                return raw_text
        except ValueError:
            pass
    return f"{value:g}"


def compute_measurement_label(
    current_ma: float | None,
    temp_c: float | None,
    suffix: str = "",
    *,
    include_suffix_in_label: bool = False,
    current_raw: str = "",
    temp_raw: str = "",
    fallback_label: str = "",
) -> str:
    """Build the measurement label per Story 3 rules."""
    if current_ma is None or temp_c is None:
        return fallback_label

    curr_str = format_numeric_value(current_ma, current_raw)
    temp_str = format_numeric_value(temp_c, temp_raw)
    label = f"{curr_str} mA, {temp_str} °C"
    if include_suffix_in_label and suffix:
        label = f"{label} [{suffix}]"
    return label


def format_legend_label(
    label: str,
    group: str,
    *,
    multiple_groups: bool,
) -> str:
    """Format legend label for single-group vs multi-group plots."""
    if multiple_groups and group:
        prefix = f"{group}: "
        if not label.startswith(prefix):
            return f"{prefix}{label}"
    return label
