"""Format-agnostic VNA measurement file loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np

from spark.io.filenames import ParsedFilename, parse_filename


class VnaLoadError(Exception):
    """Raised when a VNA measurement file is invalid, incomplete, or unreadable."""


@dataclass(frozen=True, slots=True)
class Measurement:
    """Loaded two-port VNA frequency sweep with parsed filename metadata."""

    source_path: Path
    freq_hz: np.ndarray
    s11: np.ndarray
    s21: np.ndarray
    prefix: str
    current_ma: float | None
    temp_c: float | None
    suffix: str
    filename_matched: bool
    current_raw: str = ""
    temp_raw: str = ""
    ext: str = ""

    @classmethod
    def from_parsed(
        cls,
        *,
        source_path: Path,
        freq_hz: np.ndarray,
        s11: np.ndarray,
        s21: np.ndarray,
        parsed: ParsedFilename,
    ) -> "Measurement":
        """Construct a Measurement combining numeric arrays and parsed filename parts."""
        return cls(
            source_path=source_path,
            freq_hz=freq_hz,
            s11=s11,
            s21=s21,
            prefix=parsed.prefix,
            current_ma=parsed.current_ma,
            temp_c=parsed.temp_c,
            suffix=parsed.suffix,
            filename_matched=parsed.matched,
            current_raw=parsed.current_raw,
            temp_raw=parsed.temp_raw,
            ext=parsed.ext,
        )


_FREQ_SCALE: dict[str, float] = {
    "HZ": 1.0,
    "KHZ": 1e3,
    "MHZ": 1e6,
    "GHZ": 1e9,
}

_FREQ_HEADER_RE = re.compile(
    r"^(?:FREQ(?:UENCY)?|F)(?:\s*[\(\[\_]?\s*(HZ|KHZ|MHZ|GHZ)\s*[\)\]]?)?$",
    re.IGNORECASE,
)

# Matches e.g. S11(REAL), S11_RE, S21(DB), S11(PHASE), S11(DEG), S21_RAD
_SPARAM_PAREN_RE = re.compile(
    r"^(S[12][12])\s*[\(\[\_]?\s*(REAL|RE|R|IMAG|IM|I|MAG|PHASE|PH|ANG|DEG|RAD|DB)\s*[\)\]]?$",
    re.IGNORECASE,
)

# Matches Re(S11), Im(S11), Mag(S11), Phase(S11), dB(S11)
_FUNC_SPARAM_RE = re.compile(
    r"^(REAL|RE|IMAG|IM|MAG|PHASE|PH|ANG|DB)\s*[\(\[]\s*(S[12][12])\s*[\)\]]$",
    re.IGNORECASE,
)

# Matches |S11| or |S21|
_ABS_SPARAM_RE = re.compile(r"^\|\s*(S[12][12])\s*\|$", re.IGNORECASE)

_COMMENT_PREFIXES = ("!", "#", "//")


def _detect_delimiter(header_line: str) -> str | None:
    """Detect column delimiter among comma, semicolon, tab, or whitespace."""
    for delim in (",", ";", "\t"):
        if delim in header_line:
            return delim
    return None


def _split_row(line: str, delim: str | None) -> list[str]:
    """Split a row using the detected delimiter (or arbitrary whitespace)."""
    if delim is None:
        return line.strip().split()
    return [part.strip() for part in line.split(delim)]


def _classify_header(headers: list[str]) -> tuple[
    tuple[int, float] | None,
    dict[str, dict[str, tuple[int, bool]]],
]:
    """Map header column names to frequency index/scale and S-parameter component indices.

    Returns ``(freq_info, sparam_cols)`` where ``freq_info`` is ``(index, scale_to_hz)``
    and ``sparam_cols[param][kind] = (index, is_radians)``.
    """
    freq_info: tuple[int, float] | None = None
    sparam_cols: dict[str, dict[str, tuple[int, bool]]] = {"S11": {}, "S21": {}}

    for idx, raw_col in enumerate(headers):
        col = raw_col.strip()
        if not col:
            continue

        freq_match = _FREQ_HEADER_RE.match(col)
        if freq_match and freq_info is None:
            unit = (freq_match.group(1) or "HZ").upper()
            freq_info = (idx, _FREQ_SCALE[unit])
            continue

        param: str | None = None
        kind_raw: str | None = None

        m1 = _SPARAM_PAREN_RE.match(col)
        if m1:
            param = m1.group(1).upper()
            kind_raw = m1.group(2).upper()
        else:
            m2 = _FUNC_SPARAM_RE.match(col)
            if m2:
                kind_raw = m2.group(1).upper()
                param = m2.group(2).upper()
            else:
                m3 = _ABS_SPARAM_RE.match(col)
                if m3:
                    param = m3.group(1).upper()
                    kind_raw = "MAG"

        if param not in sparam_cols or kind_raw is None:
            continue

        is_rad = kind_raw == "RAD"
        if kind_raw in ("REAL", "RE", "R"):
            kind = "REAL"
        elif kind_raw in ("IMAG", "IM", "I"):
            kind = "IMAG"
        elif kind_raw == "MAG":
            kind = "MAG"
        elif kind_raw == "DB":
            kind = "DB"
        elif kind_raw in ("PHASE", "PH", "ANG", "DEG", "RAD"):
            kind = "PHASE"
        else:
            continue

        sparam_cols[param].setdefault(kind, (idx, is_rad))

    return freq_info, sparam_cols


def _extract_complex(
    data: np.ndarray,
    cols: dict[str, tuple[int, bool]],
    param: str,
    file_name: str,
) -> np.ndarray:
    """Convert matched S-parameter columns into a 1D complex128 array."""
    if "REAL" in cols and "IMAG" in cols:
        re_idx, _ = cols["REAL"]
        im_idx, _ = cols["IMAG"]
        return data[:, re_idx] + 1j * data[:, im_idx]

    if "MAG" in cols and "PHASE" in cols:
        mag_idx, _ = cols["MAG"]
        ph_idx, is_rad = cols["PHASE"]
        phase = data[:, ph_idx] if is_rad else np.deg2rad(data[:, ph_idx])
        return data[:, mag_idx] * np.exp(1j * phase)

    if "DB" in cols and "PHASE" in cols:
        db_idx, _ = cols["DB"]
        ph_idx, is_rad = cols["PHASE"]
        mag = 10.0 ** (data[:, db_idx] / 20.0)
        phase = data[:, ph_idx] if is_rad else np.deg2rad(data[:, ph_idx])
        return mag * np.exp(1j * phase)

    raise VnaLoadError(
        f"{file_name}: missing a valid column pair for {param} "
        f"(expected REAL/IMAG, MAG/PHASE, or DB/PHASE)."
    )


def _read_text(path: Path) -> str:
    """Read a text file with UTF-8 (handling BOM) or Latin-1 fallback."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")
    except OSError as exc:
        raise VnaLoadError(f"{path.name}: cannot read file ({exc}).") from exc


def _extract_block_lines(lines: list[str], file_name: str) -> list[str]:
    """Extract the CH1/data block between BEGIN and END if present, else all lines."""
    begin_idx: int | None = None
    end_idx: int | None = None

    for i, raw in enumerate(lines):
        stripped = raw.strip()
        upper = stripped.upper()
        if begin_idx is None and upper.startswith("BEGIN"):
            begin_idx = i
        elif begin_idx is not None and upper == "END":
            end_idx = i
            break

    if begin_idx is not None:
        if end_idx is None:
            raise VnaLoadError(
                f"{file_name}: incomplete file (found BEGIN marker without END)."
            )
        return lines[begin_idx + 1 : end_idx]

    return lines


def load_vna_file(path: str | Path, *, min_points: int = 2) -> Measurement:
    """Load a VNA S-parameter file into a ``Measurement`` object.

    Supports Keysight P5008B CSV exports (``BEGIN``/``END``) as well as plain
    CSV/TXT files with comma, semicolon, tab, or whitespace delimiters.
    Columns are located by header name (never by fixed position).
    """
    file_path = Path(path)
    file_name = file_path.name
    content = _read_text(file_path)
    if not content.strip():
        raise VnaLoadError(f"{file_name}: file is empty.")

    block_lines = _extract_block_lines(content.splitlines(), file_name)
    relevant = [
        line.strip()
        for line in block_lines
        if line.strip() and not line.strip().startswith(_COMMENT_PREFIXES)
    ]
    if not relevant:
        raise VnaLoadError(f"{file_name}: no header or data rows found.")

    header_idx: int | None = None
    delim: str | None = None
    freq_info: tuple[int, float] | None = None
    sparam_cols: dict[str, dict[str, tuple[int, bool]]] = {}
    headers: list[str] = []

    for i, line in enumerate(relevant):
        cand_delim = _detect_delimiter(line)
        cand_headers = _split_row(line, cand_delim)
        if len(cand_headers) < 3:
            continue
        cand_freq, cand_sp = _classify_header(cand_headers)
        if cand_freq is not None and (cand_sp["S11"] or cand_sp["S21"]):
            header_idx = i
            delim = cand_delim
            headers = cand_headers
            freq_info = cand_freq
            sparam_cols = cand_sp
            break

    if header_idx is None or freq_info is None:
        raise VnaLoadError(
            f"{file_name}: could not find a header row with frequency and S-parameter columns."
        )

    data_lines = relevant[header_idx + 1 :]
    if not data_lines:
        raise VnaLoadError(f"{file_name}: file contains a header but no data rows.")

    expected_cols = len(headers)
    rows: list[list[float]] = []
    for row_offset, line in enumerate(data_lines, start=1):
        parts = _split_row(line, delim)
        if len(parts) != expected_cols:
            raise VnaLoadError(
                f"{file_name}: expected {expected_cols} columns on data row {row_offset}, "
                f"found {len(parts)}."
            )
        try:
            rows.append([float(val) for val in parts])
        except ValueError as exc:
            raise VnaLoadError(
                f"{file_name}: non-numeric data on data row {row_offset}."
            ) from exc

    if len(rows) < min_points:
        raise VnaLoadError(
            f"{file_name}: too few data points ({len(rows)}); at least {min_points} required."
        )

    data = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise VnaLoadError(f"{file_name}: file contains non-finite (NaN or Inf) values.")

    freq_idx, freq_scale = freq_info
    freq_hz = data[:, freq_idx] * freq_scale
    if np.any(freq_hz < 0):
        raise VnaLoadError(f"{file_name}: file contains negative frequency values.")

    s11 = _extract_complex(data, sparam_cols["S11"], "S11", file_name)
    s21 = _extract_complex(data, sparam_cols["S21"], "S21", file_name)

    parsed = parse_filename(file_path)
    return Measurement.from_parsed(
        source_path=file_path,
        freq_hz=freq_hz,
        s11=s11,
        s21=s21,
        parsed=parsed,
    )
