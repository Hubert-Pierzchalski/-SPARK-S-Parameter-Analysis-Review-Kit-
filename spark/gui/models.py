"""GUI state models for loaded measurements, editable metadata, and grouping."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from spark.io.filenames import compute_measurement_label, default_group_name
from spark.io.vna_loader import Measurement


@dataclass(slots=True)
class MeasurementEntry:
    """Mutable GUI row wrapping an immutable loaded Measurement."""

    measurement: Measurement
    visible: bool = True
    group: str = ""
    label: str = ""
    current_ma: float | None = None
    temp_c: float | None = None
    custom_label: bool = False
    custom_group: bool = False

    @classmethod
    def from_measurement(
        cls,
        measurement: Measurement,
        *,
        include_suffix_in_group: bool = False,
    ) -> "MeasurementEntry":
        """Create a table entry initialized from parsed filename metadata."""
        group = default_group_name(
            measurement.prefix,
            measurement.suffix,
            include_suffix=include_suffix_in_group,
        )
        entry = cls(
            measurement=measurement,
            visible=True,
            group=group,
            label="",
            current_ma=measurement.current_ma,
            temp_c=measurement.temp_c,
        )
        entry.label = compute_measurement_label(
            entry.current_ma,
            entry.temp_c,
            measurement.suffix,
            include_suffix_in_label=False,
            current_raw=measurement.current_raw,
            temp_raw=measurement.temp_raw,
            fallback_label=measurement.source_path.stem,
        )
        return entry


def refresh_entries_metadata(
    entries: list[MeasurementEntry],
    *,
    include_suffix_in_group: bool,
) -> int:
    """Recompute non-custom groups and duplicate-aware labels across all entries.

    Returns the number of entries that share ``(group, current_ma, temp_c)`` with
    at least one other entry.
    """
    for entry in entries:
        if not entry.custom_group:
            entry.group = default_group_name(
                entry.measurement.prefix,
                entry.measurement.suffix,
                include_suffix=include_suffix_in_group,
            )

    key_counts: Counter[tuple[str, float, float]] = Counter()
    for entry in entries:
        if entry.current_ma is not None and entry.temp_c is not None:
            key_counts[(entry.group, entry.current_ma, entry.temp_c)] += 1

    duplicate_entry_count = 0
    for entry in entries:
        is_duplicate = False
        if entry.current_ma is not None and entry.temp_c is not None:
            is_duplicate = (
                key_counts[(entry.group, entry.current_ma, entry.temp_c)] > 1
            )
        if is_duplicate:
            duplicate_entry_count += 1
        if not entry.custom_label:
            entry.label = compute_measurement_label(
                entry.current_ma,
                entry.temp_c,
                entry.measurement.suffix,
                include_suffix_in_label=is_duplicate,
                current_raw=entry.measurement.current_raw,
                temp_raw=entry.measurement.temp_raw,
                fallback_label=entry.measurement.source_path.stem,
            )

    return duplicate_entry_count
