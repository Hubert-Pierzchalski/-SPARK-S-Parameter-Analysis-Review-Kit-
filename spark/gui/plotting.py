"""Matplotlib plotting helpers styled after the reference PDFs in plots/."""

from __future__ import annotations

from typing import Sequence
import matplotlib
from matplotlib.axes import Axes
from matplotlib.ticker import AutoMinorLocator
import numpy as np

from spark.analysis.impedance import (
    admittance_display_scale,
    calculate_impedance,
    complex_plane_points,
    quantity_view_arrays,
    s11_to_admittance,
)
from spark.analysis.s11 import has_non_positive, hz_to_ghz
from spark.gui.models import MeasurementEntry
from spark.io.filenames import format_legend_label

_FALLBACK_COLOR = (0.45, 0.45, 0.45, 1.0)
_VALID_QUANTITIES = ("s11", "z", "y")
_VALID_VIEWS = ("re_im", "mag", "re", "im")


def assign_magma_colors(
    currents_ma: Sequence[float | None],
) -> list[tuple[float, float, float, float]]:
    """Map currents to matplotlib 'magma' colours (darkest = lowest, lightest = highest)."""
    valid_currents = sorted({c for c in currents_ma if c is not None})
    cmap = matplotlib.colormaps["magma"]

    if not valid_currents:
        return [_FALLBACK_COLOR for _ in currents_ma]

    if len(valid_currents) == 1:
        color_map = {valid_currents[0]: cmap(0.15)}
    else:
        # Stop at 0.85 so the highest-current trace stays clearly visible on white.
        positions = np.linspace(0.0, 0.85, len(valid_currents))
        color_map = {
            curr: cmap(float(pos)) for curr, pos in zip(valid_currents, positions)
        }

    return [
        color_map[curr] if curr is not None else _FALLBACK_COLOR
        for curr in currents_ma
    ]


def _apply_reference_axes_style(ax: Axes, *, x_scale: str, y_scale: str) -> None:
    """Apply serif font and inward ticks on all four sides matching plots/ PDFs."""
    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
    )
    if x_scale == "linear":
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    if y_scale == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily("serif")


def _sort_entries_for_plot(
    entries: Sequence[MeasurementEntry],
) -> list[MeasurementEntry]:
    """Order plotted curves by group then current (lowest first) for clean legends."""
    return sorted(
        entries,
        key=lambda e: (
            e.group,
            e.current_ma is None,
            e.current_ma if e.current_ma is not None else 0.0,
            e.temp_c is None,
            e.temp_c if e.temp_c is not None else 0.0,
            e.measurement.suffix,
        ),
    )


def _compute_quantity_series(
    ordered: Sequence[MeasurementEntry],
    quantity: str,
    z0_ohm: float,
) -> tuple[list[np.ndarray], list[str], float, str]:
    """Compute S11, Z, or Y arrays with singularity warnings and display unit scaling."""
    raw_series: list[np.ndarray] = []
    warnings: list[str] = []

    for entry in ordered:
        if quantity == "s11":
            values = entry.measurement.s11
            masked = 0
        elif quantity == "z":
            values, masked = calculate_impedance(entry.measurement.s11, z0_ohm=z0_ohm)
            if masked > 0:
                warnings.append(
                    f"{entry.label}: masked {masked} open-circuit/non-finite Z point(s)."
                )
        else:
            values, masked = s11_to_admittance(entry.measurement.s11, z0_ohm=z0_ohm)
            if masked > 0:
                warnings.append(
                    f"{entry.label}: masked {masked} short-circuit/non-finite Y point(s)."
                )
        raw_series.append(values)

    if quantity == "z":
        return raw_series, warnings, 1.0, r"$\Omega$"
    if quantity == "y":
        scale_factor, unit = admittance_display_scale(raw_series)
        return raw_series, warnings, scale_factor, unit
    return raw_series, warnings, 1.0, ""


def _linthresh_for_quantity(quantity: str, unit: str) -> float:
    """Choose a sensible symlog linear threshold for the active quantity and unit."""
    if quantity == "z":
        return 1.0
    if quantity == "y":
        return 0.5 if unit == "mS" else 1e-3
    return 0.05


def _apply_axis_scales(
    ax: Axes,
    combined_x: np.ndarray,
    combined_y: np.ndarray,
    *,
    x_scale: str,
    y_scale: str,
    linthresh_x: float,
    linthresh_y: float,
) -> tuple[str, str, list[str]]:
    """Apply linear/log scales, falling back to symlog whenever data includes <= 0."""
    warnings: list[str] = []

    actual_x_scale = "linear"
    if x_scale == "log":
        if has_non_positive(combined_x):
            ax.set_xscale("symlog", linthresh=linthresh_x)
            actual_x_scale = "symlog"
            warnings.append(
                "X-axis data includes values <= 0; switched X scale from log to symlog."
            )
        else:
            ax.set_xscale("log")
            actual_x_scale = "log"
    else:
        ax.set_xscale("linear")

    actual_y_scale = "linear"
    if y_scale == "log":
        if has_non_positive(combined_y):
            ax.set_yscale("symlog", linthresh=linthresh_y)
            actual_y_scale = "symlog"
            warnings.append(
                "Y-axis data includes values <= 0; switched Y scale from log to symlog."
            )
        else:
            ax.set_yscale("log")
            actual_y_scale = "log"
    else:
        ax.set_yscale("linear")

    return actual_x_scale, actual_y_scale, warnings


def _apply_group_title(ax: Axes, base_title: str, groups: set[str]) -> None:
    """Set the plot title according to single-group vs multi-group selection."""
    if len(groups) == 1:
        only_group = next(iter(groups))
        ax.set_title(f"{base_title} — {only_group}", fontfamily="serif")
    elif len(groups) > 1:
        ax.set_title(f"{base_title} (multiple groups)", fontfamily="serif")
    else:
        ax.set_title(base_title, fontfamily="serif")


def _quantity_labels(
    quantity: str,
    view: str,
    *,
    unit: str,
    z0_ohm: float,
) -> tuple[str, str]:
    """Return (y_axis_label, base_plot_title) for a quantity/view pair."""
    if quantity == "s11":
        ylabels = {
            "re_im": r"$S_{11}$",
            "mag": r"$|S_{11}|$",
            "re": r"$\mathrm{Re}(S_{11})$",
            "im": r"$\mathrm{Im}(S_{11})$",
        }
        titles = {
            "re_im": r"$S_{11}$ ($\mathrm{Re}$ & $\mathrm{Im}$)",
            "mag": r"$|S_{11}|$",
            "re": r"$\mathrm{Re}(S_{11})$",
            "im": r"$\mathrm{Im}(S_{11})$",
        }
        return ylabels[view], titles[view]

    if quantity == "z":
        ylabels = {
            "re_im": r"impedance [$\Omega$]",
            "mag": r"$|Z|$ [$\Omega$]",
            "re": r"$\mathrm{Re}(Z)$ [$\Omega$]",
            "im": r"$\mathrm{Im}(Z)$ [$\Omega$]",
        }
        titles = {
            "re_im": rf"$Z$ ($\mathrm{{Re}}$ solid, $\mathrm{{Im}}$ dashed, $Z_0 = {z0_ohm:g}\ \Omega$)",
            "mag": rf"$|Z|$ ($Z_0 = {z0_ohm:g}\ \Omega$)",
            "re": rf"$\mathrm{{Re}}(Z)$ ($Z_0 = {z0_ohm:g}\ \Omega$)",
            "im": rf"$\mathrm{{Im}}(Z)$ ($Z_0 = {z0_ohm:g}\ \Omega$)",
        }
        return ylabels[view], titles[view]

    ylabels = {
        "re_im": rf"admittance [{unit}]",
        "mag": rf"$|Y|$ [{unit}]",
        "re": rf"$\mathrm{{Re}}(Y)$ [{unit}]",
        "im": rf"$\mathrm{{Im}}(Y)$ [{unit}]",
    }
    titles = {
        "re_im": rf"$Y$ ($\mathrm{{Re}}$ solid, $\mathrm{{Im}}$ dashed, $Z_0 = {z0_ohm:g}\ \Omega$)",
        "mag": rf"$|Y|$ ($Z_0 = {z0_ohm:g}\ \Omega$)",
        "re": rf"$\mathrm{{Re}}(Y)$ ($Z_0 = {z0_ohm:g}\ \Omega$)",
        "im": rf"$\mathrm{{Im}}(Y)$ ($Z_0 = {z0_ohm:g}\ \Omega$)",
    }
    return ylabels[view], titles[view]


def plot_frequency_quantity(
    ax: Axes,
    entries: Sequence[MeasurementEntry],
    *,
    quantity: str = "s11",
    view: str = "re_im",
    z0_ohm: float = 50.0,
    x_scale: str = "linear",
    y_scale: str = "linear",
) -> list[str]:
    """Render S11, Z, or Y versus frequency onto ``ax`` and return warnings."""
    if quantity not in _VALID_QUANTITIES:
        raise ValueError(f"Unsupported quantity: {quantity!r}")
    if view not in _VALID_VIEWS:
        raise ValueError(f"Unsupported view: {view!r}")

    ax.clear()
    ordered = _sort_entries_for_plot(entries)
    if not ordered:
        ylabel, _ = _quantity_labels(quantity, view, unit="S", z0_ohm=z0_ohm)
        ax.set_xlabel(r"$f$ [GHz]", fontfamily="serif")
        ax.set_ylabel(ylabel, fontfamily="serif")
        ax.set_title("No measurements selected", fontfamily="serif")
        _apply_reference_axes_style(ax, x_scale="linear", y_scale="linear")
        return []

    raw_series, warnings, y_scale_factor, unit = _compute_quantity_series(
        ordered,
        quantity,
        z0_ohm,
    )
    groups = {e.group for e in ordered if e.group}
    multiple_groups = len(groups) > 1
    colors = assign_magma_colors([e.current_ma for e in ordered])

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    for entry, series, color in zip(ordered, raw_series, colors):
        freq_ghz = hz_to_ghz(entry.measurement.freq_hz)
        components = quantity_view_arrays(series * y_scale_factor, view)
        legend_text = format_legend_label(
            entry.label,
            entry.group,
            multiple_groups=multiple_groups,
        )

        all_x.append(freq_ghz)
        first_component = True
        for comp_name, y_vals in components.items():
            all_y.append(y_vals)
            linestyle = (
                "--"
                if (quantity in ("z", "y") and view == "re_im" and comp_name == "Im")
                else "-"
            )
            ax.plot(
                freq_ghz,
                y_vals,
                color=color,
                linestyle=linestyle,
                linewidth=1.2,
                label=legend_text if first_component else "_nolegend_",
                zorder=2,
            )
            first_component = False

    combined_x = np.concatenate(all_x)
    combined_y = np.concatenate(all_y)

    if view in ("re_im", "re", "im") and (
        quantity != "y" or has_non_positive(combined_y)
    ):
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, zorder=1)

    actual_x_scale, actual_y_scale, scale_warnings = _apply_axis_scales(
        ax,
        combined_x,
        combined_y,
        x_scale=x_scale,
        y_scale=y_scale,
        linthresh_x=0.1,
        linthresh_y=_linthresh_for_quantity(quantity, unit),
    )
    warnings.extend(scale_warnings)

    ylabel, base_title = _quantity_labels(
        quantity,
        view,
        unit=unit,
        z0_ohm=z0_ohm,
    )
    ax.set_xlabel(r"$f$ [GHz]", fontfamily="serif")
    ax.set_ylabel(ylabel, fontfamily="serif")

    if len(groups) == 1:
        only_group = next(iter(groups))
        ax.set_title(f"{base_title} — {only_group}", fontfamily="serif")
    elif multiple_groups:
        ax.set_title(f"{base_title} (multiple groups)", fontfamily="serif")
    else:
        ax.set_title(base_title, fontfamily="serif")

    _apply_reference_axes_style(ax, x_scale=actual_x_scale, y_scale=actual_y_scale)
    return warnings



def plot_complex_plane(
    ax: Axes,
    entries: Sequence[MeasurementEntry],
    *,
    quantity: str = "z",
    z0_ohm: float = 50.0,
) -> list[str]:
    """Plot complex S11, impedance, or admittance in the Re/Im plane.

    For Z and Y, each measurement is converted from its complex S11 data.
    Admittance is automatically shown in mS when that gives more readable
    values. Each measurement is a separate trace with its own legend entry.
    """
    if quantity not in _VALID_QUANTITIES:
        raise ValueError(f"Unsupported quantity: {quantity!r}")

    ax.clear()
    warnings: list[str] = []
    ordered = _sort_entries_for_plot(entries)

    if not ordered:
        ax.set_xlabel("Real")
        ax.set_ylabel("Imaginary")
        ax.set_title("No measurements selected")
        _apply_reference_axes_style(ax, x_scale="linear", y_scale="linear")
        return warnings

    raw_series: list[np.ndarray] = []
    for entry in ordered:
        if quantity == "s11":
            values = np.asarray(entry.measurement.s11, dtype=np.complex128)
        elif quantity == "z":
            values, masked = calculate_impedance(
                entry.measurement.s11, z0_ohm=z0_ohm
            )
            if masked:
                warnings.append(
                    f"{entry.label}: masked {masked} open-circuit/non-finite Z point(s)."
                )
        else:
            values, masked = s11_to_admittance(
                entry.measurement.s11, z0_ohm=z0_ohm
            )
            if masked:
                warnings.append(
                    f"{entry.label}: masked {masked} short-circuit/non-finite Y point(s)."
                )
        raw_series.append(values)

    scale_factor = 1.0
    if quantity == "z":
        unit = r"$\Omega$"
        title = rf"Complex impedance ($Z_0 = {z0_ohm:g}\ \Omega$)"
        x_label = r"$\mathrm{Re}(Z)$ [$\Omega$]"
        y_label = r"$\mathrm{Im}(Z)$ [$\Omega$]"
    elif quantity == "y":
        finite_mags = [
            float(np.nanmax(np.abs(values)))
            for values in raw_series
            if np.any(np.isfinite(values))
        ]
        peak_mag = max(finite_mags) if finite_mags else 0.0
        if 0.0 < peak_mag < 0.1:
            scale_factor = 1e3
            unit = "mS"
        else:
            unit = "S"
        title = rf"Complex admittance ($Z_0 = {z0_ohm:g}\ \Omega$)"
        x_label = rf"$\mathrm{{Re}}(Y)$ [{unit}]"
        y_label = rf"$\mathrm{{Im}}(Y)$ [{unit}]"
    else:
        unit = ""
        title = r"Complex reflection coefficient $S_{11}$"
        x_label = r"$\mathrm{Re}(S_{11})$"
        y_label = r"$\mathrm{Im}(S_{11})$"

    groups = {entry.group for entry in ordered if entry.group}
    multiple_groups = len(groups) > 1
    colors = assign_magma_colors([entry.current_ma for entry in ordered])

    for entry, values, color in zip(ordered, raw_series, colors):
        values = values * scale_factor
        finite = np.isfinite(values.real) & np.isfinite(values.imag)
        if not np.any(finite):
            warnings.append(f"{entry.label}: no finite points available for complex-plane plot.")
            continue

        legend_text = format_legend_label(
            entry.label,
            entry.group,
            multiple_groups=multiple_groups,
        )
        ax.plot(
            values.real[finite],
            values.imag[finite],
            color=color,
            linewidth=1.2,
            label=legend_text,
            zorder=2,
        )

    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.65, zorder=1)
    ax.axvline(0.0, color="black", linewidth=0.8, alpha=0.65, zorder=1)
    ax.set_xlabel(x_label, fontfamily="serif")
    ax.set_ylabel(y_label, fontfamily="serif")
    ax.set_title(title, fontfamily="serif")
    ax.grid(True, which="major", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.set_aspect("equal", adjustable="datalim")
    _apply_reference_axes_style(ax, x_scale="linear", y_scale="linear")
    return warnings


def plot_s11(
    ax: Axes,
    entries: Sequence[MeasurementEntry],
    *,
    quantity: str = "z",
    z0_ohm: float = 50.0,
    x_scale: str = "linear",
    y_scale: str = "linear",
) -> list[str]:
    """Render Z(f) or Y(f) in the complex plane (Im vs Re) with start/end markers."""
    if quantity not in ("z", "y"):
        raise ValueError(f"Complex-plane plot supports 'z' or 'y', got {quantity!r}")

    ax.clear()
    ordered = _sort_entries_for_plot(entries)
    symbol = "Z" if quantity == "z" else "Y"
    default_unit = r"$\Omega$" if quantity == "z" else "S"

    if not ordered:
        ax.set_xlabel(rf"$\mathrm{{Re}}({symbol})$ [{default_unit}]", fontfamily="serif")
        ax.set_ylabel(rf"$\mathrm{{Im}}({symbol})$ [{default_unit}]", fontfamily="serif")
        ax.set_title("No measurements selected", fontfamily="serif")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6, zorder=0)
        _apply_reference_axes_style(ax, x_scale="linear", y_scale="linear")
        return []

    raw_series, warnings, scale_factor, unit = _compute_quantity_series(
        ordered,
        quantity,
        z0_ohm,
    )
    groups = {e.group for e in ordered if e.group}
    multiple_groups = len(groups) > 1
    colors = assign_magma_colors([e.current_ma for e in ordered])

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    freq_ranges_ghz: list[tuple[float, float]] = []

    for entry, series, color in zip(ordered, raw_series, colors):
        curve = complex_plane_points(series * scale_factor, entry.measurement.freq_hz)
        if curve is None:
            warnings.append(
                f"{entry.label}: no finite {symbol} points available for complex-plane plot."
            )
            continue

        legend_text = format_legend_label(
            entry.label,
            entry.group,
            multiple_groups=multiple_groups,
        )
        all_x.append(curve.re)
        all_y.append(curve.im)
        freq_ranges_ghz.append(
            (curve.start_freq_hz * 1e-9, curve.end_freq_hz * 1e-9)
        )

        # Thin line with dots; legend uses only this Line2D handle for external legend sync.
        ax.plot(
            curve.re,
            curve.im,
            color=color,
            linestyle="-",
            linewidth=0.9,
            marker=".",
            markersize=3.0,
            label=legend_text,
            zorder=2,
        )
        # Start frequency marker (filled circle with dark edge).
        ax.plot(
            [curve.start_re],
            [curve.start_im],
            color=color,
            linestyle="none",
            marker="o",
            markersize=6.0,
            markerfacecolor=color,
            markeredgecolor="black",
            markeredgewidth=0.7,
            label="_nolegend_",
            zorder=4,
        )
        # End frequency marker (open square outlined in curve colour).
        ax.plot(
            [curve.end_re],
            [curve.end_im],
            color=color,
            linestyle="none",
            marker="s",
            markersize=6.0,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.4,
            label="_nolegend_",
            zorder=4,
        )

    ax.set_xlabel(rf"$\mathrm{{Re}}({symbol})$ [{unit}]", fontfamily="serif")
    ax.set_ylabel(rf"$\mathrm{{Im}}({symbol})$ [{unit}]", fontfamily="serif")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6, zorder=0)

    if not all_x:
        ax.set_title(f"{symbol} complex plane (no finite points)", fontfamily="serif")
        _apply_reference_axes_style(ax, x_scale="linear", y_scale="linear")
        return warnings

    combined_x = np.concatenate(all_x)
    combined_y = np.concatenate(all_y)
    finite_x = combined_x[np.isfinite(combined_x)]
    finite_y = combined_y[np.isfinite(combined_y)]

    # Draw zero reference axes when zero falls inside the data range.
    if finite_y.size > 0 and float(finite_y.min()) <= 0.0 <= float(finite_y.max()):
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5, zorder=1)
    if finite_x.size > 0 and float(finite_x.min()) <= 0.0 <= float(finite_x.max()):
        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5, zorder=1)

    linthresh = _linthresh_for_quantity(quantity, unit)
    actual_x_scale, actual_y_scale, scale_warnings = _apply_axis_scales(
        ax,
        combined_x,
        combined_y,
        x_scale=x_scale,
        y_scale=y_scale,
        linthresh_x=linthresh,
        linthresh_y=linthresh,
    )
    warnings.extend(scale_warnings)

    first_start, first_end = freq_ranges_ghz[0]
    same_range = all(
        np.isclose(s, first_start, atol=1e-6) and np.isclose(e, first_end, atol=1e-6)
        for s, e in freq_ranges_ghz[1:]
    )
    if same_range:
        marker_key = rf"● {first_start:g} GHz, □ {first_end:g} GHz"
    else:
        marker_key = r"● $f_{\min}$, □ $f_{\max}$"

    base_title = rf"${symbol}$ complex plane ({marker_key}, $Z_0 = {z0_ohm:g}\ \Omega$)"
    _apply_group_title(ax, base_title, groups)
    _apply_reference_axes_style(ax, x_scale=actual_x_scale, y_scale=actual_y_scale)
    return warnings
