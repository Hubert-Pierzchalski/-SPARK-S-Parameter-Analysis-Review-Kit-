"""Matplotlib plotting helpers styled after the reference PDFs in plots/."""

from __future__ import annotations

from typing import Sequence
import matplotlib
from matplotlib.axes import Axes
from matplotlib.patches import Circle
from matplotlib.ticker import AutoMinorLocator
import numpy as np

from spark.analysis.impedance import (
    calculate_impedance,
    quantity_view_arrays,
    s11_to_admittance,
)
from spark.analysis.s11 import has_non_positive, hz_to_ghz
from spark.analysis.s21 import low_frequency_level_db, s21_db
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
    warnings: list[str] = []

    ordered = _sort_entries_for_plot(entries)
    if not ordered:
        ylabel, _ = _quantity_labels(quantity, view, unit="S", z0_ohm=z0_ohm)
        ax.set_xlabel(r"$f$ [GHz]", fontfamily="serif")
        ax.set_ylabel(ylabel, fontfamily="serif")
        ax.set_title("No measurements selected", fontfamily="serif")
        _apply_reference_axes_style(ax, x_scale="linear", y_scale="linear")
        return warnings

    raw_series: list[np.ndarray] = []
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

    unit = ""
    y_scale_factor = 1.0
    if quantity == "z":
        unit = r"$\Omega$"
    elif quantity == "y":
        finite_mags = [
            float(np.nanmax(np.abs(arr)))
            for arr in raw_series
            if np.any(np.isfinite(arr))
        ]
        peak_mag = max(finite_mags) if finite_mags else 0.0
        if 0.0 < peak_mag < 0.1:
            y_scale_factor = 1e3
            unit = "mS"
        else:
            unit = "S"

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

    actual_x_scale = "linear"
    if x_scale == "log":
        if has_non_positive(combined_x):
            ax.set_xscale("symlog", linthresh=0.1)
            actual_x_scale = "symlog"
            warnings.append(
                "X-axis has values <= 0 GHz; switched X scale from log to symlog."
            )
        else:
            ax.set_xscale("log")
            actual_x_scale = "log"
    else:
        ax.set_xscale("linear")

    linthresh_y = (
        1.0
        if quantity == "z"
        else (0.5 if (quantity == "y" and unit == "mS") else (1e-3 if quantity == "y" else 0.05))
    )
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


def plot_s11(
    ax: Axes,
    entries: Sequence[MeasurementEntry],
    *,
    view: str = "re_im",
    x_scale: str = "linear",
    y_scale: str = "linear",
) -> list[str]:
    """Render S11 traces onto ``ax`` and return any scale/plot warning messages."""
    return plot_frequency_quantity(
        ax,
        entries,
        quantity="s11",
        view=view,
        x_scale=x_scale,
        y_scale=y_scale,
    )


# ---------------------------------------------------------------------------
# Stories 6-8: complex plane, Smith chart and S21 response.
# ---------------------------------------------------------------------------


def _prepare(ax: Axes, entries: Sequence[MeasurementEntry]):
    """Clear ``ax``; return sorted entries, their colours, legend labels and group names."""
    ax.clear()
    ordered = _sort_entries_for_plot(entries)
    colors = assign_magma_colors([e.current_ma for e in ordered])
    groups = {e.group for e in ordered if e.group}
    labels = [
        format_legend_label(e.label, e.group, multiple_groups=len(groups) > 1)
        for e in ordered
    ]
    return ordered, colors, labels, groups


def _set_title(ax: Axes, base_title: str, groups: set[str], has_data: bool) -> None:
    """Title with the group name (or a hint when nothing is selected)."""
    if not has_data:
        title = "No measurements selected"
    elif len(groups) == 1:
        title = f"{base_title} — {next(iter(groups))}"
    elif groups:
        title = f"{base_title} (multiple groups)"
    else:
        title = base_title
    ax.set_title(title, fontfamily="serif")


def plot_complex_plane(
    ax: Axes,
    entries: Sequence[MeasurementEntry],
    *,
    quantity: str = "z",
    z0_ohm: float = 50.0,
) -> list[str]:
    """Story 6: plot Im vs Re of S11, Z or Y, one curve per measurement."""
    if quantity not in _VALID_QUANTITIES:
        raise ValueError(f"Unsupported quantity: {quantity!r}")
    ordered, colors, labels, groups = _prepare(ax, entries)
    warnings: list[str] = []

    series = []
    for entry in ordered:
        if quantity == "s11":
            values, masked = entry.measurement.s11, 0
        elif quantity == "z":
            values, masked = calculate_impedance(entry.measurement.s11, z0_ohm=z0_ohm)
        else:
            values, masked = s11_to_admittance(entry.measurement.s11, z0_ohm=z0_ohm)
        if masked:
            warnings.append(f"{entry.label}: masked {masked} non-finite point(s).")
        series.append(values)

    symbol, unit, scale = {"s11": ("S_{11}", "", 1.0), "z": ("Z", r" [$\Omega$]", 1.0)}.get(
        quantity, ("Y", " [S]", 1.0)
    )
    if quantity == "y" and series and np.nanmax([np.nanmax(np.abs(v)) for v in series]) < 0.1:
        unit, scale = " [mS]", 1e3

    for values, color, label in zip(series, colors, labels):
        values = values * scale
        ax.plot(values.real, values.imag, ".-", color=color, linewidth=0.8,
                markersize=3, label=label, zorder=2)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=1)

    ax.set_xlabel(rf"$\mathrm{{Re}}({symbol})${unit}", fontfamily="serif")
    ax.set_ylabel(rf"$\mathrm{{Im}}({symbol})${unit}", fontfamily="serif")
    _set_title(ax, rf"${symbol}$ in the complex plane", groups, bool(ordered))
    _apply_reference_axes_style(ax, x_scale="linear", y_scale="linear")
    return warnings


_SMITH_VALUES = (0.2, 0.5, 1.0, 2.0, 5.0)
_GRID = {"fill": False, "color": "0.75", "linewidth": 0.6, "zorder": 0}


def draw_smith_grid(ax: Axes) -> None:
    """Draw the unit circle with constant-resistance and constant-reactance circles."""
    edge = Circle((0, 0), 1.0, fill=False, color="black", linewidth=1.0)
    ax.add_patch(edge)
    ax.plot([-1, 1], [0, 0], color="0.75", linewidth=0.6, zorder=0)
    for v in _SMITH_VALUES:
        # Constant resistance r: centre (r/(1+r), 0), radius 1/(1+r).
        ax.add_patch(Circle((v / (1 + v), 0), 1 / (1 + v), **_GRID))
        ax.text((v - 1) / (v + 1), 0.02, f"{v:g}", fontsize=7, color="0.4")
        # Constant reactance +-x: centre (1, +-1/x), radius 1/x, clipped to the chart.
        for x in (v, -v):
            arc = ax.add_patch(Circle((1, 1 / x), 1 / v, **_GRID))
            arc.set_clip_path(edge)
            gamma = (1j * x - 1) / (1j * x + 1)
            ax.text(gamma.real * 1.07, gamma.imag * 1.07, f"{x:+g}j", fontsize=7,
                    color="0.4", ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.axis("off")


def plot_smith_chart(ax: Axes, entries: Sequence[MeasurementEntry]) -> list[str]:
    """Story 7: plot S11 (the reflection coefficient) on a Smith chart."""
    ordered, colors, labels, groups = _prepare(ax, entries)
    draw_smith_grid(ax)
    for entry, color, label in zip(ordered, colors, labels):
        s11 = entry.measurement.s11
        ax.plot(s11.real, s11.imag, color=color, linewidth=1.2, label=label, zorder=2)
    _set_title(ax, r"$S_{11}$ on the Smith chart", groups, bool(ordered))
    return []


def plot_s21(
    ax: Axes,
    entries: Sequence[MeasurementEntry],
    *,
    normalize: bool = False,
    x_scale: str = "linear",
) -> list[str]:
    """Story 8: plot |S21| in dB versus frequency and mark the -3 dB level.

    With ``normalize`` every curve is shifted so its low-frequency level is 0 dB and a
    single dashed line marks -3 dB. Without it, a dotted line in each curve's colour
    marks 3 dB below that curve's own low-frequency level.
    """
    ordered, colors, labels, groups = _prepare(ax, entries)
    for entry, color, label in zip(ordered, colors, labels):
        freq_hz = entry.measurement.freq_hz
        db = s21_db(entry.measurement.s21)
        level = low_frequency_level_db(db, freq_hz)
        if normalize:
            db = db - level
        else:
            ax.axhline(level - 3.0, color=color, linestyle=":", linewidth=1.0, zorder=1)
        ax.plot(hz_to_ghz(freq_hz), db, color=color, linewidth=1.2, label=label, zorder=2)

    if normalize and ordered:
        ax.axhline(-3.0, color="black", linestyle="--", linewidth=1.2, zorder=1)
        ax.annotate("−3 dB", xy=(1.0, -3.0), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=8)

    ax.set_xscale(x_scale)
    ax.set_xlabel(r"$f$ [GHz]", fontfamily="serif")
    ax.set_ylabel(r"$|S_{21}|$ [dB]" + (" (normalised)" if normalize else ""),
                  fontfamily="serif")
    _set_title(ax, r"$|S_{21}|$ modulation response", groups, bool(ordered))
    _apply_reference_axes_style(ax, x_scale=x_scale, y_scale="linear")
    return []
