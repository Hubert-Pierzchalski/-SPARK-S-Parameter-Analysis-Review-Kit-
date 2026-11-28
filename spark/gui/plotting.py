"""Matplotlib plotting helpers styled after the reference PDFs in plots/."""

from __future__ import annotations

from typing import Sequence
import matplotlib
from matplotlib.axes import Axes
from matplotlib.ticker import AutoMinorLocator
import numpy as np

from spark.analysis.s11 import has_non_positive, hz_to_ghz, s11_view_arrays
from spark.gui.models import MeasurementEntry
from spark.io.filenames import format_legend_label

_S11_VIEW_YLABELS: dict[str, str] = {
    "re_im": r"$S_{11}$",
    "mag": r"$|S_{11}|$",
    "re": r"$\mathrm{Re}(S_{11})$",
    "im": r"$\mathrm{Im}(S_{11})$",
}

_S11_VIEW_TITLES: dict[str, str] = {
    "re_im": r"$S_{11}$ ($\mathrm{Re}$ & $\mathrm{Im}$)",
    "mag": r"$|S_{11}|$",
    "re": r"$\mathrm{Re}(S_{11})$",
    "im": r"$\mathrm{Im}(S_{11})$",
}

_FALLBACK_COLOR = (0.45, 0.45, 0.45, 1.0)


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


def plot_s11(
    ax: Axes,
    entries: Sequence[MeasurementEntry],
    *,
    view: str = "re_im",
    x_scale: str = "linear",
    y_scale: str = "linear",
) -> list[str]:
    """Render S11 traces onto ``ax`` and return any scale/plot warning messages."""
    ax.clear()
    warnings: list[str] = []

    if view not in _S11_VIEW_YLABELS:
        raise ValueError(f"Unsupported S11 view: {view!r}")

    ordered = _sort_entries_for_plot(entries)
    if not ordered:
        ax.set_xlabel(r"$f$ [GHz]", fontfamily="serif")
        ax.set_ylabel(_S11_VIEW_YLABELS[view], fontfamily="serif")
        ax.set_title("No measurements selected", fontfamily="serif")
        _apply_reference_axes_style(ax, x_scale="linear", y_scale="linear")
        return warnings

    groups = {e.group for e in ordered if e.group}
    multiple_groups = len(groups) > 1
    colors = assign_magma_colors([e.current_ma for e in ordered])

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    if view in ("re_im", "re", "im"):
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, zorder=1)

    for entry, color in zip(ordered, colors):
        freq_ghz = hz_to_ghz(entry.measurement.freq_hz)
        components = s11_view_arrays(entry.measurement.s11, view)
        legend_text = format_legend_label(
            entry.label,
            entry.group,
            multiple_groups=multiple_groups,
        )

        all_x.append(freq_ghz)
        first_component = True
        for y_vals in components.values():
            all_y.append(y_vals)
            ax.plot(
                freq_ghz,
                y_vals,
                color=color,
                linewidth=1.2,
                label=legend_text if first_component else "_nolegend_",
                zorder=2,
            )
            first_component = False

    combined_x = np.concatenate(all_x)
    combined_y = np.concatenate(all_y)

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

    actual_y_scale = "linear"
    if y_scale == "log":
        if has_non_positive(combined_y):
            ax.set_yscale("symlog", linthresh=0.05)
            actual_y_scale = "symlog"
            warnings.append(
                "Y-axis data includes values <= 0; switched Y scale from log to symlog."
            )
        else:
            ax.set_yscale("log")
            actual_y_scale = "log"
    else:
        ax.set_yscale("linear")

    ax.set_xlabel(r"$f$ [GHz]", fontfamily="serif")
    ax.set_ylabel(_S11_VIEW_YLABELS[view], fontfamily="serif")

    base_title = _S11_VIEW_TITLES[view]
    if len(groups) == 1:
        only_group = next(iter(groups))
        ax.set_title(f"{base_title} — {only_group}", fontfamily="serif")
    elif multiple_groups:
        ax.set_title(f"{base_title} (multiple groups)", fontfamily="serif")
    else:
        ax.set_title(base_title, fontfamily="serif")

    ncol = 2 if len(ordered) >= 4 else 1
    legend = ax.legend(
        loc="upper right",
        ncol=ncol,
        frameon=False,
        prop={"family": "serif", "size": 9},
    )
    if legend is not None:
        legend.set_zorder(5)

    _apply_reference_axes_style(ax, x_scale=actual_x_scale, y_scale=actual_y_scale)
    return warnings
