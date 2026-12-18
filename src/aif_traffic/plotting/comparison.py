"""Cross-controller comparison plots.

Scalar day-series metrics (system cost, peak queue, signal variation) are
overlaid on one chart, one coloured line per controller; the green-split policy
is shown as one heatmap panel per controller. A small summary table collects
the headline numbers. Pure ``Figure`` / ``DataFrame``-returning helpers.

The controllers can be any subset of the paper's benchmark roster
(:data:`aif_traffic.benchmark.ROSTER`). Their costs span more than an order of
magnitude (a constant plan that starves one movement against the adaptive
controllers), so cost and queue axes switch to a logarithmic scale when the
plotted values differ by more than a factor of :data:`LOG_RATIO`.
"""

from __future__ import annotations

from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .network import _edges
from .palette import PHI_CMAP, PHI_VMAX, PHI_VMIN
from .palette import (
    CTRL_ABBR,
    controller_colour,
    controller_label,
    controller_linestyle,
    ordered_controllers,
    route_colour,
    route_linestyle,
)
from .primitives import light_borders, panel_label, text_w
from .style import active_style


def _ordered(results_by_ctrl: Mapping[str, object]) -> list[tuple[str, object]]:
    """(name, result) pairs in canonical order, for the controllers present;
    keys outside the roster follow in insertion order."""
    known = ordered_controllers(results_by_ctrl)
    rest = [k for k in results_by_ctrl if k not in known]
    return [(k, results_by_ctrl[k]) for k in known + rest]


# Cost / queue axes go logarithmic when the plotted values span more than this.
LOG_RATIO = 5.0


def _maybe_log(ax, series, *, floor: float = 1.0) -> bool:
    """Put ``ax`` on a log y-scale when the positive values in ``series`` span
    more than :data:`LOG_RATIO`; returns whether it did."""
    vals = np.concatenate([np.asarray(v, float).ravel() for v in series]) if series else np.array([])
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if len(vals) == 0 or vals.max() / max(vals.min(), floor) <= LOG_RATIO:
        return False
    ax.set_yscale("log")
    return True


def _controller_legend(fig, keys, *, lw: float, y: float,
                       labels: Mapping[str, str] | None = None) -> None:
    """One legend above the panels: full names for up to four controllers,
    abbreviations (as in the paper's figures) for more. ``labels`` overrides
    the name of individual keys."""
    abbr = len(keys) > 4
    labels = dict(labels or {})
    handles = [
        Line2D([0], [0], color=controller_colour(k), linewidth=lw,
               linestyle=controller_linestyle(k),
               label=labels.get(k, controller_label(k, abbr=abbr)))
        for k in keys
    ]
    fig.legend(handles=handles, loc="upper center",
               ncol=len(handles) if abbr else min(len(handles), 2),
               frameon=False, bbox_to_anchor=(0.5, y), fontsize=7.5,
               handlelength=2.6)


# --- per-day metric series --------------------------------------------------
def _keys(step: pd.DataFrame) -> list[str]:
    return ["seed", "day"] if "seed" in step.columns else ["day"]


def _per_day(series_by_group: pd.Series, step: pd.DataFrame) -> pd.Series:
    """Collapse a (seed, day)-indexed series to a day-indexed one (mean over seeds)."""
    if "seed" in step.columns:
        return series_by_group.groupby("day").mean()
    return series_by_group


def _daily_cost(step: pd.DataFrame) -> pd.Series:
    return _per_day(step.groupby(_keys(step))["SC"].first(), step)


def _daily_peak_total_queue(step: pd.DataFrame) -> pd.Series:
    # Total network queue: both signalised movements plus the bypass (L5).
    tmp = step.assign(_Ltot=step["L2"] + step["L5"] + step["L6"])
    return _per_day(tmp.groupby(_keys(step))["_Ltot"].max(), step)


def _daily_total_queue_band(step: pd.DataFrame):
    """Per-day within-day mean / min / max of the total network queue
    ``L2+L5+L6`` (mean over seeds), as three day-indexed Series."""
    tmp = step.assign(_Ltot=step["L2"] + step["L5"] + step["L6"])
    g = tmp.groupby(_keys(step))["_Ltot"]
    return (_per_day(g.mean(), step), _per_day(g.min(), step),
            _per_day(g.max(), step))


def _daily_signal_variation(step: pd.DataFrame) -> pd.Series:
    """Per-day total variation of the green split, ``sum |phi2(t) - phi2(t-1)|``.

    The split is piecewise-constant between control epochs, so this equals the
    sum of the absolute green-split changes the controller made that day. Lower
    means smoother, more stable signal operation.
    """
    def _tv(g: pd.DataFrame) -> float:
        return float(g.sort_values("tau")["phi2"].diff().abs().sum())

    per = step.groupby(_keys(step), group_keys=False).apply(_tv)
    return _per_day(per, step)


# --- figures ----------------------------------------------------------------
def plot_controller_metrics(results_by_ctrl: Mapping[str, object]):
    """Three stacked overlay panels (one line per controller): daily system
    cost, daily peak total queue, and daily green-split variation."""
    items = _ordered(results_by_ctrl)
    panels = [
        ("system cost [veh-min]", _daily_cost),
        ("peak queue $L_2+L_5+L_6$ [veh]", _daily_peak_total_queue),
        (r"green-split variation $\sum|\Delta\phi_2|$", _daily_signal_variation),
    ]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(text_w(), text_w() * 1.45), sharex=True,
    )
    lw = active_style().line_main
    for i, (ax, (ylabel, fn)) in enumerate(zip(axes, panels)):
        drawn = []
        for name, res in items:
            s = fn(res.step)
            drawn.append(s.to_numpy())
            ax.plot(s.index.to_numpy(), s.to_numpy(),
                    color=controller_colour(name), linewidth=lw,
                    linestyle=controller_linestyle(name))
        if i < 2:  # cost and peak queue: log scale when the controllers differ widely
            _maybe_log(ax, drawn)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, which="both" if ax.get_yscale() == "log" else "major")
    axes[-1].set_xlabel("day")
    light_borders(axes)

    _controller_legend(fig, [k for k, _ in items], lw=lw, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_controller_queue_comparison(results_by_ctrl: Mapping[str, object], *,
                                     labels: Mapping[str, str] | None = None):
    """Two day-series panels, one coloured line per controller: (a) daily system
    cost and (b) the daily **total** network queue ``L_2+L_5+L_6``. The queue
    panel draws the within-day **mean** total queue as a solid line with the
    within-day min--max range as a shaded band, so both the level and the daily
    excursion of the total queue can be compared per controller. The bands are
    drawn only on a linear axis with at most four controllers; on a log axis or
    with more lines they cover each other and the zero floor, so only the mean is
    shown. ``labels`` overrides the legend name of individual keys.
    """
    items = _ordered(results_by_ctrl)
    st = active_style()
    lw, band_a = st.line_main, st.band_alpha

    fig, axes = plt.subplots(1, 2, figsize=(text_w(), text_w() * 0.42))
    costs = []
    for name, res in items:
        cost = _daily_cost(res.step)
        costs.append(cost.to_numpy())
        axes[0].plot(cost.index.to_numpy(), cost.to_numpy(),
                     color=controller_colour(name), linewidth=lw,
                     linestyle=controller_linestyle(name))
    _maybe_log(axes[0], costs)
    axes[0].set_ylabel("system cost [veh-min]")
    panel_label(axes[0], "a")

    ax = axes[1]
    bands = [(name, *_daily_total_queue_band(res.step)) for name, res in items]
    log_q = _maybe_log(ax, [m.to_numpy() for _n, m, _lo, _hi in bands])
    show_bands = not log_q and len(bands) <= 4
    for name, mean, lo, hi in bands:
        days = mean.index.to_numpy()
        colour = controller_colour(name)
        ax.plot(days, mean.to_numpy(), color=colour, linewidth=lw,
                linestyle=controller_linestyle(name))
        if show_bands:
            ax.fill_between(days, lo.to_numpy(), hi.to_numpy(),
                            color=colour, alpha=band_a, linewidth=0)
    ax.set_ylabel(r"total queue $L_2{+}L_5{+}L_6$ [veh]")
    panel_label(ax, "b")

    for ax in axes:
        ax.set_xlabel("day")
        ax.grid(alpha=0.25, which="both" if ax.get_yscale() == "log" else "major")
    light_borders(axes)

    _controller_legend(fig, [k for k, _ in items], lw=lw, y=1.04, labels=labels)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return fig


def plot_within_day_queue_by_controller(
    results_by_ctrl: Mapping[str, object], *, day: int | None = None,
    seed: int | None = None,
):
    """The within-day queue on the two signalised approaches, one line per
    controller: ``L_2`` (A--B intersection approach, left) and ``L_6`` (C--D
    approach, right) at a representative day, as one demand column of the
    paper's within-day queue figure.

    The bypass ``L_5`` is not drawn: its capacity exceeds the A--B demand, so it
    never queues under any controller. ``day`` selects the inspected day (default
    the last recorded day); ``seed`` picks the run when several are present
    (default the first).
    """
    items = _ordered(results_by_ctrl)
    lw = active_style().line_main
    links = [("L2", r"$L_2$ (A–B intersection approach)"),
             ("L6", r"$L_6$ (C–D approach)")]

    fig, axes = plt.subplots(1, 2, figsize=(text_w(), text_w() * 0.55), sharex=True)
    for name, res in items:
        step = res.step
        if "seed" in step.columns:
            s = int(step["seed"].min()) if seed is None else int(seed)
            step = step[step["seed"] == s]
        d_use = int(step["day"].max()) if day is None else int(day)
        dd = step[step["day"] == d_use].sort_values("tau")
        tau = dd["tau"].to_numpy(dtype=float)
        for ax, (col, _lab) in zip(axes, links):
            ax.plot(tau, dd[col].to_numpy(), color=controller_colour(name),
                    linewidth=lw, linestyle=controller_linestyle(name),
                    zorder=3 if name == "aif" else 2)
    for ax, (_col, lab), letter in zip(axes, links, "ab"):
        ax.set_title(lab, fontsize=8)
        ax.set_xlabel("time of day [min]")
        ax.set_ylabel("queue [veh]")
        ax.grid(alpha=0.25)
        panel_label(ax, letter)
    light_borders(axes)

    _controller_legend(fig, [k for k, _ in items], lw=lw, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


def _is_constant(hm: pd.DataFrame) -> bool:
    v = hm.to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    return len(v) > 0 and float(v.max() - v.min()) < 1e-9


def plot_green_split_heatmaps_by_controller(
    results_by_ctrl: Mapping[str, object], value: str = "phi2", *,
    ncols: int = 3, skip_constant: bool = True,
):
    """One square heatmap panel per controller: ``value`` over (day x
    time-of-day), on a shared colour scale with a single colorbar, in a grid of
    at most ``ncols`` columns (the paper's green-split figure is 2 x 3).

    With ``skip_constant`` a controller whose ``value`` never changes (a constant
    fixed-time plan, a single flat colour) is left out, as in the paper; if every
    controller is constant they are all shown."""
    items = _ordered(results_by_ctrl)
    pivots = []
    for name, res in items:
        step = res.step
        sd = step if "seed" not in step.columns else step[step["seed"] == step["seed"].min()]
        pivots.append((name, sd.pivot_table(index="tau", columns="day", values=value,
                                            aggfunc="mean")))
    if skip_constant:
        varying = [(n, hm) for n, hm in pivots if not _is_constant(hm)]
        pivots = varying or pivots
    n = len(pivots)
    nc = max(1, min(int(ncols), n))
    nr = int(np.ceil(n / nc))
    if value.startswith("phi"):
        cmap, vmin, vmax = PHI_CMAP, PHI_VMIN, PHI_VMAX
    else:
        cmap, vmin = "viridis", 0.0
        vmax = float(max(np.nanmax(hm.to_numpy(dtype=float)) for _n, hm in pivots))
    # Authored at the display width (the paper style's equals its text width):
    # the square panels would otherwise be spread apart when the notebook widens
    # the figure to its column.
    w = max(text_w(), float(getattr(active_style(), "fig_display_w", 0) or 0))
    fig, axes = plt.subplots(nr, nc, figsize=(w, (0.30 * nr + 0.04) * w),
                             sharex=True, sharey=True, squeeze=False,
                             layout="compressed")
    im = None
    for ax, (name, hm) in zip(axes.flat, pivots):
        taus = hm.index.to_numpy(dtype=float)
        days = hm.columns.to_numpy(dtype=float)
        im = ax.pcolormesh(_edges(days), _edges(taus), hm.values,
                           cmap=cmap, vmin=vmin, vmax=vmax, shading="flat",
                           edgecolors="face", linewidth=0.0,
                           rasterized=True)
        ax.set_box_aspect(1)
        # Abbreviation-only titles (as in the paper): the caption and the
        # notebook text carry the expansions.
        ax.set_title(controller_label(name, abbr=True), fontsize=8)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for j in range(nc):  # the lowest visible panel of each column labels the day axis
        col = [ax for ax in axes[:, j] if ax.get_visible()]
        if col:
            col[-1].tick_params(labelbottom=True)
            col[-1].set_xlabel("day")
    for ax in axes[:, 0]:
        ax.set_ylabel("time of day [min]")
    label = {"phi2": r"green split $\phi_2$", "L2": r"queue $L_2$",
             "L6": r"queue $L_6$"}.get(value, value)
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02, label=label)
    return fig


def controller_summary(results_by_ctrl: Mapping[str, object], *,
                       reference: str | None = None) -> pd.DataFrame:
    """One row per controller: mean cost + day-to-day cost stability (std), the
    green-split variation (mean and its day-to-day std, the 'stable splits'
    claim), the mean daily peak total queue, and the mean daily peak on the C--D
    movement ``L_6`` (the queue the SCOOT-style controller mismanages).

    With ``reference`` (a key present in ``results_by_ctrl``, e.g. the perfect
    information baseline) a ``dSC_vs_<abbr>_pct`` column gives each controller's
    mean cost relative to the reference's, in percent."""
    rows = []
    for name, res in _ordered(results_by_ctrl):
        cost = _daily_cost(res.step)
        sig_var = _daily_signal_variation(res.step)
        peak_l6 = _per_day(
            res.step.groupby(_keys(res.step))["L6"].max(), res.step)
        rows.append({
            "controller": controller_label(name),
            "mean_SC": float(cost.mean()),
            "std_SC": float(cost.std()),
            "mean_signal_variation": float(sig_var.mean()),
            "std_signal_variation": float(sig_var.std()),
            "mean_peak_queue": float(_daily_peak_total_queue(res.step).mean()),
            "mean_peak_L6": float(peak_l6.mean()),
        })
    df = pd.DataFrame(rows)
    if reference is not None and reference in results_by_ctrl:
        ref_cost = float(_daily_cost(results_by_ctrl[reference].step).mean())
        col = f"dSC_vs_{CTRL_ABBR.get(reference, reference).rstrip('*')}_pct"
        df.insert(2, col, 100.0 * (df["mean_SC"] / ref_cost - 1.0))
    return df
