"""Charts of the benchmark notebook (paper Section 5.5).

They take an :class:`aif_traffic.benchmark_data.BenchData`, so the same figure
draws the paper's ten-seed results (with bands and whiskers) or the notebook's
own single run. Controllers keep their palette colour and dash pattern.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator, ScalarFormatter

from ..benchmark import ROSTER
from .change import QUANTITIES, QUANTITY_COLOURS, QUANTITY_LABELS, paired_change
from .comparison import plot_green_split_heatmaps_by_controller
from .palette import controller_colour, controller_label, controller_linestyle
from .primitives import light_borders, panel_label

_ERR = "#4A4A4A"
_FIXED = ("fixed_time", "fixed_time_028", "fixed_time_065")


def _style(c: str) -> dict:
    return dict(color=controller_colour(c), ls=controller_linestyle(c),
                lw=2.0 if c == "aif" else 1.3, label=controller_label(c, abbr=True))


def _order(keys) -> list[str]:
    return [k for k in ROSTER if k in keys]


def _ci95(col: np.ndarray) -> float:
    col = col[np.isfinite(col)]
    n = len(col)
    return float(2.262 * col.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan


def plot_benchmark_cost(data, *, controllers=None, figsize=(9.0, 3.8)):
    """The paper's Fig. 9: (a) the daily system cost per controller (log
    scale; with ten seeds, the mean and a 95% band); (b) the change against
    AIF in the steady-state system cost and the mean travel time of each
    stream (fixed-time plans omitted, as in the paper)."""
    keys = _order(controllers) if controllers is not None else data.controllers
    keys = [c for c in keys if c in data.series]
    fig, (a, b) = plt.subplots(1, 2, figsize=figsize)
    n_days = 1
    for c in keys:
        runs = data.series[c]
        n_days = max(len(r) for r in runs.values())
        mat = np.full((len(runs), n_days), np.nan)
        for i, r in enumerate(runs.values()):
            v = r["SC"].to_numpy(float) / 1e3
            mat[i, :len(v)] = v
        x = np.arange(n_days)
        mu = np.nanmean(mat, axis=0)
        if mat.shape[0] > 1:
            ci = np.array([_ci95(col) for col in mat.T])
            a.fill_between(x, mu - ci, mu + ci, color=controller_colour(c),
                           alpha=0.15, lw=0)
        a.plot(x, mu, **_style(c))
    a.set_yscale("log")
    a.yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000]))
    a.yaxis.set_major_formatter(ScalarFormatter())
    a.yaxis.set_minor_locator(NullLocator())
    a.set_xlim(0, max(n_days - 1, 1))
    if n_days > 30:
        a.xaxis.set_major_locator(MultipleLocator(20))
    a.set_xlabel("day")
    a.set_ylabel("system cost [k veh-min]")
    a.grid(alpha=0.25, which="both")

    groups = [c for c in keys if c not in _FIXED and c != "aif"]
    m = data.metrics
    vals = m[m["ctrl"].isin(groups + ["aif"])][["ctrl", "seed", *QUANTITIES]].rename(
        columns={"ctrl": "group", "seed": "pair"})
    if "aif" in set(m["ctrl"]) and groups:
        ch = paired_change(vals, "aif")
        nq = len(QUANTITIES)
        width = 0.8 / nq
        x = np.arange(len(groups))
        for j, q in enumerate(QUANTITIES):
            sub = ch[ch.quantity == q].set_index("group").reindex(groups)
            pos = x + (j - (nq - 1) / 2) * width
            b.bar(pos, sub["mean"], width=width * 0.9, color=QUANTITY_COLOURS[q],
                  edgecolor="none", zorder=2)
            if data.n_seeds > 1:
                err = np.vstack([sub["mean"] - sub["lo"], sub["hi"] - sub["mean"]])
                b.errorbar(pos, sub["mean"], yerr=err, fmt="none", ecolor=_ERR,
                           elinewidth=0.7, capsize=1.6, zorder=3)
        b.set_xticks(x)
        b.set_xticklabels([controller_label(g, abbr=True) for g in groups])
    b.axhline(0.0, color=_ERR, lw=0.7, zorder=1)
    b.set_ylabel("change relative to AIF (%)")
    b.grid(alpha=0.25, axis="y")
    b.set_axisbelow(True)
    b.legend(handles=[Patch(facecolor=QUANTITY_COLOURS[q], label=QUANTITY_LABELS[q])
                      for q in QUANTITIES],
             loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
             frameon=False, fontsize=8, handlelength=1.2, columnspacing=1.0)
    panel_label(a, "a")
    panel_label(b, "b")
    light_borders([a, b])
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    h, lbl = a.get_legend_handles_labels()
    top = max(ax.get_position().y1 for ax in (a, b))
    fig.legend(h, lbl, loc="lower center", ncol=min(len(h), 10), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, top + 0.01))
    return fig


def plot_benchmark_heatmaps(data, *, controllers=None, figsize=(9.0, 2.6)):
    """The paper's Fig. 10: the green split phi_2 as a day x time-of-day
    heatmap, one panel per controller (constant plans left out)."""
    keys = _order(controllers) if controllers is not None else data.controllers
    keys = [c for c in keys if c in data.steps and c not in _FIXED]
    fig = plot_green_split_heatmaps_by_controller(
        {c: SimpleNamespace(step=data.steps[c]) for c in keys},
        ncols=len(keys) or 1)
    fig.set_size_inches(*figsize)
    return fig


def plot_benchmark_queues(data, demand: float = 1.0, *, controllers=None,
                          figsize=(9.0, 3.2)):
    """The paper's Fig. 11 (one demand column): the queue on L_2 (left) and on
    L_6 (right) over the last simulated day, one line per controller."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True)
    keys = _order([c for (c, dm) in data.lastday if abs(dm - demand) < 1e-9
                   and (controllers is None or c in controllers)])
    for c in keys:
        d = data.lastday[(c, float(demand))]
        for ax, col in zip(axes, ("L2", "L6")):
            ax.plot(d["tau"], d[col], **_style(c))
    for ax, t in zip(axes, (r"queue $L_2$ (A–B approach) [veh]",
                            r"queue $L_6$ (C–D approach) [veh]")):
        ax.set_ylabel(t)
        ax.set_xlabel("time of day [min]")
        ax.grid(alpha=0.25)
    fig.suptitle(f"demand {demand:g}x, last simulated day", fontsize=9, y=0.98)
    light_borders(list(axes))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    h, lbl = axes[0].get_legend_handles_labels()
    top = max(ax.get_position().y1 for ax in axes)
    fig.legend(h, lbl, loc="lower center", ncol=min(len(h), 10), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, top + 0.06))
    return fig


def plot_benchmark_by_demand(rel: pd.DataFrame, *, figsize=(7.0, 3.2),
                             demands=(0.8, 1.0, 1.2, 1.4)):
    """The paper's Table 5 as a chart: the cost of each adaptive controller
    relative to PI* (%) at each demand level, one line per controller, SD over
    the ten seeds as whiskers (fixed-time plans omitted)."""
    fig, ax = plt.subplots(figsize=figsize)
    r = rel[rel["demand"].isin(demands) & ~rel["ctrl"].isin(_FIXED)]
    for c in _order(r["ctrl"].unique()):
        sub = r[r["ctrl"] == c].sort_values("demand")
        ax.errorbar(sub["demand"], sub["mean"], yerr=sub["sd"], marker="o", ms=5,
                    capsize=2, elinewidth=0.8, **_style(c))
    ax.axhline(0.0, color=_ERR, lw=0.7)
    ax.set_xticks(list(demands))
    ax.set_xticklabels([f"{d:g}x" for d in demands])
    ax.set_xlabel("demand level")
    ax.set_ylabel("cost relative to PI* (%)")
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              fontsize=8)
    light_borders([ax])
    fig.tight_layout()
    return fig


def animate_benchmark_queues(steps_by_ctrl: dict, out_path, *, figsize=(9.0, 3.4),
                             fps: int = 8) -> Path:
    """Write a gif, one frame per day: the queue on L_2 (left) and L_6 (right),
    one line per controller. Axes are fixed across frames."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = {k: steps_by_ctrl[k] for k in _order(steps_by_ctrl)}
    days = sorted(set.intersection(*(set(st["day"].unique()) for st in steps.values())))
    allst = pd.concat(steps.values())
    y2 = float(max(allst["L2"].max(), 1.0)) * 1.05
    y6 = float(max(allst["L6"].max(), 1.0)) * 1.05
    t_max = float(allst["tau"].max())
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    # Built once; each frame only moves the lines and the title.
    by_day = {c: {day: d.sort_values("tau") for day, d in st.groupby("day")}
              for c, st in steps.items()}
    lines = []
    for ax, col, ymax, title in ((axes[0], "L2", y2, r"queue $L_2$ (A–B)"),
                                 (axes[1], "L6", y6, r"queue $L_6$ (C–D)")):
        for c in steps:
            (ln,) = ax.plot([], [], **_style(c))
            lines.append((ln, c, col))
        ax.set_xlim(0, t_max)
        ax.set_ylim(0, ymax)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("time of day [min]")
        ax.set_ylabel("queue [veh]")
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8, ncol=2)
    suptitle = fig.suptitle(f"Day {days[0]}", fontsize=10)
    from .animation import settle_layout, write_gif  # noqa: PLC0415

    settle_layout(fig)

    def draw(day: int) -> None:
        for ln, c, col in lines:
            d = by_day[c][day]
            ln.set_data(d["tau"], d[col])
        suptitle.set_text(f"Day {day}")

    return write_gif(fig, days, draw, out_path, fps=fps,
                     moving=[ln for ln, _, _ in lines] + [suptitle])


def plot_benchmark_day(results_by_ctrl: dict, *, day: int | None = None,
                       figsize=(9.0, 3.2)):
    """One inspected day, one line per controller: the green split phi_2
    (left), the queue on L_2 (middle) and on L_6 (right)."""
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=True)
    d_used = None
    for c in _order(results_by_ctrl):
        st = results_by_ctrl[c].step
        d_used = int(st["day"].max()) if day is None else int(day)
        dd = st[st["day"] == d_used].sort_values("tau")
        for ax, col in zip(axes, ("phi2", "L2", "L6")):
            ax.plot(dd["tau"], dd[col], **_style(c))
    for ax, ylab in zip(axes, (r"green split $\phi_2$", r"queue $L_2$ [veh]",
                               r"queue $L_6$ [veh]")):
        ax.set_ylabel(ylab)
        ax.set_xlabel("time of day [min]")
        ax.grid(alpha=0.25)
    axes[0].set_ylim(0, 1)
    light_borders(list(axes))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    h, lbl = axes[0].get_legend_handles_labels()
    top = max(ax.get_position().y1 for ax in axes)
    fig.legend(h, lbl, loc="lower center", ncol=min(len(h), 10), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, top + 0.06))
    fig.text(0.5, top + 0.01, f"day {d_used}", ha="center", fontsize=9)
    return fig
