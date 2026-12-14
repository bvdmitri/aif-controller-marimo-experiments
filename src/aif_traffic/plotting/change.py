"""Relative-change ("who pays") bar charts.

Each group (an information setting or a controller) is compared with a
reference (the baseline BL, or the AIF controller) on three quantities: the
daily system cost and the mean travel times of the A--B and the C--D stream.
Bars show the mean relative change in percent, whiskers a 95% confidence
interval of the paired difference. Pairing is by seed when several seeds are
available (the paper) and by day over the steady-state window for a single run
(the notebooks).

The data helpers return tidy ``DataFrame``s; the plotting helpers draw on a
given ``Axes`` or return a new ``Figure`` and never show or save it.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .palette import CTRL_ABBR
from .primitives import text_w

QUANTITIES: tuple[str, ...] = ("SC", "tt_ab", "tt_cd")
QUANTITY_LABELS: dict[str, str] = {
    "SC": "system cost",
    "tt_ab": "A–B travel time",
    "tt_cd": "C–D travel time",
}
# System cost in dark grey; the two streams in their route colours
# (A--B as the intersection route alpha, C--D as gamma) for consistency
# with the route-coloured figures.
QUANTITY_COLOURS: dict[str, str] = {"SC": "#4d4d4d", "tt_ab": "#1f77b4", "tt_cd": "#ff7f0e"}
QUANTITY_HATCH: dict[str, str] = {"SC": "", "tt_ab": "", "tt_cd": ""}


def stream_daily_metrics(step: pd.DataFrame) -> pd.DataFrame:
    """Per-day system cost and flow-weighted mean travel time of each stream.

    ``SC`` is the simulator's daily system cost; ``tt_ab`` is the A--B
    travellers' mean travel time over both routes (weights ``Q_alpha`` and
    ``Q_beta``), ``tt_cd`` the C--D stream's (weights ``Q_gamma``), in minutes.
    """
    s = step.sort_values(["day", "tau"])
    w_ab = s.Q_alpha + s.Q_beta
    tmp = s.assign(_ab=s.Q_alpha * s.TT_alpha + s.Q_beta * s.TT_beta, _w_ab=w_ab,
                   _cd=s.Q_gamma * s.TT_gamma)
    g = tmp.groupby("day")
    return pd.DataFrame({
        "SC": g.SC.first(),
        "tt_ab": g._ab.sum() / g._w_ab.sum(),
        "tt_cd": g._cd.sum() / g.Q_gamma.sum(),
    })



# Two-sided 95% quantiles of Student's t for 1-30 degrees of freedom.
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def _t975(df: int) -> float:
    """97.5% quantile of Student's t with ``df`` degrees of freedom."""
    if df <= len(_T975):
        return _T975[df - 1]
    z = 1.959964
    return z + (z ** 3 + z) / (4 * df)

def paired_change(values: pd.DataFrame, reference: str, *, group_col: str = "group",
                  pair_col: str = "pair",
                  quantities: Sequence[str] = QUANTITIES) -> pd.DataFrame:
    """Mean relative change (%) of every group against ``reference``.

    ``values`` holds one row per (group, pair) with a column per quantity;
    pairs are seeds or days. Returns one row per (group, quantity) with
    ``mean``, ``lo`` and ``hi`` (95% CI of the mean paired relative difference,
    normal approximation) and ``n`` pairs; the reference itself is omitted.
    """
    ref = values[values[group_col] == reference].set_index(pair_col)
    rows = []
    for grp in [g for g in pd.unique(values[group_col]) if g != reference]:
        cur = values[values[group_col] == grp].set_index(pair_col)
        common = cur.index.intersection(ref.index)
        for q in quantities:
            rel = 100.0 * (cur.loc[common, q] / ref.loc[common, q] - 1.0)
            rel = rel.to_numpy(float)
            n = len(rel)
            m = float(rel.mean()) if n else np.nan
            h = _t975(n - 1) * float(rel.std(ddof=1)) / np.sqrt(n) if n > 1 else 0.0
            rows.append({"group": grp, "quantity": q, "mean": m, "lo": m - h,
                         "hi": m + h, "n": n})
    return pd.DataFrame(rows)


def change_vs_reference(results_by_label: Mapping[str, object], reference: str, *,
                        n_last: int = 30) -> pd.DataFrame:
    """:func:`paired_change` for single runs, paired by day over the last
    ``n_last`` days (the steady-state window)."""
    frames = []
    for label, res in results_by_label.items():
        d = stream_daily_metrics(res.step)
        d = d.iloc[-int(n_last):]
        frames.append(d.reset_index().rename(columns={"day": "pair"}).assign(group=label))
    return paired_change(pd.concat(frames, ignore_index=True), reference)


def draw_change_bars(ax, changes: pd.DataFrame, *, groups: Sequence[str] | None = None,
                     labels: Mapping[str, str] | None = None,
                     quantities: Sequence[str] = QUANTITIES, ylabel: str | None = None,
                     legend: bool = True, fontsize: float = 7.0):
    """Grouped bars of :func:`paired_change` output on ``ax``.

    One cluster per group (x axis), one bar per quantity, a zero line for the
    reference, and 95% CI whiskers.
    """
    groups = list(groups) if groups is not None else list(pd.unique(changes["group"]))
    labels = dict(labels or {})
    nq = len(quantities)
    width = 0.8 / nq
    x = np.arange(len(groups))
    for j, q in enumerate(quantities):
        sub = changes[changes.quantity == q].set_index("group").reindex(groups)
        pos = x + (j - (nq - 1) / 2) * width
        err = np.vstack([sub["mean"] - sub["lo"], sub["hi"] - sub["mean"]])
        ax.bar(pos, sub["mean"], width=width * 0.92, color=QUANTITY_COLOURS[q],
               hatch=QUANTITY_HATCH[q], edgecolor="white", linewidth=0.4,
               label=QUANTITY_LABELS[q], zorder=2)
        ax.errorbar(pos, sub["mean"], yerr=err, fmt="none", ecolor="#222222",
                    elinewidth=0.8, capsize=1.8, zorder=3)
    ax.axhline(0.0, color="#222222", lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(g, g) for g in groups], fontsize=fontsize)
    ax.grid(alpha=0.25, axis="y")
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)
    if legend:
        ax.legend(fontsize=fontsize - 0.5, frameon=False, loc="best")
    return ax


def plot_change_vs_reference(results_by_label: Mapping[str, object], reference: str, *,
                             n_last: int = 30, labels: Mapping[str, str] | None = None):
    """Figure: relative change of each run against ``reference`` in system cost
    and in the two streams' mean travel times (day-paired 95% CI over the last
    ``n_last`` days)."""
    ch = change_vs_reference(results_by_label, reference, n_last=n_last)
    labels = {k: CTRL_ABBR.get(k, k) for k in results_by_label} | dict(labels or {})
    fig, ax = plt.subplots(figsize=(text_w() * 0.62, text_w() * 0.36))
    draw_change_bars(ax, ch, labels=labels,
                     ylabel=f"change vs {labels.get(reference, reference)} [%]")
    fig.tight_layout()
    return fig
