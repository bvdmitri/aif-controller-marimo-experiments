"""Charts of the information-communication notebook (paper Section 5.3).

Every chart takes an :class:`aif_traffic.information.InfoData`, so the same
figure draws the paper's ten-seed results (mean with a 95% band, or error bars)
or the notebook's own single run (plain lines and values).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from .change import QUANTITIES, QUANTITY_COLOURS, QUANTITY_LABELS, paired_change
from .palette import comm_colour, comm_label, comm_linestyle, route_colour
from .primitives import light_borders, panel_label

_ERR = "#4A4A4A"


def _ci95(col: np.ndarray) -> float:
    col = col[np.isfinite(col)]
    n = len(col)
    if n < 2:
        return np.nan
    t = {9: 2.262}.get(n - 1, 2.0)
    return float(t * col.std(ddof=1) / np.sqrt(n))


def _lines(ax, data, col: str, ylabel: str, scale: float = 1.0) -> None:
    """One across-day panel: one line per setting (mean over seeds, 95% band)."""
    n_days = 1
    for s in data.settings:
        runs = data.series[s]
        n_days = max(len(r) for r in runs.values())
        mat = np.full((len(runs), n_days), np.nan)
        for i, r in enumerate(runs.values()):
            if col in r:
                v = r[col].to_numpy(float) * scale
                mat[i, :len(v)] = v
        x = np.arange(n_days)
        mu = np.nanmean(mat, axis=0)
        if mat.shape[0] > 1:
            ci = np.array([_ci95(c) for c in mat.T])
            ax.fill_between(x, np.maximum(mu - ci, 0.0), mu + ci,
                            color=comm_colour(s), alpha=0.15, lw=0)
        ax.plot(x, mu, color=comm_colour(s), ls=comm_linestyle(s),
                lw=1.8 if s == "BL" else 1.2, label=comm_label(s))
    ax.set_xlim(0, max(n_days - 1, 1))
    if n_days > 30:
        ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.set_xlabel("day")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)


def _change(ax, data) -> None:
    """Grouped bars of the change against BL (%), 95% CI whiskers over seeds."""
    m = data.metrics
    groups = [s for s in data.settings if s != "BL"]
    vals = m[["setting", "seed", *QUANTITIES]].rename(
        columns={"setting": "group", "seed": "pair"})
    ch = paired_change(vals, "BL")
    nq = len(QUANTITIES)
    width = 0.8 / nq
    x = np.arange(len(groups))
    for j, q in enumerate(QUANTITIES):
        sub = ch[ch.quantity == q].set_index("group").reindex(groups)
        pos = x + (j - (nq - 1) / 2) * width
        ax.bar(pos, sub["mean"], width=width * 0.9, color=QUANTITY_COLOURS[q],
               edgecolor="none", zorder=2)
        if data.n_seeds > 1:
            err = np.vstack([sub["mean"] - sub["lo"], sub["hi"] - sub["mean"]])
            ax.errorbar(pos, sub["mean"], yerr=err, fmt="none", ecolor=_ERR,
                        elinewidth=0.7, capsize=1.6, zorder=3)
    ax.axhline(0.0, color=_ERR, lw=0.7, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("+", "\n+") for g in groups])
    ax.set_ylabel("change relative to BL (%)")
    ax.grid(alpha=0.25, axis="y")
    ax.set_axisbelow(True)


def _legend_above(fig, ax, ncol: int = 3) -> None:
    """The settings legend, centred on the figure just above the panels."""
    h, lbl = ax.get_legend_handles_labels()
    top = max(a.get_position().y1 for a in fig.axes)
    fig.legend(h, lbl, loc="lower center", ncol=ncol, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, top + 0.01), borderaxespad=0.2)


def plot_information_cost(data, *, figsize=(9.0, 3.8)):
    """The paper's Fig. 5 (c)-(d): (c) the daily system cost per setting; (d)
    the change against BL in the steady-state system cost and the mean travel
    time of each stream."""
    fig, (c, d) = plt.subplots(1, 2, figsize=figsize)  # equal panels, as (a)-(b)
    _lines(c, data, "SC", "system cost [k veh-min]", 1e-3)
    _change(d, data)
    panel_label(c, "c")
    panel_label(d, "d")
    light_borders([c, d])
    d.legend(handles=[Patch(facecolor=QUANTITY_COLOURS[q], label=QUANTITY_LABELS[q])
                      for q in QUANTITIES],
             loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
             frameon=False, fontsize=8, handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    _legend_above(fig, c)
    return fig


def plot_information_uncertainty(data, *, figsize=(9.0, 3.4)):
    """The paper's Fig. 5 (a)-(b): (a) the travellers' uncertainty about the
    intersection travel time; (b) the controller's uncertainty about the daily
    queueing delay, per setting."""
    fig, (a, b) = plt.subplots(1, 2, figsize=figsize)
    _lines(a, data, "trav_sd", r"traveller SD on $TT_\alpha$ [min]")
    _lines(b, data, "ctrl_sd", "controller SD on queue delay [veh-min]")
    panel_label(a, "a")
    panel_label(b, "b")
    light_borders([a, b])
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    _legend_above(fig, a)
    return fig


# What travellers believe about route alpha and how many take it (the paper's
# Table 2): one panel per quantity, so each keeps its own units.
BELIEF_PANELS: tuple[tuple[str, str], ...] = (
    ("L_alpha_belief", r"believed queue on $\alpha$ [veh]"),
    ("phi_alpha_belief", r"believed green split on $\alpha$"),
    ("frac_chose_alpha", r"share choosing $\alpha$"),
)


def plot_information_beliefs(data, *, figsize=(9.0, 2.9)):
    """The paper's Table 2 as a chart: one panel per quantity (believed queue
    and believed green split on route alpha, share choosing alpha). Each
    setting is a dot in its colour, with the SD across seeds as whiskers when
    there are several seeds; BL is the dashed reference line (with its SD as a
    grey band)."""
    fig, axes = plt.subplots(1, len(BELIEF_PANELS), figsize=figsize)
    m = data.metrics
    others = [s for s in data.settings if s != "BL"]
    y = np.arange(len(others))[::-1]
    for ax, (key, label), k in zip(axes, BELIEF_PANELS, "abc"):
        g = m.groupby("setting")[key]
        mu = g.mean()
        sd = g.std(ddof=1) if data.n_seeds > 1 else None
        if "BL" in mu:
            ax.axvline(mu["BL"], color=comm_colour("BL"), ls="--", lw=1.3,
                       label="BL", zorder=1)
            if sd is not None:
                ax.axvspan(mu["BL"] - sd["BL"], mu["BL"] + sd["BL"],
                           color="0.88", lw=0, zorder=0)
        for yi, s in zip(y, others):
            ax.errorbar(mu[s], yi, xerr=None if sd is None else sd[s], fmt="o",
                        ms=7, color=comm_colour(s), elinewidth=1, capsize=2,
                        zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(others if k == "a" else [])
        ax.set_ylim(-0.6, len(others) - 0.4)
        ax.set_xlabel(label)
        ax.grid(alpha=0.25, axis="x")
        ax.margins(x=0.12)
        panel_label(ax, k)
    light_borders(list(axes))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="upper right", frameon=False, fontsize=8,
               bbox_to_anchor=(0.99, 1.0))
    return fig


def animate_information_pair(
    step_a: pd.DataFrame,
    step_b: pd.DataFrame,
    labels: tuple[str, str],
    out_path: str | Path,
    *,
    figsize=(8.0, 4.4),
    fps: int = 8,
) -> Path:
    """Write a gif, one frame per day, of two settings side by side: the route
    flows on the intersection route alpha and the bypass beta (top) and the
    queue L2 (bottom). Axis limits are fixed across frames and settings."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    days = sorted(set(step_a["day"].unique()) & set(step_b["day"].unique()))
    both = pd.concat([step_a, step_b])
    f_max = float(max(both["Q_alpha"].max(), both["Q_beta"].max(), 1.0)) * 1.05
    q_max = float(max(both["L2"].max(), 1.0)) * 1.05
    t_max = float(both["tau"].max())
    ca, cb = route_colour("alpha"), route_colour("beta")
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True, sharey="row")

    def draw(day: int) -> None:
        for j, (st, lab) in enumerate(((step_a, labels[0]), (step_b, labels[1]))):
            d = st[st["day"] == day].sort_values("tau")
            ax_f, ax_q = axes[0][j], axes[1][j]
            ax_f.clear()
            ax_q.clear()
            ax_f.plot(d["tau"], d["Q_alpha"], color=ca, lw=1.6, label=r"flow $\alpha$")
            ax_f.plot(d["tau"], d["Q_beta"], color=cb, lw=1.6, ls="--",
                      label=r"flow $\beta$")
            ax_q.plot(d["tau"], d["L2"], color=ca, lw=1.6)
            ax_f.set_ylim(0, f_max)
            ax_q.set_ylim(0, q_max)
            ax_q.set_xlim(0, t_max)
            ax_f.set_title(comm_label(lab), fontsize=9, color=comm_colour(lab))
            ax_q.set_xlabel("time of day [min]")
            for ax in (ax_f, ax_q):
                ax.grid(alpha=0.25)
        axes[0][0].set_ylabel("route flow [veh/h]")
        axes[1][0].set_ylabel(r"queue $L_2$ [veh]")
        axes[0][1].legend(loc="upper right", frameon=False, fontsize=8)
        fig.suptitle(f"Day {day}", fontsize=10)
        fig.tight_layout()

    anim = FuncAnimation(fig, draw, frames=days, interval=1000 / max(fps, 1))
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)
    return out_path


def animate_information_settings(
    steps_by_setting: dict,
    out_path: str | Path,
    *,
    figsize=(9.0, 3.6),
    fps: int = 8,
) -> Path:
    """Write a gif, one frame per day, comparing settings: the flow on the
    intersection route alpha (left) and on the bypass beta (right), one line
    per setting in its page colour. Axes are fixed across frames."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = dict(steps_by_setting)
    days = sorted(set.intersection(*(set(st["day"].unique()) for st in steps.values())))
    allst = pd.concat(steps.values())
    f_max = float(max(allst["Q_alpha"].max(), allst["Q_beta"].max(), 1.0)) * 1.05
    t_max = float(allst["tau"].max())
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    # Built once; each frame only moves the lines and the title.
    by_day = {s: {day: d.sort_values("tau") for day, d in st.groupby("day")}
              for s, st in steps.items()}
    lines = []
    for ax, col, title in ((ax_a, "Q_alpha", r"flow on the intersection route $\alpha$"),
                           (ax_b, "Q_beta", r"flow on the bypass $\beta$")):
        for s in steps:
            (ln,) = ax.plot([], [], color=comm_colour(s), ls=comm_linestyle(s),
                            lw=2.0 if s == "BL" else 1.5, label=s)
            lines.append((ln, s, col))
        ax.set_xlim(0, t_max)
        ax.set_ylim(0, f_max)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("time of day [min]")
        ax.grid(alpha=0.25)
    ax_a.set_ylabel("route flow [veh/h]")
    ax_a.legend(loc="upper right", frameon=False, fontsize=8, ncol=3)
    suptitle = fig.suptitle(f"Day {days[0]}", fontsize=10)
    from .animation import settle_layout, write_gif  # noqa: PLC0415

    settle_layout(fig)

    def draw(day: int) -> None:
        for ln, s, col in lines:
            d = by_day[s][day]
            ln.set_data(d["tau"], d[col])
        suptitle.set_text(f"Day {day}")

    return write_gif(fig, days, draw, out_path, fps=fps,
                     moving=[ln for ln, _, _ in lines] + [suptitle])


def plot_information_day(results_by_setting: dict, params, *, day: int | None = None,
                         figsize=(9.0, 3.6)):
    """One inspected day, all settings: the realised travel time on the
    intersection route alpha (left) and the travellers' mean predicted travel
    time on it by departure minute (right), one line per setting."""
    from .beliefs import _belief_profile_by_minute  # noqa: PLC0415

    dt_min = int(params.sim.dt_min)
    fig, (ax_r, ax_b) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    d_used = None
    for s, res in results_by_setting.items():
        st = res.step
        seed = int(st["seed"].iloc[0]) if "seed" in st.columns else 0
        d = int(st["day"].max()) if day is None else int(day)
        d_used = d
        dd = st[st["day"] == d].sort_values("tau")
        kw = dict(color=comm_colour(s), ls=comm_linestyle(s),
                  lw=2.0 if s == "BL" else 1.5, label=s)
        ax_r.plot(dd["tau"], dd["TT_alpha"], **kw)
        snap = (res.snapshots or {}).get((seed, d))
        if snap is not None:
            prof = _belief_profile_by_minute(snap, dt_min)
            ax_b.plot(prof.index, prof["mu_alpha"], **kw)
    ax_r.set_title(r"realised travel time on $\alpha$", fontsize=9)
    ax_b.set_title(r"travellers' believed travel time on $\alpha$", fontsize=9)
    ax_r.set_ylabel(r"$TT_\alpha$ [min]")
    for ax in (ax_r, ax_b):
        ax.set_xlabel("time of day [min]")
        ax.grid(alpha=0.25)
    ax_r.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    light_borders([ax_r, ax_b])
    fig.suptitle(f"Day {d_used}", fontsize=10)
    fig.tight_layout()
    return fig
