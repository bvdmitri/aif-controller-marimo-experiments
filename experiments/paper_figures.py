"""Benchmark figures for the paper (controller comparison, Section 5.5).

Usage (from the repo root)::

    uv run python experiments/paper_figures.py           # writes experiments/paper/*.pdf
    uv run python experiments/paper_figures.py --quick   # from the --quick results

* ``green_split_controllers.pdf``: green split phi_2 over day x time of day,
  one square panel per adaptive controller and PI (2 x 3; the constant FT1 is
  omitted), nominal demand, seed 42;
* ``within_day_queue_controllers.pdf``: within-day queues on L2 and L6 (rows)
  at demand x0.8--x1.4 (columns) on the last day, seed 42, one line per
  controller;
* ``controller_comparison.pdf``: (a) daily system cost, mean over the ten
  seeds, nominal demand; (b) change against AIF in system cost and in the A-B
  and C-D travel times (seed-paired, 95% CI);
* ``communication_cost.pdf``: information settings (Section 5.3), (a) daily
  system cost, mean over the ten seeds; (b) change against BL in system cost
  and in the A-B and C-D travel times.

The benchmark figures read the cached B1 runs (AC and AIF forecast from the
previous day's inflows; the starred benchmarks are tuned per demand level on
separate seeds). The information figure reads the I6 runs (the controller
forecasts the same day's inflows, as in Sections 5.2-5.4).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402
from aif_traffic.plotting import apply_style  # noqa: E402
from aif_traffic.plotting.change import QUANTITIES, draw_change_bars, paired_change  # noqa: E402
from aif_traffic.plotting.palette import comm_colour, comm_label, comm_linestyle  # noqa: E402
from aif_traffic.plotting.primitives import light_borders, panel_label  # noqa: E402
from aif_traffic.plotting.style import text_w  # noqa: E402

OUT = Path(__file__).resolve().parent / "paper"
SEED = 42
DEMANDS = [0.8, 1.0, 1.2, 1.4]

# The seven controllers in the figures (FT2 and the paper-gain RF are in the
# tables only). Okabe-Ito colours, FT/RF/AC/AIF as in the original figures;
# the line style is a second cue, so no pair relies on colour alone.
FIG_CTRLS = ["FT-paper", "PI", "RF-tuned", "MP", "RW-tuned", "AC", "AIF"]
STYLE = {  # colour, line style, line width, label
    "FT-paper": ("#000000", (0, (1, 1.2)), 1.0, "FT1"),
    "PI": ("#D55E00", (0, (5, 1.5)), 1.0, "PI*"),
    "RF-tuned": ("#0072B2", "-.", 1.0, "RF*"),
    "MP": ("#56B4E9", (0, (2, 1, 0.6, 1)), 1.0, "MP"),
    "RW-tuned": ("#CC79A7", (0, (4, 1, 1, 1, 1, 1)), 1.0, "RW*"),
    "AC": ("#E69F00", "--", 1.0, "AC"),
    "AIF": ("#009E73", "-", 1.7, "AIF"),
}


def _step(ctrl: str, dm: float, seed: int | None = SEED):
    df = A.sel("B1", ctrl=ctrl, demand=dm)
    if seed is not None:
        df = df[df.seed == seed]
    return [A.run(k)["step"] for k in df.key]


def _edges(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    mid = (x[1:] + x[:-1]) / 2
    return np.concatenate([[x[0] - (mid[0] - x[0])], mid, [x[-1] + (x[-1] - mid[-1])]])


def _legend(fig, ctrls, y=1.0, ncol=4):
    h = [Line2D([0], [0], color=STYLE[c][0], ls=STYLE[c][1], lw=STYLE[c][2],
                label=STYLE[c][3]) for c in ctrls]
    fig.legend(handles=h, loc="lower center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, y), fontsize=7, handlelength=2.6, columnspacing=1.4)


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fig_green_split(out: Path):
    # FT1 is a constant split (one flat colour), so it is left out: 2 x 3 panels.
    ctrls = [c for c in FIG_CTRLS if c != "FT-paper" and len(A.sel("B1", ctrl=c, demand=1.0))]
    piv = {c: _step(c, 1.0)[0].pivot_table(index="tau", columns="day", values="phi2")
           for c in ctrls}
    vmax = max(float(p.values.max()) for p in piv.values())
    w = text_w()
    fig, axes = plt.subplots(2, 3, figsize=(w, 0.62 * w), sharex=True, sharey=True,
                             layout="constrained")
    im = None
    for ax, c in zip(axes.flat, ctrls):
        p = piv[c]
        im = ax.pcolormesh(_edges(p.columns.to_numpy()), _edges(p.index.to_numpy()), p.values,
                           cmap="viridis", vmin=0.0, vmax=vmax, shading="flat",
                           rasterized=True)
        ax.set_box_aspect(1)
        ax.set_title(STYLE[c][3], fontsize=8)
    for ax in axes.flat[len(ctrls):]:
        ax.set_visible(False)
    for j in range(axes.shape[1]):  # the lowest visible panel of each column labels the day axis
        col = [ax for ax in axes[:, j] if ax.get_visible()]
        col[-1].tick_params(labelbottom=True)
        col[-1].set_xlabel("day")
    for ax in axes[:, 0]:
        ax.set_ylabel("time of day [min]")
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02, label=r"green split $\phi_2$")
    _save(fig, out, "green_split_controllers")


def _identical_across(name: str, ctrls: list[str], dms: list[float]) -> bool:
    """True when the last-day queue on this link is the same for every controller,
    so the panel shows one neutral line. The step frames hold the detector
    readings (true queue + noise, floored at 0); on the bypass the true queue is
    zero, so what remains is the seed's noise stream, shared by all controllers."""
    for dm in dms:
        ref = None
        for c in ctrls:
            runs = _step(c, dm)
            if not runs:
                continue
            st = runs[0]
            v = st[st.day == st.day.max()].sort_values("tau")[name].to_numpy()
            if ref is None:
                ref = v
            elif v.shape != ref.shape or not np.allclose(v, ref):
                return False
    return True


BAR_CTRLS = ["PI", "RF-tuned", "MP", "RW-tuned", "AC"]   # FT1/FT2 are off-scale: tables only


def _ctrl_changes(dm: float):
    """Seed-paired change of each benchmark against AIF at demand ``dm``."""
    df = A.sel("B1", demand=dm)
    df = df[df.ctrl.isin(BAR_CTRLS + ["AIF"])]
    vals = df[["ctrl", "seed", *QUANTITIES]].rename(columns={"ctrl": "group", "seed": "pair"})
    return paired_change(vals, "AIF")


def _short(c: str) -> str:
    return STYLE[c][3]


def fig_within_day(out: Path):
    dms = [d for d in DEMANDS if d in set(A.sel("B1").demand)]
    ctrls = [c for c in FIG_CTRLS if len(A.sel("B1", ctrl=c))]
    store = A.link_storage()
    # The bypass L5 never queues (its capacity exceeds the A-B demand), so its
    # panel would show only detector noise; the text states this instead.
    links = [("L2", 2, r"$L_2$ (A–B intersection)"), ("L6", 6, r"$L_6$ (C–D approach)")]
    same = {name for name, _, _ in links if _identical_across(name, ctrls, dms)}
    w = text_w()
    fig = plt.figure(figsize=(w, (0.14 + 0.25 * (len(links) + 1.15)) * w))
    gs = fig.add_gridspec(len(links) + 1, len(dms), height_ratios=[1] * len(links) + [1.15])
    axes = np.empty((len(links), len(dms)), dtype=object)
    for i in range(len(links)):
        for j in range(len(dms)):
            axes[i, j] = fig.add_subplot(gs[i, j], sharex=axes[0, 0] if (i or j) else None,
                                         sharey=axes[i, 0] if j else None)
    bars = [fig.add_subplot(gs[len(links), j]) for j in range(len(dms))]
    for j, dm in enumerate(dms):
        for c in ctrls:
            runs = _step(c, dm)
            if not runs:
                continue
            st = runs[0]
            dd = st[st.day == st.day.max()].sort_values("tau")
            col, ls, lw, _ = STYLE[c]
            for i, (name, _, _) in enumerate(links):
                if name in same:   # identical under every controller: one neutral line
                    continue
                axes[i, j].plot(dd.tau, dd[name], color=col, ls=ls, lw=lw,
                                zorder=3 if c == "AIF" else 2)
            for i, (name, _, _) in enumerate(links):
                if name in same and c == ctrls[0]:
                    axes[i, j].plot(dd.tau, dd[name], color="#444444", lw=0.9)
                    axes[i, j].text(0.97, 0.95, "detector noise only (true queue 0),\nsame for all controllers", fontsize=5.5,
                                    color="#444444", ha="right", va="top",
                                    transform=axes[i, j].transAxes)
        axes[0, j].set_title(f"demand ×{dm:.1f}", fontsize=8)
        axes[-1, j].set_xlabel("time of day [min]")
        draw_change_bars(bars[j], _ctrl_changes(dm), groups=BAR_CTRLS,
                         labels={c: _short(c) for c in BAR_CTRLS}, legend=False,
                         fontsize=5.5)
        bars[j].tick_params(axis="x", length=0, pad=1.5)
    for i, (name, lid, lab) in enumerate(links):
        if name in same:   # headroom so the note clears the noise spikes
            lo, hi = axes[i, 0].get_ylim()
            axes[i, 0].set_ylim(lo, lo + 1.6 * (hi - lo))
        axes[i, 0].set_ylabel(f"{lab}\nqueue [veh]", fontsize=7)
        top = max(ax.get_ylim()[1] for ax in axes[i])
        if store[lid] < top:
            for ax in axes[i]:
                ax.axhline(store[lid], color="#b3261e", lw=0.7, ls=":", zorder=1)
            axes[i, 0].text(5, store[lid], "storage", color="#b3261e", fontsize=5.5,
                            ha="left", va="bottom")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 300)
    for ax in axes[:-1].flat:
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in axes[:, 1:].flat:
        plt.setp(ax.get_yticklabels(), visible=False)
    lo = min(b.get_ylim()[0] for b in bars)
    hi = max(b.get_ylim()[1] for b in bars)
    for j, b in enumerate(bars):
        b.set_ylim(lo, hi)
        if j:
            plt.setp(b.get_yticklabels(), visible=False)
    bars[0].set_ylabel("change vs AIF [%]", fontsize=7)
    light_borders(list(axes.flat) + bars)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    _legend(fig, ctrls, y=0.935)
    _bar_legend(fig, y=0.0)
    _save(fig, out, "within_day_queue_controllers")


def fig_comparison(out: Path):
    ctrls = [c for c in FIG_CTRLS if len(A.sel("B1", ctrl=c, demand=1.0))]
    w = text_w()
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, 0.40 * w))
    for c in ctrls:
        runs = _step(c, 1.0, seed=None)
        cost = np.mean([st.groupby("day").SC.first().to_numpy() for st in runs], axis=0)
        days = np.arange(len(cost))
        col, ls, lw, _ = STYLE[c]
        a.plot(days, cost / 1e3, color=col, ls=ls, lw=lw, zorder=3 if c == "AIF" else 2)
    a.set_ylabel("system cost [k veh-min]")
    a.set_yscale("log")
    a.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("day")
    a.grid(alpha=0.25, which="both")
    panel_label(a, "a")
    draw_change_bars(b, _ctrl_changes(1.0), groups=BAR_CTRLS,
                     labels={c: _short(c) for c in BAR_CTRLS}, legend=False)
    b.set_ylabel("change vs AIF [%]")
    panel_label(b, "b")
    light_borders([a, b])
    fig.tight_layout(rect=(0, 0.06, 1, 0.88))
    _legend(fig, ctrls, y=0.88, ncol=8)
    _bar_legend(fig, y=0.0)
    _save(fig, out, "controller_comparison")


def _bar_legend(fig, y: float):
    from matplotlib.patches import Patch
    from aif_traffic.plotting.change import QUANTITY_COLOURS, QUANTITY_HATCH, QUANTITY_LABELS
    h = [Patch(facecolor=QUANTITY_COLOURS[q], hatch=QUANTITY_HATCH[q], edgecolor="white",
               label=QUANTITY_LABELS[q]) for q in QUANTITIES]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, y))


INFO_SETTINGS = ["BL", "CG", "SN", "CG+SN", "RT", "RT+SN"]   # RT is shown as LC
INFO_LABEL = {"RT": "LC", "RT+SN": "LC+SN"}


def _info_rows():
    df = A.sel("I6")
    df = df.assign(setting=df.label.str.split("|").str[1])
    return df[df.setting.isin(INFO_SETTINGS)]


def fig_communication(out: Path, n_last: int = 30):
    df = _info_rows()
    present = [s for s in INFO_SETTINGS if (df.setting == s).any()]
    w = text_w()
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, 0.42 * w),
                               gridspec_kw={"width_ratios": [1.15, 1]})
    for s in present:
        keys = df[df.setting == s].key
        cost = np.mean([A.run(k)["step"].groupby("day").SC.first().to_numpy() for k in keys],
                       axis=0)
        lab = INFO_LABEL.get(s, s)
        a.plot(np.arange(len(cost)), cost / 1e3, color=comm_colour(lab), ls=comm_linestyle(lab),
               lw=1.6 if s == "BL" else 1.0, label=comm_label(lab))
    last = len(cost) - 1
    a.axvspan(last - n_last + 1, last, color="0.5", alpha=0.10, lw=0, zorder=0)
    a.set_xlabel("day")
    a.set_ylabel("system cost [k veh-min]")
    a.grid(alpha=0.25)
    panel_label(a, "a")
    vals = df[["setting", "seed", *QUANTITIES]].rename(columns={"setting": "group", "seed": "pair"})
    ch = paired_change(vals, "BL")
    groups = [s for s in present if s != "BL"]
    draw_change_bars(b, ch, groups=groups, labels={s: INFO_LABEL.get(s, s) for s in groups},
                     legend=False)
    b.set_ylabel("change vs BL [%]")
    panel_label(b, "b")
    light_borders([a, b])
    h, l = a.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 0.84))
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0))
    _bar_legend(fig, y=0.0)
    _save(fig, out, "communication_cost")


def _check_daily_cost_units():
    """The daily cost in the figure must match the table's steady-state cost."""
    st = _step("AIF", 1.0)[0]
    daily = st.groupby("day").SC.first()
    tab = float(A.sel("B1", ctrl="AIF", demand=1.0).query("seed == @SEED").SC.iloc[0])
    late = float(daily.iloc[-30:].mean())
    assert abs(late / tab - 1) < 1e-6, (late, tab)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    A.QUICK = a.quick
    out = OUT / "quick" if a.quick else OUT
    apply_style("paper")
    if not a.quick:
        _check_daily_cost_units()
    fig_green_split(out)
    fig_within_day(out)
    fig_comparison(out)
    if len(A.sel("I6")) and all(A.has_run(k) for k in _info_rows().key):
        fig_communication(out)
    print("wrote figures to", out)


if __name__ == "__main__":
    main()
