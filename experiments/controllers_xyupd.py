"""Section 5.5 benchmark figures (Figures 10 to 12), restyled.

Usage (from the repo root)::

    uv run python experiments/controllers_xyupd.py --workers 12   # runs + data + figures
    uv run python experiments/controllers_xyupd.py --plot-only    # figures from saved data

Same runs as ``paper_figures.py`` (the B1 benchmark runs of ``run_experiments.py``;
the configs reproduce the cache keys of ``results/summary.csv``), so only the
style changes:

* ``controller_comparison_xyupd.pdf`` (Figure 10): (a) daily system cost, mean
  over the ten seeds at nominal demand; (b) change against AIF, Morandi bars.
* ``green_split_controllers_xyupd.pdf`` (Figure 11): green split phi_2 heatmaps,
  six panels in one row, ``coolwarm`` colour map, seed 42, nominal demand.
* ``within_day_queue_controllers_xyupd.pdf`` (Figure 12): last-day queues on L2
  and L6 at four demand levels (seed 42), and a row of Morandi change bars.

The full run needs 121 simulations: every plotted controller on the ten seeds at
nominal demand (Figure 10a) and seed 42 at the other three demand levels
(Figure 12). The bars and the tables come from ``results/summary.csv``, as before.
The extracted series are saved to ``paper/controllers_xyupd_data.pkl.gz`` so that
``--plot-only`` redraws the figures in seconds on any machine (Arial on a Mac).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import communication_xyupd as C  # noqa: E402  (Arial set-up, Morandi bar colours)
import lib  # noqa: E402
import paper_figures as PF  # noqa: E402  (controller line styles, link storage)
import run_experiments as R  # noqa: E402
from aif_traffic.plotting import apply_style  # noqa: E402
from aif_traffic.plotting.change import QUANTITIES, paired_change  # noqa: E402
from aif_traffic.plotting.primitives import light_borders, panel_label  # noqa: E402
from aif_traffic.plotting.style import text_w  # noqa: E402

OUT = HERE / "paper"
SUFFIX = "_xyupd"
SEED = 42
DEMANDS = [0.8, 1.0, 1.2, 1.4]
FIG_CTRLS = PF.FIG_CTRLS            # FT1, PI, RF*, MP, RW*, AC, AIF
BAR_CTRLS = PF.BAR_CTRLS            # PI, RF*, MP, RW*, AC (FT plans are off-scale)
HEAT_CTRLS = [c for c in FIG_CTRLS if c != "FT-paper"]
STYLE = dict(PF.STYLE)
STYLE.update({   # the controllers that appear only in the tables until now
    "FT-0.28": ("#6E6E6E", (0, (2.5, 1.5)), 1.0, "FT2"),
    "FT-0.65": ("#A8A8A8", (0, (1, 1, 3, 1)), 1.0, "FT3"),
    "RF-paper": ("#7FB4D9", (0, (1, 1.5)), 1.0, "RF"),
})
STYLE["AIF-20"] = STYLE["AIF"]   # AIF with a 20-min prediction horizon, drawn as AIF
AIF20 = {"type": "aif", "horizon_min": 20}
# Figure 10 shows every controller of Table 4.
FIG10_CTRLS = ["FT-paper", "FT-0.28", "FT-0.65", "PI", "RF-paper", "RF-tuned", "MP",
               "RW-tuned", "AC", "AIF"]
FIG10_BARS = [c for c in FIG10_CTRLS if c != "PI" and not c.startswith("FT")]   # vs PI; no fixed-time bars
BAR_REF = "PI"
PHI_MIN, PHI_MAX = 0.1, 0.8     # feasible green split [phi_min, phi_sat - phi_min]


def short(c: str) -> str:
    return STYLE[c][3]


def data_path() -> Path:
    return OUT / f"controllers{SUFFIX}_data.pkl.gz"


# ------------------------------------------------------------------ runs
def build_cfgs(S) -> dict[tuple[str, float, int], dict]:
    """{(controller, demand, seed): cfg}, as in run_experiments.b_entries (B1)."""
    ch = json.loads((R.RESULTS / "chosen.json").read_text())
    lib.AIF_KAPPA = float(ch["kappa"]["kappa"])
    tuned = {float(k): v for k, v in ch["tuned"].items()}
    out = {}
    for dm in DEMANDS:
        r = R.roster(tuned[dm])
        ctrls = FIG10_CTRLS if dm == 1.0 else FIG_CTRLS
        seeds = S.s10 if dm == 1.0 else [SEED]
        for c in ctrls:
            for sd in seeds:
                out[(c, dm, sd)] = S.cfg(controller=r[c], demand_scale=dm, seed=sd)
    for sd in S.s10:   # AIF with the 20-min horizon (horizon_xyupd.py), nominal demand
        out[("AIF-20", 1.0, sd)] = S.cfg(controller=AIF20, demand_scale=1.0, seed=sd)
    return out


def export(workers: int) -> None:
    S = R.Scale(False)
    cfgs = build_cfgs(S)
    lib.run_cfgs(list(cfgs.values()), workers, "B1 benchmark figures")
    cost, phi2, lastday, check = {}, {}, {}, []
    summ = pd.read_csv(R.RESULTS / "summary.csv")[["key", "SC"]]
    for (c, dm, sd), cfg in cfgs.items():
        st = lib.load(cfg)["step"]
        daily = st.groupby("day").SC.first()
        if dm == 1.0:
            cost.setdefault(c, {})[sd] = daily.to_numpy()
            if sd == SEED and (c in HEAT_CTRLS or c == "AIF-20"):
                phi2[c] = st.pivot_table(index="tau", columns="day", values="phi2")
        if sd == SEED and c in FIG_CTRLS:
            d = st[st.day == st.day.max()].sort_values("tau")
            lastday[(c, dm)] = d[["tau", "L2", "L6"]].reset_index(drop=True)
        ref = summ[summ.key == lib.cfg_key(cfg)]
        mine = float(daily.tail(lib.WINDOW).mean())
        check.append({"ctrl": c, "demand": dm, "seed": sd, "SC_rerun": mine,
                      "SC_paper": float(ref.SC.iloc[0]) if len(ref) else np.nan})
    report_check(pd.DataFrame(check))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"cost": cost, "phi2": phi2, "lastday": lastday}, data_path(),
                 compression="gzip")
    print("wrote", data_path())


def report_check(chk: pd.DataFrame) -> None:
    """Compare every re-run with the run behind the paper (results/summary.csv).

    The steady-state cost (mean of the last 30 days) of each re-run is set against
    the value recorded when the paper's figures and tables were made. Identical
    code and inputs give identical numbers; a different CPU or BLAS can change the
    last digits and, through the travellers' sampled route choices, let a run
    drift slightly. The full comparison is written to controllers_xyupd_check.csv.
    """
    chk = chk.assign(rel_pct=100 * (chk.SC_rerun / chk.SC_paper - 1))
    OUT.mkdir(parents=True, exist_ok=True)
    chk.to_csv(OUT / f"controllers{SUFFIX}_check.csv", index=False, float_format="%.6g")
    missing = int(chk.SC_paper.isna().sum())
    exact = int((chk.rel_pct.abs() < 1e-4).sum())
    print(f"check vs summary.csv: {len(chk)} runs, {exact} identical to the paper's runs, "
          f"max |difference| {chk.rel_pct.abs().max():.3f}%"
          + (f", {missing} runs not found in summary.csv" if missing else ""))
    by = chk.groupby(["ctrl", "demand"]).rel_pct.agg(lambda x: float(x.abs().max()))
    off = by[by >= 1e-4]
    if len(off):
        print("runs that differ (max |difference| per controller and demand, %):")
        print(off.round(3).to_string())
    else:
        print("REPRODUCED: every re-run matches the paper's run exactly.")


# ---------------------------------------------------------------- figures
def ctrl_changes(dm: float, groups: list[str] | None = None, ref: str = "AIF") -> pd.DataFrame:
    """Seed-paired change of each controller against ``ref`` (from summary.csv)."""
    groups = groups or BAR_CTRLS
    df = A.sel("B1", demand=dm)
    df = df[df.ctrl.isin(groups + [ref])]
    vals = df[["ctrl", "seed", *QUANTITIES]].rename(columns={"ctrl": "group", "seed": "pair"})
    return paired_change(vals, ref)


def change_bars(ax, ch: pd.DataFrame, fontsize: float = 7.0,
                groups: list[str] | None = None) -> None:
    groups = groups or BAR_CTRLS
    nq = len(QUANTITIES)
    width = 0.8 / nq
    x = np.arange(len(groups))
    for j, q in enumerate(QUANTITIES):
        sub = ch[ch.quantity == q].set_index("group").reindex(groups)
        pos = x + (j - (nq - 1) / 2) * width
        err = np.vstack([sub["mean"] - sub["lo"], sub["hi"] - sub["mean"]])
        ax.bar(pos, sub["mean"], width=width * 0.9, color=C.BAR_COLOURS[q],
               edgecolor="none", zorder=2)
        ax.errorbar(pos, sub["mean"], yerr=err, fmt="none", ecolor=C.ERR_COLOUR,
                    elinewidth=0.7, capsize=1.4, zorder=3)
    ax.axhline(0.0, color=C.ERR_COLOUR, lw=0.7, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([short(c) for c in groups], fontsize=fontsize)
    ax.grid(alpha=0.25, axis="y")
    ax.set_axisbelow(True)


def bar_legend(fig, y: float) -> None:
    fig.legend(handles=C._bar_handles(), loc="lower center", ncol=3, frameon=False,
               fontsize=7, bbox_to_anchor=(0.5, y))


def fig_comparison(data: dict) -> None:
    ctrls = [c for c in FIG_CTRLS if c in data["cost"]]
    w = text_w()
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, 0.42 * w))
    for c in ctrls:
        cost = np.mean(list(data["cost"][c].values()), axis=0)
        col, ls, lw, _ = STYLE[c]
        a.plot(np.arange(len(cost)), cost / 1e3, color=col, ls=ls, lw=lw,
               zorder=3 if c == "AIF" else 2)
    a.set_ylabel("system cost [k veh-min]")
    a.set_yscale("log")
    a.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.xaxis.set_major_locator(MultipleLocator(20))
    a.set_xlim(0, len(cost) - 1)
    a.set_xlabel("day")
    a.grid(alpha=0.25, which="both")
    change_bars(b, ctrl_changes(1.0))
    b.set_ylabel("Relative change to AIF (%)")
    panel_label(a, "a")
    panel_label(b, "b")
    light_borders([a, b])
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    PF._legend(fig, ctrls, y=0.88, ncol=7)
    bar_legend(fig, 0.0)
    C._save(fig, OUT, "controller_comparison" + tag + SUFFIX)


def fig_green_split(data: dict, aif: str = "AIF", tag: str = "") -> None:
    """Six heatmaps in one row, with the same geometry as Figure 6
    (plot_route_choice_heatmaps): tall panels, shared axes, one colour bar."""
    piv = data["phi2"]
    ctrls = [aif if c == "AIF" else c for c in HEAT_CTRLS]
    ctrls = [c for c in ctrls if c in piv]
    vmin, vmax = PHI_MIN, PHI_MAX   # the feasible split range, shared by all controllers
    w = text_w()
    fig, axes = plt.subplots(1, len(ctrls), figsize=(w, 0.30 * w), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[0]
    im = None
    for ax, c in zip(axes, ctrls):
        p = piv[c]
        im = ax.pcolormesh(PF._edges(p.columns.to_numpy()), PF._edges(p.index.to_numpy()),
                           p.values, cmap="coolwarm", vmin=vmin, vmax=vmax, shading="flat",
                           edgecolors="face", linewidth=0.0, rasterized=True)
        ax.set_title(short(c), fontsize=8)
        ax.set_xlabel("day")
        ax.xaxis.set_major_locator(MultipleLocator(50))
        ax.yaxis.set_major_locator(MultipleLocator(50))
    axes[0].set_ylabel("time of day [min]")
    fig.colorbar(im, ax=list(axes), pad=0.02, fraction=0.046, label=r"green split $\phi_2$")
    C._save(fig, OUT, "green_split_controllers" + tag + SUFFIX)


def fig_within_day(data: dict) -> None:
    lastday = data["lastday"]
    dms = [d for d in DEMANDS if any(k[1] == d for k in lastday)]
    ctrls = [c for c in FIG_CTRLS if any(k[0] == c for k in lastday)]
    store = A.link_storage()
    links = [("L2", 2, r"$L_2$ (A–B intersection)"), ("L6", 6, r"$L_6$ (C–D approach)")]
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
            if (c, dm) not in lastday:
                continue
            dd = lastday[(c, dm)]
            col, ls, lw, _ = STYLE[c]
            for i, (name, _, _) in enumerate(links):
                axes[i, j].plot(dd.tau, dd[name], color=col, ls=ls, lw=lw,
                                zorder=3 if c == "AIF" else 2)
        axes[0, j].set_title(f"demand ×{dm:.1f}", fontsize=8)
        axes[-1, j].set_xlabel("time of day [min]")
        change_bars(bars[j], ctrl_changes(dm), fontsize=5.5)
        bars[j].tick_params(axis="x", length=0, pad=1.5)
    for i, (name, lid, lab_) in enumerate(links):
        axes[i, 0].set_ylabel(f"{lab_}\nqueue [veh]", fontsize=7)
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
    bars[0].set_ylabel("Relative change\nto AIF (%)", fontsize=7)
    light_borders(list(axes.flat) + bars)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    PF._legend(fig, ctrls, y=0.935)
    bar_legend(fig, 0.0)
    C._save(fig, OUT, "within_day_queue_controllers" + SUFFIX)


def fig_combined(data: dict) -> None:
    """Figure 10: (a) daily system cost at nominal demand for every controller of
    Table 4 (FT1-FT3 included); (b)-(e) change against AIF at the four demand levels
    for PI and the adaptive benchmarks (no fixed-time plans), on a shared linear axis."""
    ctrls = [c for c in FIG10_CTRLS if c in data["cost"]]
    w = text_w()
    fig = plt.figure(figsize=(w, 0.68 * w))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95], hspace=0.42, wspace=0.12)
    a = fig.add_subplot(gs[0, :])
    n_days = 0
    for c in ctrls:
        cost = np.mean(list(data["cost"][c].values()), axis=0)
        n_days = len(cost)
        col, ls, lw, _ = STYLE[c]
        a.plot(np.arange(n_days), cost / 1e3, color=col, ls=ls, lw=lw,
               zorder=3 if c == "AIF" else 2, label=short(c))
    a.axvspan(n_days - lib.WINDOW, n_days - 1, color="0.5", alpha=0.10, lw=0, zorder=0)
    a.set_yscale("log")
    a.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.xaxis.set_major_locator(MultipleLocator(20))
    a.set_xlim(0, n_days - 1)
    a.set_ylim(top=1200)   # headroom above FT3 (about 790 k veh-min)
    a.set_xlabel("day")
    a.set_ylabel("system cost [k veh-min]")
    a.grid(alpha=0.25, which="both")
    panel_label(a, "a", x=0.012)
    bars = [fig.add_subplot(gs[1, j]) for j in range(len(DEMANDS))]
    for j, (ax, dm) in enumerate(zip(bars, DEMANDS)):
        change_bars(ax, ctrl_changes(dm, FIG10_BARS, BAR_REF), fontsize=6, groups=FIG10_BARS)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_title(f"demand ×{dm:.1f}", fontsize=8)
        panel_label(ax, "bcde"[j], fontsize=8)
    lo = min(b.get_ylim()[0] for b in bars)
    hi = max(b.get_ylim()[1] for b in bars)
    for j, ax in enumerate(bars):
        ax.set_ylim(lo, hi * 1.08)
        if j:
            plt.setp(ax.get_yticklabels(), visible=False)
    bars[0].set_ylabel("Relative change\nto PI (%)")
    light_borders([a] + bars)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.875, bottom=0.10)
    h, lbl = a.get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=5, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.885), handlelength=2.6, columnspacing=1.4)
    bar_legend(fig, 0.0)
    C._save(fig, OUT, "controller_comparison_combined" + SUFFIX)


def fig_cost_only(data: dict, aif: str = "AIF", tag: str = "") -> None:
    """Figure 10 (single panel): daily system cost at nominal demand, mean over the
    ten seeds, log scale, for the controllers of Table 4 (untuned RF left out)."""
    ctrls = [aif if c == "AIF" else c for c in FIG10_CTRLS if c != "RF-paper"]
    ctrls = [c for c in ctrls if c in data["cost"]]
    w = text_w()
    fig, a = plt.subplots(figsize=(w, 0.42 * w))
    n_days = 0
    for c in ctrls:
        cost = np.mean(list(data["cost"][c].values()), axis=0)
        n_days = len(cost)
        col, ls, lw, _ = STYLE[c]
        a.plot(np.arange(n_days), cost / 1e3, color=col, ls=ls, lw=lw,
               zorder=3 if c.startswith("AIF") else 2, label=short(c))
    a.axvspan(n_days - lib.WINDOW, n_days - 1, color="0.5", alpha=0.10, lw=0, zorder=0)
    a.set_yscale("log")
    a.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.xaxis.set_major_locator(MultipleLocator(20))
    a.set_xlim(0, n_days - 1)
    a.set_ylim(top=1200)
    a.set_xlabel("day")
    a.set_ylabel("system cost [k veh-min]")
    a.grid(alpha=0.25, which="both")
    light_borders([a])
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    h, lbl = a.get_legend_handles_labels()
    fig.legend(h, lbl, loc="upper center", ncol=len(ctrls), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.1)
    C._save(fig, OUT, "controller_comparison" + tag + SUFFIX)


def fig_queues_only(data: dict, with_ft1: bool) -> None:
    """Appendix figure: last-day queues on L2 and L6 at four demand levels
    (seed 42), without the bar row; FT1 optional (it dominates the L6 scale)."""
    lastday = data["lastday"]
    ctrls = [c for c in FIG_CTRLS if any(k[0] == c for k in lastday)
             and (with_ft1 or c != "FT-paper")]
    store = A.link_storage()
    links = [("L2", 2, r"$L_2$ (A–B intersection)"), ("L6", 6, r"$L_6$ (C–D approach)")]
    w = text_w()
    fig, axes = plt.subplots(2, len(DEMANDS), figsize=(w, 0.56 * w), sharex=True,
                             sharey="row")
    for j, dm in enumerate(DEMANDS):
        for c in ctrls:
            if (c, dm) not in lastday:
                continue
            dd = lastday[(c, dm)]
            col, ls, lw, _ = STYLE[c]
            for i, (name, _, _) in enumerate(links):
                axes[i, j].plot(dd.tau, dd[name], color=col, ls=ls, lw=lw,
                                zorder=3 if c == "AIF" else 2)
        axes[0, j].set_title(f"demand ×{dm:.1f}", fontsize=8)
        axes[-1, j].set_xlabel("time of day [min]")
    for i, (name, lid, lab_) in enumerate(links):
        axes[i, 0].set_ylabel(f"{lab_}\nqueue [veh]", fontsize=7)
        top = axes[i, 0].get_ylim()[1]
        if store[lid] < top:
            for ax in axes[i]:
                ax.axhline(store[lid], color="#b3261e", lw=0.7, ls=":", zorder=1)
            axes[i, 0].text(5, store[lid], "storage", color="#b3261e", fontsize=5.5,
                            ha="left", va="bottom")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 300)
        ax.xaxis.set_major_locator(MultipleLocator(100))
    light_borders(list(axes.flat))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    PF._legend(fig, ctrls, y=0.905, ncol=len(ctrls))
    name = "within_day_queue_controllers_only" + ("_FT1" if with_ft1 else "")
    C._save(fig, OUT, name + SUFFIX)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the figures from the saved data file; no simulation runs")
    a = ap.parse_args()
    if not a.plot_only:
        export(a.workers)
    data = pd.read_pickle(data_path(), compression="gzip")
    apply_style("paper")
    C.use_arial()
    fig_cost_only(data)                  # Figure 9 (daily cost), default AIF (10 min)
    if "AIF-20" in data["cost"]:
        fig_cost_only(data, aif="AIF-20", tag="_AIF20")      # same with AIF at 20 min
    if "AIF-20" in data["phi2"]:
        fig_green_split(data, aif="AIF-20", tag="_AIF20")    # Figure 10 with AIF at 20 min
    fig_combined(data)                   # Figure 10 with bars (kept for reference)
    fig_green_split(data)                # Figure 11
    fig_queues_only(data, with_ft1=False)  # Figure B.1, adaptive controllers and PI
    fig_queues_only(data, with_ft1=True)   # Figure B.1 variant with FT1


if __name__ == "__main__":
    main()
