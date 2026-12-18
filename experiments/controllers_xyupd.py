"""Section 5.5 benchmark figures (Figures 9, 10 and D.1) and the data behind them.

Usage (from the repo root)::

    uv run python experiments/controllers_xyupd.py --workers 12   # runs + data + figures
    uv run python experiments/controllers_xyupd.py --plot-only    # figures from saved data

``scripts/export_paper_figures.py`` calls this script's :func:`make_figures`
together with the other paper figures. The runs are the B1 benchmark runs of
``run_experiments.py`` (the configs reproduce the cache keys of
``results/summary.csv``) plus AIF with a 20-min prediction horizon (AIF-20, as in
``horizon_xyupd.py``). The figures go to ``paper_figures/`` under the file names
the manuscript uses:

* ``controller_comparison_AIF20_xyupd.pdf`` (Figure 9): daily system cost, mean
  over the ten seeds at nominal demand, AIF with the 20-min horizon; linear scale,
  with FT1 and FT3 (far above the axis) in a key with their level.
* ``green_split_controllers_AIF20_xyupd.pdf`` (Figure 10): green split phi_2
  heatmaps, six panels in one row, ``coolwarm`` colour map, seed 42, nominal
  demand, AIF with the 20-min horizon.
* ``within_day_queue_controllers_only_xyupd.pdf`` (Figure D.1): last-day queues on
  L2 and L6 at four demand levels (seed 42), PI and the adaptive controllers
  (AIF with its default 10-min horizon).

The full run needs 131 simulations: every controller of Table 4 on the ten seeds
at nominal demand, AIF-20 on the ten seeds, and seed 42 at the other three demand
levels. The extracted series are saved to ``paper/controllers_xyupd_data.pkl.gz``,
so that ``--plot-only`` redraws the figures in seconds on any machine (Arial on a
Mac). The notebook of Section 5.5 shows the same data
(``aif_traffic.benchmark_data``).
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import communication_xyupd as C  # noqa: E402  (Arial set-up, Morandi bar colours)
import lib  # noqa: E402
import run_experiments as R  # noqa: E402
from aif_traffic.plotting import apply_style  # noqa: E402
from aif_traffic.plotting.primitives import light_borders  # noqa: E402
from aif_traffic.plotting.style import text_w  # noqa: E402

OUT = HERE / "paper"
FIG_OUT = HERE.parent / "paper_figures"
SUFFIX = "_xyupd"
SEED = 42
DEMANDS = [0.8, 1.0, 1.2, 1.4]
# Okabe-Ito colours; the line style is a second cue, so no pair relies on colour alone.
FIG_CTRLS = ["FT-paper", "PI", "RF-tuned", "MP", "RW-tuned", "AC", "AIF"]
HEAT_CTRLS = [c for c in FIG_CTRLS if c != "FT-paper"]
STYLE = {  # colour, line style, line width, label
    "FT-paper": ("#000000", (0, (1, 1.2)), 1.0, "FT1"),
    "PI": ("#D55E00", (0, (5, 1.5)), 1.0, "PI*"),
    "RF-tuned": ("#0072B2", "-.", 1.0, "RF*"),
    "MP": ("#56B4E9", (0, (2, 1, 0.6, 1)), 1.0, "MP"),
    "RW-tuned": ("#CC79A7", (0, (4, 1, 1, 1, 1, 1)), 1.0, "RW*"),
    "AC": ("#E69F00", "--", 1.0, "AC"),
    "AIF": ("#009E73", "-", 1.7, "AIF"),
}
STYLE.update({   # the controllers that appear in Figure 9 and the tables only
    "FT-0.28": ("#6E6E6E", (0, (2.5, 1.5)), 1.0, "FT2"),
    "FT-0.65": ("#A8A8A8", (0, (1, 1, 3, 1)), 1.0, "FT3"),
    "RF-paper": ("#7FB4D9", (0, (1, 1.5)), 1.0, "RF"),
})
STYLE["AIF-20"] = STYLE["AIF"]   # AIF with a 20-min prediction horizon, drawn as AIF
AIF20 = {"type": "aif", "horizon_min": 20}
# Figure 10 shows every controller of Table 4.
FIG10_CTRLS = ["FT-paper", "FT-0.28", "FT-0.65", "PI", "RF-paper", "RF-tuned", "MP",
               "RW-tuned", "AC", "AIF"]
PHI_MIN, PHI_MAX = 0.1, 0.8     # feasible green split [phi_min, phi_sat - phi_min]


def short(c: str) -> str:
    return STYLE[c][3]


def _edges(x: np.ndarray) -> np.ndarray:
    """Cell edges for pcolormesh from cell centres."""
    x = np.asarray(x, float)
    mid = (x[1:] + x[:-1]) / 2
    return np.concatenate([[x[0] - (mid[0] - x[0])], mid, [x[-1] + (x[-1] - mid[-1])]])


def _legend(fig, ctrls, y=1.0, ncol=4):
    h = [Line2D([0], [0], color=STYLE[c][0], ls=STYLE[c][1], lw=STYLE[c][2],
                label=STYLE[c][3]) for c in ctrls]
    fig.legend(handles=h, loc="lower center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, y), fontsize=7, handlelength=2.6, columnspacing=1.4)


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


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
def fig_green_split(data: dict, out: Path, aif: str = "AIF-20") -> None:
    """Figure 10: six heatmaps in one row, with the same geometry as Figure 6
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
        im = ax.pcolormesh(_edges(p.columns.to_numpy()), _edges(p.index.to_numpy()),
                           p.values, cmap="coolwarm", vmin=vmin, vmax=vmax, shading="flat",
                           edgecolors="face", linewidth=0.0, rasterized=True)
        ax.set_title(short(c), fontsize=8)
        ax.set_xlabel("day")
        ax.xaxis.set_major_locator(MultipleLocator(50))
        ax.yaxis.set_major_locator(MultipleLocator(50))
    axes[0].set_ylabel("time of day [min]")
    fig.colorbar(im, ax=list(axes), pad=0.02, fraction=0.046, label=r"green split $\phi_2$")
    _save(fig, out, "green_split_controllers_AIF20" + SUFFIX)


# Figure 9: FT1 and FT3 cost several times more than the other controllers, so the
# axis shows the others on a linear scale and a key gives the level of these two.
COST_OFF_SCALE = ["FT-paper", "FT-0.65"]
COST_YLIM = (45, 130)                 # k veh-min


def fig_cost(data: dict, out: Path, aif: str = "AIF-20") -> None:
    """Figure 9: daily system cost at nominal demand, mean over the ten seeds, for the
    controllers of Table 4 (untuned RF left out), on a linear scale. FT1 and FT3 lie
    far above the axis; a key gives their mean cost over the last 30 days."""
    ctrls = [aif if c == "AIF" else c for c in FIG10_CTRLS if c != "RF-paper"]
    ctrls = [c for c in ctrls if c in data["cost"]]
    mean = {c: np.mean(list(data["cost"][c].values()), axis=0) / 1e3 for c in ctrls}
    n_days = len(mean[ctrls[0]])

    def handle(c, label=None):
        col, ls, lw, _ = STYLE[c]
        return Line2D([0], [0], color=col, ls=ls, lw=lw, label=label or short(c))

    w = text_w()
    fig, a = plt.subplots(figsize=(w, 0.42 * w))
    for c in ctrls:
        if c in COST_OFF_SCALE:
            continue
        col, ls, lw, _ = STYLE[c]
        a.plot(np.arange(n_days), mean[c], color=col, ls=ls, lw=lw,
               zorder=3 if c.startswith("AIF") else 2)
    a.axvspan(n_days - lib.WINDOW, n_days - 1, color="0.5", alpha=0.10, lw=0, zorder=0)
    a.xaxis.set_major_locator(MultipleLocator(20))
    a.set_xlim(0, n_days - 1)
    a.set_ylim(*COST_YLIM)
    a.set_xlabel("day")
    a.set_ylabel("system cost [k veh-min]")
    a.grid(alpha=0.25)
    off = [c for c in COST_OFF_SCALE if c in ctrls]
    key = a.legend(handles=[handle(c, f"{short(c)}: {mean[c][-lib.WINDOW:].mean():.0f}")
                            for c in off],
                   title="Off scale \u2191  [k veh-min]", title_fontsize=7, fontsize=7,
                   loc="upper right", bbox_to_anchor=(0.995, 0.985), frameon=True,
                   framealpha=1.0, edgecolor="0.6", fancybox=False, handlelength=2.6,
                   borderpad=0.5)
    key.get_frame().set_linewidth(0.6)
    key._legend_box.align = "left"
    light_borders([a])
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(handles=[handle(c) for c in ctrls], loc="upper center", ncol=len(ctrls),
               frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0), handlelength=2.4,
               columnspacing=1.1)
    _save(fig, out, "controller_comparison_AIF20" + SUFFIX)


def fig_queues(data: dict, out: Path) -> None:
    """Figure D.1: last-day queues on L2 and L6 at four demand levels (seed 42),
    PI and the adaptive controllers (FT1 left out: it dominates the L6 scale)."""
    lastday = data["lastday"]
    ctrls = [c for c in FIG_CTRLS if any(k[0] == c for k in lastday) and c != "FT-paper"]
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
    _legend(fig, ctrls, y=0.905, ncol=len(ctrls))
    _save(fig, out, "within_day_queue_controllers_only" + SUFFIX)


def make_figures(fig_out: Path = FIG_OUT, *, rerun: bool = False, workers: int = 12) -> None:
    """Figures 9, 10 and D.1 into ``fig_out``. With ``rerun`` the runs are read (and
    computed where missing) from the run cache and the data file is rewritten
    first; otherwise the figures come from the saved data."""
    if rerun:
        export(workers)
    data = pd.read_pickle(data_path(), compression="gzip")
    apply_style("paper")
    C.use_arial()
    fig_cost(data, fig_out)
    fig_green_split(data, fig_out)
    fig_queues(data, fig_out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the figures from the saved data file; no simulation runs")
    a = ap.parse_args()
    make_figures(rerun=not a.plot_only, workers=a.workers)


if __name__ == "__main__":
    main()
