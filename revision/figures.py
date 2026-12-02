"""Figures for the revision report (paper style, vector PDF).

    uv run python revision/figures.py [--quick]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402
from aif_traffic.plotting import apply_style  # noqa: E402
from aif_traffic.plotting.style import text_w  # noqa: E402
from lib import agg  # noqa: E402

OUT = Path(__file__).resolve().parent / "report" / "figures"

SET_COL = {"BL": "#666666", "CG": "#0072B2", "SN": "#D55E00", "CG+SN": "#CC79A7",
           "RT": "#009E73", "RT+SN": "#E69F00", "ALL": "#000000"}
CTRL_STYLE = {  # colour, marker, filled
    "FT-paper": ("#000000", "s", False), "FT": ("#000000", "s", True),
    "TOD": ("#777777", "D", True), "RF-paper": ("#0072B2", "^", False),
    "RF": ("#0072B2", "^", True), "MP": ("#56B4E9", "v", True),
    "WA": ("#CC79A7", "P", True), "AC": ("#E69F00", "o", True),
    "AIF": ("#009E73", "*", True),
}
CTRL_NAME = {"FT-paper": "FT (paper, 0.45)", "FT": "FT (tuned)", "TOD": "TOD-FT (tuned)",
             "RF-paper": "RF (paper gain)", "RF": "RF (tuned)", "MP": "Max-pressure",
             "WA": "Webster-adaptive", "AC": "AC", "AIF": "AIF"}


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _zero(ax):
    ax.axhline(0, color="#999999", lw=0.7, zorder=0)


# ---------------------------------------------------------------- Figure 1
def fig_info():
    w = text_w()
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, 0.36 * w),
                               gridspec_kw={"width_ratios": [1.35, 1]})
    rel = A.e1_seed_rel()
    tab = A.e1_table().set_index("setting")
    order = ["CG", "SN", "CG+SN", "RT", "RT+SN", "ALL"]
    rng = np.random.default_rng(0)
    for i, s in enumerate(order):
        r = rel[rel.setting == s].rel.values * 100
        a.scatter(i + rng.uniform(-0.12, 0.12, len(r)), r, s=7, color=SET_COL[s],
                  alpha=0.45, lw=0)
        m, c = tab.loc[s, "rel"] * 100, tab.loc[s, "rel_ci"] * 100
        a.errorbar(i + 0.25, m, yerr=c, fmt="o", ms=4, color=SET_COL[s], capsize=2, lw=1)
        a.annotate(f"{int(tab.loc[s, 'n_lower'])}/{int(tab.loc[s, 'n'])}",
                   (i + 0.1, 1.01), xycoords=("data", "axes fraction"), ha="center",
                   va="bottom", fontsize=6, color="#444444")
    _zero(a)
    a.set_xticks(range(len(order)), order)
    a.set_ylabel(r"$\Delta$ system cost vs BL (%)")
    a.set_title("(a) information setting, 10 seeds", loc="left", pad=11)

    e2 = A.e2_table()
    for st in ("CG", "SN"):
        for win, ls, off in (("d61_90", "-", 0.0), ("d31_45", "--", 0.03)):
            d = e2[(e2.setting == st) & (e2.window == win)].sort_values("N")
            x = d.N.values * (1 + off)
            b.errorbar(x, d.rel * 100, yerr=d.rel_ci * 100, color=SET_COL[st], ls=ls,
                       marker="o", ms=3, capsize=2, lw=1,
                       label=f"{st}, days {'61-90' if win == 'd61_90' else '31-45'}")
    _zero(b)
    b.set_xscale("log")
    b.set_xticks([500, 1000, 2000, 4000], ["500", "1000", "2000", "4000"])
    b.minorticks_off()
    b.set_xlabel("number of travellers")
    b.set_title("(b) population size, 5 seeds", loc="left", pad=11)
    b.legend(fontsize=6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    fig.tight_layout()
    _save(fig, "fig_info")


# ---------------------------------------------------------------- Figure 2
def fig_disruption():
    w = text_w()
    fig = plt.figure(figsize=(w, 0.62 * w))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], hspace=0.55, wspace=0.3)
    tab = A.e3_table()
    titles = {"incident": "(a) single-day incidents", "roadworks": "(b) 10-day roadworks",
              "glitch": "(c) single-day signal glitch"}
    groups = {"incident": ["event", "next", "other"], "glitch": ["event", "next", "other"],
              "roadworks": ["before", "event", "after", "late"]}
    gl = {"event": "event\ndays", "next": "day\nafter", "other": "other\ndays",
          "before": "before", "after": "10 days\nafter", "late": "late"}
    sets = ["CG", "SN", "RT", "RT+SN"]
    ax0 = None
    for j, sc in enumerate(["incident", "roadworks", "glitch"]):
        ax = fig.add_subplot(gs[0, j], sharey=ax0)
        ax0 = ax0 or ax
        t = tab[tab.scenario == sc]
        for gi, g in enumerate(groups[sc]):
            for si, s in enumerate(sets):
                r = t[(t.setting == s) & (t.group == g)]
                if r.empty:
                    continue
                x = gi + (si - 1.5) * 0.17
                ax.errorbar(x, r.rel.iloc[0] * 100, yerr=r.rel_ci.iloc[0] * 100, fmt="o",
                            ms=3, color=SET_COL[s], capsize=1.5, lw=0.9,
                            label=s if (gi == 0 and j == 0) else None)
        _zero(ax)
        ax.set_xticks(range(len(groups[sc])), [gl[g] for g in groups[sc]], fontsize=6)
        ax.set_title(titles[sc], loc="left", fontsize=7)
        if j == 0:
            ax.set_ylabel(r"$\Delta$ cost vs BL (%)")
            ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper left")
    ax = fig.add_subplot(gs[1, :])
    ser = A.e3_series("roadworks")
    for s in ["BL", "CG", "SN", "RT"]:
        d = ser[(ser.setting == s) & (ser.day >= 25) & (ser.day <= 75)]
        ax.plot(d.day, d.SC / 1e3, color=SET_COL[s], lw=1.1 if s != "BL" else 1.4,
                ls=":" if s == "BL" else "-", label=s)
    ax.axvspan(39.5, 49.5, color="#999999", alpha=0.15, lw=0)
    ax.text(44.5, 0.97, "roadworks", transform=ax.get_xaxis_transform(), ha="center",
            va="top", fontsize=6)
    ax.set_xlabel("day")
    ax.set_ylabel("system cost (k veh-min)")
    ax.set_title("(d) roadworks: daily system cost, mean of 5 seeds", loc="left", fontsize=7)
    ax.legend(fontsize=6, frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    _save(fig, "fig_disruption")


# ---------------------------------------------------------------- Figure 3
def fig_ft():
    w = text_w()
    fig, ax = plt.subplots(figsize=(0.62 * w, 0.36 * w))
    ft = A.e4_ft_curve()
    cols = {1.0: "#000000", 1.2: "#0072B2", 1.4: "#D55E00"}
    for dm, d in ft.groupby("demand"):
        ax.plot(d.phi2, d.SC / 1e3, "s-", ms=2.5, lw=1, color=cols[dm],
                label=f"FT, demand ×{dm:.1f}")
        e4 = A.e4_table(dm).set_index("controller")
        for c, ls in (("TOD", "--"), ("AIF", ":")):
            if c in e4.index:
                ax.axhline(e4.loc[c, "SC"] / 1e3, color=cols[dm], ls=ls, lw=0.9)
    ax.axvline(0.45, color="#999999", lw=0.7)
    ax.text(0.455, 0.98, "paper FT", transform=ax.get_xaxis_transform(), fontsize=6,
            va="top")
    ax.set_yscale("log")
    ax.set_xlabel(r"fixed A–B green split $\phi_2$")
    ax.set_ylabel("system cost (k veh-min)")
    h, lab = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], color="k", ls="--", lw=0.9), plt.Line2D([], [], color="k", ls=":", lw=0.9)]
    lab += ["TOD-FT (tuned)", "AIF"]
    ax.legend(h, lab, fontsize=6, frameon=False, loc="upper left", ncol=1)
    _save(fig, "fig_ft")


# ---------------------------------------------------------------- Figure 4
def fig_bench():
    w = text_w()
    fig, axes = plt.subplots(1, 3, figsize=(w, 0.36 * w))
    for ax, dm in zip(axes, [1.0, 1.2, 1.4]):
        t = A.e4_table(dm).set_index("controller")
        for c in A.E4_CTRLS:
            if c not in t.index or c == "FT-paper":
                continue
            col, mk, filled = CTRL_STYLE[c]
            r = t.loc[c]
            ax.errorbar(r.dphi, r.SC / 1e3, xerr=r.dphi_ci, yerr=r.SC_ci / 1e3, fmt=mk,
                        ms=6 if c == "AIF" else 4, color=col, mfc=col if filled else "white",
                        capsize=1.5, lw=0.8, label=CTRL_NAME[c])
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xticks([0, 0.5, 1, 2, 5, 10], ["0", "0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
        ax.set_xlim(-0.1, 20)
        ax.set_title(f"demand ×{dm:.1f}", loc="left")
        ax.set_xlabel(r"$\sum_t|\Delta\phi_2|$ per day")
    axes[0].set_ylabel("system cost (k veh-min)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, frameon=False, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    _save(fig, "fig_bench")


# ---------------------------------------------------------------- Figure 5
def fig_ablation():
    w = text_w()
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, 0.34 * w))
    t = A.e5_table()
    for v, col, mk, name in (("AIF", "#009E73", "o", "full EFE (with uncertainty)"),
                             ("PE", "#666666", "s", "point estimate (no uncertainty)")):
        d = t[(t.variant == v) & t.kappa.notna()].sort_values("kappa")
        for ax, y, ci, sc in ((a, d.SC, d.SC_ci, 1e3), (b, d.dphi, d.dphi_ci, 1.0)):
            ax.plot(d.kappa, y / sc, mk + "-", ms=3, color=col, lw=1, label=name)
            ax.fill_between(d.kappa, (y - ci) / sc, (y + ci) / sc, color=col, alpha=0.15, lw=0)
    for prm, mk, col, lab in (("lambda=0", "*", "#D55E00", r"full EFE, $\lambda_c=0$"),
                              ("omega=0", "X", "#0072B2", r"full EFE, $\omega=0$")):
        r = t[(t.variant == "AIF") & (t.param == prm)]
        if not r.empty:
            a.plot([1.0], r.SC / 1e3, mk, ms=6, color=col, label=lab, ls="none")
            b.plot([1.0], r.dphi, mk, ms=6, color=col, ls="none")
    for ax in (a, b):
        ax.set_xscale("symlog", linthresh=0.25)
        ax.set_xticks([0, 0.25, 1, 4, 32, 128, 512], ["0", "0.25", "1", "4", "32", "128", "512"])
        ax.minorticks_off()
        ax.axvline(1.0, color="#999999", lw=0.6, ls=":")
        ax.set_xlabel(r"smoothness weight $\kappa$ (paper: 1)")
    a.set_ylabel("system cost (k veh-min)")
    b.set_ylabel(r"$\sum_t|\Delta\phi_2|$ per day")
    a.set_title("(a) efficiency", loc="left")
    b.set_title("(b) control activity", loc="left")
    a.legend(fontsize=6, frameon=False, loc="center right")
    fig.tight_layout()
    _save(fig, "fig_ablation")


# ---------------------------------------------------------------- Figure 6
def fig_long():
    w = text_w()
    fig, ax = plt.subplots(figsize=(0.62 * w, 0.28 * w))
    s = A.b1_series()
    for st, col in (("BL", SET_COL["BL"]), ("CG", SET_COL["CG"])):
        d = s[s.setting == st].groupby("day").SC.mean()
        ax.plot(d.index, d.rolling(7, center=True, min_periods=1).mean() / 1e3, color=col,
                lw=1, label=f"{st} (3 seeds, 7-day mean)")
    ax.set_xlabel("day")
    ax.set_ylabel("cost (k veh-min)")
    ax.legend(fontsize=6, frameon=False)
    _save(fig, "fig_long")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    A.QUICK = a.quick
    apply_style("paper")
    for f in (fig_info, fig_disruption, fig_ft, fig_bench, fig_ablation, fig_long):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # keep going so one missing experiment does not block the rest
            print("FAILED", f.__name__, repr(e))


if __name__ == "__main__":
    main()
