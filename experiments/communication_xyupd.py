"""Section 5.3 (information communication): Figures 5 and 6 and the data behind them.

Usage (from the repo root)::

    uv run python experiments/communication_xyupd.py               # runs + data + figures
    uv run python experiments/communication_xyupd.py --plot-only   # figures from saved data
    uv run python experiments/communication_xyupd.py --quick       # smoke scale

``scripts/export_paper_figures.py`` calls this script's :func:`make_figures`
together with the other paper figures.

Reads, and computes where missing, the I6 runs of ``run_experiments.py``: the
six information settings BL, CG, SN, CG+SN, LC and LC+SN (LC is ``RT`` in the
run configs) on the ten evaluation seeds 42-51, with the controller forecasting
the same day's inflows as in Sections 5.2 and 5.4. The configs are built
exactly as in ``run_experiments.i_entries``, so the cache keys match the rows
of ``results/summary.csv``. Runs cached before the controller frame was saved
are re-run once (``lib.ensure_controller``).

The figures go to ``paper_figures/`` under the file names the manuscript uses:

* ``communication_cost_xyupd_1-4.pdf`` (Figure 5): (a) the travellers'
  posterior SD on TT_alpha, (b) the controller's posterior SD on its daily
  junction queueing delay, (c) the daily system cost, each the mean over the
  seeds with a 95% confidence band; (d) the change against BL in the
  steady-state system cost and in the A-B and C-D travel times (seed-paired).
* ``vary_observation_info_b_xyupd.pdf`` (Figure 6): queue L2 as day x
  time-of-day heatmaps for all six settings, from the seed-42 run of the same
  batch (a representative seed; the ten-seed variability is in the table).

The data and tables go to ``experiments/paper/`` (``paper/quick/`` and its
figures too with ``--quick``):

* ``tab_communication_mechanism_xyupd.tex``: Table 2 with more rows. Six settings,
  rows grouped as beliefs, behaviour and queue, and cost, with four rows added:
  the travellers' and the controller's posterior SD, the day-to-day SD of the
  daily peak L2, and the day-to-day SD of the daily system cost.
* ``communication_xyupd_stats.csv``: every table entry with its 95% CI over the
  seeds and its seed-paired change against BL, for quoting in the text.
* ``communication_xyupd_data.pkl.gz``: the per-day series and per-run metrics
  behind the figures, so ``--plot-only`` can restyle them without the run cache
  (and on a machine with Arial installed). The notebook of Section 5.3 shows the
  same data (``aif_traffic.information``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib  # noqa: E402
import run_experiments as R  # noqa: E402
from aif_traffic import plotting as pl  # noqa: E402
from aif_traffic.plotting import apply_style  # noqa: E402
from aif_traffic.plotting.change import (  # noqa: E402
    QUANTITIES, paired_change,
)
from aif_traffic.plotting.palette import comm_colour, comm_label, comm_linestyle  # noqa: E402
from aif_traffic.plotting.primitives import light_borders, panel_label  # noqa: E402
from aif_traffic.plotting.style import text_w  # noqa: E402

OUT = HERE / "paper"
FIG_OUT = HERE.parent / "paper_figures"
SUFFIX = "_xyupd"
SETTINGS = ["BL", "CG", "SN", "CG+SN", "RT", "RT+SN"]
LABEL = {"RT": "LC", "RT+SN": "LC+SN"}  # RT is the live-congestion channel, LC in the paper
REP_SEED = 42
N_LAST = lib.WINDOW  # steady-state window: the last 30 recorded days


def lab(s: str) -> str:
    return LABEL.get(s, s)


# ------------------------------------------------------------------ runs
def build_cfgs(S) -> dict[str, dict[int, dict]]:
    """{setting: {seed: cfg}}, identical to the I6 entries of run_experiments."""
    return {s: {sd: S.cfg(info=R.INFO[s], seed=sd, forecast="oracle") for sd in S.s10}
            for s in SETTINGS}


def set_kappa(quick: bool) -> None:
    """Use the smoothness weight that run_experiments adopted (cache keys depend on it)."""
    p = R.RESULTS / ("chosen_quick.json" if quick else "chosen.json")
    if p.exists():
        ch = json.loads(p.read_text())
        if "kappa" in ch:
            lib.AIF_KAPPA = float(ch["kappa"]["kappa"])


def day_series(run: dict) -> pd.DataFrame:
    """One row per day: traveller SD on TT_alpha, controller SD, cost, peak L2."""
    d = lib.daily_metrics(run["step"])
    trav = run["cohort"].groupby("day")["sigma_alpha_post"].mean()
    ctrl = run["controller"].groupby("day")["SC_belief_sd"].last()
    return pd.DataFrame({"trav_sd": trav, "ctrl_sd": ctrl, "SC": d.SC, "peak_L2": d.peak_L2,
                         "tt_ab": d.tt_ab, "tt_cd": d.tt_cd}).sort_index()


def run_metrics(run: dict, ser: pd.DataFrame) -> dict:
    """Steady-state metrics of one run (last N_LAST days), Table 3 plus new rows."""
    m = lib.run_summary(run)
    tail = ser.tail(N_LAST)
    m["ctrl_sd"] = float(tail.ctrl_sd.mean())
    m["peak_L2_sd"] = float(tail.peak_L2.std())
    return m


# ---------------------------------------------------------------- figure
def _band(ax, x, mat, colour, ls, lw, label):
    """Mean over seeds (rows of ``mat``) with a 95% confidence band."""
    mat = np.asarray(mat, float)
    mu = np.nanmean(mat, axis=0)
    ci = np.array([lib.ci95(col[np.isfinite(col)]) if np.isfinite(col).sum() > 1 else np.nan
                   for col in mat.T])
    # Every plotted quantity (posterior SDs, system cost) is non-negative, so the
    # band is clipped at zero rather than drawn below it.
    ax.fill_between(x, np.maximum(mu - ci, 0.0), mu + ci, color=colour, alpha=0.15, lw=0)
    ax.plot(x, mu, color=colour, ls=ls, lw=lw, label=label)


# Morandi (muted, greyed) colours for the change bars in panel (d).
BAR_COLOURS = {"SC": "#6F7D8C",      # slate blue-grey: system cost
               "tt_ab": "#A3B5A0",   # sage green: A-B travellers
               "tt_cd": "#C9A08F"}   # dusty terracotta: C-D stream
BAR_LABELS = {"SC": "system cost", "tt_ab": "A\u2013B travel time",
              "tt_cd": "C\u2013D travel time"}
ERR_COLOUR = "#4A4A4A"


def use_arial() -> None:
    """Arial for all text, maths included (TT_alpha), on top of the paper style."""
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    if "Arial" not in names:
        print("WARNING: Arial is not installed here; matplotlib falls back to another "
              "font. Re-run with --plot-only on a machine that has Arial (e.g. a Mac).")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _change_bars(ax, ch: pd.DataFrame, groups: list[str]) -> None:
    """Grouped bars of the paired change against BL, with 95% CI whiskers."""
    nq = len(QUANTITIES)
    width = 0.8 / nq
    x = np.arange(len(groups))
    for j, q in enumerate(QUANTITIES):
        sub = ch[ch.quantity == q].set_index("group").reindex(groups)
        pos = x + (j - (nq - 1) / 2) * width
        err = np.vstack([sub["mean"] - sub["lo"], sub["hi"] - sub["mean"]])
        ax.bar(pos, sub["mean"], width=width * 0.9, color=BAR_COLOURS[q],
               edgecolor="none", label=BAR_LABELS[q], zorder=2)
        ax.errorbar(pos, sub["mean"], yerr=err, fmt="none", ecolor=ERR_COLOUR,
                    elinewidth=0.7, capsize=1.6, zorder=3)
    ax.axhline(0.0, color=ERR_COLOUR, lw=0.7, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([lab(g) for g in groups])
    ax.grid(alpha=0.25, axis="y")
    ax.set_axisbelow(True)


LINE_PANELS = [("trav_sd", r"traveller SD on $TT_\alpha$ [min]", 1.0),
               ("ctrl_sd", "controller SD on queue delay [veh-min]", 1.0),
               ("SC", "system cost [k veh-min]", 1e-3)]


def _draw_lines(ax, series: dict, col: str, ylabel: str, scale: float) -> None:
    """One across-day panel: mean over seeds with a 95% band, one line per setting."""
    from matplotlib.ticker import MultipleLocator
    n_days = 0
    for s in SETTINGS:
        runs = series[s]
        n_days = max(len(r) for r in runs.values())
        mat = np.full((len(runs), n_days), np.nan)
        for i, r in enumerate(runs.values()):
            v = r[col].to_numpy(float) * scale
            mat[i, :len(v)] = v
        L = lab(s)
        _band(ax, np.arange(n_days), mat, comm_colour(L), comm_linestyle(L),
              1.6 if s == "BL" else 1.0, comm_label(L))
    ax.set_xlim(0, n_days - 1)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.set_xlabel("day")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)


def _draw_change(ax, metrics: pd.DataFrame) -> None:
    vals = metrics[["setting", "seed", *QUANTITIES]].rename(
        columns={"setting": "group", "seed": "pair"})
    _change_bars(ax, paired_change(vals, "BL"), [s for s in SETTINGS if s != "BL"])
    ax.set_ylabel("Relative change to BL (%)")


def _bar_handles():
    return [Patch(facecolor=BAR_COLOURS[q], edgecolor="none", label=BAR_LABELS[q])
            for q in QUANTITIES]


def fig_row(series: dict, metrics: pd.DataFrame, out: Path) -> None:
    """Figure 5: four square panels in one row, legends above and below."""
    w = text_w()
    fig, axs = plt.subplots(1, 4, figsize=(w, 0.315 * w))
    ylabels = ["traveller SD on $TT_\\alpha$\n[min]",
               "controller SD on\nqueue delay [veh-min]",
               "system cost\n[k veh-min]"]
    for ax, (col, _, scale), ylabel in zip(axs[:3], LINE_PANELS, ylabels):
        _draw_lines(ax, series, col, ylabel, scale)
    _draw_change(axs[3], metrics)
    axs[3].set_ylabel("Relative change\nto BL (%)")
    for ax, k in zip(axs, "abcd"):
        ax.set_box_aspect(1)
        ax.tick_params(labelsize=6.5)
        ax.yaxis.label.set_size(7)
        ax.xaxis.label.set_size(7)
        panel_label(ax, k, fontsize=8)
    axs[3].set_xticklabels([lab(g).replace("+", "\n+") for g in SETTINGS if g != "BL"])
    axs[3].tick_params(axis="x", labelsize=6, length=2, pad=2)
    light_borders(list(axs))
    h, lbl = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.11, 1, 0.885), w_pad=0.6)
    fig.legend(h, lbl, loc="upper center", ncol=3, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=2.4)
    fig.legend(handles=_bar_handles(), loc="lower center", ncol=3, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    _save(fig, out, "communication_cost" + SUFFIX + "_1-4")


def fig_heatmaps(rep_steps: dict, out: Path) -> None:
    """Figure 6: queue L2 heatmaps, one per setting (seed 42)."""
    by_setting = {lab(s): SimpleNamespace(step=rep_steps[s]) for s in SETTINGS}
    fig = pl.plot_route_choice_heatmaps(by_setting, value="L2")
    _save(fig, out, "vary_observation_info_b" + SUFFIX)


QUICK = False


def _save(fig, out: Path, name: str) -> None:
    if QUICK:  # never mistake a smoke-test figure for a result
        fig.text(0.5, 0.5, "QUICK SMOKE TEST\nnot results", ha="center", va="center",
                 fontsize=28, color="red", alpha=0.35, rotation=20,
                 transform=fig.transFigure, zorder=100)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


# ----------------------------------------------------------------- table
# (column, row label, format); groups separated by \midrule. New rows are marked.
ROWS = [
    [("L_alpha_belief", r"Believed queue on $\alpha$, $\mu_{L_\alpha}$ (veh)", "{:.1f}"),
     ("phi_alpha_belief", r"Believed green split on $\alpha$, $\mu_{\phi_\alpha}$", "{:.3f}"),
     ("sigma_tt_alpha", r"Traveller posterior SD on $TT_\alpha$ (min)", "{:.2f}"),
     ("ctrl_sd", r"Controller posterior SD on queue delay (veh-min)", "{:,.0f}")],
    [("frac_chose_alpha", r"Share choosing $\alpha$", "{:.3f}"),
     ("peak_L2", r"Daily maximum queue $L_2$ (veh)", "{:.1f}"),
     ("peak_L2_sd", r"Day-to-day SD of the daily maximum $L_2$ (veh)", "{:.1f}"),
     ("tt_ab", r"Mean travel time, A--B travellers (min)", "{:.2f}"),
     ("tt_cd", r"Mean travel time, C--D stream (min)", "{:.2f}")],
    [("SC", r"System cost (veh-min)", "{:,.0f}"),
     ("SC_sd", r"Day-to-day SD of the system cost (veh-min)", "{:,.0f}")],
]
NEW_ROWS = {"sigma_tt_alpha", "ctrl_sd", "peak_L2_sd", "SC_sd"}


def write_table(metrics: pd.DataFrame, out: Path, n_seeds: int) -> None:
    mean = metrics.groupby("setting").mean(numeric_only=True)
    cols = " & ".join(lab(s) for s in SETTINGS)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Belief-level mechanism behind the communication results (means over "
        rf"the last {N_LAST} days and {n_seeds} seeds; SD: standard deviation). Relaying "
        r"the realised queue (CG, LC) lowers the believed queue on route $\alpha$ and "
        r"draws travellers onto it; relaying the green split (SN) lowers the believed "
        r"split and steers them away.}",
        r"\label{tab:communication-mechanism}",
        r"\small",
        r"\begin{tabular}{l" + "r" * len(SETTINGS) + "}",
        r"\toprule",
        rf"Quantity & {cols} \\",
    ]
    for group in ROWS:
        lines.append(r"\midrule")
        for col, label, fmt in group:
            cells = " & ".join(fmt.format(mean.loc[s, col]).replace(",", "{,}")
                               for s in SETTINGS)
            mark = "" if col not in NEW_ROWS else r"%  new row"
            lines.append(rf"{label} & {cells} \\ {mark}".rstrip())
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"tab_communication_mechanism{SUFFIX}.tex"
    p.write_text("\n".join(lines))
    print("wrote", p)


def write_stats(metrics: pd.DataFrame, out: Path) -> None:
    cols = [c for g in ROWS for c, _, _ in g]
    ref = metrics[metrics.setting == "BL"].sort_values("seed")
    rows = []
    for s in SETTINGS:
        cur = metrics[metrics.setting == s].sort_values("seed")
        for c in cols:
            r = {"setting": lab(s), "metric": c, "mean": cur[c].mean(), "ci95": lib.ci95(cur[c]),
                 "seed_sd": cur[c].std(ddof=1), "n": len(cur)}
            if s != "BL":
                m = cur[["seed", c]].merge(ref[["seed", c]], on="seed", suffixes=("", "_bl"))
                p = lib.paired(m[c], m[f"{c}_bl"])
                r.update(rel_vs_BL_pct=100 * p["rel"], rel_ci_pct=100 * p["rel_ci"],
                         n_lower_than_BL=p["n_lower"])
            rows.append(r)
    p = out / f"communication{SUFFIX}_stats.csv"
    pd.DataFrame(rows).to_csv(p, index=False, float_format="%.6g")
    print("wrote", p)


def check_against_summary(metrics: pd.DataFrame) -> None:
    """The recomputed steady-state cost must match results/summary.csv (same runs)."""
    p = R.RESULTS / "summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    s = s[s.exp == "I6"][["key", "SC"]]
    m = metrics.merge(s, on="key", suffixes=("", "_summary"))
    if len(m):
        rel = m.SC / m.SC_summary - 1
        err = float(rel.abs().max())
        print(f"check vs summary.csv: {len(m)} runs, max relative SC difference {err:.2e}")
        if err > 1e-6:  # other CPU or JAX build: report, do not stop
            per = m.assign(rel=rel).groupby("setting").rel.agg(["mean", "min", "max"])
            print("WARNING: runs differ from summary.csv (floating point on another "
                  "machine?). Relative SC difference per setting:")
            print((100 * per).round(2).to_string(), "(%)")


# ------------------------------------------------------------------ main
def data_path(out: Path) -> Path:
    return out / f"communication{SUFFIX}_data.pkl.gz"


def make_figures(fig_out: Path = FIG_OUT, *, rerun: bool = False, quick: bool = False,
                 workers: int = 12) -> None:
    """Figures 5 and 6 into ``fig_out``. With ``rerun`` the runs are read (and
    computed where missing) from the run cache and the data, table and stats
    files are rewritten first; otherwise the figures come from the saved data."""
    global QUICK
    QUICK = quick
    out = OUT / "quick" if quick else OUT
    if quick:
        fig_out = out

    if rerun:
        S = R.Scale(quick)
        set_kappa(quick)
        cfgs = build_cfgs(S)
        lib.ensure_controller([c for by in cfgs.values() for c in by.values()], workers,
                              "I6 information settings")
        series: dict[str, dict[int, pd.DataFrame]] = {}
        rows = []
        for s in SETTINGS:
            series[s] = {}
            for sd, cfg in cfgs[s].items():
                run = lib.load(cfg)
                ser = day_series(run)
                series[s][sd] = ser
                rows.append({"setting": s, "seed": sd, "key": lib.cfg_key(cfg),
                             **run_metrics(run, ser)})
        metrics = pd.DataFrame(rows)
        if not quick:
            check_against_summary(metrics)
        rep = REP_SEED if REP_SEED in S.s10 else S.s10[0]
        rep_steps = {s: lib.load(cfgs[s][rep])["step"][["day", "tau", "L2"]]
                     for s in SETTINGS}
        out.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"series": series, "metrics": metrics, "rep_steps": rep_steps,
                      "n_seeds": len(S.s10)}, data_path(out), compression="gzip")
        print("wrote", data_path(out))
        write_table(metrics, out, len(S.s10))
        write_stats(metrics, out)

    data = pd.read_pickle(data_path(out), compression="gzip")
    apply_style("paper")
    use_arial()
    fig_row(data["series"], data["metrics"], fig_out)
    fig_heatmaps(data["rep_steps"], fig_out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the figures from the saved data file; no simulation runs")
    a = ap.parse_args()
    make_figures(rerun=not a.plot_only, quick=a.quick, workers=a.workers)


if __name__ == "__main__":
    main()
