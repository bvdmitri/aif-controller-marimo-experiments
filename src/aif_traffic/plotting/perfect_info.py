"""Charts and tables of the perfect information notebook.

The perfect information baseline (PI*) is a three-block fixed-time plan tuned
per demand level (:mod:`aif_traffic.pi_tuning`). These helpers draw the stored
plans, the live plan search, and the change in steady-state cost when a plan is
run at a demand level other than the one it was tuned for. Plot functions
return a ``Figure`` and never show or save it.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..pi_tuning import (
    AIF_KEY,
    PERIOD_BOUNDARIES_MIN,
    RETUNED_KEY,
    SPLIT_MAX,
    SPLIT_MIN,
    TRANSFER_KEY,
    PlanSearch,
)
from .comparison import _maybe_log
from .palette import controller_colour, controller_label, controller_linestyle, sweep_linestyle
from .primitives import light_borders, panel_label, text_w
from .style import active_style

_HORIZON_MIN = 300.0
_PERIODS = ("minutes 0–100", "100–200", "200–300")


def _display_w() -> float:
    """Author at the display width (the notebook widens narrower figures and
    keeps their height, which flattens line charts)."""
    return max(text_w(), float(getattr(active_style(), "fig_display_w", text_w())))


def _demand_colours(n: int) -> list:
    cmap = plt.get_cmap("viridis")
    return [cmap(x) for x in np.linspace(0.1, 0.85, max(n, 1))]


def _fmt_ci(mean: float, lo: float, hi: float) -> str:
    return f"{mean:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def plot_pi_plans(plans: Mapping[str, Sequence[float]], *,
                  legend_title: str | None = "tuned at demand"):
    """The A--B green split of each three-block plan over the time of day.

    ``plans`` maps a label (e.g. ``"1.0×"``) to the three splits for minutes
    0--100, 100--200 and 200--300; one step line per plan, coloured along a
    sequential ramp in the given order. Earlier lines are drawn wider so that
    plans which coincide stay visible. Dotted lines mark the bounds of the split
    grid the paper searches (0.10 and 0.75)."""
    st = active_style()
    w = _display_w()
    fig, ax = plt.subplots(figsize=(w, 0.34 * w))
    labels = list(plans)
    n = len(labels)
    colours = _demand_colours(n)
    edges = np.array([0.0, *PERIOD_BOUNDARIES_MIN, _HORIZON_MIN])
    for i, lab in enumerate(labels):
        y = [float(v) for v in plans[lab]]
        lw = st.line_main * (1.0 + 1.0 * (n - 1 - i) / max(n - 1, 1))
        ax.step(edges, y + [y[-1]], where="post", color=colours[i], linewidth=lw,
                linestyle=sweep_linestyle(i), label=lab, zorder=3 + i,
                solid_capstyle="butt", dash_capstyle="butt")
    for b in (SPLIT_MIN, SPLIT_MAX):
        ax.axhline(b, color="0.55", lw=st.line_ref, ls=":", zorder=1)
    ax.text(_HORIZON_MIN, SPLIT_MIN, " search bound", va="center", ha="left",
            fontsize=7, color="0.4", clip_on=False)
    ax.text(_HORIZON_MIN, SPLIT_MAX, " search bound", va="center", ha="left",
            fontsize=7, color="0.4", clip_on=False)
    for b in PERIOD_BOUNDARIES_MIN:
        ax.axvline(b, color="0.85", lw=st.line_ref, zorder=0)
    ax.set_xlim(0.0, _HORIZON_MIN)
    ax.set_ylim(0.0, 0.8)
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_xlabel("time of day [min]")
    ax.set_ylabel(r"A–B green split $\phi_2$")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(1.09, 1.0), frameon=False,
              title=legend_title, fontsize=7.5, title_fontsize=7.5,
              handlelength=3.0)
    light_borders([ax])
    fig.tight_layout()
    return fig


def plot_pi_transfer_sweep(changes: pd.DataFrame, *, tuning_demand: float | None = None,
                           labels: Mapping[str, str] | None = None):
    """Change in steady-state system cost against test demand, for a plan
    tuned at one demand level and run at every test level.

    ``changes`` is :func:`aif_traffic.pi_tuning.transfer_sweep` output. Panel
    (a): the transferred plan and the plan tuned at each test demand (PI*),
    relative to AIF; panel (b): the transferred plan relative to PI*. Markers are
    day-paired means over the steady-state window, whiskers 95% confidence
    intervals; a vertical line marks the tuning demand."""
    st = active_style()
    labels = {k: controller_label(k, abbr=True) for k in (TRANSFER_KEY, RETUNED_KEY)} \
        | dict(labels or {})
    w = _display_w()
    fig, axes = plt.subplots(1, 2, figsize=(w, 0.36 * w))
    panels = [
        (axes[0], AIF_KEY, (RETUNED_KEY, TRANSFER_KEY),
         f"system cost vs {controller_label(AIF_KEY, abbr=True)} [%]"),
        (axes[1], RETUNED_KEY, (TRANSFER_KEY,),
         f"system cost vs {controller_label(RETUNED_KEY, abbr=True)} [%]"),
    ]
    markers = {TRANSFER_KEY: "o", RETUNED_KEY: "s"}
    shown = []
    for ax, ref, runs, ylabel in panels:
        sub = changes[changes.reference == ref] if len(changes) else changes
        for k, run in enumerate(runs):
            d = sub[sub.run == run].sort_values("test_demand") if len(sub) else sub
            if not len(d):
                continue
            x = d.test_demand.to_numpy(float) + (k - (len(runs) - 1) / 2) * 0.012
            m = d["mean"].to_numpy(float)
            err = np.vstack([m - d["lo"].to_numpy(float), d["hi"].to_numpy(float) - m])
            ax.errorbar(x, m, yerr=err, color=controller_colour(run),
                        linestyle=controller_linestyle(run), linewidth=st.line_main,
                        marker=markers[run], markersize=4.5, capsize=2.0,
                        elinewidth=0.8, zorder=3)
            if run not in shown:
                shown.append(run)
        ax.axhline(0.0, color="#222222", lw=0.8, zorder=1)
        if tuning_demand is not None:
            ax.axvline(float(tuning_demand), color="0.45", lw=st.line_ref, ls=":",
                       zorder=1)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("test demand scale")
        ax.grid(alpha=0.25)
        levels = sorted(set(changes.test_demand)) if len(changes) else []
        if levels:
            ax.set_xticks(levels)
            ax.set_xticklabels([f"{v:.1f}×" for v in levels])
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    light_borders(axes)
    handles = [Line2D([0], [0], color=controller_colour(r), linestyle=controller_linestyle(r),
                      linewidth=st.line_main, marker=markers[r], markersize=4.5,
                      label=labels[r]) for r in shown]
    if tuning_demand is not None:
        handles.append(Line2D([0], [0], color="0.45", lw=st.line_ref, ls=":",
                              label=f"tuning demand {float(tuning_demand):.1f}×"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=7.5, handlelength=2.8)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return fig


def plot_pi_search_trace(search: PlanSearch, *, reference_cost: float | None = None,
                         reference_label: str = "stored plan", zoom: float = 0.05):
    """Steady-state cost of every plan the live search simulated, in order.

    Points are the simulated plans (grey: constant splits; coloured: the passes
    over the three splits), the step line the cheapest plan found so far. A
    dashed line marks ``reference_cost`` (e.g. the stored plan on the same run)
    when given. Panel (a) shows every plan, on a logarithmic axis when the costs
    span more than a factor of five; panel (b) repeats the plans within ``zoom``
    (5%) of the cheapest on a linear axis."""
    st = active_style()
    w = _display_w()
    fig, axes = plt.subplots(1, 2, figsize=(w, 0.32 * w),
                             gridspec_kw={"width_ratios": [1.6, 1.0]})
    stages = [s for s, _p, _c in search.trace]
    costs = np.array([c for _s, _p, c in search.trace], float)
    runs = np.arange(1, len(costs) + 1)
    best = np.minimum.accumulate(costs)
    order = list(dict.fromkeys(stages))
    pass_colours = _demand_colours(max(len(order) - 1, 1))
    colour = {"constant": "0.55"}
    for i, s in enumerate([s for s in order if s != "constant"]):
        colour[s] = pass_colours[i]
    has_ref = reference_cost is not None and np.isfinite(reference_cost)
    lo = float(costs.min()) if len(costs) else 0.0
    hi = lo * (1.0 + float(zoom))

    for k, ax in enumerate(axes):
        keep = np.ones(len(costs), bool) if k == 0 else costs <= hi
        for s in order:
            idx = np.array([i for i, t in enumerate(stages) if t == s and keep[i]], int)
            ax.scatter(runs[idx], costs[idx], s=14, color=colour[s], zorder=3,
                       label="constant splits" if s == "constant" else s,
                       edgecolors="none")
        ax.step(runs, best, where="post", color="#222222", lw=st.line_main, zorder=4,
                label="cheapest so far")
        if has_ref:
            ax.axhline(float(reference_cost), color=controller_colour(RETUNED_KEY),
                       lw=st.line_main, ls=(0, (5, 1.5)), zorder=2, label=reference_label)
        ax.set_xlim(0.5, max(len(costs), 1) + 0.5)
        ax.set_xlabel("simulated plan")
        panel_label(ax, "ab"[k])
    series = [costs] + ([np.array([reference_cost])] if has_ref else [])
    log = _maybe_log(axes[0], series)
    axes[0].set_ylabel("steady-state cost [veh-min]")
    axes[0].grid(alpha=0.25, which="both" if log else "major")
    top = max(hi, float(reference_cost) if has_ref else hi)
    axes[1].set_ylim(lo - 0.15 * (top - lo), top + 0.15 * (top - lo))
    axes[1].set_title(f"plans within {100 * zoom:.0f}% of the cheapest", fontsize=8)
    axes[1].grid(alpha=0.25)
    light_borders(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=7.5, handlelength=2.4)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return fig


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def pi_plans_table(plans: Mapping[float, Sequence[float]]) -> pd.DataFrame:
    """One row per demand level: the three splits of its plan."""
    rows = []
    for level, plan in plans.items():
        rows.append({"demand": f"{float(level):.1f}×",
                     **{p: float(v) for p, v in zip(_PERIODS, plan)}})
    return pd.DataFrame(rows)


def pi_transfer_table(changes: pd.DataFrame, plans: Mapping[str, Sequence[float] | None], *,
                      labels: Mapping[str, str] | None = None) -> pd.DataFrame:
    """One row per run at the test demand: its plan, steady-state cost, and the
    day-paired change in that cost against AIF and against PI* (mean and 95%
    confidence interval, in percent).

    ``changes`` is :func:`aif_traffic.pi_tuning.transfer_changes` output for one
    test demand; ``plans`` maps the run keys to their plans (``None`` for AIF)."""
    labels = {k: controller_label(k, abbr=True) for k in plans} | dict(labels or {})
    rows = []
    for key, plan in plans.items():
        c = changes[changes.run == key]
        if key == AIF_KEY:
            ref_rows = changes[changes.reference == AIF_KEY]
            cost = float(ref_rows.ref_cost.iloc[0]) if len(ref_rows) else np.nan
        else:
            cost = float(c.cost.iloc[0]) if len(c) else np.nan
        row = {"run": labels.get(key, key),
               "plan": "adaptive" if plan is None else ", ".join(f"{v:.2f}" for v in plan),
               "steady-state cost [veh-min]": round(cost)}
        for ref, col in ((AIF_KEY, "vs AIF [%] (95% CI)"),
                         (RETUNED_KEY, "vs PI* [%] (95% CI)")):
            r = c[c.reference == ref]
            row[col] = _fmt_ci(*r[["mean", "lo", "hi"]].iloc[0]) if len(r) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def pi_sweep_table(changes: pd.DataFrame, *, labels: Mapping[str, str] | None = None) -> pd.DataFrame:
    """One row per test demand: the change in steady-state cost of the
    transferred plan against AIF and against PI*, and of PI* against AIF."""
    labels = {k: controller_label(k, abbr=True) for k in (TRANSFER_KEY, RETUNED_KEY)} \
        | dict(labels or {})
    tp, pi = labels[TRANSFER_KEY], labels[RETUNED_KEY]
    cols = ((TRANSFER_KEY, AIF_KEY, f"{tp} vs AIF [%]"),
            (RETUNED_KEY, AIF_KEY, f"{pi} vs AIF [%]"),
            (TRANSFER_KEY, RETUNED_KEY, f"{tp} vs {pi} [%]"))
    rows = []
    for level in sorted(set(changes.test_demand)):
        d = changes[changes.test_demand == level]
        row = {"test demand": f"{level:.1f}×"}
        for run, ref, col in cols:
            r = d[(d.run == run) & (d.reference == ref)]
            row[col] = _fmt_ci(*r[["mean", "lo", "hi"]].iloc[0]) if len(r) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def pi_search_table(search: PlanSearch, *, stored: Sequence[float] | None = None,
                    stored_cost: float | None = None,
                    eval_costs: Mapping[tuple, float] | None = None,
                    tuning_seed: int | None = None,
                    eval_seed: int | None = None) -> pd.DataFrame:
    """The best constant split, the plan the live search found and, when given,
    the stored plan, each with its steady-state cost on the tuning seed (the
    search run) and the change against the best constant split.

    With ``eval_costs`` (plan -> steady-state cost on the evaluation seed, from
    :func:`aif_traffic.pi_tuning.plan_costs`) two more columns give the cost and
    the change against the best constant split on the evaluation seed."""
    t = "" if tuning_seed is None else f" {int(tuning_seed)}"
    e = "" if eval_seed is None else f" {int(eval_seed)}"
    entries = [("best constant split", (search.constant_split,) * 3, search.constant_cost),
               ("live search", search.plan, search.cost)]
    if stored is not None and stored_cost is not None:
        entries.append(("stored plan (paper search)", tuple(stored), stored_cost))
    const = (round(float(search.constant_split), 2),) * 3
    ref_eval = None if eval_costs is None else eval_costs.get(const)
    rows = []
    for name, plan, cost in entries:
        row = {"plan": name, **{p: float(v) for p, v in zip(_PERIODS, plan)},
               f"cost, tuning seed{t} [veh-min]": round(float(cost)),
               "vs best constant, tuning [%]":
                   100.0 * (float(cost) / search.constant_cost - 1.0)}
        if eval_costs is not None:
            c = eval_costs.get(tuple(round(float(v), 2) for v in plan))
            row[f"cost, evaluation seed{e} [veh-min]"] = (
                np.nan if c is None else round(float(c)))
            row["vs best constant, evaluation [%]"] = (
                np.nan if c is None or not ref_eval else 100.0 * (float(c) / ref_eval - 1.0))
        rows.append(row)
    return pd.DataFrame(rows)
