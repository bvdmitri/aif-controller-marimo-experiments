"""Robustness (varying-demand) overlays for Experiment 5.

The demand-robustness sweep runs the coupled AIF system at several traffic-demand
scales and overlays one coloured line per scale, so how travellers and the
controller re-coordinate under heavier / lighter load can be read within a day
and across the learning days. Each helper takes an ordered mapping
``{scale_label: ExperimentResult}``. Pure ``Figure``-returning.
"""

from __future__ import annotations

from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .beliefs import _seed_slice
from .comparison import _daily_cost
from .palette import demand_colour
from .primitives import light_borders, panel_label, text_w
from .style import active_style


def _demand_colours(n: int) -> list:
    cmap = plt.get_cmap("viridis")
    return [cmap(x) for x in np.linspace(0.1, 0.9, max(n, 1))]


def plot_within_day_by_demand(
    results_by_scale: Mapping[str, object], *, day: int | None = None,
    seed: int | None = None, figsize=None,
):
    """Within-day coordinated adaptation under different traffic demand.

    Three panels, one coloured line per demand scale (viridis ramp): (a) the
    intersection-route flow ``Q_alpha`` [veh/h], (b) the bypass-route flow
    ``Q_beta`` [veh/h], and (c) the controller's green split ``phi_2``, all at a
    representative day (``day``, default the last recorded day). Reads how, as the
    load grows, more travellers divert to the bypass at the peak while the
    controller re-allocates green time.
    """
    items = list(results_by_scale.items())
    colours = [demand_colour(lab) for lab, _ in items]
    lw = active_style().line_main
    panels = [
        (r"route flow $Q_\alpha$ [veh/h]", "Q_alpha"),
        (r"route flow $Q_\beta$ [veh/h]", "Q_beta"),
        (r"green split $\phi_2$", "phi2"),
    ]

    fig, axgrid = plt.subplots(1, 3, figsize=figsize or (text_w(), text_w() * 0.34),
                               squeeze=False)
    axes = axgrid[0]
    for (label, res), colour in zip(items, colours):
        day_step, _ = _seed_slice(res.step, seed)
        d_use = int(day_step["day"].max()) if day is None else int(day)
        dd = day_step[day_step["day"] == d_use].sort_values("tau")
        tau = dd["tau"].to_numpy(dtype=float)
        for ax, (_ylabel, col) in zip(axes, panels):
            ax.plot(tau, dd[col].to_numpy(), color=colour, linewidth=lw,
                    label=str(label))
    for ax, (ylabel, _col) in zip(axes, panels):
        ax.set_ylabel(ylabel)
        ax.set_xlabel("time of day [min]")
        ax.grid(alpha=0.25)
    axes[2].set_ylim(0, 1)
    for ax, tag in zip(axes, ("a", "b", "c")):
        panel_label(ax, tag)
    light_borders(axgrid)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles=handles, labels=labels, loc="upper center",
               ncol=max(len(labels), 1), frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_across_day_by_demand(results_by_scale: Mapping[str, object], *,
                              figsize=None):
    """Across-day learning under different traffic demand.

    Three panels, one coloured line per demand scale (viridis ramp): (a) the
    daily intersection-route share ``P_alpha``, (b) the daily mean green split
    ``phi_2``, and (c) the daily total system cost on the left axis with the
    controller's cost-belief SD ``SC_belief_sd`` (dashed, matching colour) on a
    shared right axis. Reads whether the coupled system re-settles to a stable
    route split / signal policy at each load and how its cost and the
    controller's uncertainty co-evolve.
    """
    items = list(results_by_scale.items())
    colours = [demand_colour(lab) for lab, _ in items]
    lw = active_style().line_main

    fig, axgrid = plt.subplots(1, 3, figsize=figsize or (text_w(), text_w() * 0.34),
                               squeeze=False)
    ax_pa, ax_phi, ax_cost = axgrid[0]

    for (label, res), colour in zip(items, colours):
        step = res.step
        pa = step.groupby("day")["P_alpha"].mean()
        phi = step.groupby("day")["phi2"].mean()
        cost = _daily_cost(step)
        ax_pa.plot(pa.index.to_numpy(), pa.to_numpy(), color=colour,
                   linewidth=lw, label=str(label))
        ax_phi.plot(phi.index.to_numpy(), phi.to_numpy(), color=colour,
                    linewidth=lw)
        ax_cost.plot(cost.index.to_numpy(), cost.to_numpy(), color=colour,
                     linewidth=lw)

    ax_pa.set_ylabel(r"route share $P_\alpha$")
    ax_pa.set_ylim(0, 1)
    ax_phi.set_ylabel(r"green split $\phi_2$")
    ax_phi.set_ylim(0, 1)
    ax_cost.set_ylabel("system cost [veh-min]")

    # Controller uncertainty on a shared right axis of the cost panel: one dashed
    # line per demand scale (matching colour). Skipped for a scale whose result
    # records no cost belief (e.g. a non-AIF controller).
    ax_sd = ax_cost.twinx()
    drew_sd = False
    for (label, res), colour in zip(items, colours):
        ctrl = getattr(res, "controller", None)
        cols = getattr(ctrl, "columns", [])
        if ctrl is None or "SC_belief_sd" not in cols:
            continue
        c = ctrl[ctrl["seed"] == ctrl["seed"].min()] if "seed" in cols else ctrl
        c = c.sort_values("day")
        if not c["SC_belief_sd"].notna().any():
            continue
        ax_sd.plot(c["day"].to_numpy(), c["SC_belief_sd"].to_numpy(),
                   color=colour, linewidth=1.0, linestyle="--")
        drew_sd = True
    if drew_sd:
        ax_sd.set_ylabel("queue-delay belief SD [veh-min]", color="0.3")
        ax_sd.tick_params(axis="y", labelcolor="0.3")
    else:
        ax_sd.set_visible(False)

    for ax in (ax_pa, ax_phi, ax_cost):
        ax.set_xlabel("day")
        ax.grid(alpha=0.25)
    for ax, tag in zip((ax_pa, ax_phi, ax_cost), ("a", "b", "c")):
        panel_label(ax, tag)
    # ax_sd is a twin of ax_cost; without it here its default heavy spines
    # draw a black frame over panel (c) that panels (a)/(b) do not have.
    light_borders([ax_pa, ax_phi, ax_cost] + ([ax_sd] if drew_sd else []))

    handles, _labels = ax_pa.get_legend_handles_labels()
    if drew_sd:
        handles = handles + [
            Line2D([0], [0], color="0.3", linewidth=lw, label="system cost"),
            Line2D([0], [0], color="0.3", linewidth=1.0, linestyle="--",
                   label="controller SD"),
        ]
    labels = [h.get_label() for h in handles]
    fig.legend(handles=handles, labels=labels, loc="upper center",
               ncol=min(len(handles), 6), frameon=False,
               bbox_to_anchor=(0.5, 1.03), fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def plot_demand_levels(params, labels, *, figsize=(9.0, 2.8)):
    """The input at each demand level: the A--B demand (left) and the C--D
    demand (right) over the time of day, one line per level in its colour.
    Only the peaks are scaled; the off-peak minima stay the same."""
    from dataclasses import replace  # noqa: PLC0415

    from ..demand import DemandProfile  # noqa: PLC0415
    from .palette import demand_scale_of  # noqa: PLC0415

    fig, (ax_ab, ax_cd) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    base = params.demand
    for lab in labels:
        sc = demand_scale_of(lab)
        dem = replace(base, d_AB_max=base.d_AB_max * sc, d_CD_max=base.d_CD_max * sc)
        prof = DemandProfile.from_params(params.sim, dem)
        kw = dict(color=demand_colour(lab), lw=1.8, label=str(lab))
        ax_ab.plot(params.sim.time, prof.d_AB, **kw)
        ax_cd.plot(params.sim.time, prof.d_CD, **kw)
    ax_ab.set_title("A\u2013B demand", fontsize=9)
    ax_cd.set_title("C\u2013D demand", fontsize=9)
    ax_ab.set_ylabel("demand [veh/h]")
    for ax in (ax_ab, ax_cd):
        ax.set_xlabel("time of day [min]")
        ax.grid(alpha=0.25)
    ax_ab.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    light_borders([ax_ab, ax_cd])
    fig.tight_layout()
    return fig


def animate_demand_levels(steps_by_label, out_path, *, figsize=(9.0, 3.2),
                          fps: int = 8):
    """Write a gif, one frame per day, of the demand levels together: the flow
    on the intersection route alpha (left), on the bypass beta (middle) and the
    green split phi_2 (right), one line per level in its colour. Axes are fixed
    across frames."""
    from pathlib import Path  # noqa: PLC0415

    import pandas as pd  # noqa: PLC0415

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = dict(steps_by_label)
    days = sorted(set.intersection(*(set(st["day"].unique()) for st in steps.values())))
    allst = pd.concat(steps.values())
    q_max = float(max(allst["Q_alpha"].max(), allst["Q_beta"].max(), 1.0)) * 1.05
    t_max = float(allst["tau"].max())
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    panels = ((r"flow on $\alpha$ [veh/h]", "Q_alpha", q_max),
              (r"flow on $\beta$ [veh/h]", "Q_beta", q_max),
              (r"green split $\phi_2$", "phi2", 1.0))

    # Built once; each frame only moves the lines and the title.
    by_day = {lab: {day: d.sort_values("tau") for day, d in st.groupby("day")}
              for lab, st in steps.items()}
    lines = []
    for ax, (ylabel, col, ymax) in zip(axes, panels):
        for lab in steps:
            (ln,) = ax.plot([], [], color=demand_colour(lab), lw=1.6, label=str(lab))
            lines.append((ln, lab, col))
        ax.set_xlim(0, t_max)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("time of day [min]")
        ax.grid(alpha=0.25)
    axes[2].legend(loc="upper right", frameon=False, fontsize=8)
    suptitle = fig.suptitle(f"Day {days[0]}", fontsize=10)
    from .animation import settle_layout, write_gif  # noqa: PLC0415

    settle_layout(fig)

    def draw(day: int) -> None:
        for ln, lab, col in lines:
            d = by_day[lab][day]
            ln.set_data(d["tau"], d[col])
        suptitle.set_text(f"Day {day}")

    return write_gif(fig, days, draw, out_path, fps=fps,
                     moving=[ln for ln, _, _ in lines] + [suptitle])
