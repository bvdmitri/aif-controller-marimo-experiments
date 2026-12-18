"""Animations of the simulation (saved as gif).

One frame per day: the day's within-day queues on the two signalised links and
the green split the controller chose, so the viewer watches the controller and
the junction co-evolve across days. Requires Pillow (``PillowWriter``).

Each animation builds its figure once (axes, labels, legend, layout) and
:func:`write_gif` draws that once; every frame then only redraws the moving
lines and what lies on top of them, so a 90-day gif renders in about a second.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize

from .network import _network_color_scale, _render_network_axes
from .palette import controller_label, route_colour, signal_colour
from .primitives import place_legend_above, text_w, wrap_label


def write_gif(fig, frames, update, out_path: str | Path, *, fps: int,
              moving=None, dpi: int = 110) -> Path:
    """Write the gif of ``update(frame)`` over ``frames`` and close ``fig``.

    ``moving`` lists the artists that ``update`` changes (lines, titles). The
    rest of the figure is drawn once and reused as the background of every
    frame; the moving artists are drawn on it, followed by the axes spines and
    legends, which a full draw also puts on top of the lines. Without
    ``moving`` every frame is drawn in full. Either way each frame is drawn
    once, at ``dpi``, and saved as Matplotlib's ``PillowWriter`` saves it.
    """
    from PIL import Image  # noqa: PLC0415

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = list(frames)
    fig.set_dpi(dpi)
    canvas = fig.canvas
    on_top = []
    if moving is not None:
        for ax in fig.axes:
            on_top += list(ax.spines.values())
            if ax.get_legend() is not None:
                on_top.append(ax.get_legend())
        for a in list(moving) + on_top:
            a.set_animated(True)
    images = []
    try:
        if moving is not None:
            update(frames[0])
            canvas.draw()
            background = canvas.copy_from_bbox(fig.bbox)
        for frame in frames:
            update(frame)
            if moving is None:
                canvas.draw()
            else:
                canvas.restore_region(background)
                for a in list(moving) + on_top:
                    fig.draw_artist(a)
            w, h = canvas.get_width_height()
            images.append(Image.frombuffer(
                "RGBA", (w, h), bytes(canvas.buffer_rgba()), "raw", "RGBA", 0, 1))
        images[0].save(out_path, save_all=True, append_images=images[1:],
                       duration=int(1000 / fps), loop=0)
    finally:
        plt.close(fig)
    return out_path


def settle_layout(fig, max_passes: int = 5) -> None:
    """``fig.tight_layout()`` repeated until the axes stop moving. One pass is
    not enough with fixed-aspect panels or titles that wrap; the old per-frame
    layout reached this state after a few frames."""
    for _ in range(max_passes):
        before = [ax.get_position().bounds for ax in fig.axes]
        fig.tight_layout()
        if [ax.get_position().bounds for ax in fig.axes] == before:
            break


def _by_day(step: pd.DataFrame) -> dict:
    """The rows of each day, in time order (grouped once, not per frame)."""
    return {day: d.sort_values("tau") for day, d in step.groupby("day")}


def animate_days(
    step: pd.DataFrame,
    out_path: str | Path,
    *,
    seed: int | None = None,
    fps: int = 12,
    figsize: tuple[float, float] = (6.4, 3.4),
    panel_aspect: float = 1.0,
) -> Path:
    """Write a gif with one frame per day (within-day queues + green split).

    ``figsize`` is the frame size in inches (width, height); ``panel_aspect`` is
    each panel's height over its width (1 = square, smaller = flatter).

    Returns the path written. Axis limits are fixed across frames so the
    day-to-day evolution is visually comparable. ``fps`` sets the playback speed
    (frames per second); raise it for a quicker run-through of a long run.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = step if seed is None else step[step["seed"] == seed]
    days = sorted(sd["day"].unique())

    tau_max = float(sd["tau"].max())
    q_max = float(max(sd["L2"].max(), sd["L6"].max(), 1.0)) * 1.05
    phi_max = float(sd["phi2"].max() + sd["phi6"].max())  # phi_sat

    # Two square panels side by side: queues (left) and the green split phi_2
    # (right), in the colours of the paper's Figure 4 (L2 blue, L6 amber,
    # phi_2 green). phi_6 is left out: it is the usable green minus phi_2.
    fig, (ax_q, ax_phi) = plt.subplots(1, 2, figsize=figsize)
    c2, c6, cphi = route_colour("alpha"), route_colour("gamma"), signal_colour()
    by_day = _by_day(sd)

    (l2,) = ax_q.plot([], [], color=c2, lw=1.6, label=r"$L_2$ (A-B)")
    (l6,) = ax_q.plot([], [], color=c6, lw=1.6, label=r"$L_6$ (C-D)")
    ax_q.set_ylim(0, q_max)
    ax_q.set_ylabel("queue [veh]")
    ax_q.legend(loc="upper right", frameon=False, fontsize=8)

    (lphi,) = ax_phi.plot([], [], color=cphi, lw=1.8,
                          label=r"green split $\phi_2$ (A-B)")
    ax_phi.set_ylim(0, 1.0)
    ax_phi.set_ylabel(r"green split $\phi_2$")
    ax_phi.legend(loc="upper right", frameon=False, fontsize=8)
    for ax in (ax_q, ax_phi):
        ax.set_xlim(0, tau_max)
        ax.set_xlabel("time of day [min]")
        ax.set_box_aspect(panel_aspect)
        ax.grid(alpha=0.25)
    title = fig.suptitle(f"Day {days[0]}", fontsize=10)
    settle_layout(fig)

    def draw(day: int) -> None:
        d = by_day[day]
        l2.set_data(d["tau"], d["L2"])
        l6.set_data(d["tau"], d["L6"])
        lphi.set_data(d["tau"], d["phi2"])
        title.set_text(f"Day {day}")

    return write_gif(fig, days, draw, out_path, fps=fps, moving=[l2, l6, lphi, title])


def animate_route_flows(
    step: pd.DataFrame,
    out_path: str | Path,
    *,
    seed: int | None = None,
    fps: int = 12,
    figsize: tuple[float, float] = (5.2, 2.9),
) -> Path:
    """Write a gif with one frame per day of the travellers' per-route flow.

    ``figsize`` is the frame size in inches (width, height).

    The day-by-day counterpart of :func:`animate_days` for the *traveller* layer:
    each frame is the within-day route flow of :func:`plot_route_flows`, the
    A--B total demand and its split into the intersection route ``alpha`` and the
    bypass ``beta``, alongside the exogenous C--D stream ``gamma``, so the
    viewer watches the population redistribute between routes across learning
    days. Axis limits are fixed to the run-wide maximum across frames so heights
    are comparable. ``fps`` sets the playback speed. Returns the path written.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = step if seed is None else step[step["seed"] == seed]
    days = sorted(sd["day"].unique())

    tau_max = float(sd["tau"].max())
    total_all = (sd["Q_alpha"] + sd["Q_beta"]).to_numpy()
    f_max = max(float(np.nanmax([
        total_all,
        sd["Q_alpha"].to_numpy(),
        sd["Q_beta"].to_numpy(),
        sd["Q_gamma"].to_numpy(),
    ])), 1.0) * 1.05

    fig, ax = plt.subplots(figsize=figsize)
    by_day = _by_day(sd)

    (l_ab,) = ax.plot([], [], color="0.6", ls="--", label=r"$Q_{AB}$")
    (l_a,) = ax.plot([], [], color=route_colour("alpha"), label=r"$Q_\alpha$")
    (l_b,) = ax.plot([], [], color=route_colour("beta"), label=r"$Q_\beta$")
    (l_cd,) = ax.plot([], [], color=route_colour("gamma"), label=r"$Q_{CD}$")
    ax.set_ylim(0, f_max)
    ax.set_xlim(0, tau_max)
    ax.set_xlabel("time of day [min]")
    ax.set_ylabel("traveller flow [veh/h]")
    title = ax.set_title(f"Day {days[0]}", fontsize=10)
    ax.legend(loc="upper right", frameon=False, fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)
    settle_layout(fig)

    def draw(day: int) -> None:
        d = by_day[day]
        l_ab.set_data(d["tau"], d["Q_alpha"] + d["Q_beta"])
        l_a.set_data(d["tau"], d["Q_alpha"])
        l_b.set_data(d["tau"], d["Q_beta"])
        l_cd.set_data(d["tau"], d["Q_gamma"])
        title.set_text(f"Day {day}")

    return write_gif(fig, days, draw, out_path, fps=fps,
                     moving=[l_ab, l_a, l_b, l_cd, title])


def animate_network_state(
    step: pd.DataFrame,
    net,
    out_path: str | Path,
    *,
    day: int | None = None,
    color_by: str = "travellers",
    seed: int | None = None,
    shared_scale: bool = True,
    fps: int = 12,
    scale: float = 1.0,
    figsize: tuple[float, float] | None = None,
    stretch: bool = False,
) -> Path:
    """Write a gif of the network state, one frame per time of day within a day.

    Animates the node-edge network of :func:`plot_network_state` across the
    minutes of a single ``day`` (the day chosen by the notebook's inspect-day
    slider, or the last day when ``day is None``), so the viewer watches the
    traveller flow (or queue) wave build up and clear across the junction. The
    colour scale is fixed across frames: to the run-wide maximum with
    ``shared_scale`` (default) so it is comparable with the other days, or the
    day's own maximum otherwise. ``fps`` sets the playback speed (frames per
    second); at the default a 5-minute time step plays a day in about 5 s.
    Returns the path written.
    """
    if tuple(net.link_ids) != (1, 2, 3, 4, 5, 6, 7):
        raise ValueError(
            "animate_network_state assumes the default 7-link intersection "
            f"network; got link ids {net.link_ids}."
        )
    if color_by not in ("travellers", "queue"):
        raise ValueError(f"color_by must be 'travellers' or 'queue', got {color_by!r}.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sd = step if (seed is None or "seed" not in step.columns) else step[step["seed"] == seed]
    if "seed" in sd.columns and seed is None:
        sd = sd[sd["seed"] == sd["seed"].min()]
    if day is None:
        day = int(sd["day"].max())
    day_df = sd[sd["day"] == day].sort_values("tau")
    taus = [int(t) for t in day_df["tau"].to_numpy()]

    scale_df = sd if shared_scale else day_df
    cmap, clabel, vmax = _network_color_scale(scale_df, net, color_by)
    norm = Normalize(vmin=0.0, vmax=max(vmax, 1e-6))

    fig, ax = plt.subplots(figsize=figsize or (text_w() * 1.35, text_w() * 0.88))
    # Colour key as a slim horizontal strip below the map (created once, out of
    # the way of the link labels) rather than a cramped vertical side bar.
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05,
                      pad=0.02)
    cb.set_label(clabel, fontsize=7 * scale)
    cb.ax.tick_params(labelsize=6.5 * scale)

    laid_out = []

    def draw(tau: int) -> None:
        row = day_df[day_df["tau"] == tau].iloc[0]
        ax.clear()
        _render_network_axes(ax, row, net, norm, cmap, color_by, scale=scale,
                             stretch=stretch)
        phi2, phi6 = float(row["phi2"]), float(row["phi6"])
        ax.set_title(
            f"Network state, day {day}, t = {tau} min\n"
            f"green split $\\phi_2$={phi2:.2f}, $\\phi_6$={phi6:.2f}   "
            f"(colour: {color_by})",
            fontsize=8 * scale,
        )
        if not laid_out:  # fill the frame, as the static network plot does
            settle_layout(fig)
            laid_out.append(True)

    return write_gif(fig, taus, draw, out_path, fps=fps)


def animate_controller_comparison(
    results_by_ctrl: Mapping[str, pd.DataFrame],
    out_path: str | Path,
    *,
    fps: int = 4,
) -> Path:
    """Write a gif comparing controllers, one frame per day.

    Layout is a 2 x N grid: top row the within-day queues (L2, L6), bottom row
    the green split, one column per controller. Axis limits are shared across
    frames and controllers so the comparison is fair. ``results_by_ctrl`` maps a
    controller label to its ``ExperimentResult`` (or its ``.step`` frame).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = {
        name: (r.step if hasattr(r, "step") else r)
        for name, r in results_by_ctrl.items()
    }
    names = list(steps)
    n = len(names)

    all_step = pd.concat(steps.values())
    days = sorted(all_step["day"].unique())
    tau_max = float(all_step["tau"].max())
    q_max = float(max(all_step["L2"].max(), all_step["L6"].max(), 1.0)) * 1.05
    phi_max = float(all_step["phi2"].max() + all_step["phi6"].max())

    fig, axes = plt.subplots(
        2, n, figsize=(text_w(), text_w() * 0.55), sharex=True, squeeze=False,
    )

    def draw(day: int) -> None:
        for j, name in enumerate(names):
            d = steps[name][steps[name]["day"] == day].sort_values("tau")
            ax_q, ax_phi = axes[0][j], axes[1][j]
            ax_q.clear()
            ax_phi.clear()
            ax_q.plot(d["tau"], d["L2"], color=route_colour("alpha"), lw=1.0)
            ax_q.plot(d["tau"], d["L6"], color=route_colour("gamma"), lw=1.0)
            ax_q.set_ylim(0, q_max)
            # Controller name (just its abbreviation when there are many
            # columns), not the raw snake_case key.
            ax_q.set_title(wrap_label(controller_label(name, abbr=n > 4)), fontsize=7.5)
            ax_phi.plot(d["tau"], d["phi2"], color=route_colour("alpha"), lw=1.0)
            ax_phi.plot(d["tau"], d["phi6"], color=route_colour("gamma"), lw=1.0)
            ax_phi.set_ylim(0, phi_max * 1.05)
            ax_phi.set_xlim(0, tau_max)
            ax_phi.set_xlabel("time [min]")
            for ax in (ax_q, ax_phi):
                ax.grid(alpha=0.2)
        axes[0][0].set_ylabel("queue [veh]")
        axes[1][0].set_ylabel("green frac.")
        fig.suptitle(f"day {day}", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.95))

    anim = FuncAnimation(fig, draw, frames=days, interval=1000 / max(fps, 1))
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path
