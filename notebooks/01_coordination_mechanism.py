"""Experiment 1: how the two layers coordinate (paper Section 5.2).

The AIF signal controller and one traveller population share the network with
no information channel between them. One run shows how they adapt to each other
within a day (route flows, believed and realised travel times and queues, the
green split) and across days (route shares, green-split policy, system cost and
belief uncertainty).
"""

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium", css_file="assets/custom.css")


@app.cell
def _():
    import marimo as mo

    from aif_traffic.usage_log import usage_log

    usage = usage_log("01_coordination_mechanism")
    # Settings this page opened with (its defaults), by run cell; filled on
    # page load, used to keep the default runs in the cache for good.
    page_defaults = {}
    return mo, page_defaults, usage


@app.cell
def _(mo):
    from aif_traffic.notebook_io import nav_bar as _nav_bar

    mo.vstack([
        _nav_bar("01_coordination_mechanism.py"),
        mo.md("# Experiment 1: Understanding the Coordination Mechanism"),
        mo.md(r"""
    This notebook reproduces Section 5.2 of the paper. The Active Inference
    controller and a population of Active Inference travellers share the network.
    Nobody coordinates them and no information passes between them: they interact
    only through the queues. Yet they adapt to each other, within a day and from
    day to day, and this is what the charts below show.
    """),
        mo.md(r"""
    ## How to use this notebook

    - **Set the parameters.** They are grouped by what they affect. The defaults
      (seed 42, 90 days, peak demand scale 1.0) give the run shown in Section 5.2.
      Change any of them to explore other cases.
    - **Run.** Click **Run experiment** below the parameters. A 90-day run takes
      several minutes.
    - **Read the charts.** Within a day, the controller shifts green as the queues
      build and travellers move between the intersection and the bypass. Across
      days, the route shares and the green split settle, the system cost falls and
      the controller becomes more certain. With the defaults, compare them with the
      figures of Section 5.2.
    - **Try next.** The end of the page suggests parameter changes worth trying.
    """),
    ])
    return


@app.cell
def _():
    from dataclasses import replace
    from pathlib import Path

    from aif_traffic import notebook_controls as nc
    from aif_traffic.notebook_io import (
        cached_gif,
        cached_run,
        same_as_on_open,
        figure_block,
        figure_image,
        png_image,
        table_block,
    )
    from aif_traffic.parameters import (
        AIFControllerSpec,
        DemandParams,
        Params,
        SimParams,
    )
    from aif_traffic.plotting import (
        animate_days,
        animate_network_state,
        animate_route_flows,
        figure_placeholder,
        plot_co_adaptation,
        plot_demand_profile,
        plot_green_split_heatmap,
        plot_learning_uncertainty,
        plot_network_state,
        plot_within_day_profile,
        run_summary_table,
        setup_style,
    )
    from aif_traffic.simulator import run_experiment

    setup_style()
    return (
        AIFControllerSpec,
        DemandParams,
        Params,
        SimParams,
        animate_days,
        animate_network_state,
        animate_route_flows,
        cached_gif,
        cached_run,
        same_as_on_open,
        figure_block,
        figure_image,
        figure_placeholder,
        nc,
        plot_co_adaptation,
        plot_demand_profile,
        plot_green_split_heatmap,
        plot_learning_uncertainty,
        plot_network_state,
        plot_within_day_profile,
        png_image,
        replace,
        run_experiment,
        run_summary_table,
        table_block,
    )


@app.cell
def _(mo, nc):
    # All controls come from aif_traffic.notebook_controls (shared across the
    # experiments; see CLAUDE.md). This coordination-mechanism notebook exposes
    # the simulation and AIF-controller knobs (no controller->traveller signal is
    # used here, so no communication controls).
    days = nc.days()
    warmup = nc.warmup()
    seed = nc.seed()
    control_interval = nc.control_interval()
    demand_scale = nc.demand_scale()
    learn_noise = nc.learn_noise()
    noise_regime = nc.noise_regime()
    stationary = nc.stationary()
    gamma = nc.gamma()
    omega = nc.omega()
    sigma_pref = nc.sigma_pref()
    phi_grid = nc.phi_grid()
    time_step = nc.time_step()
    bypass_capacity_scale = nc.bypass_capacity_scale()

    run_btn = mo.ui.run_button(label="Run experiment")
    return (
        bypass_capacity_scale,
        control_interval,
        days,
        demand_scale,
        gamma,
        learn_noise,
        noise_regime,
        omega,
        phi_grid,
        run_btn,
        seed,
        sigma_pref,
        stationary,
        time_step,
        warmup,
    )


@app.cell
def _(
    bypass_capacity_scale,
    control_interval,
    days,
    demand_scale,
    gamma,
    learn_noise,
    nc,
    noise_regime,
    omega,
    phi_grid,
    run_btn,
    seed,
    sigma_pref,
    stationary,
    time_step,
    warmup,
):
    # The rolling-window sliders live under (and are disabled by) the stationary
    # toggle: they only bite in the non-stationary mode. Defined here, downstream
    # of `stationary`, so toggling it re-renders them (updating `disabled`)
    # without resetting the other controls.
    traveller_window = nc.traveller_window(disabled=stationary.value)
    controller_window = nc.controller_window(disabled=stationary.value)

    controls = nc.standard_panel({
        "days": days, "warmup": warmup, "seed": seed,
        "time_step": time_step, "control_interval": control_interval,
        "demand_scale": demand_scale,
        "bypass_capacity_scale": bypass_capacity_scale,
        "learn_noise": learn_noise, "noise_regime": noise_regime,
        "stationary": stationary, "traveller_window": traveller_window,
        "controller_window": controller_window,
        "gamma": gamma, "omega": omega, "sigma_pref": sigma_pref,
        "phi_grid": phi_grid,
    }, run_btn)
    controls
    return controller_window, traveller_window


@app.cell
def _(
    AIFControllerSpec,
    DemandParams,
    Params,
    SimParams,
    bypass_capacity_scale,
    cached_run,
    control_interval,
    controller_window,
    days,
    demand_scale,
    gamma,
    learn_noise,
    mo,
    noise_regime,
    omega,
    page_defaults,
    phi_grid,
    replace,
    run_btn,
    run_experiment,
    same_as_on_open,
    seed,
    sigma_pref,
    stationary,
    time_step,
    traveller_window,
    usage,
    warmup,
):
    spec = AIFControllerSpec(
        control_interval_min=int(control_interval.value),
        horizon_min=int(control_interval.value),
        gamma=float(gamma.value),
        omega=float(omega.value),
        sigma_pref=float(sigma_pref.value),
        phi_grid_size=int(phi_grid.value),
        controller_window_size=int(controller_window.value),
    )
    base_d = DemandParams()
    scale = float(demand_scale.value)
    demand = replace(
        base_d,
        d_AB_max=base_d.d_AB_max * scale,
        d_CD_max=base_d.d_CD_max * scale,
    )
    # The controller and travellers co-adapt through the shared network with
    # no controller->traveller signal here (that is Experiment 3).
    _params = replace(
        Params(),
        sim=replace(SimParams(), days=int(days.value), seed=int(seed.value),
                    burn_in=int(warmup.value), dt_min=int(time_step.value)),
        controller=spec,
        demand=demand,
    ).with_window_size(int(traveller_window.value)).with_learn_obs_noise(
        bool(learn_noise.value)
    ).with_stationary(bool(stationary.value)).with_noise_regime(
        noise_regime.value
    ).with_bypass_capacity_scale(float(bypass_capacity_scale.value))
    # The default settings (those the page opened with) stay in the cache.
    _pin = same_as_on_open(page_defaults, "exp1", (_params, int(seed.value)))

    if not run_btn.value:
        params = None
        results = None
    else:
        params = _params
        # Snapshot every day so the belief-vs-realised charts have the per-agent
        # posterior on the days they overlay.
        with usage.run("experiment", demand=scale, days=int(days.value),
                       seed=int(seed.value), interval=int(control_interval.value),
                       noise=noise_regime.value):
            # Saved to disk: the same settings load in seconds, also after a
            # marimo restart (outputs/run_cache/; delete it to run afresh).
            results = cached_run(
                "exp1", (params, int(seed.value)),
                lambda: run_experiment(
                    params, seeds=[int(seed.value)],
                    progress=mo.status.progress_bar,
                    snapshot_days=range(int(days.value)),
                ),
                pin=_pin,
            )
    default_run = _pin
    return default_run, params, results


@app.cell
def _(
    figure_block,
    figure_placeholder,
    mo,
    params,
    plot_demand_profile,
    results,
):
    _ASPECT = 0.4     # shape: height / width
    _WIDTH = "60%"    # share of the page width

    if results is None:
        _block = figure_block("plot_demand_profile",
                              figure_placeholder("Demand profile"))
    else:
        _block = figure_block("plot_demand_profile",
                              plot_demand_profile(params, aspect=_ASPECT),
                              width=_WIDTH)
    mo.vstack([mo.md("## Results"), _block])
    return


@app.cell
def _(figure_block, figure_placeholder, mo, plot_co_adaptation, results):
    _SIZE = (9.0, 3.9)   # shape: width, height in inches
    _WIDTH = "90%"      # share of the page width

    if results is None:
        _block = figure_block("plot_co_adaptation",
                              figure_placeholder("Across days"))
    else:
        _fig = plot_co_adaptation(results.step, results.controller)
        _fig.set_size_inches(*_SIZE)
        _block = figure_block("plot_co_adaptation", _fig, width=_WIDTH)
    mo.vstack([mo.md("### Across days"), _block])
    return


@app.cell
def _(
    animate_days,
    animate_route_flows,
    cached_gif,
    default_run,
    figure_block,
    mo,
    results,
):
    # Day-by-day animations, rendered automatically after a run (a few seconds
    # each) and saved with the run cache, so the same run shows them at once.
    if results is None:
        _body = mo.md("_The animations appear here after a run._")
    else:
        _SIZE1 = (6.4, 2.4)   # frame width, height in inches: lower height = less tall
        _ASPECT1 = 0.65       # each panel's height / width: 1 = square, smaller = flatter
        _SIZE2 = (5.2, 2.4)   # frame width, height in inches
        _g1 = cached_gif(
            "aif_controller_days", (results.step, _SIZE1, _ASPECT1),
            lambda _out: animate_days(results.step, _out, figsize=_SIZE1,
                                      panel_aspect=_ASPECT1),
            pin=default_run)
        _g2 = cached_gif(
            "aif_traveller_days", (results.step, _SIZE2),
            lambda _out: animate_route_flows(results.step, _out, figsize=_SIZE2),
            pin=default_run)
        _body = mo.vstack([
            figure_block("animate_days", mo.image(_g1, width="85%")),         # share of page width
            figure_block("animate_route_flows", mo.image(_g2, width="60%")),  # share of page width
        ], gap=2)
    mo.vstack([mo.md("#### Watch the days go by"), _body])
    return


@app.cell
def _(SimParams, days, mo):
    # One control bar for the "Explore one day" section: the day (default the
    # last day, the day of the paper's Figure 4), the time of day and the
    # network colouring. marimo keeps every displayed copy in sync.
    day_sel = mo.ui.slider(
        0, max(int(days.value) - 1, 0),
        value=max(int(days.value) - 1, 0),
        label="inspect day", show_value=True,
        debounce=True,
    )
    tod_sel = mo.ui.slider(
        0, SimParams().h_min, value=150, step=5, label="time of day [min]",
        show_value=True,
        debounce=True,
    )
    color_metric = mo.ui.radio(
        options=["travellers", "queue"], value="travellers",
        label="colour links by", inline=True,
    )
    play_btn = mo.ui.run_button(label="Animate this day")
    return color_metric, day_sel, play_btn, tod_sel


@app.cell
def _(
    color_metric,
    day_sel,
    figure_block,
    figure_placeholder,
    mo,
    params,
    plot_within_day_profile,
    results,
    tod_sel,
):
    fig_within = (
        figure_placeholder("Within one day")
        if results is None
        else plot_within_day_profile(
            results.step, results.snapshots, params,
            day=int(day_sel.value), tau_mark=int(tod_sel.value))
    )
    _controls = mo.hstack([day_sel, tod_sel, color_metric],
                          justify="start", gap=2)
    _SIZE = (9.0, 5.2)   # shape: width, height in inches
    _WIDTH = "100%"       # share of the page width

    if results is None:
        _block = figure_block("plot_within_day_profile", fig_within, keep_aspect=True)
    else:
        fig_within.set_size_inches(*_SIZE)
        _block = figure_block("plot_within_day_profile", fig_within,
                              width=_WIDTH)
    mo.vstack([
        mo.md("### Explore one day"),
        _controls if results is not None else mo.md(""),
        _block,
    ])
    return


@app.cell
def _(
    animate_network_state,
    cached_gif,
    color_metric,
    day_sel,
    figure_block,
    figure_placeholder,
    mo,
    params,
    play_btn,
    plot_network_state,
    png_image,
    results,
    tod_sel,
):
    import io as _io

    _NET_SCALE = 1.4            # nodes, arrows and text together: bigger = larger
    _NET_SIZE = (6.0, 3.8)      # shape of both pictures: width, height in inches
    _NET_WIDTH = "100%"         # both pictures: share of their half of the row

    if results is None:
        _left = figure_block("plot_network_state",
                             figure_placeholder("Network state at a time of day"))
    else:
        _snap = plot_network_state(
            results.step, params.network,
            day=int(day_sel.value), tau=int(tod_sel.value),
            color_by=color_metric.value, scale=_NET_SCALE,
            figsize=_NET_SIZE,
        )
        _snap.axes[0].set_aspect("auto")   # fill the frame, like the animation
        _buf = _io.BytesIO()
        _snap.savefig(_buf, format="png", dpi=110)   # no cropping, like the animation
        _left = figure_block("plot_network_state",
                             png_image(_buf.getvalue(), width=_NET_WIDTH))
    if results is None:
        _right = mo.md("")
    elif play_btn.value:
        _gif = cached_gif(
            "aif_network_flow",
            (results.step, params.network, int(day_sel.value), color_metric.value,
             _NET_SCALE, _NET_SIZE),
            lambda _out: animate_network_state(
                results.step, params.network, _out,
                day=int(day_sel.value), color_by=color_metric.value,
                scale=_NET_SCALE,
                figsize=_NET_SIZE,
                stretch=True,   # the network fills the frame, whatever its shape
            ),
        )
        _right = mo.vstack([
            play_btn,
            figure_block("animate_network_state",
                         mo.image(_gif, width=_NET_WIDTH)),
        ])
    else:
        _right = mo.vstack([
            play_btn,
            mo.md("_Click to play the whole inspected day on the network "
                  "(a few seconds to render the first time)._"),
        ])
    mo.vstack([
        mo.md("#### The network at that moment"),
        mo.hstack([_left, _right], widths="equal", align="start", gap=2),
    ])
    return


@app.cell
def _(
    figure_block,
    figure_image,
    figure_placeholder,
    mo,
    plot_green_split_heatmap,
    plot_learning_uncertainty,
    results,
):
    _UNC_SIZE = (9.0, 2.5)    # learning uncertainty: width, height in inches
    _UNC_WIDTH = "80%"       # learning uncertainty: share of the page width
    _HM_SIZE = (4.8, 2.2)     # each queue heatmap: width, height in inches
    _HM_WIDTH = "100%"        # each queue heatmap: share of its half of the row

    if results is None:
        _unc = figure_block("plot_learning_uncertainty",
                            figure_placeholder("Learning uncertainty over days"))
        _hm = figure_block("plot_green_split_heatmap",
                           figure_placeholder("Queue heatmaps (L2, L6)"))
    else:
        _fu = plot_learning_uncertainty(
            results.cohort, results.controller, side_by_side=True)
        _fu.set_size_inches(*_UNC_SIZE)
        _fu.tight_layout()
        _unc = figure_block("plot_learning_uncertainty", _fu, width=_UNC_WIDTH)
        _imgs = []
        for _v in ("L2", "L6"):
            _f = plot_green_split_heatmap(results.step, value=_v)
            _f.set_size_inches(*_HM_SIZE)
            _f.tight_layout()
            _imgs.append(figure_image(_f, width=_HM_WIDTH))
        _hm = figure_block("plot_green_split_heatmap",
                           mo.hstack(_imgs, widths="equal"),
                           extra="_Showing the queues $L_2$ and $L_6$._")
    mo.vstack([
        mo.md("### More from this run (not in the paper)"),
        _unc,
        _hm,
    ])
    return


@app.cell
def _(results, run_summary_table, table_block):
    # The steady-state numbers behind the day-series charts for this single run.
    run_df = None if results is None else run_summary_table(results)
    table_block("run_summary_table", run_df)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Try next

    - Set **noise regime** to *off* for a deterministic run, and compare the
      day-to-day spread of the cost with the default.
    - Raise the **demand scale** (for example to 1.4) and see how route
      choice and the green split change. Experiment 3 compares several levels.
    - Turn off **assume stationary environment** so both layers learn from a
      rolling window of recent days, and compare how their uncertainty evolves.
    - Turn off **learn observation noise** to use fixed observation noise, as in
      the original traveller model.
    """)
    return


@app.cell
def _(mo):
    from aif_traffic.explainers import model_in_brief as _model_in_brief

    mo.accordion({
        "The model in brief": mo.md(_model_in_brief("coordination_mechanism")),
    })
    return


if __name__ == "__main__":
    app.run()
