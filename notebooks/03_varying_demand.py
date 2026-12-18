"""Experiment 3: robustness under varying demand (paper Section 5.4).

The AIF controller and the travellers are re-run with the peak A--B and C--D
demand scaled (by default 0.8, 1.0, 1.2 and 1.4), with nothing retuned. Within a
day, the route flows and the green split shift with the load; across days,
each level settles to its own route split and signal policy.
"""

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium", css_file="assets/custom.css")


@app.cell
def _():
    import marimo as mo

    from aif_traffic.usage_log import usage_log

    usage = usage_log("03_varying_demand")
    # Settings this page opened with (its defaults), by run cell; filled on
    # page load, used to keep the default runs in the cache for good.
    page_defaults = {}
    return mo, page_defaults, usage


@app.cell
def _(mo):
    from aif_traffic.notebook_io import nav_bar as _nav_bar

    mo.vstack([
        _nav_bar("03_varying_demand.py"),
        mo.md("# Experiment 3: Robustness under Varying Demand"),
        mo.md(r"""
    This notebook reproduces Section 5.4 of the paper. Does the coordination of
    Experiment 1 survive a busier network? The same controller and travellers are
    run with the peak demand scaled up and down, and nothing is retuned. At every
    level the two layers find a new way to share the junction, and the charts
    below show how.
    """),
        mo.md(r"""
    ## How to use this notebook

    - **Set the parameters.** The defaults (seed 42, 90 days, demand levels 0.8,
      1.0, 1.2 and 1.4) give the runs of Section 5.4. Pick other **demand
      levels**, for example 1.6, to explore.
    - **Run.** Click **Run experiment**. Each level is a separate 90-day run,
      about 3 minutes the first time, and seconds after that because it is saved.
    - **Read the charts.** Within a day, then across days, then the animation and
      the network at the peak, which share the day and time-of-day sliders.
    - **Try next.** The end of the page suggests changes, and shows the paper's
      ten-seed numbers for every level.
    """),
    ])
    return


@app.cell
def _():
    from dataclasses import replace

    from aif_traffic import notebook_controls as nc
    from aif_traffic.demand_sweep import paper_demand_table
    from aif_traffic.explainers import model_in_brief
    from aif_traffic.notebook_io import (
        cached_gif,
        cached_run,
        same_as_on_open,
        figure_block,
        figure_image,
        sweep_progress_bar,
        table_block,
    )
    from aif_traffic.parameters import (
        AIFControllerSpec,
        DemandParams,
        Params,
        SimParams,
    )
    from aif_traffic.plotting import (
        animate_demand_levels,
        figure_placeholder,
        network_color_max,
        plot_across_day_by_demand,
        plot_demand_levels,
        plot_network_state,
        plot_within_day_by_demand,
        setup_style,
    )
    from aif_traffic.plotting.palette import demand_scale_of
    from aif_traffic.simulator import run_experiment

    setup_style()
    return (
        AIFControllerSpec,
        DemandParams,
        Params,
        SimParams,
        animate_demand_levels,
        cached_gif,
        cached_run,
        same_as_on_open,
        demand_scale_of,
        figure_block,
        figure_image,
        figure_placeholder,
        model_in_brief,
        nc,
        network_color_max,
        paper_demand_table,
        plot_across_day_by_demand,
        plot_demand_levels,
        plot_network_state,
        plot_within_day_by_demand,
        replace,
        run_experiment,
        sweep_progress_bar,
        table_block,
    )


@app.cell
def _(mo, nc):
    # All controls come from aif_traffic.notebook_controls (see CLAUDE.md).
    days = nc.days()
    warmup = nc.warmup()
    seed = nc.seed()
    control_interval = nc.control_interval()
    learn_noise = nc.learn_noise()
    noise_regime = nc.noise_regime()
    stationary = nc.stationary()
    time_step = nc.time_step()
    bypass_capacity_scale = nc.bypass_capacity_scale()
    demand_levels = nc.demand_levels()
    run_btn = mo.ui.run_button(label="Run experiment")
    return (
        bypass_capacity_scale,
        control_interval,
        days,
        demand_levels,
        learn_noise,
        noise_regime,
        run_btn,
        seed,
        stationary,
        time_step,
        warmup,
    )


@app.cell
def _(
    bypass_capacity_scale,
    control_interval,
    days,
    demand_levels,
    learn_noise,
    nc,
    noise_regime,
    run_btn,
    seed,
    stationary,
    time_step,
    warmup,
):
    # Window sliders under (and disabled by) the stationary toggle.
    traveller_window = nc.traveller_window(disabled=stationary.value)
    controller_window = nc.controller_window(disabled=stationary.value)
    nc.standard_panel({
        "days": days, "warmup": warmup, "seed": seed,
        "time_step": time_step, "control_interval": control_interval,
        "demand_levels": demand_levels,
        "bypass_capacity_scale": bypass_capacity_scale,
        "learn_noise": learn_noise, "noise_regime": noise_regime,
        "stationary": stationary, "traveller_window": traveller_window,
        "controller_window": controller_window,
    }, run_btn)
    return controller_window, traveller_window


@app.cell
def _(
    AIFControllerSpec,
    Params,
    SimParams,
    bypass_capacity_scale,
    control_interval,
    controller_window,
    days,
    demand_levels,
    demand_scale_of,
    learn_noise,
    noise_regime,
    replace,
    seed,
    stationary,
    time_step,
    traveller_window,
    warmup,
):
    # The shared base of every level (the demand is scaled per level below).
    base_params = replace(
        Params(),
        sim=replace(SimParams(), days=int(days.value), seed=int(seed.value),
                    burn_in=int(warmup.value), dt_min=int(time_step.value)),
        controller=AIFControllerSpec(
            control_interval_min=int(control_interval.value),
            horizon_min=int(control_interval.value),
            controller_window_size=int(controller_window.value)),
    ).with_window_size(int(traveller_window.value)).with_learn_obs_noise(
        bool(learn_noise.value)
    ).with_stationary(bool(stationary.value)).with_noise_regime(
        noise_regime.value
    ).with_bypass_capacity_scale(float(bypass_capacity_scale.value))
    # The chosen levels, lightest first.
    levels = sorted(demand_levels.value, key=demand_scale_of)
    return base_params, levels


@app.cell
def _(base_params, figure_block, levels, mo, plot_demand_levels):
    _SIZE = (9.0, 2.8)   # shape: width, height in inches
    _WIDTH = "90%"       # share of the page width

    mo.vstack([
        mo.md(r"""
    ## The demand levels

    Each level multiplies the peak of both demand streams; the start and the end
    of the day stay the same. Every chart below uses these colours.
    """),
        figure_block("plot_demand_levels",
                     plot_demand_levels(base_params, levels or ["1.0x"],
                                        figsize=_SIZE),
                     width=_WIDTH),
    ])
    return


@app.cell
def _(
    DemandParams,
    base_params,
    cached_run,
    page_defaults,
    demand_scale_of,
    levels,
    replace,
    run_btn,
    run_experiment,
    same_as_on_open,
    sweep_progress_bar,
    usage,
):
    # The default settings (those the page opened with) stay in the cache.
    _pin = same_as_on_open(page_defaults, "exp3", base_params)
    if not run_btn.value or not levels:
        results_by_demand = None
    else:
        _seed = int(base_params.sim.seed)
        _bd = DemandParams()
        results_by_demand = {}
        with (
            usage.run("robustness", demands=list(levels),
                      days=base_params.sim.days, seed=_seed),
            sweep_progress_bar(len(levels), base_params.sim,
                               title="demand levels") as _bar,
        ):
            for _lab in levels:
                _s = demand_scale_of(_lab)
                _p = replace(base_params, demand=replace(
                    _bd, d_AB_max=_bd.d_AB_max * _s, d_CD_max=_bd.d_CD_max * _s))
                _done = [0]

                def _tick(_done=_done):
                    _done[0] += 1
                    _bar.update()

                # Saved to disk (outputs/run_cache/): a level that already ran
                # with these parameters loads in seconds.
                results_by_demand[_lab] = cached_run(
                    "exp3_" + _lab, (_p, _seed),
                    lambda _p=_p, _tick=_tick: run_experiment(
                        _p, seeds=[_seed], on_step=_tick),
                    pin=_pin,
                )
                # A level loaded from disk simulated no days: fill its share.
                for _ in range(int(_p.sim.burn_in) + int(_p.sim.days) - _done[0]):
                    _bar.update()
    default_run = _pin
    return default_run, results_by_demand


@app.cell
def _(SimParams, days, levels, mo):
    # Shared controls: the inspected day (default the last day, as in the
    # paper) and time of day, the network colouring and the animation choice.
    day_sel = mo.ui.slider(
        0, max(int(days.value) - 1, 0), value=max(int(days.value) - 1, 0),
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
    level_sel = mo.ui.dropdown(
        options={"all levels": "All",
                 **{f"{_l} next to 1.0x": _l for _l in levels if _l != "1.0x"}},
        value="all levels", label="levels shown",
    )
    return color_metric, day_sel, level_sel, tod_sel


@app.cell
def _(
    day_sel,
    figure_block,
    figure_placeholder,
    mo,
    plot_within_day_by_demand,
    results_by_demand,
):
    _SIZE = (9.0, 3.0)   # shape: width, height in inches
    _WIDTH = "100%"      # share of the page width

    if results_by_demand is None:
        _top = mo.md("_Click **Run experiment** above to fill this section._")
        _block = figure_block("plot_within_day_by_demand",
                              figure_placeholder("Within one day"))
    else:
        _top = day_sel
        _block = figure_block(
            "plot_within_day_by_demand",
            plot_within_day_by_demand(results_by_demand, day=int(day_sel.value),
                                      figsize=_SIZE),
            width=_WIDTH)
    mo.vstack([
        mo.md(r"""
    ### 1. Within one day

    At light demand (0.8×) many travellers keep the intersection and the green
    split hardly moves. The heavier the demand, the more travellers leave for the
    bypass at the peak, the more green the controller gives the C–D stream, and
    the earlier both start.
    """),
        _top,
        _block,
    ])
    return


@app.cell
def _(
    figure_block,
    figure_placeholder,
    mo,
    plot_across_day_by_demand,
    results_by_demand,
):
    _SIZE = (9.0, 3.0)   # shape: width, height in inches
    _WIDTH = "100%"      # share of the page width

    _block = (figure_block("plot_across_day_by_demand",
                           figure_placeholder("Across days"))
              if results_by_demand is None else
              figure_block("plot_across_day_by_demand",
                           plot_across_day_by_demand(results_by_demand,
                                                     figsize=_SIZE),
                           width=_WIDTH))
    mo.vstack([
        mo.md(r"""
    ### 2. Across days

    Every level settles to its own pattern: the heavier the demand, the smaller
    the share on the intersection, the smaller its green split and the higher the
    cost. The controller's uncertainty falls at every level, more slowly when the
    junction is busier.
    """),
        _block,
    ])
    return


@app.cell
def _(
    animate_demand_levels,
    cached_gif,
    default_run,
    figure_block,
    level_sel,
    mo,
    results_by_demand,
):
    _FIGSIZE = (9.0, 3.0)   # frame: width, height in inches
    _WIDTH = "100%"          # share of the page width

    if results_by_demand is None:
        _body = mo.md("_The animation appears after **Run experiment**._")
    else:
        if level_sel.value == "All":
            _keep = list(results_by_demand)
        else:
            _keep = [_l for _l in ("1.0x", level_sel.value)
                     if _l in results_by_demand]
        _steps = {k: results_by_demand[k].step for k in _keep}
        _gif = cached_gif(
            "demand_levels", (_steps, _FIGSIZE),
            lambda _out: animate_demand_levels(_steps, _out, figsize=_FIGSIZE),
            pin=default_run)
        _body = figure_block("animate_demand_levels",
                             mo.image(_gif, width=_WIDTH))
    mo.vstack([
        mo.md("### 3. Watch it happen: the levels day by day"),
        level_sel,
        _body,
    ])
    return


@app.cell
def _(
    base_params,
    color_metric,
    day_sel,
    figure_block,
    figure_image,
    figure_placeholder,
    mo,
    network_color_max,
    plot_network_state,
    results_by_demand,
    tod_sel,
):
    _NET_SCALE = 1.2           # nodes, arrows and text together
    _NET_SIZE = (6.0, 3.8)     # each graph: width, height in inches
    _NET_WIDTH = "100%"        # each graph: share of its half of the row

    if results_by_demand is None:
        _top = mo.md("_Click **Run experiment** above to fill this section._")
        _block = figure_block("plot_network_state",
                              figure_placeholder("The network at the peak"))
    else:
        _NET = base_params.network
        _vmax = network_color_max([r.step for r in results_by_demand.values()],
                                  _NET, color_metric.value)
        _imgs = []
        for _lab, _res in results_by_demand.items():
            _f = plot_network_state(
                _res.step, _NET, day=int(day_sel.value), tau=int(tod_sel.value),
                color_by=color_metric.value, scale=_NET_SCALE,
                figsize=_NET_SIZE, vmax=_vmax,
                title=f"peak demand {_lab}, day {int(day_sel.value)}, "
                      f"t = {int(tod_sel.value)} min")
            _f.axes[0].set_aspect("auto")
            _imgs.append(figure_image(_f, width=_NET_WIDTH))
        _rows = [mo.hstack(_imgs[_i:_i + 2], widths="equal", gap=1)
                 for _i in range(0, len(_imgs), 2)]
        _top = mo.hstack([day_sel, tod_sel, color_metric], justify="start", gap=2)
        _block = figure_block("plot_network_state", mo.vstack(_rows, gap=1))
    mo.vstack([
        mo.md(r"""
    ### 4. The network at the peak (beyond the paper)

    The same junction at the same moment under each demand level, on one shared
    colour scale. Move the day and time-of-day sliders to watch where each
    level's traffic goes as the peak builds and clears.
    """),
        _top,
        _block,
    ])
    return


@app.cell
def _(mo, paper_demand_table, table_block):
    try:
        _tab = table_block("demand_ten_seed_table", paper_demand_table())
    except Exception:  # the stored summaries are not shipped with this copy
        _tab = mo.md("_The stored ten-seed runs are not available in this copy._")
    mo.vstack([
        mo.md(r"""
    ## Try next

    Change the parameters, click **Run experiment**, and compare with the charts
    above.

    - **Add 1.6×** to the demand levels: the junction saturates. Does the
      controller still keep both queues in check?
    - **Bypass capacity 0.6**: the bypass can now congest as well. Do travellers
      still leave the intersection at heavy demand?
    - **Noise regime off**: exact observations. Do the levels settle faster?
    - **Assume stationary environment off**: both layers learn from a rolling
      window of recent days. Does every level still settle?

    **Ten seeds.** The numbers below come from the paper's stored runs over ten
    seeds (42 to 51), including 1.6×. In those runs the controller forecasts the
    day's inflows from the previous day, as in the benchmark of Section 5.5;
    your runs use the same day's planned inflows, as in Section 5.4. So the two
    are close but not identical.
    """),
        _tab,
    ])
    return


@app.cell
def _(mo, model_in_brief):
    mo.accordion({
        "The model in brief": mo.md(model_in_brief("varying_demand")),
    })
    return


if __name__ == "__main__":
    app.run()
