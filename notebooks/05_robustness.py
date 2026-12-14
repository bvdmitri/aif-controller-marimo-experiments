"""Experiment 5: robustness to demand (paper Section 5.4).

The AIF signal controller and the travellers are re-run with the peak A--B and
C--D demand scaled by 0.8, 1.0, 1.2 and 1.4. Within a day, the route flows and
the green split should shift with the load; across days, each load should settle
to its own route split and signal policy.
"""

import marimo

__generated_with = "0.23.7"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from aif_traffic.usage_log import usage_log

    usage = usage_log("05_robustness")
    return mo, usage


@app.cell
def _(mo):
    mo.md(
        r"""
        # Experiment 5: Robustness to demand

        *Paper Section 5.4.* Does the coupled system keep coordinating as the network
        fills up? The AIF controller is re-run with the peak A--B and C--D demand scaled
        by $0.8$, $1.0$, $1.2$ and $1.4$, one coloured line per level.

        - **Within the day**: the flows on the intersection route $Q_\alpha$ and on the
          bypass $Q_\beta$, and the green split $\phi_2$. As demand rises, look for more
          travellers on the bypass at the peak and a split that shifts with them.
        - **Across days**: the share of travellers on $\alpha$, the daily mean green
          split and the system cost, with the controller's uncertainty about the cost.
          Each level should settle to its own route split and signal policy.

        The paper backs this with 270 ninety-day runs over ten seeds, demand from 0.8×
        to 1.6× and all information settings: the median drift of the daily cost over
        the last 30 days was 1.9%, against day-to-day fluctuations of about 5%. That is
        an empirical finding for this network, not a proof.
        """
    )
    return


@app.cell
def _():
    from dataclasses import replace

    from aif_traffic import notebook_controls as nc
    from aif_traffic.explainers import explainer_pointer, notebook_explainer
    from aif_traffic.notebook_io import figure_block, sweep_progress_bar
    from aif_traffic.parameters import (
        AIFControllerSpec,
        DemandParams,
        Params,
        SimParams,
    )
    from aif_traffic.plotting import (
        figure_placeholder,
        plot_across_day_by_demand,
        plot_within_day_by_demand,
        setup_style,
    )
    from aif_traffic.simulator import run_experiment

    setup_style()
    return (
        AIFControllerSpec,
        DemandParams,
        Params,
        SimParams,
        explainer_pointer,
        figure_block,
        figure_placeholder,
        nc,
        notebook_explainer,
        plot_across_day_by_demand,
        plot_within_day_by_demand,
        replace,
        run_experiment,
        sweep_progress_bar,
    )


@app.cell
def _(explainer_pointer, mo):
    mo.md(explainer_pointer())
    return


@app.cell
def _(mo, nc):
    # All controls come from aif_traffic.notebook_controls (shared across the
    # experiments; see CLAUDE.md). Traffic demand is swept (hard-coded list
    # below), so it is not a panel slider; no controller->traveller signal is used.
    days = nc.days()
    warmup = nc.warmup()
    seed = nc.seed()
    control_interval = nc.control_interval()
    learn_noise = nc.learn_noise()
    noise_regime = nc.noise_regime()
    stationary = nc.stationary()
    time_step = nc.time_step()

    run_btn = mo.ui.run_button(label="Run the demand-robustness sweep")
    return (
        control_interval,
        days,
        learn_noise,
        noise_regime,
        run_btn,
        seed,
        stationary,
        time_step,
        warmup,
    )


@app.cell
def _(control_interval, days, learn_noise, nc,
      noise_regime, run_btn, seed, stationary, time_step, warmup):
    # Window sliders under (and disabled by) the stationary toggle.
    traveller_window = nc.traveller_window(disabled=stationary.value)
    controller_window = nc.controller_window(disabled=stationary.value)

    controls = nc.standard_panel({
        "days": days, "warmup": warmup, "seed": seed,
        "time_step": time_step, "control_interval": control_interval,
        "learn_noise": learn_noise, "noise_regime": noise_regime,
        "stationary": stationary, "traveller_window": traveller_window,
        "controller_window": controller_window,
    }, run_btn)
    controls
    return controller_window, traveller_window


@app.cell
def _(
    AIFControllerSpec,
    Params,
    SimParams,
    control_interval,
    controller_window,
    days,
    learn_noise,
    noise_regime,
    replace,
    seed,
    stationary,
    time_step,
    traveller_window,
    warmup,
):
    # Base params: fixed AIF controller, no controller->traveller signal; traffic
    # demand is scaled per run in the sweep below.
    _base = replace(
        Params(),
        sim=replace(SimParams(), days=int(days.value), seed=int(seed.value),
                    burn_in=int(warmup.value), dt_min=int(time_step.value)),
        controller=AIFControllerSpec(
            control_interval_min=int(control_interval.value),
            horizon_min=int(control_interval.value),
            controller_window_size=int(controller_window.value)),
    )
    base_params = (
        _base
        .with_window_size(int(traveller_window.value))
        .with_learn_obs_noise(bool(learn_noise.value))
        .with_stationary(bool(stationary.value))
        .with_noise_regime(noise_regime.value)
    )
    DEMAND_SCALES = [0.8, 1.0, 1.2, 1.4]
    return DEMAND_SCALES, base_params


@app.cell
def _(DEMAND_SCALES, DemandParams, base_params, replace, run_btn,
      run_experiment, seed, sweep_progress_bar, usage):
    # Demand sweep: re-run the coupled system at each peak-demand scale.
    # Result shape: {scale_label: ExperimentResult}.
    if not run_btn.value:
        results_by_demand = None
    else:
        results_by_demand = {}
        with (
            usage.run("robustness", demands=list(DEMAND_SCALES),
                      days=base_params.sim.days, seed=base_params.sim.seed),
            sweep_progress_bar(len(DEMAND_SCALES), base_params.sim,
                               title="demand robustness") as _bar,
        ):
            for _s in DEMAND_SCALES:
                _demand = replace(DemandParams(),
                                  d_AB_max=DemandParams().d_AB_max * _s,
                                  d_CD_max=DemandParams().d_CD_max * _s)
                _p = replace(base_params, demand=_demand)
                results_by_demand[f"{_s:g}x"] = run_experiment(
                    _p, seeds=[int(seed.value)], on_step=_bar.update)
    return (results_by_demand,)


@app.cell
def _(figure_block, figure_placeholder, plot_within_day_by_demand,
      results_by_demand):
    fig_within = (
        figure_placeholder("Within-day adaptation, one line per demand scale")
        if results_by_demand is None
        else plot_within_day_by_demand(results_by_demand)
    )
    figure_block("plot_within_day_by_demand", fig_within)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_across_day_by_demand,
      results_by_demand):
    fig_across = (
        figure_placeholder("Across-day learning, one line per demand scale")
        if results_by_demand is None
        else plot_across_day_by_demand(results_by_demand)
    )
    figure_block("plot_across_day_by_demand", fig_across)
    return


@app.cell
def _(mo, notebook_explainer):
    mo.md(notebook_explainer("robustness"))
    return


if __name__ == "__main__":
    app.run()
