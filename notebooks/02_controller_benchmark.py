"""Experiment 2: Controller benchmark comparison.

Runs the same network and demand under the controllers of the paper's benchmark
(Section 5.5): three constant fixed-time plans (FT1, FT2, FT3), the perfect
information baseline (PI*), reactive feedback with the paper gain and with a
tuned gain (RF, RF*), cycle-based max pressure (MP), real-time Webster (RW*),
anticipatory control (AC) and the Active Inference controller (AIF). It compares
the most relevant outcomes: total system cost, who carries it, queues, and how
steadily each controller drives the green split. Scalar day-series are overlaid
on one chart; the green-split policy is shown one panel per controller. The
paper's ten-seed tables are rebuilt from the committed run summaries at the end.
"""

import marimo

__generated_with = "0.23.7"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # Experiment 2: Controller benchmark comparison

        The same network and demand under the controllers of the paper's
        benchmark, swapping only the control strategy:

        * **FT1, FT2, FT3**: constant fixed-time plans that give the A--B
          movement a split of $0.45$, $0.28$ and $0.65$;
        * **PI\***: the perfect information baseline, the best constant or
          three-block fixed-time plan, chosen by replaying the same day for every
          candidate plan with the true demand and the travellers' responses. No
          deployable controller has that information, so PI\* is the reference
          for the lowest cost a fixed plan can attain, not a deployable benchmark;
        * **RF** and **RF\***: reactive (SCOOT-like) queue feedback with the
          paper gain and with a gain tuned for the demand level;
        * **MP**: cycle-based max pressure; **RW\***: real-time Webster with a
          tuned arrival window;
        * **AC**: anticipatory (predictive) control; **AIF**: the Active
          Inference controller.

        Pick the controllers, set the parameters, click **Run**, and read the
        comparison below. One seed is run here; the paper averages ten, and its
        tables are rebuilt at the bottom of this page from the committed run
        summaries.
        """
    )
    return


@app.cell
def _():
    from dataclasses import replace

    from aif_traffic import notebook_controls as nc
    from aif_traffic.benchmark import (
        MODEL_BASED,
        REFERENCE,
        benchmark_specs,
        is_constant_plan,
        paper_benchmark_tables,
        tuned_settings,
    )
    from aif_traffic.explainers import explainer_pointer, notebook_explainer
    from aif_traffic.notebook_io import (
        figure_block,
        is_deployed,
        outputs_dir,
        sweep_progress_bar,
        table_block,
    )
    from aif_traffic.parameters import (
        AIFControllerSpec,
        Params,
        SimParams,
    )
    from aif_traffic.plotting import (
        animate_controller_comparison,
        controller_summary,
        figure_placeholder,
        plot_change_vs_reference,
        plot_controller_metrics,
        plot_controller_queue_comparison,
        plot_green_split_heatmaps_by_controller,
        plot_learned_obs_noise,
        plot_within_day_queue_by_controller,
        setup_style,
    )
    from aif_traffic.simulator import run_experiment

    setup_style()
    return (
        AIFControllerSpec,
        MODEL_BASED,
        Params,
        REFERENCE,
        SimParams,
        animate_controller_comparison,
        benchmark_specs,
        controller_summary,
        explainer_pointer,
        figure_block,
        figure_placeholder,
        is_constant_plan,
        is_deployed,
        nc,
        notebook_explainer,
        outputs_dir,
        paper_benchmark_tables,
        plot_change_vs_reference,
        plot_controller_metrics,
        plot_controller_queue_comparison,
        plot_green_split_heatmaps_by_controller,
        plot_learned_obs_noise,
        plot_within_day_queue_by_controller,
        replace,
        run_experiment,
        sweep_progress_bar,
        table_block,
        tuned_settings,
    )


@app.cell
def _(explainer_pointer, mo):
    mo.md(explainer_pointer())
    return


@app.cell
def _(mo, nc):
    # All controls come from aif_traffic.notebook_controls (shared across the
    # experiments; see CLAUDE.md). No controller->traveller signal is used in the
    # benchmark, so there are no communication controls.
    days = nc.days()
    warmup = nc.warmup()
    seed = nc.seed()
    control_interval = nc.control_interval()
    demand_scale = nc.demand_scale()
    learn_noise = nc.learn_noise()
    noise_regime = nc.noise_regime()
    stationary = nc.stationary()
    controllers = nc.controllers()
    forecast = nc.forecast()
    gamma = nc.gamma()
    omega = nc.omega()
    sigma_pref = nc.sigma_pref()
    phi_grid = nc.phi_grid()
    k_L = nc.k_L()
    time_step = nc.time_step()
    bypass_capacity_scale = nc.bypass_capacity_scale()

    run_btn = mo.ui.run_button(label="Run experiment")
    return (
        bypass_capacity_scale,
        control_interval,
        controllers,
        days,
        demand_scale,
        forecast,
        gamma,
        k_L,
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
def _(bypass_capacity_scale, control_interval, controllers, days,
      demand_scale, forecast, gamma, k_L, learn_noise, nc, noise_regime, omega,
      phi_grid, run_btn, seed, sigma_pref, stationary, time_step, warmup):
    # Window sliders under (and disabled by) the stationary toggle.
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
        "controllers": controllers, "forecast": forecast,
        "gamma": gamma, "omega": omega, "sigma_pref": sigma_pref,
        "phi_grid": phi_grid, "k_L": k_L,
    }, run_btn)
    controls
    return controller_window, traveller_window


@app.cell
def _(demand_scale, mo, tuned_settings):
    # The starred settings were tuned per demand level (five tuning seeds, as
    # in the paper); the run uses the tuned level nearest the slider.
    _level, _t = tuned_settings(float(demand_scale.value))
    _plan = ", ".join(f"{x:.2f}" for x in _t["SFT"])
    mo.callout(
        mo.md(
            f"PI\\*, RF\\* and RW\\* use the settings tuned at demand "
            f"**{_level:g}×**, the tuned level nearest the demand-scale slider "
            f"(tuned levels 0.8 to 1.6): PI\\* splits {_plan} for minutes "
            f"0–100, 100–200 and 200–300; RF\\* gain {_t['RF']:g}; RW\\* window "
            f"{int(_t['RW'])} min."
        ),
        kind="info",
    )
    return


@app.cell
def _(
    AIFControllerSpec,
    MODEL_BASED,
    Params,
    SimParams,
    benchmark_specs,
    bypass_capacity_scale,
    control_interval,
    controller_window,
    controllers,
    days,
    demand_scale,
    forecast,
    gamma,
    k_L,
    learn_noise,
    noise_regime,
    stationary,
    omega,
    warmup,
    phi_grid,
    replace,
    run_btn,
    run_experiment,
    seed,
    sigma_pref,
    sweep_progress_bar,
    time_step,
    traveller_window,
):
    if not run_btn.value or not controllers.value:
        results_by_ctrl = None
    else:
        ci = int(control_interval.value)
        base = Params()
        scale = float(demand_scale.value)
        specs = benchmark_specs(
            controllers.value, demand_scale=scale, phi_sat=base.signal.phi_sat,
            control_interval_min=ci, k_L=float(k_L.value),
            aif_spec=AIFControllerSpec(
                horizon_min=ci,
                gamma=float(gamma.value), omega=float(omega.value),
                sigma_pref=float(sigma_pref.value),
                phi_grid_size=int(phi_grid.value),
                controller_window_size=int(controller_window.value)),
        )
        demand = replace(
            base.demand,
            d_AB_max=base.demand.d_AB_max * scale,
            d_CD_max=base.demand.d_CD_max * scale,
        )
        results_by_ctrl = {}
        _sim = replace(SimParams(), days=int(days.value), seed=int(seed.value),
                       burn_in=int(warmup.value), dt_min=int(time_step.value))
        with sweep_progress_bar(len(specs), _sim, title="controllers") as _bar:
            for _name, _spec in specs.items():
                # Each controller is compared on the same coupled network; no
                # controller->traveller signal is used. Learn-noise per checkbox.
                _p = replace(
                    base,
                    sim=_sim,
                    controller=_spec,
                    demand=demand,
                ).with_window_size(
                    int(traveller_window.value)
                ).with_learn_obs_noise(bool(learn_noise.value)).with_stationary(
                    bool(stationary.value)).with_noise_regime(
                    noise_regime.value
                ).with_bypass_capacity_scale(float(bypass_capacity_scale.value))
                if _name in MODEL_BASED:
                    # Only AC and AIF forecast their inflows; real-time Webster
                    # measures the arrivals before each decision itself.
                    _p = _p.with_controller_forecast(forecast.value)
                results_by_ctrl[_name] = run_experiment(
                    _p, seeds=[int(seed.value)], on_step=_bar.update,
                )
    return (results_by_ctrl,)


@app.cell
def _(figure_block, figure_placeholder, plot_controller_metrics, results_by_ctrl):
    fig_metrics = (
        figure_placeholder("System cost, peak queue, signal variation")
        if results_by_ctrl is None
        else plot_controller_metrics(results_by_ctrl)
    )
    figure_block("plot_controller_metrics", fig_metrics)
    return


@app.cell
def _(figure_block, figure_placeholder, is_constant_plan,
      plot_change_vs_reference, results_by_ctrl):
    # Who pays: change of every controller against AIF in system cost and in
    # the A-B and C-D travel times, day-paired over the steady-state window. The
    # constant fixed-time plans are off this scale and left out, as in the paper.
    _bars = (
        None if results_by_ctrl is None
        else {k: v for k, v in results_by_ctrl.items() if not is_constant_plan(k)}
    )
    fig_change = (
        figure_placeholder("Change against AIF (select AIF and another controller)")
        if _bars is None or "aif" not in _bars or len(_bars) < 2
        else plot_change_vs_reference(_bars, "aif")
    )
    figure_block("plot_change_vs_reference", fig_change,
                 extra="_The constant fixed-time plans FT1 to FT3 are not shown "
                 "here; their costs are in the summary table._")
    return


@app.cell
def _(figure_block, figure_placeholder, plot_controller_queue_comparison,
      results_by_ctrl):
    # System cost plus the daily total network queue L2+L5+L6, mean + within-day
    # range.
    fig_queue_cmp = (
        figure_placeholder("System cost & total queue by controller")
        if results_by_ctrl is None
        else plot_controller_queue_comparison(results_by_ctrl)
    )
    figure_block("plot_controller_queue_comparison", fig_queue_cmp)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_within_day_queue_by_controller,
      results_by_ctrl):
    # Within-day queue on the two signalised approaches L2 / L6, one line per
    # controller, at the representative (last) day.
    fig_within_q = (
        figure_placeholder("Within-day queue on L2/L6 by controller")
        if results_by_ctrl is None
        else plot_within_day_queue_by_controller(results_by_ctrl)
    )
    figure_block("plot_within_day_queue_by_controller", fig_within_q)
    return


@app.cell
def _(figure_block, figure_placeholder, learn_noise, plot_learned_obs_noise,
      results_by_ctrl):
    # The AIF controller's learned observation noise (only when the VB checkbox
    # is on; the other controllers have no queue belief to learn noise for).
    fig_obs_noise = (
        plot_learned_obs_noise(results_by_ctrl["aif"].controller)
        if (results_by_ctrl is not None and "aif" in results_by_ctrl
            and bool(learn_noise.value))
        else figure_placeholder(
            "Learned observation noise (select AIF and enable the checkbox)")
    )
    figure_block("plot_learned_obs_noise", fig_obs_noise)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_green_split_heatmaps_by_controller,
      results_by_ctrl):
    # Constant fixed-time plans are a single flat colour and are left out, as in
    # the paper's green-split figure (2 x 3 for its six non-constant controllers).
    fig_heatmaps = (
        figure_placeholder("Green split by controller")
        if results_by_ctrl is None
        else plot_green_split_heatmaps_by_controller(results_by_ctrl)
    )
    figure_block("plot_green_split_heatmaps_by_controller", fig_heatmaps)
    return


@app.cell
def _(REFERENCE, controller_summary, results_by_ctrl, table_block):
    summary_df = (
        None if results_by_ctrl is None
        else controller_summary(results_by_ctrl, reference=REFERENCE)
    )
    table_block(
        "controller_summary", summary_df,
        extra="_`dSC_vs_PI_pct` appears when PI\\* is among the selected "
        "controllers._",
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ### Paper results (ten seeds)

        The two tables below are the paper's benchmark tables, rebuilt from the
        committed summaries of the cached multi-seed runs (ten evaluation seeds,
        last 30 of 90 days; AC and AIF forecast from the previous day's inflows;
        starred settings tuned per demand level on five separate seeds). Both
        report each controller relative to the perfect information baseline PI\*,
        the lowest cost a fixed plan attains. They do not depend on the controls
        above.
        """
    )
    return


@app.cell
def _(paper_benchmark_tables):
    try:
        paper_nominal, paper_by_demand = paper_benchmark_tables()
        paper_note = None
    except Exception as _err:  # summaries or experiment scripts not shipped
        paper_nominal = paper_by_demand = None
        paper_note = (
            "_The committed run summaries (`experiments/results/summary.csv`) are "
            f"not available here ({type(_err).__name__}); see the repository._"
        )
    return paper_by_demand, paper_nominal, paper_note


@app.cell
def _(paper_nominal, paper_note, table_block):
    table_block("paper_benchmark_nominal", paper_nominal, extra=paper_note,
                round_to=1)
    return


@app.cell
def _(paper_by_demand, paper_note, table_block):
    table_block("paper_benchmark_by_demand", paper_by_demand, extra=paper_note)
    return


@app.cell
def _(is_deployed, mo):
    make_gif = mo.ui.checkbox(value=False, label="Render per-day comparison gif")
    make_gif if not is_deployed() else mo.md("")
    return (make_gif,)


@app.cell
def _(
    animate_controller_comparison,
    figure_block,
    is_deployed,
    make_gif,
    mo,
    outputs_dir,
    results_by_ctrl,
):
    if results_by_ctrl is None or is_deployed() or not make_gif.value:
        gif_view = mo.md("")
    else:
        gif_path = animate_controller_comparison(
            results_by_ctrl, outputs_dir() / "controller_comparison_days.gif",
        )
        gif_view = figure_block("animate_controller_comparison",
                                mo.image(str(gif_path)))
    gif_view
    return


@app.cell
def _(mo, notebook_explainer):
    mo.md(notebook_explainer("controller_benchmark"))
    return


if __name__ == "__main__":
    app.run()
