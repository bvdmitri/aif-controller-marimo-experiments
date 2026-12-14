"""Experiment 3: information for travellers (paper Section 5.3).

The controller and the traveller population are fixed; only what travellers
learn about the network changes. The ``communication mechanism`` dropdown picks
the channel:

* **Extra observations** (default, the paper's experiment): after the day, the
  realised queue (CG) and/or green split (SN) of the route a traveller did not
  take; or the live queues of both routes just before departure (LC, LC+SN),
  for that day's choice only. Settings BL/CG/SN/CG+SN/LC/LC+SN.
* **Belief sharing** (exploratory): the AIF controller's own forecast, its queue
  belief (QB) and/or planned split (SP), fused by compliant travellers at
  decision time. Settings BL/QB/SP/QB+SP at full compliance.
* **Both**: each channel alone and combined (BL/CG+SN/QB+SP/CG+SN+QB+SP).
* **Disable**: BL only.
"""

import marimo

__generated_with = "0.23.7"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from aif_traffic.usage_log import usage_log

    usage = usage_log("03_information_communication")
    return mo, usage


@app.cell
def _(mo):
    mo.md(
        r"""
        # Experiment 3: Information for travellers

        *Paper Section 5.3.* The controller and the traveller population are fixed;
        only what travellers learn about the network changes. In the default channel the
        controller relays, after the day, the realised queue (CG) and/or green split
        (SN) of the route a traveller did not take, or shows every traveller the current
        queues just before departure (LC, LC+SN). BL relays nothing.

        In the paper (ten seeds), more information does not mean lower cost. Relaying
        the queue raises the system cost by 5.0% and live queues raise it by 8.8%, while
        relaying the green split lowers it by 3.2%. The intersection route is quiet at
        the peak only because travellers expect it to be busy; tell them it is quiet and
        they come back. Watch the share of travellers on $\alpha$ under CG and LC, and
        which stream pays in the *who pays* chart.

        The *communication mechanism* dropdown can also run belief sharing, in which the
        AIF controller shares its own forecast (exploratory, not in the paper). Set the
        parameters, click **Run**, and read the overlay below.
        """
    )
    return


@app.cell
def _():
    from dataclasses import replace

    from aif_traffic import notebook_controls as nc
    from aif_traffic.explainers import explainer_pointer, notebook_explainer
    from aif_traffic.notebook_io import (
        figure_block,
        sweep_progress_bar,
        table_block,
    )
    from aif_traffic.parameters import (
        AIFControllerSpec,
        BeliefSignal,
        DemandParams,
        ObservationSignal,
        Params,
        SimParams,
    )
    from aif_traffic.plotting import (
        communication_cost_table,
        communication_summary_table,
        figure_placeholder,
        plot_belief_sd_sweep,
        plot_change_vs_reference,
        plot_communication_cost,
        plot_day_overview_grid,
        plot_queue_belief_day,
        plot_route_choice_heatmaps,
        plot_sweep_metrics,
        plot_within_day_by_setting,
        plot_within_day_communication,
        setup_style,
    )
    from aif_traffic.simulator import run_experiment

    setup_style()
    return (
        AIFControllerSpec,
        BeliefSignal,
        DemandParams,
        ObservationSignal,
        Params,
        SimParams,
        communication_cost_table,
        communication_summary_table,
        explainer_pointer,
        figure_block,
        figure_placeholder,
        nc,
        notebook_explainer,
        plot_belief_sd_sweep,
        plot_change_vs_reference,
        plot_communication_cost,
        plot_day_overview_grid,
        plot_queue_belief_day,
        plot_route_choice_heatmaps,
        plot_sweep_metrics,
        plot_within_day_by_setting,
        plot_within_day_communication,
        replace,
        run_experiment,
        sweep_progress_bar,
        table_block,
    )


@app.cell
def _(explainer_pointer, mo):
    mo.md(explainer_pointer())
    return


@app.cell
def _(mo, nc):
    # All controls come from aif_traffic.notebook_controls (shared across the
    # experiments; see CLAUDE.md). The comm_mechanism dropdown selects which
    # information channel is swept. compliance gates the belief-sharing channel
    # only (extra observations reach everyone); the AIF-tuning knobs are not used
    # here.
    comm_mechanism = nc.comm_mechanism()
    days = nc.days()
    warmup = nc.warmup()
    seed = nc.seed()
    control_interval = nc.control_interval()
    demand_scale = nc.demand_scale()
    learn_noise = nc.learn_noise()
    noise_regime = nc.noise_regime()
    stationary = nc.stationary()
    compliance = nc.compliance()
    time_step = nc.time_step()
    bypass_capacity_scale = nc.bypass_capacity_scale()

    run_btn = mo.ui.run_button(label="Run all communication settings")
    return (
        bypass_capacity_scale,
        comm_mechanism,
        compliance,
        control_interval,
        days,
        demand_scale,
        learn_noise,
        noise_regime,
        run_btn,
        seed,
        stationary,
        time_step,
        warmup,
    )


@app.cell
def _(bypass_capacity_scale, comm_mechanism, compliance, control_interval, days,
      demand_scale, learn_noise, nc, noise_regime, run_btn, seed, stationary,
      time_step, warmup):
    # Window sliders under (and disabled by) the stationary toggle; see the
    # note in Experiment 1's control panel.
    traveller_window = nc.traveller_window(disabled=stationary.value)
    controller_window = nc.controller_window(disabled=stationary.value)

    controls = nc.standard_panel({
        "comm_mechanism": comm_mechanism,
        "days": days, "warmup": warmup, "seed": seed,
        "time_step": time_step, "control_interval": control_interval,
        "demand_scale": demand_scale,
        "bypass_capacity_scale": bypass_capacity_scale,
        "learn_noise": learn_noise, "noise_regime": noise_regime,
        "stationary": stationary, "traveller_window": traveller_window,
        "controller_window": controller_window,
        "compliance": compliance,
    }, run_btn)
    controls
    return controller_window, traveller_window


@app.cell
def _(
    AIFControllerSpec,
    BeliefSignal,
    DemandParams,
    ObservationSignal,
    Params,
    SimParams,
    bypass_capacity_scale,
    comm_mechanism,
    compliance,
    control_interval,
    controller_window,
    days,
    demand_scale,
    learn_noise,
    noise_regime,
    replace,
    run_btn,
    run_experiment,
    seed,
    stationary,
    sweep_progress_bar,
    time_step,
    traveller_window,
    usage,
    warmup,
):
    if not run_btn.value:
        results_by_setting = None
        sweep_params = None
    else:
        base_d = DemandParams()
        _scale = float(demand_scale.value)
        _demand = replace(
            base_d,
            d_AB_max=base_d.d_AB_max * _scale,
            d_CD_max=base_d.d_CD_max * _scale,
        )
        # compliance gates the belief-sharing channel only; extra observations
        # reach every traveller regardless.
        _base = replace(
            Params(),
            sim=replace(SimParams(), days=int(days.value), seed=int(seed.value),
                        burn_in=int(warmup.value), dt_min=int(time_step.value)),
            controller=AIFControllerSpec(
                control_interval_min=int(control_interval.value),
                horizon_min=int(control_interval.value),
                controller_window_size=int(controller_window.value)),
            demand=_demand,
        ).with_compliance(
            float(compliance.value)
        ).with_window_size(int(traveller_window.value)).with_learn_obs_noise(
            bool(learn_noise.value)
        ).with_stationary(bool(stationary.value)).with_noise_regime(
            noise_regime.value
        ).with_bypass_capacity_scale(float(bypass_capacity_scale.value))

        _CG = ObservationSignal.ROUTE_CONGESTION
        _SN = ObservationSignal.SIGNAL_CONTROL
        _QB = BeliefSignal.QUEUE_BELIEF
        _SP = BeliefSignal.SPLIT_PLAN
        _mech = comm_mechanism.value
        if _mech == "Disable":
            _settings = {"BL": _base}
        elif _mech == "Belief sharing":
            # Belief sharing is studied at full compliance (the swept content is
            # what the controller shares, not who listens).
            _bb = _base.with_compliance(1.0)
            _settings = {
                "BL": _bb.with_belief_signals(),
                "QB": _bb.with_belief_signals(_QB),
                "SP": _bb.with_belief_signals(_SP),
                "QB+SP": _bb.with_belief_signals(_QB, _SP),
            }
        elif _mech == "Both":
            _bb = _base.with_compliance(1.0)
            _settings = {
                "BL": _bb,
                "CG+SN": _bb.with_extra_observations(_CG, _SN),
                "QB+SP": _bb.with_belief_signals(_QB, _SP),
                "CG+SN+QB+SP": _bb.with_extra_observations(_CG, _SN).with_belief_signals(_QB, _SP),
            }
        else:  # "Extra observations" (default)
            _settings = {
                "BL": _base.with_extra_observations(),
                "CG": _base.with_extra_observations(_CG),
                "SN": _base.with_extra_observations(_SN),
                "CG+SN": _base.with_extra_observations(_CG, _SN),
                # Live congestion: the current queues of both routes, seen just
                # before departure (within-day, not stored in the smoother).
                "LC": _base.with_extra_observations().with_realtime(True),
                "LC+SN": _base.with_extra_observations(_SN).with_realtime(True),
            }
        results_by_setting = {}
        sweep_params = _base
        with (
            usage.run("information", settings=list(_settings), demand=_scale,
                      days=_base.sim.days, seed=_base.sim.seed,
                      compliance=float(compliance.value)),
            sweep_progress_bar(
                len(_settings), _base.sim, title="communication settings"
            ) as _bar,
        ):
            for _name, _p in _settings.items():
                # Snapshot every day so the per-setting belief-vs-realised chart
                # has the travellers' posterior on the days it overlays.
                results_by_setting[_name] = run_experiment(
                    _p, seeds=[int(seed.value)], on_step=_bar.update,
                    snapshot_days=range(int(days.value)))
    return results_by_setting, sweep_params


@app.cell
def _(figure_block, figure_placeholder, plot_sweep_metrics, results_by_setting):
    # 2x2 grid layout of the sweep overlay.
    fig_comm = (
        figure_placeholder("Communication settings overlay")
        if results_by_setting is None
        else plot_sweep_metrics(results_by_setting, layout="grid")
    )
    figure_block("plot_sweep_metrics", fig_comm)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_belief_sd_sweep,
      results_by_setting):
    # The value-of-information readout: traveller belief SD on TT_alpha and the
    # controller's belief SD per setting (the paper's belief-uncertainty figure).
    fig_belief_sd = (
        figure_placeholder("Belief uncertainty by setting")
        if results_by_setting is None
        else plot_belief_sd_sweep(results_by_setting)
    )
    figure_block("plot_belief_sd_sweep", fig_belief_sd)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_communication_cost,
      results_by_setting):
    # Total system cost per setting: the daily trend plus post-convergence
    # mean +/- SD bars; with the change chart below it covers the paper's
    # system-cost-by-setting figure.
    fig_comm_cost = (
        figure_placeholder("System cost by setting")
        if results_by_setting is None
        else plot_communication_cost(results_by_setting)
    )
    figure_block("plot_communication_cost", fig_comm_cost)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_change_vs_reference,
      results_by_setting):
    # Who pays: change against the baseline in system cost and in the A-B and
    # C-D travel times, day-paired over the steady-state window.
    fig_change = (
        figure_placeholder("Change against the baseline")
        if results_by_setting is None or "BL" not in results_by_setting
        else plot_change_vs_reference(results_by_setting, "BL")
    )
    figure_block("plot_change_vs_reference", fig_change)
    return


@app.cell
def _(communication_cost_table, results_by_setting, table_block):
    # System-cost summary per setting (avg / best / worst / std): the numbers
    # that replace the noisy day-by-day cost chart in the paper figure.
    comm_cost_df = (
        None if results_by_setting is None
        else communication_cost_table(results_by_setting)
    )
    table_block("communication_cost_table", comm_cost_df)
    return


@app.cell
def _(communication_summary_table, results_by_setting, table_block):
    # The numbers behind the sweep overlay: cost / belief SD / share per setting.
    comm_df = (
        None if results_by_setting is None
        else communication_summary_table(results_by_setting)
    )
    table_block("communication_summary_table", comm_df)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_within_day_by_setting,
      results_by_setting, sweep_params):
    fig_by_setting = (
        figure_placeholder("Within-day belief vs reality by setting")
        if results_by_setting is None
        else plot_within_day_by_setting(results_by_setting, sweep_params)
    )
    figure_block("plot_within_day_by_setting", fig_by_setting)
    return


@app.cell
def _(day_sel, figure_block, figure_placeholder, mo,
      plot_within_day_communication, results_by_setting, sweep_params):
    # Within-day communication grid: realised vs believed travel times
    # (travellers, routes alpha/beta) and queues (controller, L2/L6), one line
    # per setting, for the inspected day.
    fig_wd_comm = (
        figure_placeholder("Within-day realised vs belief by setting")
        if results_by_setting is None
        else plot_within_day_communication(
            results_by_setting, sweep_params, day=int(day_sel.value)
        )
    )
    _out = figure_block("plot_within_day_communication", fig_wd_comm,
                        extra="Follows the **inspect day** slider below.")
    mo.vstack([day_sel, _out]) if results_by_setting is not None else _out
    return (fig_wd_comm,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ### Controller belief against the realised queue

        For one setting and day: the AIF controller's posterior over the within-day
        queue (mean $\pm 1\sigma$) drawn over that day's realised queue. Under belief
        sharing, this posterior is what the controller broadcasts.
        """
    )
    return


@app.cell
def _(figure_block, figure_placeholder, plot_day_overview_grid,
      results_by_setting):
    # At-a-glance comparison of the first / middle / last day (shared Y per row),
    # so the day-to-day change is visible without moving the slider below. Shown
    # for the richest (last) setting of the sweep; the dropdown below drills into
    # any setting/day.
    _ov_key = (
        None if results_by_setting is None
        else list(results_by_setting.keys())[-1]
    )
    fig_overview = (
        figure_placeholder("Multi-day overview")
        if results_by_setting is None
        else plot_day_overview_grid(results_by_setting[_ov_key].step)
    )
    figure_block(
        "plot_day_overview_grid", fig_overview,
        extra=(
            None if _ov_key is None
            else f"_Shown for the **{_ov_key}** setting; use the dropdown below "
            "to drill into any setting and day._"
        ),
    )
    return (fig_overview,)


@app.cell
def _(days, mo, results_by_setting):
    # Defined once; displayed as a synced copy directly above the belief chart.
    # Options follow whichever settings the selected mechanism actually swept.
    _labels = list(results_by_setting.keys()) if results_by_setting else ["BL"]
    setting_sel = mo.ui.dropdown(
        options=_labels, value=_labels[-1], label="setting",
    )
    day_sel = mo.ui.slider(
        0, max(int(days.value) - 1, 0),
        value=max(int(days.value) - 1, 0),
        label="inspect day",
    )
    return day_sel, setting_sel


@app.cell
def _(day_sel, figure_block, figure_placeholder, mo, plot_queue_belief_day,
      results_by_setting, setting_sel):
    fig_belief = (
        figure_placeholder("Controller belief vs realised queue")
        if results_by_setting is None
        else plot_queue_belief_day(
            results_by_setting[setting_sel.value].step, day=int(day_sel.value)
        )
    )
    _out = figure_block("plot_queue_belief_day", fig_belief,
                        extra="Pick the **setting** and **inspect day** above.")
    _controls = mo.hstack([setting_sel, day_sel], justify="start", gap=2)
    mo.vstack([_controls, _out]) if results_by_setting is not None else _out
    return (fig_belief,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ### When travellers take the intersection

        The overlay above shows where each setting settles; these heatmaps show when
        within the day travellers take the intersection route $\alpha$ (share
        $P_\alpha$ over day $\times$ time of day), one column per setting, followed by
        the same view of the queue $L_2$. Compare each setting with BL: a pattern that
        keeps shifting, or a peak queue that grows, means the information makes
        travellers switch together.
        """
    )
    return


@app.cell
def _(figure_block, figure_placeholder, plot_route_choice_heatmaps,
      results_by_setting):
    fig_routes = (
        figure_placeholder("Route-choice heatmaps")
        if results_by_setting is None
        else plot_route_choice_heatmaps(results_by_setting)
    )
    figure_block("plot_route_choice_heatmaps", fig_routes)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_route_choice_heatmaps,
      results_by_setting):
    # Across-day queue patterns (L_2) alongside the route-choice patterns above.
    fig_queue_hm = (
        figure_placeholder("Queue heatmaps by setting")
        if results_by_setting is None
        else plot_route_choice_heatmaps(results_by_setting, value="L2")
    )
    figure_block(
        "plot_route_choice_heatmaps", fig_queue_hm,
        extra="_Showing the A--B queue $L_2$ instead of the route share._")
    return


@app.cell
def _(mo, notebook_explainer):
    mo.md(notebook_explainer("information_communication"))
    return


if __name__ == "__main__":
    app.run()
