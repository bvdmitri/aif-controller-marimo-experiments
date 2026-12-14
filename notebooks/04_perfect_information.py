"""Experiment 4: Perfect information plans.

The perfect information baseline (PI*) of the paper's benchmark is a three-block
fixed-time plan tuned at each demand level by simulating every candidate plan
with the true demand and the travellers' responses. This notebook shows the
stored plans, runs PI* against the Active Inference controller (AIF) at one
level, runs a plan tuned at one demand level at another (exploratory, not part of
the paper), and repeats a reduced version of the plan search live.
"""

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # Experiment 4: Perfect information plans

        The paper compares every controller with the perfect information
        baseline **PI\***. PI\* is a fixed-time plan with three blocks: one A--B
        green split for minutes 0--100, one for 100--200 and one for 200--300. At
        each demand level from 0.8× to 1.6× the nominal peak demand, the paper
        keeps the plan with the lowest steady-state system cost. It scores a
        candidate plan by simulating the same days with that plan, using the true
        demand and the travellers' responses to the plan. A deployed controller
        knows neither in advance, so PI\* is a reference for the lowest cost a
        fixed plan reaches at a known demand level, not a controller one could
        deploy.

        This notebook looks at the plans themselves, in four steps:

        1. the stored plans and how they change with demand;
        2. PI\* against the Active Inference controller (AIF) at one demand
           level, with the charts of Experiment 2;
        3. a plan tuned at one demand level run at another
           (**exploratory, not part of the paper**);
        4. **Tune now**: a reduced live version of the plan search, whose plan
           can replace the stored one in step 3.

        Each run uses one seed. The paper tunes the plans on five seeds and
        compares the controllers on ten other seeds; **Tune now** likewise
        searches on a tuning seed and compares the plans on the seed under
        *Simulation*.
        """
    )
    return


@app.cell
def _():
    import time
    from dataclasses import replace

    from aif_traffic import notebook_controls as nc
    from aif_traffic.benchmark import benchmark_specs
    from aif_traffic.explainers import explainer_pointer, notebook_explainer
    from aif_traffic.notebook_io import (
        figure_block,
        is_deployed,
        sweep_progress_bar,
        table_block,
    )
    from aif_traffic.parameters import (
        AIFControllerSpec,
        AnticipatoryControllerSpec,
        Params,
        PopulationParams,
        SimParams,
    )
    from aif_traffic.pi_tuning import (
        AIF_KEY,
        RETUNED_KEY,
        TRANSFER_KEY,
        max_search_runs,
        pi_spec,
        plan_costs,
        split_grid,
        stored_plan,
        stored_plans,
        sweep_run_count,
        transfer_changes,
        transfer_run_count,
        transfer_runs,
        transfer_sweep,
        tune_pi_plan,
    )
    from aif_traffic.plotting import (
        controller_summary,
        figure_placeholder,
        pi_plans_table,
        pi_search_table,
        pi_sweep_table,
        pi_transfer_table,
        plot_change_vs_reference,
        plot_controller_queue_comparison,
        plot_green_split_heatmaps_by_controller,
        plot_pi_plans,
        plot_pi_search_trace,
        plot_pi_transfer_sweep,
        plot_within_day_queue_by_controller,
        setup_style,
    )
    from aif_traffic.simulator import run_experiment

    setup_style()
    return (
        AIFControllerSpec,
        AIF_KEY,
        AnticipatoryControllerSpec,
        Params,
        PopulationParams,
        RETUNED_KEY,
        SimParams,
        TRANSFER_KEY,
        benchmark_specs,
        controller_summary,
        explainer_pointer,
        figure_block,
        figure_placeholder,
        is_deployed,
        max_search_runs,
        nc,
        notebook_explainer,
        pi_plans_table,
        pi_search_table,
        pi_spec,
        pi_sweep_table,
        pi_transfer_table,
        plan_costs,
        plot_change_vs_reference,
        plot_controller_queue_comparison,
        plot_green_split_heatmaps_by_controller,
        plot_pi_plans,
        plot_pi_search_trace,
        plot_pi_transfer_sweep,
        plot_within_day_queue_by_controller,
        replace,
        run_experiment,
        split_grid,
        stored_plan,
        stored_plans,
        sweep_progress_bar,
        sweep_run_count,
        table_block,
        time,
        transfer_changes,
        transfer_run_count,
        transfer_runs,
        transfer_sweep,
        tune_pi_plan,
    )


@app.cell
def _(explainer_pointer, mo):
    mo.md(explainer_pointer())
    return


@app.cell
def _(mo, nc):
    # All controls come from aif_traffic.notebook_controls (CLAUDE.md). The
    # simulation settings apply to every run on this page; the demand is set by
    # the PI* level here and by the tuning and test demands below.
    days = nc.days()
    warmup = nc.warmup()
    seed = nc.seed()
    n_agents = nc.n_agents()
    time_step = nc.time_step()
    control_interval = nc.control_interval()
    learn_noise = nc.learn_noise()
    noise_regime = nc.noise_regime()
    stationary = nc.stationary()
    forecast = nc.forecast()
    pi_level = nc.pi_level()

    run_btn = mo.ui.run_button(label="Run PI* and AIF")
    return (
        control_interval,
        days,
        forecast,
        learn_noise,
        n_agents,
        noise_regime,
        pi_level,
        run_btn,
        seed,
        stationary,
        time_step,
        warmup,
    )


@app.cell
def _(control_interval, days, forecast, learn_noise, n_agents, nc,
      noise_regime, pi_level, run_btn, seed, stationary, time_step, warmup):
    # Window sliders under (and disabled by) the stationary toggle.
    traveller_window = nc.traveller_window(disabled=stationary.value)
    controller_window = nc.controller_window(disabled=stationary.value)

    controls = nc.standard_panel({
        "days": days, "warmup": warmup, "seed": seed, "n_agents": n_agents,
        "time_step": time_step, "control_interval": control_interval,
        "learn_noise": learn_noise, "noise_regime": noise_regime,
        "stationary": stationary, "traveller_window": traveller_window,
        "controller_window": controller_window, "forecast": forecast,
        "pi_level": pi_level,
    }, run_btn)
    controls
    return controller_window, traveller_window


@app.cell
def _(AIFControllerSpec, AnticipatoryControllerSpec, Params, PopulationParams,
      SimParams, benchmark_specs, control_interval, controller_window, days,
      forecast, learn_noise, n_agents, noise_regime, replace, seed,
      stationary, time_step, traveller_window, warmup):
    # One place builds the parameters of every run on this page from the
    # controls: the same simulation settings, the given controller and demand.
    ci = int(control_interval.value)
    base_sim = replace(SimParams(), days=int(days.value), seed=int(seed.value),
                       burn_in=int(warmup.value), dt_min=int(time_step.value))
    _base = Params()
    _base = replace(
        _base, sim=base_sim,
        population=PopulationParams(cohorts=(
            replace(_base.population.cohorts[0], n_agents=int(n_agents.value)),)),
    ).with_window_size(int(traveller_window.value)).with_learn_obs_noise(
        bool(learn_noise.value)).with_stationary(bool(stationary.value)
    ).with_noise_regime(noise_regime.value)

    def make_params(spec, demand_scale):
        p = replace(_base, controller=spec).with_demand_scale(float(demand_scale))
        if isinstance(spec, (AIFControllerSpec, AnticipatoryControllerSpec)):
            # Only the model-based controllers forecast their inflows.
            p = p.with_controller_forecast(forecast.value)
        return p

    aif_spec = benchmark_specs(
        ["aif"], control_interval_min=ci,
        aif_spec=AIFControllerSpec(
            horizon_min=ci, controller_window_size=int(controller_window.value)),
    )["aif"]
    return aif_spec, base_sim, ci, make_params


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 1. The stored plans

        The plans below were found by the paper's search at each demand level
        and are the PI\* plans of its benchmark tables. They do not depend on
        the controls above.
        """
    )
    return


@app.cell
def _(figure_block, plot_pi_plans, stored_plans):
    fig_plans = plot_pi_plans({f"{k:.1f}×": v for k, v in stored_plans().items()})
    figure_block("plot_pi_plans", fig_plans)
    return


@app.cell
def _(pi_plans_table, stored_plans, table_block):
    table_block("pi_plans", pi_plans_table(stored_plans()))
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. PI\* against AIF at one demand level

        PI\* runs the stored plan for the chosen level and AIF runs at the same
        demand, with the simulation settings above. The charts are those of
        Experiment 2 for the two controllers.
        """
    )
    return


@app.cell
def _(aif_spec, base_sim, ci, make_params, pi_level, pi_spec, run_btn,
      run_experiment, seed, stored_plan, sweep_progress_bar):
    if not run_btn.value:
        results_pi = None
    else:
        _level = float(pi_level.value)
        _specs = {"perfect_info": pi_spec(stored_plan(_level), control_interval_min=ci),
                  "aif": aif_spec}
        results_pi = {}
        with sweep_progress_bar(len(_specs), base_sim, title="PI* and AIF") as _bar:
            for _name, _spec in _specs.items():
                results_pi[_name] = run_experiment(
                    make_params(_spec, _level), seeds=[int(seed.value)],
                    on_step=_bar.update)
    return (results_pi,)


@app.cell
def _(figure_block, figure_placeholder, plot_controller_queue_comparison,
      results_pi):
    fig_pi_queue = (
        figure_placeholder("System cost & total queue, PI* and AIF")
        if results_pi is None else plot_controller_queue_comparison(results_pi)
    )
    figure_block("plot_controller_queue_comparison", fig_pi_queue)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_change_vs_reference, results_pi):
    fig_pi_change = (
        figure_placeholder("Change of PI* against AIF")
        if results_pi is None else plot_change_vs_reference(results_pi, "aif")
    )
    figure_block("plot_change_vs_reference", fig_pi_change)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_green_split_heatmaps_by_controller,
      results_pi):
    fig_pi_heat = (
        figure_placeholder("Green split, PI* and AIF")
        if results_pi is None else plot_green_split_heatmaps_by_controller(results_pi)
    )
    figure_block("plot_green_split_heatmaps_by_controller", fig_pi_heat)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_within_day_queue_by_controller,
      results_pi):
    fig_pi_within = (
        figure_placeholder("Within-day queue on L2/L6, PI* and AIF")
        if results_pi is None else plot_within_day_queue_by_controller(results_pi)
    )
    figure_block("plot_within_day_queue_by_controller", fig_pi_within)
    return


@app.cell
def _(controller_summary, results_pi, table_block):
    table_block(
        "controller_summary",
        None if results_pi is None
        else controller_summary(results_pi, reference="perfect_info"),
        extra="_Means over all recorded days; the change charts above use the "
        "last 30 days._",
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3. A plan tuned at one demand, run at another

        PI\* is tuned at the demand it then meets. Here the plan tuned at the
        **tuning demand** (TP) runs at a **test demand**, next to the plan tuned
        at the test demand (PI\*, when the test demand is a stored level) and
        AIF, on the same seed and settings. **Sweep test demands** runs TP at
        every stored level and plots its cost relative to AIF and to PI\*.
        """
    )
    return


@app.cell
def _(mo):
    mo.callout(
        mo.md(
            "**Exploratory, not part of the paper.** The paper reports each PI\\* "
            "plan at the demand level it was tuned for. This section runs one "
            "seed at a time."
        ),
        kind="warn",
    )
    return


@app.cell
def _(mo, nc):
    tuning_demand = nc.tuning_demand()
    test_demand = nc.test_demand()
    pi_plan_source = nc.pi_plan_source()
    transfer_btn = mo.ui.run_button(label="Run transfer")
    sweep_btn = mo.ui.run_button(label="Sweep test demands")
    return pi_plan_source, sweep_btn, test_demand, transfer_btn, tuning_demand


@app.cell
def _(mo, nc, pi_plan_source, sweep_btn, test_demand, transfer_btn,
      tuning_demand):
    nc.standard_panel(
        {"tuning_demand": tuning_demand, "test_demand": test_demand,
         "pi_plan_source": pi_plan_source},
        mo.hstack([transfer_btn, sweep_btn], justify="start", gap=1),
        title="### Transfer settings",
    )
    return


@app.cell
def _(live_search, mo, pi_plan_source, stored_plan, test_demand,
      tuning_demand):
    # The plan to transfer: the stored plan for the tuning demand, or the plan
    # of the last Tune now run (which always belongs to the current tuning
    # demand and settings: changing either clears it).
    _tune = float(tuning_demand.value)
    _test = round(float(test_demand.value), 2)
    if pi_plan_source.value == "live":
        transfer_plan = None if live_search is None else live_search.plan
        transfer_origin = "Tune now"
    else:
        transfer_plan = stored_plan(_tune)
        transfer_origin = "stored"
    retuned_plan = stored_plan(_test)

    def _fmt(p):
        return ", ".join(f"{v:.2f}" for v in p)

    if transfer_plan is None:
        _msg = ("No **Tune now** plan yet: run the search in section 4 or "
                "switch the transferred plan to the stored plan.")
        _kind = "warn"
    else:
        _msg = (f"TP: the {transfer_origin} plan for {_tune:.1f}× "
                f"({_fmt(transfer_plan)}), run at {_test:.1f}×. ")
        _msg += (f"PI\\*: the stored plan for {_test:.1f}× ({_fmt(retuned_plan)})."
                 if retuned_plan is not None else
                 f"No plan is stored for {_test:.1f}×, so PI\\* is not run.")
        _kind = "info"
    mo.callout(mo.md(_msg), kind=_kind)
    return retuned_plan, transfer_origin, transfer_plan


@app.cell
def _(test_demand, transfer_origin, tuning_demand):
    # Legend and table names of the runs in this section.
    transfer_labels = {
        "transferred_plan": f"TP ({transfer_origin} plan for "
                            f"{float(tuning_demand.value):.1f}×)",
        "perfect_info": f"PI* (tuned at {float(test_demand.value):.1f}×)",
        "aif": "AIF",
    }
    return (transfer_labels,)


@app.cell
def _(aif_spec, base_sim, ci, make_params, retuned_plan, sweep_progress_bar,
      test_demand, transfer_btn, transfer_changes, transfer_plan,
      transfer_run_count, transfer_runs):
    if not transfer_btn.value or transfer_plan is None:
        transfer_results = transfer_change_df = None
    else:
        _test = round(float(test_demand.value), 2)
        with sweep_progress_bar(transfer_run_count(transfer_plan, retuned_plan),
                                base_sim, title="transfer") as _bar:
            transfer_results = transfer_runs(
                make_params, transfer_plan, _test, aif_spec=aif_spec,
                retuned_plan=retuned_plan, control_interval_min=ci,
                on_step=_bar.update)
        transfer_change_df = transfer_changes(transfer_results, _test)
    return transfer_results, transfer_change_df


@app.cell
def _(figure_block, figure_placeholder, plot_controller_queue_comparison,
      transfer_labels, transfer_results):
    fig_tr_queue = (
        figure_placeholder("System cost & total queue at the test demand",
                           subtitle="Click *Run transfer* to generate this figure.")
        if transfer_results is None
        else plot_controller_queue_comparison(transfer_results, labels=transfer_labels)
    )
    figure_block("plot_controller_queue_comparison", fig_tr_queue)
    return


@app.cell
def _(figure_block, figure_placeholder, plot_change_vs_reference,
      transfer_labels, transfer_results):
    fig_tr_change = (
        figure_placeholder("Change against AIF at the test demand",
                           subtitle="Click *Run transfer* to generate this figure.")
        if transfer_results is None
        else plot_change_vs_reference(transfer_results, "aif", labels={
            k: v.split(" (")[0] for k, v in transfer_labels.items()})
    )
    figure_block("plot_change_vs_reference", fig_tr_change,
                 extra="_TP is the transferred plan, PI\\* the plan tuned at the "
                 "test demand._")
    return


@app.cell
def _(AIF_KEY, RETUNED_KEY, TRANSFER_KEY, pi_transfer_table, retuned_plan,
      table_block, transfer_labels, transfer_plan, transfer_change_df):
    if transfer_change_df is None:
        _df = None
    else:
        _plans = {TRANSFER_KEY: transfer_plan}
        if retuned_plan is not None:
            _plans[RETUNED_KEY] = retuned_plan
        _plans[AIF_KEY] = None
        _df = pi_transfer_table(transfer_change_df, _plans, labels=transfer_labels)
    table_block("pi_transfer_summary", _df)
    return


@app.cell
def _(aif_spec, base_sim, ci, make_params, stored_plans, sweep_btn,
      sweep_progress_bar, sweep_run_count, transfer_plan, transfer_sweep):
    if not sweep_btn.value or transfer_plan is None:
        sweep_changes = None
    else:
        _levels = stored_plans()
        with sweep_progress_bar(sweep_run_count(transfer_plan, _levels), base_sim,
                                title="test demands") as _bar:
            sweep_changes = transfer_sweep(
                make_params, transfer_plan, _levels, aif_spec=aif_spec,
                control_interval_min=ci, on_step=_bar.update)
    return (sweep_changes,)


@app.cell
def _(figure_block, figure_placeholder, plot_pi_transfer_sweep, sweep_changes,
      transfer_labels, tuning_demand):
    _labels = {"transferred_plan": transfer_labels["transferred_plan"],
               "perfect_info": "PI* (tuned at each test demand)"}
    fig_sweep = (
        figure_placeholder("Plan transfer across test demands",
                           subtitle="Click *Sweep test demands* to generate this figure.")
        if sweep_changes is None
        else plot_pi_transfer_sweep(sweep_changes,
                                    tuning_demand=float(tuning_demand.value),
                                    labels=_labels)
    )
    figure_block("plot_pi_transfer_sweep", fig_sweep)
    return


@app.cell
def _(pi_sweep_table, sweep_changes, table_block):
    table_block(
        "pi_transfer_sweep",
        None if sweep_changes is None
        else pi_sweep_table(sweep_changes, labels={"transferred_plan": "TP",
                                                   "perfect_info": "PI*"}),
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 4. Tune now

        **Tune now** repeats a reduced version of the paper's plan search at the
        tuning demand of section 3, with the simulation settings at the top of
        the page. It first runs every constant plan on a grid of splits from
        0.10 to 0.75 and starts from the cheapest. It then changes one block at
        a time: in the first pass each split tries every grid value, in later
        passes the two grid values on each side of its current value. A split
        changes only when the plan gets cheaper, and the search stops after a
        pass that changes nothing, at most three passes. Each plan is scored by
        its mean system cost over the last 30 recorded days on the **tuning
        seed**. The best constant split, the live plan and the stored plan for
        the tuning demand are then run on the seed under *Simulation* (the
        evaluation seed), which the search has not seen.

        The paper's search is larger in five ways. It scores the candidate plans
        on five tuning seeds (100 to 104), each with 90 days and 2000
        travellers. It starts from two plans, the best constant split and a
        hand-picked plan. It refines the splits in steps of 0.01. At each level
        it also tries the plans found at the other levels. And it compares the
        tuned plans on ten other seeds, where here the comparison uses one. If
        the tuning seed equals the evaluation seed, the comparison is in sample:
        the live plan is fitted to the days it is judged on.

        Set the transferred plan in section 3 to *plan from Tune now* to run the
        live plan in place of the stored one.
        """
    )
    return


@app.cell
def _(mo, nc):
    pi_grid_step = nc.pi_grid_step()
    tuning_seed = nc.tuning_seed()
    tune_btn = mo.ui.run_button(label="Tune now")
    return pi_grid_step, tune_btn, tuning_seed


@app.cell
def _(is_deployed, max_search_runs, mo, nc, pi_grid_step, seed, split_grid,
      tune_btn, tuning_demand, tuning_seed):
    # On the public server the grid and the number of passes are capped so a
    # click cannot occupy the server for long.
    _deployed = is_deployed()
    tune_step = 0.10 if _deployed else float(pi_grid_step.value)
    tune_passes = 2 if _deployed else 3
    _grid = split_grid(tune_step)
    _same = int(tuning_seed.value) == int(seed.value)
    tune_extra = 1 if _same else 4  # stored plan on the tuning seed, three plans on the evaluation seed
    _note = (f"Searching at **{float(tuning_demand.value):.1f}×** on seed "
             f"{int(tuning_seed.value)}, {len(_grid)} splits (step {tune_step:.2f}), "
             f"at most {tune_passes} passes: at most "
             f"{max_search_runs(len(_grid), tune_passes) + tune_extra} runs, one per "
             "plan plus the comparison runs. The progress bar counts this maximum; "
             "the search usually stops earlier.")
    if _same:
        _note += (" The tuning seed equals the evaluation seed, so the comparison "
                  "is in sample.")
    if _deployed:
        _note += " On this server the grid step is 0.10 and the search stops after two passes."
    mo.vstack([
        nc.standard_panel({"pi_grid_step": pi_grid_step, "tuning_seed": tuning_seed},
                          tune_btn, title="### Search settings"),
        mo.callout(mo.md(_note), kind="info"),
    ])
    return tune_extra, tune_passes, tune_step


@app.cell
def _(base_sim, ci, make_params, max_search_runs, plan_costs, seed,
      split_grid, stored_plan, sweep_progress_bar, time, tune_btn, tune_extra,
      tune_passes, tune_pi_plan, tune_step, tuning_demand, tuning_seed):
    if not tune_btn.value:
        live_search = live_stored_cost = live_eval = live_seconds = None
    else:
        _level = float(tuning_demand.value)
        _grid = split_grid(tune_step)
        _stored = stored_plan(_level)
        _tseed, _eseed = int(tuning_seed.value), int(seed.value)
        _t0 = time.perf_counter()
        with sweep_progress_bar(max_search_runs(len(_grid), tune_passes) + tune_extra,
                                base_sim, title="PI plan search") as _bar:
            def _report(stage, plan, cost, best, best_cost):
                _bar.update(increment=0, subtitle=(
                    f"{stage}: ({', '.join(f'{v:.2f}' for v in plan)}) "
                    f"{cost:,.0f} veh-min; cheapest so far "
                    f"({', '.join(f'{v:.2f}' for v in best)}) {best_cost:,.0f}"))

            live_search = tune_pi_plan(
                make_params, _level, grid=_grid, max_passes=tune_passes,
                control_interval_min=ci, seed=_tseed, on_step=_bar.update,
                on_evaluation=_report)
            # The stored plan on the tuning seed (the reference line of the trace).
            _known = {p: c for _s, p, c in live_search.trace}
            if _stored is None:
                live_stored_cost = None
            elif _stored in _known:
                live_stored_cost = _known[_stored]
            else:
                live_stored_cost = plan_costs(
                    make_params, [_stored], _level, control_interval_min=ci,
                    seed=_tseed, on_step=_bar.update)[_stored]
            # The three plans on the evaluation seed, which the search has not seen.
            _compare = [(live_search.constant_split,) * 3, live_search.plan]
            _compare += [] if _stored is None else [_stored]
            if _tseed == _eseed:
                _known = {**_known, **({} if _stored is None else {_stored: live_stored_cost})}
                live_eval = {p: _known[p] for p in map(tuple, _compare)}
            else:
                live_eval = plan_costs(make_params, _compare, _level,
                                       control_interval_min=ci, seed=_eseed,
                                       on_step=_bar.update)
        live_seconds = time.perf_counter() - _t0
    return live_eval, live_search, live_seconds, live_stored_cost


@app.cell
def _(live_search, live_seconds, mo):
    if live_search is None:
        _out = mo.md("")
    else:
        _out = mo.callout(mo.md(
            f"The search ran {live_search.n_runs} plans in {live_search.passes} "
            f"pass(es) after the constant splits, in {live_seconds:.0f} s. Plan: "
            f"{', '.join(f'{v:.2f}' for v in live_search.plan)}."), kind="success")
    _out
    return


@app.cell
def _(live_eval, live_search, live_stored_cost, pi_search_table, seed,
      stored_plan, table_block, tuning_demand, tuning_seed):
    table_block(
        "pi_search_result",
        None if live_search is None else pi_search_table(
            live_search, stored=stored_plan(float(tuning_demand.value)),
            stored_cost=live_stored_cost, eval_costs=live_eval,
            tuning_seed=int(tuning_seed.value), eval_seed=int(seed.value)),
        extra="_Click **Tune now** to run the search._" if live_search is None else None,
    )
    return


@app.cell
def _(figure_block, figure_placeholder, live_search, live_stored_cost,
      plot_pi_search_trace, tuning_demand):
    fig_trace = (
        figure_placeholder("Live plan search",
                           subtitle="Click *Tune now* to generate this figure.")
        if live_search is None
        else plot_pi_search_trace(
            live_search, reference_cost=live_stored_cost,
            reference_label=f"stored plan for {float(tuning_demand.value):.1f}×, "
                            "tuning seed")
    )
    figure_block("plot_pi_search_trace", fig_trace)
    return


@app.cell
def _(figure_block, figure_placeholder, live_search, plot_pi_plans,
      stored_plan, tuning_demand):
    _level = float(tuning_demand.value)
    if live_search is None:
        fig_live_plans = figure_placeholder(
            "Live plan and stored plan",
            subtitle="Click *Tune now* to generate this figure.")
    else:
        _plans = {}
        if stored_plan(_level) is not None:
            _plans[f"stored plan, {_level:.1f}×"] = stored_plan(_level)
        _plans[f"Tune now, {_level:.1f}×"] = live_search.plan
        fig_live_plans = plot_pi_plans(_plans, legend_title=None)
    figure_block("plot_pi_plans", fig_live_plans,
                 extra="_The stored plan for the tuning demand and the plan the "
                 "live search found._")
    return


@app.cell
def _(mo, notebook_explainer):
    mo.md(notebook_explainer("perfect_information"))
    return


if __name__ == "__main__":
    app.run()
