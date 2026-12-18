"""Experiment 4: performance comparison with benchmark controllers (paper Section 5.5).

The network, demand and travellers stay the same; only the signal controller
changes. The paper's ten-seed results show straight away; a run of your own
replaces them with the switch at the top of the results. A folded section shows
how the perfect-information plan PI* is found.
"""

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium", css_file="assets/custom.css")


@app.cell
def _():
    import marimo as mo

    from aif_traffic.usage_log import usage_log

    usage = usage_log("04_benchmark_controllers")
    # Settings this page opened with (its defaults), by run cell; filled on
    # page load, used to keep the default runs in the cache for good.
    page_defaults = {}
    return mo, page_defaults, usage


@app.cell
def _(mo):
    from aif_traffic.notebook_io import nav_bar as _nav_bar

    mo.vstack([
        _nav_bar("04_benchmark_controllers.py"),
        mo.md("# Experiment 4: Performance Comparison with Benchmark Controllers"),
        mo.md(r"""
    This notebook reproduces Section 5.5 of the paper. The network, the demand
    and the travellers stay the same; only the signal controller changes. Fixed
    plans, reactive controllers, a predictive controller and the Active Inference
    controller each run the junction. Which one handles it best, and why?
    """),
        mo.md(r"""
    ## How to use this notebook

    - **Read the paper's results first.** The charts start with the paper's
      ten-seed results (seeds 42 to 51), before anything runs.
    - **Run it yourself.** Pick the controllers and click **Run experiment**.
      Each controller is a separate 90-day run, about 3 minutes the first time
      and seconds after that, because each is saved. With the defaults it
      reproduces the paper's seed-42 runs.
    - **Switch the source.** The switch at the top of the results swaps every
      chart between the paper's ten seeds and your run. The animation and
      *Explore one day* need your run.
    - **Look under the hood.** The folded section at the end shows how the
      perfect-information plan PI\* is found, with a button to search for one.
    """),
    ])
    return


@app.cell
def _():
    import time
    from dataclasses import replace

    from aif_traffic import notebook_controls as nc
    from aif_traffic.benchmark import (
        MODEL_BASED,
        PAPER_FIGURE_SET,
        REFERENCE,
        ROSTER,
        benchmark_specs,
        paper_benchmark_tables,
        tuned_settings,
    )
    from aif_traffic.benchmark_data import (
        paper_benchmark_data,
        relative_to_pi_by_demand,
        run_benchmark_data,
    )
    from aif_traffic.explainers import model_in_brief
    from aif_traffic.notebook_io import (
        cached_gif,
        cached_run,
        same_as_on_open,
        figure_block,
        is_deployed,
        sweep_progress_bar,
        table_block,
    )
    from aif_traffic.parameters import (
        AIFControllerSpec,
        AnticipatoryControllerSpec,
        Params,
        SimParams,
    )
    from aif_traffic.pi_tuning import (
        max_search_runs,
        plan_costs,
        split_grid,
        stored_plan,
        stored_plans,
        tune_pi_plan,
    )
    from aif_traffic.plotting import (
        animate_benchmark_queues,
        controller_summary,
        figure_placeholder,
        plot_benchmark_by_demand,
        plot_benchmark_cost,
        plot_benchmark_day,
        plot_benchmark_heatmaps,
        plot_benchmark_queues,
        plot_pi_plans,
        plot_pi_search_trace,
        setup_style,
    )
    from aif_traffic.plotting.palette import controller_colour, controller_label
    from aif_traffic.simulator import run_experiment

    setup_style()
    return (
        AIFControllerSpec,
        AnticipatoryControllerSpec,
        PAPER_FIGURE_SET,
        Params,
        REFERENCE,
        ROSTER,
        SimParams,
        animate_benchmark_queues,
        benchmark_specs,
        cached_gif,
        cached_run,
        same_as_on_open,
        controller_colour,
        controller_label,
        controller_summary,
        figure_block,
        figure_placeholder,
        is_deployed,
        max_search_runs,
        model_in_brief,
        nc,
        paper_benchmark_data,
        paper_benchmark_tables,
        plan_costs,
        plot_benchmark_by_demand,
        plot_benchmark_cost,
        plot_benchmark_day,
        plot_benchmark_heatmaps,
        plot_benchmark_queues,
        plot_pi_plans,
        plot_pi_search_trace,
        relative_to_pi_by_demand,
        replace,
        run_benchmark_data,
        run_experiment,
        split_grid,
        stored_plan,
        stored_plans,
        sweep_progress_bar,
        table_block,
        time,
        tune_pi_plan,
        tuned_settings,
    )


@app.cell
def _(ROSTER, controller_colour, controller_label, mo):
    # A key to the controllers, in the colours every chart below uses.
    _family = {
        "fixed_time": ("non-adaptive", "a fixed green split of 0.45 for A–B"),
        "fixed_time_028": ("non-adaptive", "a fixed green split of 0.28"),
        "fixed_time_065": ("non-adaptive", "a fixed green split of 0.65"),
        "perfect_info": ("reference", "a three-block plan chosen with perfect information"),
        "reactive": ("reactive", "more green to the longer queue (paper gain)"),
        "reactive_tuned": ("reactive", "as RF, with the gain tuned per demand level"),
        "max_pressure": ("reactive", "all spare green to the movement with more pressure"),
        "webster": ("reactive", "green in proportion to the measured flow ratios"),
        "anticipatory": ("predictive", "the split with the lowest predicted cost"),
        "aif": ("probabilistic", "the split with the lowest expected free energy"),
    }
    _cells = "".join(
        f"<tr><td><span style='display:inline-block;width:14px;height:14px;"
        f"border-radius:3px;background:{controller_colour(_k)};"
        f"vertical-align:middle;margin-right:8px'></span>"
        f"<b>{controller_label(_k, abbr=True)}</b></td>"
        f"<td>{controller_label(_k).split(' (')[0]}</td>"
        f"<td>{_family[_k][0]}</td><td>{_family[_k][1]}</td></tr>"
        for _k in ROSTER
    )
    mo.vstack([
        mo.md("## The controllers"),
        mo.Html(
            "<table style='width:100%;border-collapse:collapse;font-size:15px'>"
            "<tr style='text-align:left;border-bottom:1px solid #ccc'>"
            "<th>Controller</th><th>Name</th><th>Type</th>"
            "<th>How it sets the green split</th></tr>" + _cells + "</table>"
        ),
    ])
    return


@app.cell
def _(mo, nc):
    # All controls come from aif_traffic.notebook_controls (see CLAUDE.md).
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
def _(
    bypass_capacity_scale,
    control_interval,
    controllers,
    days,
    demand_scale,
    forecast,
    gamma,
    k_L,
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
    # Window sliders under (and disabled by) the stationary toggle.
    traveller_window = nc.traveller_window(disabled=stationary.value)
    controller_window = nc.controller_window(disabled=stationary.value)
    nc.standard_panel({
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
    return controller_window, traveller_window


@app.cell
def _(demand_scale, mo, tuned_settings):
    # The starred controllers use the settings tuned at the nearest demand level.
    _level, _t = tuned_settings(float(demand_scale.value))
    _plan = ", ".join(f"{x:.2f}" for x in _t["SFT"])
    mo.md(
        f"_PI\\*, RF\\* and RW\\* use the settings tuned at demand {_level:g}×, "
        f"the tuned level nearest the demand scale: PI\\* splits {_plan} for "
        f"minutes 0–100, 100–200 and 200–300; RF\\* gain {_t['RF']:g}; RW\\* "
        f"window {int(_t['RW'])} min._"
    )
    return


@app.cell
def _(
    AIFControllerSpec,
    AnticipatoryControllerSpec,
    Params,
    SimParams,
    benchmark_specs,
    bypass_capacity_scale,
    control_interval,
    controller_window,
    days,
    demand_scale,
    forecast,
    gamma,
    k_L,
    learn_noise,
    noise_regime,
    omega,
    phi_grid,
    replace,
    seed,
    sigma_pref,
    stationary,
    time_step,
    traveller_window,
    warmup,
):
    # Shared settings: the simulation, and one Params per controller.
    ci = int(control_interval.value)
    _scale = float(demand_scale.value)
    base_sim = replace(SimParams(), days=int(days.value), seed=int(seed.value),
                       burn_in=int(warmup.value), dt_min=int(time_step.value))
    _base = replace(Params(), sim=base_sim).with_demand_scale(_scale).with_window_size(
        int(traveller_window.value)).with_learn_obs_noise(
        bool(learn_noise.value)).with_stationary(bool(stationary.value)).with_noise_regime(
        noise_regime.value).with_bypass_capacity_scale(float(bypass_capacity_scale.value))

    def make_params(spec, demand_scale_):
        """Params for one controller spec at a demand level (used by the runs and
        by the PI* search)."""
        _p = replace(_base, controller=spec).with_demand_scale(float(demand_scale_))
        if isinstance(spec, (AIFControllerSpec, AnticipatoryControllerSpec)):
            # Only the model-based controllers forecast their inflows.
            _p = _p.with_controller_forecast(forecast.value)
        return _p

    def specs_for(keys):
        return benchmark_specs(
            keys, demand_scale=_scale, phi_sat=Params().signal.phi_sat,
            control_interval_min=ci, k_L=float(k_L.value),
            aif_spec=AIFControllerSpec(
                horizon_min=ci, gamma=float(gamma.value), omega=float(omega.value),
                sigma_pref=float(sigma_pref.value), phi_grid_size=int(phi_grid.value),
                controller_window_size=int(controller_window.value)))

    return base_sim, ci, make_params, specs_for


@app.cell
def _(
    ROSTER,
    base_sim,
    cached_run,
    controllers,
    demand_scale,
    make_params,
    page_defaults,
    run_btn,
    run_experiment,
    same_as_on_open,
    specs_for,
    sweep_progress_bar,
    usage,
):
    # The default settings (those the page opened with) stay in the cache:
    # every controller's parameters at the chosen demand.
    _pin = same_as_on_open(page_defaults, "exp4", [
        make_params(_s, float(demand_scale.value))
        for _s in specs_for(ROSTER).values()])
    if not run_btn.value or not controllers.value:
        results_by_ctrl = None
    else:
        _specs = specs_for(controllers.value)
        _seed = int(base_sim.seed)
        _scale = float(demand_scale.value)
        results_by_ctrl = {}
        with (
            usage.run("benchmark", ctrls=list(_specs), demand=_scale,
                      days=base_sim.days, seed=_seed),
            sweep_progress_bar(len(_specs), base_sim, title="controllers") as _bar,
        ):
            for _name, _spec in _specs.items():
                _p = make_params(_spec, _scale)
                _done = [0]

                def _tick(_done=_done):
                    _done[0] += 1
                    _bar.update()

                # Saved to disk (outputs/run_cache/): a controller that already
                # ran with these parameters loads in seconds.
                results_by_ctrl[_name] = cached_run(
                    "exp4_" + _name, (_p, _seed),
                    lambda _p=_p, _tick=_tick: run_experiment(
                        _p, seeds=[_seed], on_step=_tick),
                    pin=_pin,
                )
                # A controller loaded from disk simulated no days: fill its share.
                for _ in range(int(_p.sim.burn_in) + int(_p.sim.days) - _done[0]):
                    _bar.update()
    default_run = _pin
    return default_run, results_by_ctrl


@app.cell
def _(
    demand_scale,
    paper_benchmark_data,
    paper_benchmark_tables,
    relative_to_pi_by_demand,
    results_by_ctrl,
    run_benchmark_data,
):
    try:
        paper_data = paper_benchmark_data()
        paper_nominal, paper_by_demand = paper_benchmark_tables()
        paper_rel = relative_to_pi_by_demand()
    except Exception:  # the stored paper runs are not shipped with this copy
        paper_data = paper_nominal = paper_by_demand = paper_rel = None
    run_data = (None if results_by_ctrl is None
                else run_benchmark_data(results_by_ctrl, float(demand_scale.value)))
    return paper_by_demand, paper_data, paper_nominal, paper_rel, run_data


@app.cell
def _(mo, run_data):
    _opts = ["Paper (ten seeds)", "Your run"]
    source = mo.ui.radio(
        options=_opts, value=_opts[1] if run_data is not None else _opts[0],
        inline=True, label="Show results from",
    )
    return (source,)


@app.cell
def _(PAPER_FIGURE_SET, mo, paper_data, run_data, source):
    if source.value == "Your run" and run_data is not None:
        bench = run_data
        shown = None  # every controller you ran
        _note = ("**Your run**: one seed, as set in the parameters. The bands and "
                 "whiskers of the paper's ten seeds are not shown.")
    elif paper_data is not None:
        bench = paper_data
        shown = list(PAPER_FIGURE_SET)  # the seven controllers of the paper's figures
        _note = ("**The paper's runs**: ten seeds (42 to 51), mean with a 95% band "
                 "or interval; heatmaps and queues are seed 42." +
                 ("" if run_data is not None else
                  " Click **Run experiment** to add your own run."))
    else:
        bench, shown = run_data, None
        _note = "The paper's stored runs are not available in this copy."
    mo.vstack([mo.md("## Results"), source, mo.md(_note)])
    return bench, shown


@app.cell
def _(bench, figure_block, figure_placeholder, mo, plot_benchmark_cost, shown):
    _SIZE = (9.0, 3.8)   # shape: width, height in inches
    _WIDTH = "100%"      # share of the page width

    _block = (figure_block("plot_benchmark_cost", figure_placeholder("System cost"))
              if bench is None else
              figure_block("plot_benchmark_cost",
                           plot_benchmark_cost(bench, controllers=shown, figsize=_SIZE),
                           width=_WIDTH))
    mo.vstack([
        mo.md(r"""
    ### 1. AIF is the cheapest controller a real junction could use

    Fixed plans cost the most, because their split never changes. Among the
    adaptive controllers AIF is the cheapest; only PI\*, which knows the future,
    does better. The C–D stream, which has no other route, pays most of the
    other controllers' extra cost.
    """),
        _block,
    ])
    return


@app.cell
def _(
    REFERENCE,
    controller_summary,
    mo,
    paper_nominal,
    results_by_ctrl,
    source,
    table_block,
):
    if source.value == "Your run" and results_by_ctrl is not None:
        _tab = table_block("controller_summary",
                           controller_summary(results_by_ctrl, reference=REFERENCE))
    elif paper_nominal is not None:
        _tab = table_block("paper_benchmark_nominal", paper_nominal, round_to=1)
    else:
        _tab = mo.md("_No table available._")
    mo.vstack([
        mo.md(r"""
    ### 2. The numbers

    Steady state over the last 30 days: cost, its day-to-day spread, the peak
    queues and how much each controller moves the green split. AIF improves on
    every adaptive controller in all of them at once.
    """),
        _tab,
    ])
    return


@app.cell
def _(
    bench,
    figure_block,
    figure_placeholder,
    mo,
    plot_benchmark_heatmaps,
    shown,
):
    _SIZE = (9.0, 3.0)      # figure: width, height in inches
    _PANEL_ASPECT = 1.8     # each panel's height / width: 1 = square, bigger = taller
    _WIDTH = "100%"         # share of the page width

    if bench is None:
        _block = figure_block("plot_benchmark_heatmaps", figure_placeholder("Green split"))
    else:
        _f = plot_benchmark_heatmaps(bench, controllers=shown, figsize=_SIZE)
        for _ax in _f.axes[:-1]:          # every panel except the colour bar
            _ax.set_box_aspect(_PANEL_ASPECT)
        _block = figure_block("plot_benchmark_heatmaps", _f, width=_WIDTH)
    mo.vstack([
        mo.md(r"""
    ### 3. Why AIF is steadier

    AC and AIF use the same queue model and the same candidate splits. In quiet
    periods several splits predict almost the same cost, and AC jumps between
    them. AIF keeps track of how uncertain each prediction is, which still
    separates the splits, so its green split changes smoothly.
    """),
        _block,
    ])
    return


@app.cell
def _(bench, mo):
    _levels = sorted({_dm for (_c, _dm) in bench.lastday}) if bench is not None else [1.0]
    queue_demand = mo.ui.dropdown(
        options={f"{_d:g}x": _d for _d in _levels},
        value=f"{(1.0 if 1.0 in _levels else _levels[0]):g}x",
        label="demand level",
    )
    return (queue_demand,)


@app.cell
def _(
    bench,
    figure_block,
    figure_placeholder,
    mo,
    plot_benchmark_queues,
    queue_demand,
    shown,
):
    _SIZE = (9.0, 3.4)   # shape: width, height in inches
    _WIDTH = "100%"      # share of the page width

    _block = (figure_block("plot_benchmark_queues", figure_placeholder("Queues"))
              if bench is None else
              figure_block("plot_benchmark_queues",
                           plot_benchmark_queues(bench, float(queue_demand.value),
                                                 controllers=shown, figsize=_SIZE),
                           width=_WIDTH))
    mo.vstack([
        mo.md(r"""
    ### 4. Who queues where

    The C–D stream has no other route, so its green time is what decides the
    cost. Controllers that give it too little let the C–D queue $L_6$ build up
    through the peak.
    """),
        queue_demand,
        _block,
    ])
    return


@app.cell
def _(
    figure_block,
    figure_placeholder,
    mo,
    paper_by_demand,
    paper_rel,
    plot_benchmark_by_demand,
    table_block,
):
    _SIZE = (7.5, 3.2)   # shape: width, height in inches
    _WIDTH = "80%"       # share of the page width

    if paper_rel is None:
        _blocks = [figure_block("plot_benchmark_by_demand",
                                figure_placeholder("Across demand levels"))]
    else:
        _blocks = [
            figure_block("plot_benchmark_by_demand",
                         plot_benchmark_by_demand(paper_rel, figsize=_SIZE),
                         width=_WIDTH),
            table_block("paper_benchmark_by_demand", paper_by_demand),
        ]
    mo.vstack([
        mo.md(r"""
    ### 5. At every demand level

    From the paper's ten seeds, with every tuned controller re-tuned at each
    level: AIF stays the closest to PI\* from 0.8× to 1.4×, cheaper than every
    adaptive controller in all ten seeds.
    """),
        *_blocks,
    ])
    return


@app.cell
def _(controller_label, mo, results_by_ctrl):
    _keys = [] if results_by_ctrl is None else [k for k in results_by_ctrl if k != "aif"]
    ctrl_cmp = mo.ui.dropdown(
        options={"all controllers": "All",
                 **{controller_label(_k): _k for _k in _keys}},
        value="all controllers", label="Compare AIF with",
    )
    return (ctrl_cmp,)


@app.cell
def _(
    animate_benchmark_queues,
    cached_gif,
    ctrl_cmp,
    default_run,
    figure_block,
    mo,
    results_by_ctrl,
):
    _FIGSIZE = (9.0, 3.4)   # frame: width, height in inches
    _WIDTH = "90%"          # share of the page width

    if results_by_ctrl is None:
        _body = mo.md("_The animation appears after **Run experiment**._")
    else:
        _keep = (list(results_by_ctrl) if ctrl_cmp.value == "All"
                 else [k for k in ("aif", ctrl_cmp.value) if k in results_by_ctrl])
        _steps = {k: results_by_ctrl[k].step for k in _keep}
        _gif = cached_gif(
            "benchmark_queues", (_steps, _FIGSIZE),
            lambda _out: animate_benchmark_queues(_steps, _out, figsize=_FIGSIZE),
            pin=default_run)
        _body = figure_block("animate_benchmark_queues",
                             mo.image(_gif, width=_WIDTH))
    mo.vstack([
        mo.md("### 6. Watch it happen: the controllers day by day"),
        ctrl_cmp,
        _body,
    ])
    return


@app.cell
def _(days, mo):
    day_sel = mo.ui.slider(
        0, max(int(days.value) - 1, 0), value=max(int(days.value) - 1, 0),
        label="inspect day", show_value=True,
        debounce=True,
    )
    return (day_sel,)


@app.cell
def _(
    ctrl_cmp,
    day_sel,
    figure_block,
    figure_placeholder,
    mo,
    plot_benchmark_day,
    results_by_ctrl,
):
    _SIZE = (9.0, 3.4)   # shape: width, height in inches
    _WIDTH = "100%"      # share of the page width

    if results_by_ctrl is None:
        _top = mo.md("_Needs your run: click **Run experiment** above._")
        _block = figure_block("plot_benchmark_day", figure_placeholder("One day"))
    else:
        _keep = (list(results_by_ctrl) if ctrl_cmp.value == "All"
                 else [k for k in ("aif", ctrl_cmp.value) if k in results_by_ctrl])
        _top = mo.hstack([ctrl_cmp, day_sel], justify="start", gap=2)
        _block = figure_block(
            "plot_benchmark_day",
            plot_benchmark_day({k: results_by_ctrl[k] for k in _keep},
                               day=int(day_sel.value), figsize=_SIZE),
            width=_WIDTH)
    mo.vstack([mo.md("### 7. Explore one day"), _top, _block])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Try next

    Change one parameter, click **Run experiment**, and switch the source to
    *Your run*.

    - **AC / AIF inflow forecast** set to *same day's planned inflows*: do the
      two model-based controllers move closer to PI\*?
    - **Demand scale 1.4**: the starred controllers switch to their 1.4× tuning.
      Does the ranking hold?
    - **Reactive k_L**: a larger gain makes RF react harder. Can it catch AC?
    - **Control interval 20 min**: AC and AIF then also predict 20 minutes ahead.
    - **Noise regime off**: exact queue readings for every controller.
    """)
    return


@app.cell
def _(mo, nc):
    pi_grid_step = nc.pi_grid_step()
    tuning_seed = nc.tuning_seed()
    tune_btn = mo.ui.run_button(label="Tune now")
    return pi_grid_step, tune_btn, tuning_seed


@app.cell
def _(
    figure_block,
    mo,
    nc,
    pi_grid_step,
    plot_pi_plans,
    stored_plans,
    tune_btn,
    tuning_seed,
):
    _SIZE = (7.0, 2.8)   # shape: width, height in inches
    _WIDTH = "75%"       # share of the page width

    _f = plot_pi_plans({f"{k:.1f}×": v for k, v in stored_plans().items()})
    _f.set_size_inches(*_SIZE)
    mo.accordion({
        "How the perfect-information plan PI* is found": mo.vstack([
            mo.md(r"""
    PI\* is a fixed plan with one green split for each third of the day. For each
    demand level the paper tried many plans, simulating each one with the true
    demand and the travellers' responses, and kept the cheapest. No real
    controller can replay the same days, so PI\* is a reference, not a controller
    to deploy. Below are the stored plans; **Tune now** runs a shorter search at
    the demand scale above, on its own tuning seed.
    """),
            figure_block("plot_pi_plans", _f, width=_WIDTH),
            nc.standard_panel({"pi_grid_step": pi_grid_step,
                               "tuning_seed": tuning_seed},
                              tune_btn, title="#### Search settings"),
        ]),
    })
    return


@app.cell
def _(
    base_sim,
    ci,
    demand_scale,
    is_deployed,
    make_params,
    max_search_runs,
    pi_grid_step,
    plan_costs,
    split_grid,
    stored_plan,
    sweep_progress_bar,
    time,
    tune_btn,
    tune_pi_plan,
    tuning_seed,
    usage,
):
    # The live PI* search (capped on the public server).
    if not tune_btn.value:
        live_search = live_stored_cost = live_seconds = None
    else:
        _deployed = is_deployed()
        _step = 0.10 if _deployed else float(pi_grid_step.value)
        _passes = 2 if _deployed else 3
        _level = float(demand_scale.value)
        _grid = split_grid(_step)
        _stored = stored_plan(_level)
        _tseed = int(tuning_seed.value)
        _t0 = time.perf_counter()
        with (
            usage.run("plan-search", demand=_level, grid=len(_grid),
                      passes=_passes, tuning_seed=_tseed, days=base_sim.days),
            sweep_progress_bar(max_search_runs(len(_grid), _passes) + 1, base_sim,
                               title="PI* plan search") as _bar,
        ):
            live_search = tune_pi_plan(
                make_params, _level, grid=_grid, max_passes=_passes,
                control_interval_min=ci, seed=_tseed, on_step=_bar.update)
            _known = {p: c for _s, p, c in live_search.trace}
            if _stored is None:
                live_stored_cost = None
            elif _stored in _known:
                live_stored_cost = _known[_stored]
            else:
                live_stored_cost = plan_costs(
                    make_params, [_stored], _level, control_interval_min=ci,
                    seed=_tseed, on_step=_bar.update)[_stored]
        live_seconds = time.perf_counter() - _t0
    return live_search, live_seconds, live_stored_cost


@app.cell
def _(
    demand_scale,
    figure_block,
    live_search,
    live_seconds,
    live_stored_cost,
    mo,
    plot_pi_search_trace,
):
    _SIZE = (8.0, 3.0)   # shape: width, height in inches
    _WIDTH = "85%"       # share of the page width

    if live_search is None:
        _out = mo.md("")
    else:
        _f = plot_pi_search_trace(
            live_search, reference_cost=live_stored_cost,
            reference_label=f"stored plan for {float(demand_scale.value):.1f}×")
        _f.set_size_inches(*_SIZE)
        _out = mo.vstack([
            mo.md(f"**Tune now** found the plan "
                  f"({', '.join(f'{v:.2f}' for v in live_search.plan)}) after "
                  f"{live_search.n_runs} runs in {live_seconds:.0f} s."),
            figure_block("plot_pi_search_trace", _f, width=_WIDTH),
        ])
    _out
    return


@app.cell
def _(mo, model_in_brief):
    mo.accordion({
        "The model in brief": mo.md(model_in_brief("benchmark_controllers")),
    })
    return


if __name__ == "__main__":
    app.run()
