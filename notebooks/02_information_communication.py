"""Experiment 2: effects of system information communication (paper Section 5.3).

The controller and the traveller population are fixed; only what travellers are
told about the network changes. Six settings (BL, CG, SN, CG+SN, LC, LC+SN). The
paper's ten-seed results show straight away; a run of your own replaces them
with the switch at the top of the results. A last section goes beyond the paper:
the controller shares its own forecast (QB, SP).
"""

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium", css_file="assets/custom.css")


@app.cell
def _():
    import marimo as mo

    from aif_traffic.usage_log import usage_log

    usage = usage_log("02_information_communication")
    # Settings this page opened with (its defaults), by run cell; filled on
    # page load, used to keep the default runs in the cache for good.
    page_defaults = {}
    return mo, page_defaults, usage


@app.cell
def _(mo):
    from aif_traffic.notebook_io import nav_bar as _nav_bar

    mo.vstack([
        _nav_bar("02_information_communication.py"),
        mo.md("# Experiment 2: Effects of System Information Communication"),
        mo.md(r"""
    This notebook reproduces Section 5.3 of the paper. A traveller only sees the
    route it took that day. What happens if the system tells travellers more:
    the queue on the other route, the green split it gets, or the live queues
    before they leave? More information sounds better. In this network, most of
    it makes the system more expensive, and the charts below show why.
    """),
        mo.md(r"""
    ## How to use this notebook

    - **Read the paper's results first.** The charts below start with the paper's
      ten-seed results (seeds 42 to 51), so you can read the whole story before
      running anything.
    - **Run it yourself.** Set the parameters and click **Run experiment**. It
      runs all six settings below for one seed: about 15 to 20 minutes the first
      time, and seconds after that, because each run is saved. With the defaults
      it reproduces the paper's seed-42 runs.
    - **Switch the source.** Once your run is done, the switch at the top of the
      results swaps every chart between the paper's ten seeds and your run. The
      animation and *Explore one day* need your run.
    - **Go beyond the paper.** The last section lets the controller share its own
      forecast with travellers, with its own button.
    """),
    ])
    return


@app.cell
def _():
    from dataclasses import replace
    from types import SimpleNamespace

    from aif_traffic import notebook_controls as nc
    from aif_traffic.explainers import model_in_brief
    from aif_traffic.information import (
        SETTINGS,
        belief_table,
        paper_information_data,
        run_information_data,
    )
    from aif_traffic.notebook_io import (
        cached_gif,
        cached_run,
        same_as_on_open,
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
        animate_information_pair,
        figure_placeholder,
        plot_information_beliefs,
        plot_information_cost,
        plot_information_uncertainty,
        plot_route_choice_heatmaps,
        plot_within_day_communication,
        setup_style,
    )
    from aif_traffic.plotting.palette import comm_colour, comm_label
    from aif_traffic.simulator import run_experiment

    setup_style()
    return (
        AIFControllerSpec,
        DemandParams,
        ObservationSignal,
        Params,
        SETTINGS,
        SimParams,
        SimpleNamespace,
        belief_table,
        cached_gif,
        cached_run,
        same_as_on_open,
        comm_colour,
        comm_label,
        figure_block,
        figure_placeholder,
        nc,
        paper_information_data,
        plot_information_beliefs,
        plot_information_cost,
        plot_information_uncertainty,
        plot_route_choice_heatmaps,
        plot_within_day_communication,
        replace,
        run_experiment,
        run_information_data,
        sweep_progress_bar,
        table_block,
    )


@app.cell
def _(comm_colour, comm_label, mo):
    # A key to the six settings, in the colours every chart below uses.
    _rows = [
        ("BL", "nothing extra", "", "the baseline: each traveller sees only its own route"),
        ("CG", "the realised queue", "after the day", "of the route it did not take"),
        ("SN", "the realised green split", "after the day", "of the route it did not take"),
        ("CG+SN", "both", "after the day", "of the route it did not take"),
        ("LC", "the live queues", "just before leaving", "of both routes, for that day's choice only"),
        ("LC+SN", "live queues + green split", "before leaving / after the day", "as LC and SN"),
    ]
    _cells = "".join(
        f"<tr><td><span style='display:inline-block;width:14px;height:14px;"
        f"border-radius:3px;background:{comm_colour(_s)};vertical-align:middle;"
        f"margin-right:8px'></span><b>{_s}</b></td>"
        f"<td>{comm_label(_s).split(' (')[0]}</td><td>{_what}</td>"
        f"<td>{_when}</td><td>{_which}</td></tr>"
        for _s, _what, _when, _which in _rows
    )
    mo.vstack([
        mo.md("## The six settings"),
        mo.Html(
            "<table style='width:100%;border-collapse:collapse;font-size:15px'>"
            "<tr style='text-align:left;border-bottom:1px solid #ccc'>"
            "<th>Setting</th><th>Name</th><th>What travellers are told</th>"
            "<th>When</th><th>About</th></tr>" + _cells + "</table>"
        ),
    ])
    return


@app.cell
def _(mo, nc):
    # All controls come from aif_traffic.notebook_controls (see CLAUDE.md).
    # compliance belongs to the belief-sharing section further down.
    days = nc.days()
    warmup = nc.warmup()
    seed = nc.seed()
    control_interval = nc.control_interval()
    demand_scale = nc.demand_scale()
    learn_noise = nc.learn_noise()
    noise_regime = nc.noise_regime()
    stationary = nc.stationary()
    time_step = nc.time_step()
    bypass_capacity_scale = nc.bypass_capacity_scale()
    run_btn = mo.ui.run_button(label="Run experiment")
    return (
        bypass_capacity_scale,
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
def _(
    bypass_capacity_scale,
    control_interval,
    days,
    demand_scale,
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
        "demand_scale": demand_scale,
        "bypass_capacity_scale": bypass_capacity_scale,
        "learn_noise": learn_noise, "noise_regime": noise_regime,
        "stationary": stationary, "traveller_window": traveller_window,
        "controller_window": controller_window,
    }, run_btn)
    return controller_window, traveller_window


@app.cell
def _(
    AIFControllerSpec,
    DemandParams,
    Params,
    SimParams,
    bypass_capacity_scale,
    control_interval,
    controller_window,
    days,
    demand_scale,
    learn_noise,
    noise_regime,
    replace,
    seed,
    stationary,
    time_step,
    traveller_window,
    warmup,
):
    # The shared base of every setting (also used by the belief-sharing runs).
    _bd = DemandParams()
    _scale = float(demand_scale.value)
    base_params = replace(
        Params(),
        sim=replace(SimParams(), days=int(days.value), seed=int(seed.value),
                    burn_in=int(warmup.value), dt_min=int(time_step.value)),
        controller=AIFControllerSpec(
            control_interval_min=int(control_interval.value),
            horizon_min=int(control_interval.value),
            controller_window_size=int(controller_window.value)),
        demand=replace(_bd, d_AB_max=_bd.d_AB_max * _scale,
                       d_CD_max=_bd.d_CD_max * _scale),
    ).with_window_size(int(traveller_window.value)).with_learn_obs_noise(
        bool(learn_noise.value)
    ).with_stationary(bool(stationary.value)).with_noise_regime(
        noise_regime.value
    ).with_bypass_capacity_scale(float(bypass_capacity_scale.value))
    return (base_params,)


@app.cell
def _(
    ObservationSignal,
    base_params,
    cached_run,
    page_defaults,
    run_btn,
    run_experiment,
    same_as_on_open,
    sweep_progress_bar,
    usage,
):
    # The default settings (those the page opened with) stay in the cache.
    _pin = same_as_on_open(page_defaults, "exp2", base_params)
    if not run_btn.value:
        results_by_setting = None
    else:
        _CG = ObservationSignal.ROUTE_CONGESTION
        _SN = ObservationSignal.SIGNAL_CONTROL
        _b = base_params
        _settings = {
            "BL": _b.with_extra_observations(),
            "CG": _b.with_extra_observations(_CG),
            "SN": _b.with_extra_observations(_SN),
            "CG+SN": _b.with_extra_observations(_CG, _SN),
            # Live congestion: the current queues of both routes just before
            # departure (that day's choice only, not stored).
            "LC": _b.with_extra_observations().with_realtime(True),
            "LC+SN": _b.with_extra_observations(_SN).with_realtime(True),
        }
        _seed = int(_b.sim.seed)
        results_by_setting = {}
        with (
            usage.run("information", settings=list(_settings),
                      days=_b.sim.days, seed=_seed),
            sweep_progress_bar(len(_settings), _b.sim,
                               title="information settings") as _bar,
        ):
            for _name, _p in _settings.items():
                # Saved to disk (outputs/run_cache/): a setting that already ran
                # with these parameters loads in seconds.
                results_by_setting[_name] = cached_run(
                    "exp2_" + _name, (_p, _seed),
                    lambda _p=_p: run_experiment(
                        _p, seeds=[_seed], on_step=_bar.update,
                        snapshot_days=range(int(_p.sim.days))),
                    pin=_pin,
                )
    default_run = _pin
    return default_run, results_by_setting


@app.cell
def _(paper_information_data, results_by_setting, run_information_data):
    try:
        paper_data = paper_information_data()
    except Exception:  # the stored paper runs are not shipped with this copy
        paper_data = None
    run_data = (None if results_by_setting is None
                else run_information_data(results_by_setting))
    return paper_data, run_data


@app.cell
def _(mo, run_data):
    _opts = ["Paper (ten seeds)", "Your run"]
    source = mo.ui.radio(
        options=_opts, value=_opts[1] if run_data is not None else _opts[0],
        inline=True, label="Show results from",
    )
    return (source,)


@app.cell
def _(mo, paper_data, run_data, source):
    if source.value == "Your run" and run_data is not None:
        info = run_data
        _note = ("**Your run**: one seed, as set in the parameters. The bands "
                 "and whiskers of the paper's ten seeds are not shown.")
    elif paper_data is not None:
        info = paper_data
        _note = ("**The paper's runs**: ten seeds (42 to 51), mean with a 95% "
                 "band or interval." + ("" if run_data is not None else
                 " Click **Run experiment** to add your own run."))
    else:
        info = run_data
        _note = "The paper's stored runs are not available in this copy."
    mo.vstack([mo.md("## Results"), source, mo.md(_note)])
    return (info,)


@app.cell
def _(
    figure_block,
    figure_placeholder,
    info,
    mo,
    plot_information_uncertainty,
):
    _SIZE = (9.0, 3.0)   # shape: width, height in inches
    _WIDTH = "90%"      # share of the page width

    _block = (figure_block("plot_information_uncertainty",
                           figure_placeholder("Uncertainty"))
              if info is None else
              figure_block("plot_information_uncertainty",
                           plot_information_uncertainty(info, figsize=_SIZE),
                           width=_WIDTH))
    mo.vstack([
        mo.md(r"""
    ### 1. More information, sharper beliefs...

    Queue information (CG, LC) makes travellers more certain about the travel
    time on the intersection route, and live queues make the controller more
    certain too. The green split (SN) leaves travellers the least certain.
    """),
        _block,
    ])
    return


@app.cell
def _(figure_block, figure_placeholder, info, mo, plot_information_cost):
    _SIZE = (9.0, 4.0)   # shape: width, height in inches
    _WIDTH = "90%"      # share of the page width

    _block = (figure_block("plot_information_cost", figure_placeholder("System cost"))
              if info is None else
              figure_block("plot_information_cost",
                           plot_information_cost(info, figsize=_SIZE), width=_WIDTH))
    mo.vstack([
        mo.md(r"""
    ### 2. ...but not a cheaper system

    Relaying the green split (SN) lowers the system cost. Relaying the queue (CG)
    and showing the live queues (LC) raise it, and the C--D stream, which has no
    other route, pays most of it.
    """),
        _block,
    ])
    return


@app.cell
def _(
    belief_table,
    figure_block,
    figure_placeholder,
    info,
    mo,
    plot_information_beliefs,
    table_block,
):
    _SIZE = (9.0, 2.5)   # shape: width, height in inches
    _WIDTH = "100%"      # share of the page width

    if info is None:
        _fig = figure_block("plot_information_beliefs", figure_placeholder("Beliefs"))
        _tab = table_block("information_beliefs_table", None)
    else:
        _fig = figure_block("plot_information_beliefs",
                            plot_information_beliefs(info, figsize=_SIZE),
                            width=_WIDTH)
        _tab = table_block("information_beliefs_table", belief_table(info))
    mo.vstack([
        mo.md(r"""
    ### 3. Why: what travellers come to believe

    Told that the intersection queue is short (CG, LC), travellers believe it,
    and more of them take the intersection. Told its green split (SN), they
    learn that it serves A–B traffic slowly, and fewer of them take it.
    """),
        _tab,
        _fig,
    ])
    return


@app.cell
def _(
    SimpleNamespace,
    figure_block,
    figure_placeholder,
    info,
    mo,
    plot_route_choice_heatmaps,
):
    _SIZE = (9.0, 2.4)   # each row of heatmaps: width, height in inches
    _WIDTH = "100%"      # share of the page width

    def _row(value):
        _f = plot_route_choice_heatmaps(
            {s: SimpleNamespace(step=st) for s, st in info.steps.items()},
            value=value)
        _f.set_size_inches(*_SIZE)
        return _f

    if info is None:
        _blocks = [figure_block("plot_route_choice_heatmaps",
                                figure_placeholder("Heatmaps"))]
    else:
        _blocks = [figure_block("plot_route_choice_heatmaps", _row("L2"),
                                width=_WIDTH,
                                extra="_The queue $L_2$ on the intersection route._")]
        if info.source == "run":
            _blocks.append(figure_block(
                "plot_route_choice_heatmaps", _row("P_alpha"), width=_WIDTH,
                extra="_The share of travellers taking the intersection route._"))
        else:
            _blocks.append(mo.md("_The route-share heatmaps appear with your run "
                                 "(the paper stored only the queue)._"))
    mo.vstack([
        mo.md(r"""
    ### 4. Herding, day by day

    Each panel is one setting (seed 42 in the paper's data): a column is one day,
    read from the bottom (start of the day) up.
    """),
        *_blocks,
    ])
    return


@app.cell
def _(SETTINGS, comm_label, mo):
    pair_sel = mo.ui.dropdown(
        options={
            "all other settings": "All",
            **{comm_label(s): s for s in SETTINGS if s != "BL"},
        },
        value="all other settings",
        label="Compare the baseline (BL) with",
    )
    return (pair_sel,)


@app.cell
def _(
    cached_gif,
    default_run,
    figure_block,
    mo,
    pair_sel,
    results_by_setting,
):
    from aif_traffic.plotting import animate_information_settings

    _FIGSIZE = (9.0, 3.0)   # frame: width, height in inches
    _WIDTH = "90%"          # share of the page width

    if results_by_setting is None:
        _body = mo.md("_The animation appears after **Run experiment**._")
    else:
        _keep = (list(results_by_setting) if pair_sel.value == "All"
                 else ["BL", pair_sel.value])
        _steps = {k: results_by_setting[k].step for k in _keep}
        _gif = cached_gif(
            "info_settings", (_steps, _FIGSIZE),
            lambda _out: animate_information_settings(_steps, _out, figsize=_FIGSIZE),
            pin=default_run)
        _body = figure_block("animate_information_settings",
                             mo.image(_gif, width=_WIDTH))
    mo.vstack([
        mo.md("#### Watch it happen: the settings day by day"),
        pair_sel,
        _body,
    ])
    return


@app.cell
def _(SETTINGS, comm_label, days, mo):
    day_sel = mo.ui.slider(
        0, max(int(days.value) - 1, 0), value=max(int(days.value) - 1, 0),
        label="inspect day", show_value=True,
        debounce=True,
    )
    day_cmp = mo.ui.dropdown(
        options={
            "all other settings": "All",
            **{comm_label(s): s for s in SETTINGS if s != "BL"},
        },
        value="all other settings",
        label="Compare the baseline (BL) with",
    )
    return day_cmp, day_sel


@app.cell
def _(
    base_params,
    day_cmp,
    day_sel,
    figure_block,
    figure_placeholder,
    mo,
    plot_within_day_communication,
    results_by_setting,
):
    _SIZE = (9.0, 7.0)   # shape: width, height in inches
    _WIDTH = "90%"       # share of the page width

    if results_by_setting is None:
        _top = mo.md("_Needs your run: click **Run experiment** above._")
        _block = figure_block("plot_within_day_communication",
                              figure_placeholder("Explore one day"))
    else:
        _keep = (list(results_by_setting) if day_cmp.value == "All"
                 else ["BL", day_cmp.value])
        _top = mo.hstack([day_cmp, day_sel], justify="start", gap=2)
        _block = figure_block(
            "plot_within_day_communication",
            plot_within_day_communication(
                {k: results_by_setting[k] for k in _keep}, base_params,
                day=int(day_sel.value), figsize=_SIZE),
            width=_WIDTH)
    mo.vstack([mo.md("### 5. Explore one day"), _top, _block])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Try next

    Change one parameter, click **Run experiment**, and switch the source to
    *Your run*.

    - **Demand scale 1.4**: the junction is busier. Does queue information still
      cost more than BL?
    - **Bypass capacity 0.6**: the bypass can now congest too. Does relaying the
      queue start to help?
    - **Noise regime off**: exact observations and deterministic choices. Is the
      herding still there?
    - **Another seed**: is the order of the settings the same? In the paper it is,
      in all ten seeds.
    """)
    return


if __name__ == "__main__":
    app.run()
