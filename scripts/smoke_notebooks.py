"""Headless smoke runner for the AIF-controller experiments.

Rather than drive the marimo notebooks (00 landing page, 01 AIF controller)
through the runtime, this script exercises the *core coupled pipeline*
directly: it runs a short simulation for every controller type and every
communication signal, and renders the available plots. Any logic error
surfaces here.

Run with::

    uv run python scripts/smoke_notebooks.py
"""

from __future__ import annotations

import sys
import traceback
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from aif_traffic.aggregation import build_daily_and_summary
from aif_traffic.benchmark import ROSTER, benchmark_specs, is_constant_plan, paper_benchmark_tables
from aif_traffic.parameters import (
    AIFControllerSpec,
    AnticipatoryControllerSpec,
    BeliefSignal,
    CohortSpec,
    DemandParams,
    FixedTimeControllerSpec,
    NoiseParams,
    ObservationSignal,
    Params,
    PopulationParams,
    SimParams,
)
from aif_traffic.plotting import (
    plot_within_day_profile,
    plot_across_day_by_demand,
    plot_belief_reality_queues,
    plot_co_adaptation,
    plot_controller_queue_comparison,
    plot_coupled_within_day,
    plot_demand_profile,
    plot_learned_obs_noise,
    plot_learning_uncertainty,
    plot_network_state,
    plot_queue_belief_day,
    plot_route_choice_heatmaps,
    plot_route_flows,
    plot_route_share_over_days,
    plot_signal_day,
    plot_sweep_metrics,
    plot_within_day_by_demand,
    plot_within_day_by_setting,
    plot_within_day_queue_by_controller,
    plot_within_day_tt_vs_belief,
    setup_style,
)
from aif_traffic.simulator import run_experiment

OUT_DIR = Path("/tmp/aif_controller_smoke")

# The paper's benchmark roster (Section 5.5), as the benchmark notebook builds
# it; AC on a coarse split grid to keep the smoke fast.
CONTROLLERS = benchmark_specs(
    ROSTER, ac_spec=AnticipatoryControllerSpec(phi_grid_size=5))


def _save_figure(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, bbox_inches="tight", dpi=80)


def _small_params(controller_spec) -> Params:
    return replace(
        Params.default(),
        sim=SimParams(days=6, burn_in=1, h_min=60, dt_min=5, seed=42,
                      selected_days=(0, 2, 5)),
        population=PopulationParams(cohorts=(CohortSpec(n_agents=200, window_size=3),)),
        noise=NoiseParams(obs_noise_sd=1.0),
        controller=controller_spec,
    )


def smoke_controllers() -> None:
    """Run the coupled pipeline under each controller; render diagnostics and
    the cross-controller comparison charts (Experiment 2)."""
    results = {}
    for name, spec in CONTROLLERS.items():
        params = _small_params(spec)
        res = run_experiment(params, snapshot_days=range(params.sim.days))
        results[name] = res
        daily, summary = build_daily_and_summary(res.step, params)
        assert not res.step.empty, f"{name}: empty step frame"
        assert (res.step["phi2"] + res.step["phi6"]).sub(
            params.signal.phi_sat).abs().max() < 1e-9, f"{name}: cycle constraint"
        _save_figure(plot_signal_day(res.step), f"signal_{name}.png")
        _save_figure(plot_queue_belief_day(res.step), f"belief_{name}.png")
        _save_figure(plot_route_flows(res.step), f"route_flows_{name}.png")
        _save_figure(plot_network_state(res.step, params.network, color_by="travellers"),
                     f"network_flow_{name}.png")
        _save_figure(plot_network_state(res.step, params.network, color_by="queue"),
                     f"network_queue_{name}.png")
        _save_figure(plot_route_share_over_days(res.step), f"route_share_{name}.png")
    # The benchmark notebook's cross-controller charts and table.
    from aif_traffic.plotting import (
        controller_summary,
        plot_change_vs_reference,
        plot_controller_metrics,
        plot_green_split_heatmaps_by_controller,
    )

    _save_figure(plot_controller_metrics(results), "controller_metrics.png")
    bars = {k: v for k, v in results.items() if not is_constant_plan(k)}
    _save_figure(plot_change_vs_reference(bars, "aif", n_last=3),
                 "change_vs_aif.png")
    _save_figure(plot_controller_queue_comparison(results),
                 "controller_queue_comparison.png")
    _save_figure(plot_within_day_queue_by_controller(results),
                 "within_day_queue_by_controller.png")
    _save_figure(plot_green_split_heatmaps_by_controller(results),
                 "green_split_by_controller.png")
    summ = controller_summary(results, reference="perfect_info")
    assert len(summ) == len(ROSTER) and "dSC_vs_PI_pct" in summ.columns
    # The paper's ten-seed tables, when the committed summaries are present.
    try:
        nominal, by_demand = paper_benchmark_tables()
    except FileNotFoundError:
        print("  (paper tables skipped: no committed run summaries)")
    else:
        assert len(nominal) == len(ROSTER) and not by_demand.empty


def smoke_mechanism() -> None:
    """Experiment-1 mechanism composites: coupled within-day, belief-vs-reality
    queue, co-adaptation, and learning-uncertainty figures, plus the
    within-day travel-time-vs-belief chart (needs per-agent snapshots)."""
    params = _small_params(AIFControllerSpec())
    res = run_experiment(params, snapshot_days=range(params.sim.days))
    _save_figure(plot_coupled_within_day(res.step, params), "coupled_within_day.png")
    _save_figure(plot_within_day_tt_vs_belief(res.step, res.snapshots, params),
                 "within_day_tt_vs_belief.png")
    _save_figure(plot_belief_reality_queues(res.step, res.snapshots, params),
                 "belief_reality_queues.png")
    _save_figure(plot_co_adaptation(res.step), "co_adaptation.png")
    _save_figure(plot_learning_uncertainty(res.cohort, res.controller),
                 "learning_uncertainty.png")
    _save_figure(plot_learning_uncertainty(res.cohort, res.controller,
                                           side_by_side=True),
                 "learning_uncertainty_row.png")
    _save_figure(plot_within_day_profile(res.step, res.snapshots, params),
                 "within_day_profile.png")


def smoke_stationary() -> None:
    """Stationary (continuous filtering, the default) vs the rolling window:
    the same short experiment should end with a TIGHTER traveller posterior
    under stationary (evidence accumulates instead of being forgotten)."""
    import numpy as np

    base = _small_params(AIFControllerSpec())

    def late_sigma(res):
        s = res.cohort.groupby("day")["sigma_alpha_post"].mean()
        return float(s.iloc[-2:].mean())

    st = run_experiment(base.with_stationary(True))
    wd = run_experiment(base.with_stationary(False))
    st_sig, wd_sig = late_sigma(st), late_sigma(wd)
    assert np.isfinite(st_sig) and np.isfinite(wd_sig)
    assert st_sig <= wd_sig + 1e-6, (
        f"stationary posterior not tighter: stationary={st_sig:.3f} "
        f"windowed={wd_sig:.3f}")


def smoke_tables() -> None:
    """Build every summary table on a small run and check they are non-empty."""
    from aif_traffic.plotting import (
        communication_summary_table,
        controller_summary,
        run_summary_table,
    )

    base = _small_params(AIFControllerSpec())
    res = run_experiment(base)
    assert not run_summary_table(res, n_last=2).empty
    assert not controller_summary({"aif": res}).empty

    ct = communication_summary_table({
        "BL": run_experiment(base.with_extra_observations()),
        "SN": run_experiment(base.with_extra_observations(ObservationSignal.SIGNAL_CONTROL)),
    }, n_last=2)
    assert list(ct["setting"]) == ["BL", "SN"]


def smoke_extra_observations() -> None:
    """Run the four extra-observation settings (BL/CG/SN/CG+SN, Experiment 3
    default) and render the sweep overlay. Extra observations are ungated by
    compliance, so this also checks the baseline is bit-identical to relaying
    no observations."""
    base = _small_params(AIFControllerSpec())
    settings = {
        "BL": base.with_extra_observations(),
        "CG": base.with_extra_observations(ObservationSignal.ROUTE_CONGESTION),
        "SN": base.with_extra_observations(ObservationSignal.SIGNAL_CONTROL),
        "CG+SN": base.with_extra_observations(
            ObservationSignal.ROUTE_CONGESTION, ObservationSignal.SIGNAL_CONTROL
        ),
    }
    results = {}
    for name, params in settings.items():
        res = run_experiment(params, snapshot_days=range(params.sim.days))
        assert not res.step.empty, f"extra-obs {name}: empty step frame"
        results[name] = res

    import numpy as np

    default = run_experiment(base)
    assert np.allclose(
        results["BL"].step["P_alpha"].values, default.step["P_alpha"].values
    ), "BL extra-obs is not bit-identical to no information"

    _save_figure(plot_sweep_metrics(results, layout="grid"),
                 "extra_observations_sweep.png")
    _save_figure(plot_route_choice_heatmaps(results), "extra_observations_route_choice.png")
    _save_figure(plot_route_choice_heatmaps(results, value="L2"),
                 "extra_observations_queue_heatmap.png")
    _save_figure(plot_within_day_by_setting(results, base),
                 "extra_observations_by_setting.png")


def smoke_belief_communication() -> None:
    """Run the four controller-belief settings (BL/QB/SP/QB+SP, Experiment 3)
    with a fully-compliant cohort and render the sweep overlay. Also checks
    that the baseline is bit-identical to sharing no belief signals."""
    base = _small_params(AIFControllerSpec()).with_compliance(1.0)
    settings = {
        "BL": base.with_belief_signals(),
        "QB": base.with_belief_signals(BeliefSignal.QUEUE_BELIEF),
        "SP": base.with_belief_signals(BeliefSignal.SPLIT_PLAN),
        "QB+SP": base.with_belief_signals(
            BeliefSignal.QUEUE_BELIEF, BeliefSignal.SPLIT_PLAN
        ),
    }
    results = {}
    for name, params in settings.items():
        res = run_experiment(params)
        assert not res.step.empty, f"belief {name}: empty step frame"
        results[name] = res

    # Baseline (empty belief set) must be bit-identical to the default comm.
    import numpy as np

    default = run_experiment(base)
    assert np.allclose(
        results["BL"].step["P_alpha"].values, default.step["P_alpha"].values
    ), "BL belief broadcast is not bit-identical to no information"

    _save_figure(plot_sweep_metrics(results), "belief_communication_sweep.png")
    _save_figure(plot_route_choice_heatmaps(results), "belief_route_choice.png")


def smoke_learn_obs_noise() -> None:
    """Variational observation-noise learning on both layers (controller per
    movement, travellers per agent). Exercises the VB path end-to-end and checks
    the learned controller sigma_obs is finite and positive."""
    import numpy as np

    params = _small_params(AIFControllerSpec()).with_learn_obs_noise(True)
    res = run_experiment(params, snapshot_days=range(params.sim.days))
    assert not res.step.empty, "learn_obs_noise: empty step frame"
    c = res.controller
    assert {"sigma_obs_l2", "sigma_obs_l6"} <= set(c.columns)
    last = c[c["day"] == c["day"].max()]
    assert np.isfinite(last["sigma_obs_l2"]).all() and (last["sigma_obs_l2"] > 0).all()
    _save_figure(plot_learned_obs_noise(res.controller), "learned_obs_noise.png")


def smoke_controls() -> None:
    """Build each experiment's parameter panel from the shared
    ``notebook_controls`` module (catches drift/breakage without the marimo
    runtime). Mirrors the per-notebook control sets."""
    from aif_traffic import notebook_controls as nc

    panels = {
        "exp1": ["days", "warmup", "seed", "time_step", "control_interval",
                 "demand_scale", "bypass_capacity_scale", "traveller_window",
                 "controller_window", "learn_noise", "stationary", "noise_regime",
                 "gamma", "omega", "sigma_pref", "phi_grid"],
        "exp2": ["days", "warmup", "seed", "control_interval", "demand_scale",
                 "bypass_capacity_scale", "traveller_window", "controller_window",
                 "learn_noise", "stationary", "noise_regime", "gamma",
                 "omega", "sigma_pref", "phi_grid", "k_L"],
        "exp3": ["days", "warmup", "seed", "control_interval", "demand_scale",
                 "traveller_window", "controller_window", "learn_noise",
                 "stationary", "noise_regime", "compliance"],
        "exp4": ["days", "warmup", "seed", "n_agents", "time_step",
                 "control_interval", "learn_noise", "noise_regime", "stationary",
                 "traveller_window", "controller_window", "forecast", "pi_level"],
        "exp4_transfer": ["tuning_demand", "test_demand", "pi_plan_source"],
        "exp4_search": ["pi_grid_step", "tuning_seed"],
        "exp5": ["days", "warmup", "seed", "time_step", "control_interval",
                 "traveller_window", "controller_window", "learn_noise",
                 "stationary", "noise_regime"],
    }
    import marimo as mo

    for name, keys in panels.items():
        widgets = {k: getattr(nc, k)() for k in keys}
        panel = nc.standard_panel(widgets, mo.ui.run_button(label="Run"))
        assert panel is not None, f"{name}: standard_panel returned None"


def smoke_perfect_information() -> None:
    """Experiment 4: the stored plans, PI* against AIF, a plan transfer, the
    transfer sweep and a tiny live plan search, with every chart and table."""
    from aif_traffic import pi_tuning as pt
    from aif_traffic.plotting import (
        controller_summary,
        pi_plans_table,
        pi_search_table,
        pi_sweep_table,
        pi_transfer_table,
        plot_change_vs_reference,
        plot_green_split_heatmaps_by_controller,
        plot_pi_plans,
        plot_pi_search_trace,
        plot_pi_transfer_sweep,
    )

    def make_params(spec, demand_scale):
        p = replace(_small_params(spec), sim=SimParams(days=6, burn_in=0, h_min=300,
                                                       dt_min=10, seed=42))
        p = p.with_demand_scale(demand_scale)
        if isinstance(spec, (AIFControllerSpec, AnticipatoryControllerSpec)):
            p = p.with_controller_forecast("previous_day")
        return p

    plans = pt.stored_plans()
    _save_figure(plot_pi_plans({f"{k:.1f}×": v for k, v in plans.items()}), "pi_plans.png")
    assert len(pi_plans_table(plans)) == len(plans)

    aif = AIFControllerSpec(phi_grid_size=5)
    level = 1.2
    res = {"perfect_info": run_experiment(make_params(pt.pi_spec(plans[level]), level)),
           "aif": run_experiment(make_params(aif, level))}
    _save_figure(plot_controller_queue_comparison(res), "pi_vs_aif_queue.png")
    _save_figure(plot_change_vs_reference(res, "aif"), "pi_vs_aif_change.png")
    _save_figure(plot_green_split_heatmaps_by_controller(res), "pi_vs_aif_heatmaps.png")
    _save_figure(plot_within_day_queue_by_controller(res), "pi_vs_aif_within_day.png")
    assert "dSC_vs_PI_pct" in controller_summary(res, reference="perfect_info")

    labels = {pt.TRANSFER_KEY: "TP (stored plan for 1.0×)", pt.RETUNED_KEY: "PI* (tuned at 1.4×)"}
    runs = pt.transfer_runs(make_params, plans[1.0], 1.4, aif_spec=aif,
                            retuned_plan=pt.stored_plan(1.4))
    ch = pt.transfer_changes(runs, 1.4, n_last=6)
    _save_figure(plot_controller_queue_comparison(runs, labels=labels), "pi_transfer_queue.png")
    table = pi_transfer_table(ch, {pt.TRANSFER_KEY: plans[1.0], pt.RETUNED_KEY: plans[1.4],
                                   pt.AIF_KEY: None}, labels=labels)
    assert len(table) == 3

    sweep = pt.transfer_sweep(make_params, plans[1.0], {0.8: plans[0.8], 1.0: plans[1.0]},
                              aif_spec=aif, n_last=6)
    _save_figure(plot_pi_transfer_sweep(sweep, tuning_demand=1.0, labels=labels),
                 "pi_transfer_sweep.png")
    assert len(pi_sweep_table(sweep)) == 2

    search = pt.tune_pi_plan(make_params, 1.0, grid=(0.2, 0.4), max_passes=1, seed=100)
    assert search.n_runs <= pt.max_search_runs(2, 1) and search.cost <= search.constant_cost
    _save_figure(plot_pi_search_trace(search, reference_cost=search.cost), "pi_search.png")
    evals = pt.plan_costs(make_params, [(search.constant_split,) * 3, search.plan, plans[1.0]],
                          1.0, n_last=6)
    table = pi_search_table(search, stored=plans[1.0], stored_cost=search.cost,
                            eval_costs=evals, tuning_seed=100, eval_seed=42)
    assert len(table) == 3 and table.filter(like="evaluation seed").notna().all().all()


def smoke_robustness() -> None:
    """Experiment 5: robustness to traffic demand. Re-run the coupled AIF system
    at a few peak-demand scales and render the within-day and across-day demand
    overlays."""
    base = _small_params(AIFControllerSpec())
    by_demand = {}
    for s in (0.8, 1.0, 1.2):
        demand = replace(DemandParams(),
                         d_AB_max=DemandParams().d_AB_max * s,
                         d_CD_max=DemandParams().d_CD_max * s)
        by_demand[f"{s:g}x"] = run_experiment(replace(base, demand=demand))
    for label, res in by_demand.items():
        assert not res.step.empty, f"{label}: empty step frame"
    _save_figure(plot_within_day_by_demand(by_demand), "robustness_within_day.png")
    _save_figure(plot_across_day_by_demand(by_demand), "robustness_across_day.png")


def smoke_demand() -> None:
    params = _small_params(FixedTimeControllerSpec())
    _save_figure(plot_demand_profile(params), "demand.png")


def main() -> int:
    setup_style()
    smokes = {
        "demand": smoke_demand,
        "controllers": smoke_controllers,
        "mechanism": smoke_mechanism,
        "tables": smoke_tables,
        "stationary": smoke_stationary,
        "extra_observations": smoke_extra_observations,
        "belief_communication": smoke_belief_communication,
        "robustness": smoke_robustness,
        "perfect_information": smoke_perfect_information,
        "learn_obs_noise": smoke_learn_obs_noise,
        "controls": smoke_controls,
    }
    failures: list[str] = []
    for name, fn in smokes.items():
        try:
            fn()
            print(f"[OK] {name}")
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()
            failures.append(name)

    if failures:
        print(f"\n{len(failures)} smokes failed: {failures}")
        return 1
    print(f"\nAll {len(smokes)} smokes passed. Figures in {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
