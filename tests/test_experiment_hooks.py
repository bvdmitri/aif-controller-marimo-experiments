"""Fast tests for the experiment hooks and the additional baseline controllers.

All hooks are additive and off by default; these tests pin that the off path is
an exact no-op and that each hook does what it says.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from aif_traffic.control import build_controller
from aif_traffic.network import run_within_day
from aif_traffic.parameters import (
    AIFControllerSpec,
    CohortSpec,
    DemandChangeSpec,
    DisruptionSpec,
    FixedTimeControllerSpec,
    MaxPressureControllerSpec,
    NetworkParams,
    Params,
    PopulationParams,
    ReactiveControllerSpec,
    SignalParams,
    SimParams,
    TimeOfDayFixedTimeControllerSpec,
    WebsterAdaptiveControllerSpec,
)
from aif_traffic.simulator import run_experiment


def _small(days: int = 4, n_agents: int = 120, controller=None) -> Params:
    p = replace(
        Params.default(),
        sim=SimParams(days=days, burn_in=0, seed=3),
        population=PopulationParams(cohorts=(CohortSpec(n_agents=n_agents),)),
    )
    if controller is not None:
        p = p.with_controller(controller)
    return p


def _assert_same(a, b):
    pd.testing.assert_frame_equal(a.step, b.step)
    pd.testing.assert_frame_equal(a.cohort, b.cohort)


def test_neutral_disruption_and_zero_penetration_are_noops():
    base = run_experiment(_small())
    neutral = run_experiment(_small().with_disruptions(
        DisruptionSpec(kind="capacity", days=(1, 2), t0_min=0, t1_min=300,
                       link_id=3, factor=1.0)))
    _assert_same(base, neutral)
    rt0 = run_experiment(_small().with_realtime(True, penetration=0.0))
    _assert_same(base, rt0)


@pytest.mark.parametrize("spec", [
    FixedTimeControllerSpec(phi2_frac=0.4),
    TimeOfDayFixedTimeControllerSpec(phi2=(0.5, 0.2, 0.6)),
    ReactiveControllerSpec(),
    MaxPressureControllerSpec(mode="bangbang"),
])
def test_previous_day_forecast_is_noop_for_model_free_controller(spec):
    # The experiment runner relies on this to share cache entries. (Webster-
    # adaptive is excluded on purpose: it *measures* past arrivals from the
    # day's inflow arrays, so it must always get today's arrivals.)
    a = run_experiment(_small(controller=spec))
    b = run_experiment(_small(controller=spec).with_controller_forecast("previous_day"))
    _assert_same(a, b)


def test_capacity_disruption_hits_only_its_link_day_and_window():
    ev = DisruptionSpec(kind="capacity", days=(2,), t0_min=100, t1_min=200,
                        link_id=3, factor=0.05)
    base = run_experiment(_small()).step
    dis = run_experiment(_small().with_disruptions(ev)).step
    # Days before the event are untouched.
    pd.testing.assert_frame_equal(base[base.day < 2], dis[dis.day < 2])
    d2b, d2d = base[base.day == 2], dis[dis.day == 2]
    before = d2b.tau < 100
    assert np.allclose(d2b.loc[before, "L3"].values, d2d.loc[before, "L3"].values)
    assert d2d["L3"].max() > d2b["L3"].max() + 1.0


def test_signal_override_forces_split_in_window():
    ev = DisruptionSpec(kind="signal", days=(1,), t0_min=90, t1_min=180, phi2=0.1)
    st = run_experiment(_small().with_disruptions(ev)).step
    d1 = st[(st.day == 1) & (st.tau >= 90) & (st.tau < 180)]
    assert np.allclose(d1["phi2"].values, 0.1)
    assert np.allclose(d1["phi2"].values + d1["phi6"].values, SignalParams().phi_sat)


def test_online_inflow_matches_precomputed():
    net, sim, sig = NetworkParams(), SimParams(), SignalParams()
    K = sim.K
    rng = np.random.default_rng(0)
    target = {r: rng.uniform(300, 1500, size=K) for r in net.routes}
    split = lambda q, k: (0.4, sig.phi_sat - 0.4)  # noqa: E731
    ref = run_within_day({r: v.copy() for r, v in target.items()}, split, 2, net, sim, sig)
    live = {r: np.zeros(K) for r in net.routes}

    def fill(k, _obs):
        for r in net.routes:
            live[r][k] = target[r][k]

    out = run_within_day(live, split, 2, net, sim, sig, route_inflow_fn=fill)
    for lid in net.link_ids:
        assert np.allclose(ref[0][lid], out[0][lid])


def test_realtime_information_changes_choices_and_stays_feasible():
    st = run_experiment(_small(days=5).with_realtime(True, 1.0)).step
    base = run_experiment(_small(days=5)).step
    assert st["P_alpha"].between(0.02, 0.98).all()
    assert not np.allclose(st["P_alpha"].values, base["P_alpha"].values)


def test_realtime_alert_is_active_only_on_its_days():
    base = run_experiment(_small(days=5)).step
    alert = run_experiment(_small(days=5).with_realtime(True, 1.0, days=(2,))).step
    # Before the alert day nothing differs; on it, choices change.
    pd.testing.assert_frame_equal(base[base.day < 2], alert[alert.day < 2])
    d2b, d2a = base[base.day == 2], alert[alert.day == 2]
    assert not np.allclose(d2b["P_alpha"].values, d2a["P_alpha"].values)
    always = run_experiment(_small(days=5).with_realtime(True, 1.0, days=None)).step
    pd.testing.assert_frame_equal(
        always, run_experiment(_small(days=5).with_realtime(True, 1.0)).step)


@pytest.mark.parametrize("spec", [
    TimeOfDayFixedTimeControllerSpec(phi2=(0.5, 0.2, 0.6)),
    MaxPressureControllerSpec(mode="proportional"),
    MaxPressureControllerSpec(mode="bangbang"),
    WebsterAdaptiveControllerSpec(),
    WebsterAdaptiveControllerSpec(window_min=10, include_queue=False, fallback="equal"),
    MaxPressureControllerSpec(mode="bangbang", feedback="interval_mean"),
    AIFControllerSpec(point_estimate=True),
])
def test_new_controllers_respect_split_constraints(spec):
    sig = SignalParams()
    st = run_experiment(_small(days=3, controller=spec)).step
    assert st["phi2"].between(sig.phi_min - 1e-9, sig.phi_sat - sig.phi_min + 1e-9).all()
    assert np.allclose(st["phi2"] + st["phi6"], sig.phi_sat)


def test_time_of_day_plan_switches_at_boundaries():
    sim, sig, net = SimParams(), SignalParams(), NetworkParams()
    ctrl = build_controller(
        TimeOfDayFixedTimeControllerSpec(phi2=(0.5, 0.2, 0.6)), sig, net, sim)
    assert ctrl.decide({}, 0)[0] == pytest.approx(0.5)
    assert ctrl.decide({}, 19)[0] == pytest.approx(0.5)   # 95 min
    assert ctrl.decide({}, 20)[0] == pytest.approx(0.2)   # 100 min
    assert ctrl.decide({}, 40)[0] == pytest.approx(0.6)   # 200 min


def test_max_pressure_follows_pressure():
    sim, sig, net = SimParams(), SignalParams(), NetworkParams()
    mp = build_controller(MaxPressureControllerSpec(), sig, net, sim)
    phi2, _ = mp.decide({2: 30.0, 3: 0.0, 6: 10.0, 7: 0.0}, 0)
    assert phi2 > sig.phi_sat / 2
    bb = build_controller(MaxPressureControllerSpec(mode="bangbang"), sig, net, sim)
    assert bb.decide({2: 1.0, 6: 50.0}, 0)[0] == pytest.approx(sig.phi_min)


def test_daily_demand_noise_is_seeded_and_scales_whole_days():
    base = run_experiment(_small()).step
    assert_noop = run_experiment(_small().with_daily_demand_noise(0.0)).step
    pd.testing.assert_frame_equal(base, assert_noop)
    a = run_experiment(_small().with_daily_demand_noise(0.2)).step
    b = run_experiment(_small().with_daily_demand_noise(0.2)).step
    pd.testing.assert_frame_equal(a, b)
    # C--D carries no route choice, so its inflow is the base profile times one
    # factor per day, and the factors differ across days.
    ratio = (a.Q_gamma / base.Q_gamma).groupby(a.day)
    assert np.allclose(ratio.std().values, 0.0, atol=1e-12)
    assert ratio.mean().std() > 0.01


def test_demand_change_applies_only_on_its_days():
    base = run_experiment(_small()).step
    ch = run_experiment(_small().with_demand_changes(
        DemandChangeSpec(day_from=2, day_to=3, ab_scale=1.0, cd_scale=0.5))).step
    pd.testing.assert_frame_equal(base[base.day < 2], ch[ch.day < 2])
    d2b, d2c = base[base.day == 2], ch[ch.day == 2]
    assert np.allclose(d2c.Q_gamma.values, 0.5 * d2b.Q_gamma.values)
    neutral = run_experiment(_small().with_demand_changes(DemandChangeSpec(day_from=1)))
    pd.testing.assert_frame_equal(run_experiment(_small()).step, neutral.step)


def _rw(window_min: int = 10):
    sim, sig, net = SimParams(), SignalParams(), NetworkParams()
    spec = WebsterAdaptiveControllerSpec(window_min=window_min, include_queue=False,
                                         fallback="equal")
    return build_controller(spec, sig, net, sim), sim, sig


def test_realtime_webster_matches_kouvelas_rule():
    """Kouvelas et al. (2011), eq. (6): g_1 / (g_1 + g_2) = y_1 / (y_1 + y_2)."""
    rw, sim, sig = _rw()
    K = sim.K
    inflow = {"alpha": np.full(K, 600.0), "beta": np.zeros(K), "gamma": np.full(K, 300.0)}
    rw.prepare_day({"inflow_by_route": inflow})
    # Equal saturation flows (2000 veh/h): phi2 = phi_sat * 600 / (600 + 300).
    assert rw.decide({2: 500.0, 6: 0.0}, 20)[0] == pytest.approx(sig.phi_sat * 2 / 3)
    # Only arrivals before the decision step count (no look-ahead).
    late = {r: v.copy() for r, v in inflow.items()}
    late["alpha"][20:] = 5000.0
    rw.prepare_day({"inflow_by_route": late})
    assert rw.decide({}, 20)[0] == pytest.approx(sig.phi_sat * 2 / 3)


def test_realtime_webster_equal_split_without_arrivals():
    rw, sim, sig = _rw()
    K = sim.K
    rw.prepare_day({"inflow_by_route": {"alpha": np.full(K, 900.0), "beta": np.zeros(K),
                                        "gamma": np.full(K, 100.0)}})
    assert rw.decide({}, 20)[0] > sig.phi_sat / 2
    rw.prepare_day({"inflow_by_route": {r: np.zeros(K) for r in ("alpha", "beta", "gamma")}})
    assert rw.decide({}, 20)[0] == pytest.approx(sig.phi_sat / 2)


def test_cycle_based_max_pressure_uses_interval_mean():
    sim, sig, net = SimParams(), SignalParams(), NetworkParams()
    mp = build_controller(MaxPressureControllerSpec(mode="bangbang", feedback="interval_mean"),
                          sig, net, sim)
    mp.prepare_day({})
    for k in range(1, 5):   # L2 was long during the interval, empty at the decision
        mp.observe_step({2: 100.0, 3: 0.0, 6: 10.0, 7: 0.0}, k)
    mp.observe_step({2: 0.0, 3: 0.0, 6: 10.0, 7: 0.0}, 5)
    phi2, phi6 = mp.decide({2: 0.0, 3: 0.0, 6: 10.0, 7: 0.0}, 5)
    assert phi2 == pytest.approx(sig.phi_sat - sig.phi_min)   # mean L2 = 80 > 10
    assert phi2 + phi6 == pytest.approx(sig.phi_sat)
    # The average restarts after each decision.
    mp.observe_step({2: 1.0, 3: 0.0, 6: 50.0, 7: 0.0}, 6)
    assert mp.decide({2: 1.0, 6: 50.0}, 7)[0] == pytest.approx(sig.phi_min)
    # Instant feedback has no per-step hook, so the simulator path is unchanged.
    inst = build_controller(MaxPressureControllerSpec(mode="bangbang"), sig, net, sim)
    assert not hasattr(inst, "observe_step")


def test_noop_step_hook_leaves_within_day_unchanged():
    sim, sig, net = SimParams(), SignalParams(), NetworkParams()
    K = sim.K
    inflow = {"alpha": np.full(K, 900.0), "beta": np.full(K, 400.0), "gamma": np.full(K, 700.0)}
    ctrl = build_controller(ReactiveControllerSpec(), sig, net, sim)
    a = run_within_day(inflow, ctrl.decide, 2, net, sim, sig)
    seen = []
    b = run_within_day(inflow, ctrl.decide, 2, net, sim, sig,
                       step_hook=lambda obs, k: seen.append(k))
    assert seen == list(range(K))
    for x, y in zip(a, b):
        if isinstance(x, dict):
            for key in x:
                np.testing.assert_array_equal(x[key], y[key])
        else:
            np.testing.assert_array_equal(x, y)
