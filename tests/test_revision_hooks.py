"""Fast tests for the revision hooks (reviewer-response experiments).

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


def test_previous_day_forecast_is_noop_for_model_free_controller():
    ft = FixedTimeControllerSpec(phi2_frac=0.4)
    a = run_experiment(_small(controller=ft))
    b = run_experiment(_small(controller=ft).with_controller_forecast("previous_day"))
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


@pytest.mark.parametrize("spec", [
    TimeOfDayFixedTimeControllerSpec(phi2=(0.5, 0.2, 0.6)),
    MaxPressureControllerSpec(mode="proportional"),
    MaxPressureControllerSpec(mode="bangbang"),
    WebsterAdaptiveControllerSpec(),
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


def test_demand_change_applies_only_on_its_days():
    base = run_experiment(_small()).step
    ch = run_experiment(_small().with_demand_changes(
        DemandChangeSpec(day_from=2, day_to=3, ab_scale=1.0, cd_scale=0.5))).step
    pd.testing.assert_frame_equal(base[base.day < 2], ch[ch.day < 2])
    d2b, d2c = base[base.day == 2], ch[ch.day == 2]
    assert np.allclose(d2c.Q_gamma.values, 0.5 * d2b.Q_gamma.values)
    neutral = run_experiment(_small().with_demand_changes(DemandChangeSpec(day_from=1)))
    pd.testing.assert_frame_equal(run_experiment(_small()).step, neutral.step)
