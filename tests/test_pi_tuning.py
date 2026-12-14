"""The perfect information plans: stored plans, the reduced plan search, and the
plan-transfer runs of the perfect information notebook."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from aif_traffic import benchmark as bm
from aif_traffic import pi_tuning as pt
from aif_traffic.parameters import (
    AIFControllerSpec,
    CohortSpec,
    Params,
    PopulationParams,
    SimParams,
)


def test_split_grid_matches_the_paper_grid():
    g = pt.split_grid(0.05)
    assert g[0] == 0.10 and g[-1] == 0.75 and len(g) == 14
    assert pt.split_grid(0.10) == (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def test_stored_plans_follow_the_tuned_table():
    plans = pt.stored_plans()
    assert list(plans) == sorted(plans)
    for key, t in bm.TUNED_FALLBACK.items():
        assert plans[float(key)] == tuple(t["SFT"])
    assert pt.stored_plan(1.0) == tuple(bm.TUNED_FALLBACK["1"]["SFT"])
    assert pt.stored_plan(1.1) is None


def test_pi_spec_is_a_three_block_plan():
    spec = pt.pi_spec([0.3, 0.2, 0.25], control_interval_min=5)
    assert spec.phi2 == (0.3, 0.2, 0.25)
    assert spec.boundaries_min == pt.PERIOD_BOUNDARIES_MIN
    assert spec.control_interval_min == 5
    with pytest.raises(ValueError):
        pt.pi_spec([0.3, 0.2])


def _quadratic(target):
    def cost(plan):
        return 1000.0 + sum((a - b) ** 2 for a, b in zip(plan, target)) * 1e4
    return cost


def test_search_finds_a_separable_optimum_on_the_grid():
    grid = pt.split_grid(0.05)
    seen = []
    res = pt.search_plan(_quadratic((0.30, 0.15, 0.25)), grid,
                         on_evaluation=lambda *a: seen.append(a))
    assert res.plan == (0.30, 0.15, 0.25)
    assert res.cost <= res.constant_cost
    assert res.constant_split in grid
    # Every constant split first, each plan simulated once, within the bound.
    assert [s for s, _p, _c in res.trace[:len(grid)]] == ["constant"] * len(grid)
    plans = [p for _s, p, _c in res.trace]
    assert len(plans) == len(set(plans)) == res.n_runs == len(seen)
    assert res.n_runs <= pt.max_search_runs(len(grid), 3)
    # The callback reports the cheapest plan so far.
    assert seen[-1][3] == res.plan


def test_search_keeps_the_constant_plan_when_nothing_is_cheaper():
    grid = (0.2, 0.4, 0.6)
    res = pt.search_plan(lambda plan: 5.0, grid, max_passes=3)
    assert res.plan == (0.2, 0.2, 0.2) and res.passes == 1
    assert res.n_runs == len(grid) + 3 * (len(grid) - 1)


def test_search_respects_max_passes():
    res = pt.search_plan(_quadratic((0.12, 0.71, 0.33)), pt.split_grid(0.05),
                         max_passes=1)
    assert res.passes == 1
    assert res.n_runs <= pt.max_search_runs(14, 1)


def _tiny(spec, demand_scale):
    p = replace(Params.default(),
                sim=SimParams(days=3, h_min=300, dt_min=10, burn_in=0, seed=5),
                population=PopulationParams(cohorts=(CohortSpec(n_agents=30),)),
                controller=spec)
    return p.with_demand_scale(demand_scale).with_noise_regime("off").with_stationary(True)


def test_tune_and_transfer_run_on_the_simulator():
    ticks = []
    res = pt.tune_pi_plan(_tiny, 1.2, grid=(0.2, 0.5), max_passes=1,
                          on_step=lambda: ticks.append(1))
    assert set(res.plan) <= {0.2, 0.5}
    assert np.isfinite(res.cost) and res.cost <= res.constant_cost
    assert len(ticks) == 3 * res.n_runs  # one tick per simulated day

    aif = AIFControllerSpec(phi_grid_size=5)
    runs = pt.transfer_runs(_tiny, res.plan, 1.2, aif_spec=aif,
                            retuned_plan=(0.3, 0.3, 0.3))
    assert set(runs) == {pt.TRANSFER_KEY, pt.RETUNED_KEY, pt.AIF_KEY}
    ch = pt.transfer_changes(runs, 1.2, n_last=3)
    assert set(zip(ch.run, ch.reference)) == {
        (pt.TRANSFER_KEY, pt.AIF_KEY), (pt.RETUNED_KEY, pt.AIF_KEY),
        (pt.TRANSFER_KEY, pt.RETUNED_KEY)}
    assert (ch.lo <= ch["mean"]).all() and (ch["mean"] <= ch.hi).all()

    # The same plan as the retuned one is run once.
    assert pt.transfer_run_count(res.plan, res.plan) == 2
    same = pt.transfer_runs(_tiny, res.plan, 1.2, aif_spec=aif, retuned_plan=res.plan)
    assert same[pt.TRANSFER_KEY] is same[pt.RETUNED_KEY]


def test_search_scores_on_the_tuning_seed_and_compares_on_another(monkeypatch):
    import aif_traffic.simulator as sim

    real, seen = sim.run_experiment, []

    def recording(p, seeds=None, **kw):
        seen.append((int(p.sim.seed), list(seeds)))
        return real(p, seeds=seeds, **kw)

    monkeypatch.setattr(sim, "run_experiment", recording)
    res = pt.tune_pi_plan(_tiny, 1.2, grid=(0.2, 0.5), max_passes=1, seed=11)
    assert seen and all(s == (11, [11]) for s in seen)  # every candidate on seed 11

    seen.clear()
    plans = [(res.constant_split,) * 3, res.plan, res.plan]
    costs = pt.plan_costs(_tiny, plans, 1.2)  # default: the seed of make_params (5)
    assert set(costs) == {pt._plan(p) for p in plans}
    assert len(seen) == len(costs) and all(s == (5, [5]) for s in seen)  # no duplicate runs

    # Same seed, same plan: the cost matches the search trace.
    again = pt.plan_costs(_tiny, [res.plan], 1.2, seed=11)
    assert again[res.plan] == pytest.approx(dict((p, c) for _s, p, c in res.trace)[res.plan])


def _sweep_frame():
    rows = []
    for d in (0.8, 1.0, 1.2):
        for run, ref, m in ((pt.TRANSFER_KEY, pt.AIF_KEY, 5.0 * d),
                            (pt.RETUNED_KEY, pt.AIF_KEY, -2.0),
                            (pt.TRANSFER_KEY, pt.RETUNED_KEY, 7.0 * (d - 1.0))):
            rows.append({"test_demand": d, "run": run, "reference": ref,
                         "cost": 100.0, "ref_cost": 95.0, "mean": m,
                         "lo": m - 1.0, "hi": m + 1.0})
    return pd.DataFrame(rows)


def test_charts_and_tables_build():
    from aif_traffic import plotting as pl

    plans = pt.stored_plans()
    assert isinstance(pl.plot_pi_plans({f"{k:g}×": v for k, v in plans.items()}), Figure)
    t = pl.pi_plans_table(plans)
    assert len(t) == len(plans) and t.shape[1] == 4

    df = _sweep_frame()
    assert isinstance(pl.plot_pi_transfer_sweep(df, tuning_demand=1.0), Figure)
    s = pl.pi_sweep_table(df)
    assert list(s["test demand"]) == ["0.8×", "1.0×", "1.2×"]

    one = df[df.test_demand == 1.2]
    tt = pl.pi_transfer_table(one, {pt.TRANSFER_KEY: (0.2, 0.2, 0.2),
                                    pt.RETUNED_KEY: (0.1, 0.1, 0.1), pt.AIF_KEY: None})
    assert list(tt["plan"]) == ["0.20, 0.20, 0.20", "0.10, 0.10, 0.10", "adaptive"]

    res = pt.search_plan(_quadratic((0.30, 0.15, 0.25)), pt.split_grid(0.10))
    assert isinstance(pl.plot_pi_search_trace(res, reference_cost=1001.0), Figure)
    st = pl.pi_search_table(res, stored=(0.3, 0.2, 0.3), stored_cost=1002.0)
    assert len(st) == 3 and st["vs best constant, tuning [%]"].iloc[0] == 0.0
    assert not st.filter(like="evaluation").columns.size  # no evaluation costs given

    const = (res.constant_split,) * 3
    ev = {const: 2000.0, res.plan: 1900.0, (0.3, 0.2, 0.3): 1950.0}
    st = pl.pi_search_table(res, stored=(0.3, 0.2, 0.3), stored_cost=1002.0,
                            eval_costs=ev, tuning_seed=100, eval_seed=42)
    assert "cost, tuning seed 100 [veh-min]" in st and "cost, evaluation seed 42 [veh-min]" in st
    assert list(st["cost, evaluation seed 42 [veh-min]"]) == [2000, 1900, 1950]
    assert st["vs best constant, evaluation [%]"].tolist() == pytest.approx([0.0, -5.0, -2.5])
