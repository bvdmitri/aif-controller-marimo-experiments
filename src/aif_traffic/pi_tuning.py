"""Perfect information (PI) plans: the stored plans, a reduced live search, and
runs of a plan at a demand level it was not tuned for.

The perfect information baseline of the paper (PI*, Section 5.5) is a
three-block fixed-time plan: one A--B green split for minutes 0--100, 100--200
and 200--300. At each demand level the paper searches for the plan with the
lowest steady-state system cost by simulating every candidate plan on the same
days, with the true demand and the travellers' responses
(``experiments/run_experiments.py``, ``tune_baselines``). The tuned plans are
stored in ``experiments/results/chosen.json`` and read through
:func:`aif_traffic.benchmark.tuned_table`.

This module holds what the perfect information notebook
(``notebooks_extra/perfect_information.py, to be folded into notebooks/04_benchmark_controllers.py``) needs on top of that:

* :func:`search_plan`, a reduced version of the paper's coordinate descent: the
  best constant split on a coarse grid, then the three splits one at a time on
  the same grid. The paper's search is larger: five tuning seeds, two starting
  plans, a refinement to steps of 0.01 and the plans found at the other demand
  levels as candidates. :func:`tune_pi_plan` runs it on the simulator;
* :func:`transfer_runs` and :func:`transfer_sweep`, which run a plan at a test
  demand next to the plan tuned at that demand (when one is stored) and the AIF
  controller, and report the paired change in steady-state cost.

The simulator settings come from a ``make_params(spec, demand_scale)`` callable
supplied by the caller (the notebook builds it from its controls), so the search
and the comparisons run at whatever scale the caller chooses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

# Bounds of the split grid searched in the paper (``FT_GRID``: 0.10 to 0.75).
SPLIT_MIN, SPLIT_MAX = 0.10, 0.75
# Minutes at which the three-block plan switches (thirds of the 300-min day).
PERIOD_BOUNDARIES_MIN: tuple[float, float] = (100.0, 200.0)
# Steady-state window: the last 30 recorded days, as in the paper.
STEADY_STATE_DAYS = 30
# After the first pass each split is searched over this many grid neighbours on
# each side (the paper's coarse search uses two).
NEIGHBOURS = 2
# Run-dictionary keys: the plan applied away from its tuning demand, the plan
# tuned at the test demand (the paper's PI*), and the AIF controller.
TRANSFER_KEY = "transferred_plan"
RETUNED_KEY = "perfect_info"
AIF_KEY = "aif"

Plan = tuple[float, float, float]


def _plan(values: Sequence[float]) -> Plan:
    p = tuple(round(float(x), 2) for x in values)
    if len(p) != 3:
        raise ValueError(f"a PI plan has three splits, got {len(p)}")
    return p  # type: ignore[return-value]


def stored_plans() -> dict[float, Plan]:
    """The stored PI plans by demand level (from ``chosen.json``), ascending."""
    from .benchmark import tuned_table

    table = tuned_table()
    return {float(k): _plan(table[k]["SFT"])
            for k in sorted(table, key=float)}


def stored_plan(demand_scale: float) -> Plan | None:
    """The stored plan tuned at exactly ``demand_scale``, or ``None``."""
    for level, plan in stored_plans().items():
        if abs(level - float(demand_scale)) < 1e-6:
            return plan
    return None


def split_grid(step: float = 0.05, lo: float = SPLIT_MIN,
               hi: float = SPLIT_MAX) -> tuple[float, ...]:
    """Splits from ``lo`` to ``hi`` in steps of ``step`` (rounded to 0.01)."""
    n = int(np.floor((hi - lo) / float(step) + 1e-9))
    return tuple(round(lo + i * float(step), 2) for i in range(n + 1))


def pi_spec(plan: Sequence[float], *, control_interval_min: int = 10):
    """The controller spec of a three-block plan."""
    from .parameters import TimeOfDayFixedTimeControllerSpec

    return TimeOfDayFixedTimeControllerSpec(
        phi2=tuple(float(x) for x in _plan(plan)),
        boundaries_min=PERIOD_BOUNDARIES_MIN,
        control_interval_min=int(control_interval_min),
    )


def steady_state_cost(result, n_last: int = STEADY_STATE_DAYS) -> float:
    """Mean daily system cost over the last ``n_last`` recorded days."""
    from .plotting.change import stream_daily_metrics

    sc = stream_daily_metrics(result.step)["SC"]
    return float(sc.iloc[-int(n_last):].mean())


# ---------------------------------------------------------------------------
# Reduced coordinate descent
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlanSearch:
    """Result of :func:`search_plan`.

    ``trace`` lists every simulated plan in order as ``(stage, plan, cost)``;
    ``stage`` is ``"constant"`` or ``"pass k"``. A plan is simulated once; the
    search reuses the cost of a plan it has already run."""

    plan: Plan
    cost: float
    constant_split: float
    constant_cost: float
    passes: int
    grid: tuple[float, ...]
    trace: tuple[tuple[str, Plan, float], ...]

    @property
    def n_runs(self) -> int:
        return len(self.trace)


def max_search_runs(n_grid: int, max_passes: int, neighbours: int = NEIGHBOURS) -> int:
    """Upper bound on the simulations :func:`search_plan` needs: every constant
    split, the full grid for each split in the first pass (the current plan is
    already known), and the grid neighbours in each later pass."""
    later = 3 * 2 * int(neighbours) * max(int(max_passes) - 1, 0)
    return int(n_grid) + 3 * (int(n_grid) - 1) + later


def search_plan(cost: Callable[[Plan], float], grid: Sequence[float], *,
                max_passes: int = 3, neighbours: int = NEIGHBOURS,
                on_evaluation: Callable | None = None) -> PlanSearch:
    """Coordinate descent over the three splits of a PI plan.

    1. Every constant plan ``(x, x, x)`` on ``grid``; the cheapest is the start.
    2. Passes over the three periods in turn. In the first pass each split tries
       every grid value; in later passes the ``neighbours`` grid values on each
       side of its current value. A split changes only to a strictly cheaper
       plan. The search stops after a pass that changes nothing, or after
       ``max_passes`` passes.

    This is the coarse stage of the paper's search (``coord_descent`` in
    ``experiments/run_experiments.py``) from one start. Because the best constant
    plan is the start, the result never costs more than it. ``cost(plan)`` returns
    the cost of a plan; ``on_evaluation(stage, plan, cost, best_plan, best_cost)``
    is called after each new simulation."""
    grid = tuple(sorted({round(float(x), 2) for x in grid}))
    if not grid:
        raise ValueError("empty split grid")
    seen: dict[Plan, float] = {}
    trace: list[tuple[str, Plan, float]] = []

    def evaluate(values, stage: str) -> float:
        plan = _plan(values)
        if plan not in seen:
            seen[plan] = float(cost(plan))
            trace.append((stage, plan, seen[plan]))
            if on_evaluation is not None:
                best = min(seen, key=seen.get)
                on_evaluation(stage, plan, seen[plan], best, seen[best])
        return seen[plan]

    const = [evaluate((x, x, x), "constant") for x in grid]
    j = int(np.argmin(const))
    constant_split, constant_cost = grid[j], const[j]
    plan, best = [grid[j]] * 3, const[j]

    passes = 0
    for it in range(int(max_passes)):
        passes += 1
        changed = False
        for per in range(3):
            if it == 0:
                cands = grid
            else:
                i = int(np.argmin([abs(g - plan[per]) for g in grid]))
                cands = grid[max(0, i - neighbours): i + neighbours + 1]
            costs = [evaluate([x if k == per else plan[k] for k in range(3)],
                              f"pass {it + 1}") for x in cands]
            j = int(np.argmin(costs))
            if costs[j] < best - 1e-9:
                changed = changed or cands[j] != plan[per]
                plan[per], best = cands[j], costs[j]
        if not changed:
            break
    return PlanSearch(plan=_plan(plan), cost=float(best),
                      constant_split=float(constant_split),
                      constant_cost=float(constant_cost), passes=passes,
                      grid=grid, trace=tuple(trace))


def tune_pi_plan(make_params: Callable, demand_scale: float, *,
                 grid: Sequence[float] | None = None, max_passes: int = 3,
                 control_interval_min: int = 10, n_last: int = STEADY_STATE_DAYS,
                 seed: int | None = None, on_step: Callable | None = None,
                 on_evaluation: Callable | None = None) -> PlanSearch:
    """:func:`search_plan` on the simulator at ``demand_scale``.

    Each candidate is run on ``seed`` (default: the seed of
    ``make_params(spec, demand_scale)``) and scored by its steady-state cost
    (:func:`steady_state_cost`). Every candidate sees the same seed, so they are
    compared on the same simulated days. Pass a ``seed`` other than the one the
    plans are later compared on (:func:`plan_costs`) to keep the comparison out
    of sample, as the paper does with separate tuning seeds. ``on_step`` is
    passed to ``run_experiment`` (one tick per simulated day)."""
    def cost(plan: Plan) -> float:
        return plan_costs(make_params, [plan], demand_scale,
                          control_interval_min=control_interval_min, n_last=n_last,
                          seed=seed, on_step=on_step)[_plan(plan)]

    return search_plan(cost, split_grid() if grid is None else grid,
                       max_passes=max_passes, on_evaluation=on_evaluation)


def plan_costs(make_params: Callable, plans: Sequence[Sequence[float]],
               demand_scale: float, *, control_interval_min: int = 10,
               n_last: int = STEADY_STATE_DAYS, seed: int | None = None,
               on_step: Callable | None = None) -> dict[Plan, float]:
    """Steady-state cost of each distinct plan in ``plans`` at ``demand_scale``,
    one run per plan on ``seed`` (default: the seed of ``make_params``)."""
    from .simulator import run_experiment

    out: dict[Plan, float] = {}
    for values in plans:
        plan = _plan(values)
        if plan in out:
            continue
        p = make_params(pi_spec(plan, control_interval_min=control_interval_min),
                        float(demand_scale))
        if seed is not None:
            p = replace(p, sim=replace(p.sim, seed=int(seed)))
        res = run_experiment(p, seeds=[int(p.sim.seed)], on_step=on_step)
        out[plan] = steady_state_cost(res, n_last)
    return out


# ---------------------------------------------------------------------------
# Transfer: a plan at a demand level it was not tuned for
# ---------------------------------------------------------------------------
def transfer_run_count(plan: Sequence[float], retuned_plan: Sequence[float] | None) -> int:
    """Simulations :func:`transfer_runs` makes (a plan equal to the retuned one
    is run once)."""
    same = retuned_plan is not None and _plan(retuned_plan) == _plan(plan)
    return 2 + int(retuned_plan is not None and not same)


def transfer_runs(make_params: Callable, plan: Sequence[float], test_demand: float, *,
                  aif_spec, retuned_plan: Sequence[float] | None = None,
                  control_interval_min: int = 10,
                  on_step: Callable | None = None) -> dict:
    """Run ``plan`` at ``test_demand`` (key :data:`TRANSFER_KEY`), the plan tuned
    at the test demand when given (key :data:`RETUNED_KEY`), and the AIF
    controller (key :data:`AIF_KEY`), all on the same seed and settings."""
    from .simulator import run_experiment

    def run(spec):
        p = make_params(spec, float(test_demand))
        return run_experiment(p, seeds=[int(p.sim.seed)], on_step=on_step)

    ci = int(control_interval_min)
    out = {TRANSFER_KEY: run(pi_spec(plan, control_interval_min=ci))}
    if retuned_plan is not None:
        out[RETUNED_KEY] = (out[TRANSFER_KEY] if _plan(retuned_plan) == _plan(plan)
                            else run(pi_spec(retuned_plan, control_interval_min=ci)))
    out[AIF_KEY] = run(aif_spec)
    return out


def transfer_changes(runs: Mapping[str, object], test_demand: float, *,
                     n_last: int = STEADY_STATE_DAYS) -> pd.DataFrame:
    """Steady-state cost of each run and its day-paired change (95% CI) against
    AIF and, when present, against the plan tuned at the test demand.

    One row per (run, reference) with ``test_demand``, ``run``, ``reference``,
    ``cost``, ``ref_cost`` and the change in system cost ``mean``, ``lo``,
    ``hi`` [%] over the last ``n_last`` days."""
    from .plotting.change import change_vs_reference

    rows = []
    refs = [AIF_KEY] + ([RETUNED_KEY] if RETUNED_KEY in runs else [])
    costs = {k: steady_state_cost(r, n_last) for k, r in runs.items()}
    for ref in refs:
        ch = change_vs_reference(dict(runs), ref, n_last=n_last)
        ch = ch[ch.quantity == "SC"].set_index("group")
        for key in (TRANSFER_KEY, RETUNED_KEY):
            if key == ref or key not in runs or key not in ch.index:
                continue
            r = ch.loc[key]
            rows.append({"test_demand": float(test_demand), "run": key,
                         "reference": ref, "cost": costs[key],
                         "ref_cost": costs[ref], "mean": float(r["mean"]),
                         "lo": float(r["lo"]), "hi": float(r["hi"])})
    return pd.DataFrame(rows)


def sweep_run_count(plan: Sequence[float], levels: Mapping[float, Sequence[float] | None]) -> int:
    """Simulations :func:`transfer_sweep` makes over ``levels``."""
    return sum(transfer_run_count(plan, rp) for rp in levels.values())


def transfer_sweep(make_params: Callable, plan: Sequence[float],
                   levels: Mapping[float, Sequence[float] | None], *, aif_spec,
                   control_interval_min: int = 10, n_last: int = STEADY_STATE_DAYS,
                   on_step: Callable | None = None) -> pd.DataFrame:
    """:func:`transfer_changes` of ``plan`` at every test demand in ``levels``
    (test demand -> plan tuned there, or ``None``), stacked into one table."""
    frames = []
    for level, retuned in levels.items():
        runs = transfer_runs(make_params, plan, level, aif_spec=aif_spec,
                             retuned_plan=retuned,
                             control_interval_min=control_interval_min,
                             on_step=on_step)
        frames.append(transfer_changes(runs, level, n_last=n_last))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
