"""Shared machinery for the extended experiments.

* ``build_params(cfg)``: a plain-dict experiment config -> ``Params``;
* ``run_cfgs(cfgs)``: run configs in parallel, caching each run on disk by a
  hash of its config (re-running is free);
* ``daily_metrics`` / ``run_summary`` / ``agg`` / ``paired``: the metrics used
  in the report (steady state = last 30 recorded days, as in the paper).
"""

from __future__ import annotations

import os

# Single-threaded numerics in every process (set before numpy/jax load; spawned
# workers inherit the environment), so 12 parallel runs do not oversubscribe.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
# Share compiled JAX kernels across worker processes (each new array shape
# otherwise costs every worker a multi-minute compile).
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "jax_cache"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "results" / "runs"

SEEDS10 = list(range(42, 52))
SEEDS5 = list(range(42, 47))
TUNE_SEEDS = list(range(100, 105))  # held out: used only to choose kappa
WINDOW = 30  # steady-state window (last recorded days), as in the paper

# Defaults: model-based controllers see only the previous day's
# inflows (no same-day foresight). Code defaults are unchanged, so the
# current paper still reproduces from ``main``.
BASE = {
    "days": 90, "n_agents": 2000, "seed": 42, "burn_in": 0,
    "controller": {"type": "aif"}, "info": [], "rt_penetration": 1.0,
    "stationary": True, "window": 15, "demand_scale": 1.0,
    "forecast": "previous_day", "disruptions": [],
}

# Smoothness weight of the AIF controller for this round: set by the runner
# once Phase P has applied the pre-committed rule (1.0 = paper value).
AIF_KAPPA = 1.0
MODEL_BASED = ("aif", "ac")


def cfg_of(**over) -> dict:
    """An experiment config: ``BASE`` with overrides, in canonical form.

    * Model-free controllers ignore the inflow forecast (pinned by a test), so
      their forecast is normalised to ``"oracle"``: identical runs share one
      cache entry whatever the default. Webster-adaptive is the exception
      that needs it: it *measures* past stop-line arrivals from the day's
      inflow arrays (steps before the decision only), so it must get today's
      arrivals, which is what ``"oracle"`` passes.
    * An AIF controller without an explicit ``kappa`` gets ``AIF_KAPPA``
      (omitted when it equals the paper value, keeping cache keys stable).
    """
    c = json.loads(json.dumps(BASE))
    for k, v in over.items():
        c[k] = json.loads(json.dumps(v))
    ctrl = c["controller"]
    if ctrl["type"] not in MODEL_BASED:
        c["forecast"] = "oracle"
    if ctrl["type"] == "aif" and "kappa" not in ctrl and AIF_KAPPA != 1.0:
        ctrl["kappa"] = float(AIF_KAPPA)
    return c


def cfg_key(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def run_path(cfg: dict) -> Path:
    return RUNS / f"{cfg_key(cfg)}.pkl.gz"


# --------------------------------------------------------------------------
#  Config -> Params
# --------------------------------------------------------------------------
def _controller(spec: dict, phi_sat: float):
    from aif_traffic.parameters import (
        AIFControllerSpec, AnticipatoryControllerSpec, FixedTimeControllerSpec,
        MaxPressureControllerSpec, ReactiveControllerSpec,
        TimeOfDayFixedTimeControllerSpec, WebsterAdaptiveControllerSpec,
    )
    s = dict(spec)
    t = s.pop("type")
    if t == "aif":
        return AIFControllerSpec(**s)
    if t == "ft":
        return FixedTimeControllerSpec(phi2_frac=float(s["phi2"]) / phi_sat)
    if t == "tod":
        return TimeOfDayFixedTimeControllerSpec(phi2=tuple(float(x) for x in s["phi2"]))
    if t == "rf":
        return ReactiveControllerSpec(**s)
    if t == "ac":
        return AnticipatoryControllerSpec(**s)
    if t == "mp":
        return MaxPressureControllerSpec(**s)
    if t == "wa":
        return WebsterAdaptiveControllerSpec(**s)
    if t == "rw":
        # Real-time Webster, demand-based rule of Kouvelas et al. (2011),
        # eq. (6): green in proportion to measured flow ratios q/s over the
        # past window, no queue term, equal split when nothing arrived.
        return WebsterAdaptiveControllerSpec(
            window_min=int(s.get("window_min", 10)), include_queue=False,
            fallback="equal")
    if t == "cbmp":
        # Cycle-based max pressure of Anderson et al. (2018): the LP of their
        # eq. (16) gives all green above the minimum to the highest-pressure
        # movement; feedback is the mean queue over the previous interval.
        return MaxPressureControllerSpec(mode="bangbang", feedback="interval_mean")
    raise ValueError(t)


def build_params(cfg: dict):
    from aif_traffic.parameters import (
        AIFControllerSpec, DisruptionSpec, ObservationSignal, Params,
    )
    p = Params.default()
    p = replace(p, sim=replace(p.sim, days=int(cfg["days"]), seed=int(cfg["seed"]),
                               burn_in=int(cfg["burn_in"])))
    p = p.with_cohorts((replace(p.population.cohorts[0], n_agents=int(cfg["n_agents"])),))
    p = p.with_controller(_controller(cfg["controller"], p.signal.phi_sat))
    if cfg["stationary"]:
        p = p.with_stationary(True)
    else:
        W = int(cfg["window"])
        p = p.with_stationary(False).with_window_size(W)
        if isinstance(p.controller, AIFControllerSpec):
            p = p.with_controller(replace(p.controller, controller_window_size=W))
    if cfg["demand_scale"] != 1.0:
        p = p.with_demand_scale(cfg["demand_scale"])
    sig = {"CG": ObservationSignal.ROUTE_CONGESTION, "SN": ObservationSignal.SIGNAL_CONTROL}
    p = p.with_extra_observations(*[sig[i] for i in cfg["info"] if i in sig])
    if "RT" in cfg["info"]:
        p = p.with_realtime(True, cfg["rt_penetration"], days=cfg.get("rt_days"))
    if cfg["forecast"] != "oracle":
        p = p.with_controller_forecast(cfg["forecast"])
    if cfg.get("noise_regime"):
        p = p.with_noise_regime(cfg["noise_regime"])
    if cfg.get("demand_cv"):
        p = p.with_daily_demand_noise(cfg["demand_cv"])
    if cfg.get("demand_changes"):
        from aif_traffic.parameters import DemandChangeSpec
        p = p.with_demand_changes(*[DemandChangeSpec(**d) for d in cfg["demand_changes"]])
    if cfg["disruptions"]:
        p = p.with_disruptions(*[
            DisruptionSpec(**{**d, "days": tuple(d["days"])}) for d in cfg["disruptions"]
        ])
    return p


# --------------------------------------------------------------------------
#  Running + caching
# --------------------------------------------------------------------------
def _worker_env() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    os.environ["XLA_FLAGS"] = (
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    )


def run_one(cfg: dict, force: bool = False) -> str:
    """Run one config (if not cached, or if ``force``) and return its cache path.

    The pickle holds the step, cohort and controller frames; the controller
    frame carries the controller's belief SD (``SC_belief_sd``) used by the
    belief-uncertainty figures. Runs cached before the controller frame was
    saved lack it; ``ensure_controller`` re-runs those.
    """
    path = run_path(cfg)
    if path.exists() and not force:
        return str(path)
    from aif_traffic.simulator import run_experiment
    t0 = time.time()
    res = run_experiment(build_params(cfg))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.to_pickle({"cfg": cfg, "step": res.step, "cohort": res.cohort,
                  "controller": res.controller,
                  "elapsed": time.time() - t0}, tmp, compression="gzip")
    tmp.rename(path)
    return str(path)


def run_cfgs(cfgs: list[dict], workers: int = 12, label: str = "",
             force: bool = False) -> None:
    todo, seen = [], set()
    for c in cfgs:
        k = cfg_key(c)
        if k not in seen and (force or not run_path(c).exists()):
            todo.append(c)
            seen.add(k)
    if not todo:
        return
    print(f"[{label}] {len(todo)} runs to do ({len(cfgs)} requested)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_worker_env) as ex:
        futs = [ex.submit(run_one, c, force) for c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if i % max(1, len(todo) // 10) == 0 or i == len(todo):
                print(f"[{label}] {i}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)


def load(cfg: dict) -> dict:
    return pd.read_pickle(run_path(cfg), compression="gzip")


def ensure_controller(cfgs: list[dict], workers: int = 12, label: str = "") -> None:
    """Make every run in ``cfgs`` exist with its controller frame.

    Missing runs are computed; cached runs from before the controller frame
    was saved are re-run (same config, same seed, so the step and cohort
    frames are reproduced and only the controller frame is added).
    """
    run_cfgs(cfgs, workers, label)
    stale = [c for c in cfgs if "controller" not in load(c)]
    if stale:
        print(f"[{label}] {len(stale)} cached runs lack the controller frame; re-running",
              flush=True)
        run_cfgs(stale, workers, label + " (controller frame)", force=True)


# --------------------------------------------------------------------------
#  Metrics
# --------------------------------------------------------------------------
UNCONGESTED_VEH = 5.0  # both signalised queues below this: an uncongested step


def daily_metrics(step: pd.DataFrame) -> pd.DataFrame:
    """One row per recorded day (vectorised).

    Besides the paper's metrics: the system cost split by stream
    (``c_alpha``/``c_beta``/``c_cd``, sum_t Q_r TT_r dt, which is exactly how SC
    is built), mean travel times per stream, and split switches split into
    uncongested steps (``L2 + L6 < UNCONGESTED_VEH``) and the rest.
    """
    s = step.sort_values(["day", "tau"])
    taus = np.sort(s.tau.unique())
    dt_h = float(taus[1] - taus[0]) / 60.0 if len(taus) > 1 else 1.0 / 60.0
    dphi = s.groupby("day").phi2.diff().abs().fillna(0.0)
    unc = (s.L2 + s.L6) < UNCONGESTED_VEH
    s = s.assign(
        Ltot=s.L2 + s.L5 + s.L6, dphi_=dphi, sw=(dphi > 1e-9).astype(float),
        unc=unc.astype(float), dphi_unc=dphi.where(unc, 0.0),
        sw_unc=((dphi > 1e-9) & unc).astype(float),
        qab=s.Q_alpha + s.Q_beta,
        ca=s.Q_alpha * s.TT_alpha * dt_h, cb=s.Q_beta * s.TT_beta * dt_h,
        cg=s.Q_gamma * s.TT_gamma * dt_h,
    )
    g = s.groupby("day")
    d = pd.DataFrame({
        "SC": g.SC.first(),
        "peak_queue": g.Ltot.max(),
        "peak_L2": g.L2.max(),
        "peak_L3": g.L3.max(),
        "peak_L5": g.L5.max(),
        "peak_L6": g.L6.max(),
        "dphi": g.dphi_.sum(),
        "dphi_unc": g.dphi_unc.sum(),
        "n_switch": g.sw.sum(),
        "n_switch_unc": g.sw_unc.sum(),
        "n_unc": g.unc.sum(),
        "share_alpha": g.Q_alpha.sum() / g.qab.sum(),
        "mean_phi2": g.phi2.mean(),
        "c_alpha": g.ca.sum(),
        "c_beta": g.cb.sum(),
        "c_cd": g.cg.sum(),
    })
    d["c_ab"] = d.c_alpha + d.c_beta
    d["tt_ab"] = d.c_ab / (g.qab.sum() * dt_h)
    d["tt_cd"] = d.c_cd / (g.Q_gamma.sum() * dt_h)
    return d


def run_summary(run: dict, window: int = WINDOW, days: tuple[int, int] | None = None,
                daily: pd.DataFrame | None = None) -> dict:
    d = daily_metrics(run["step"]) if daily is None else daily
    d = d.loc[days[0]:days[1]] if days is not None else d.tail(window)
    out = {f"{c}": float(d[c].mean()) for c in d.columns}
    out["SC_sd"] = float(d["SC"].std())
    # Trend of the daily cost over the window, % per 30 days (stability).
    if len(d) > 2:
        slope = np.polyfit(d.index.values.astype(float), d.SC.values, 1)[0]
        out["SC_trend30"] = float(100.0 * slope * 30.0 / d.SC.mean())
    c = run["cohort"]
    c = c[c.day.isin(d.index)]
    if len(c):
        out["L_alpha_belief"] = float(c["L_alpha_post"].mean())
        out["phi_alpha_belief"] = float(c["phi_alpha_post"].mean())
        out["frac_chose_alpha"] = float(c["frac_chose_alpha"].mean())
        out["sigma_tt_alpha"] = float(c["sigma_alpha_post"].mean())
    return out


_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
         8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 14: 2.145, 19: 2.093}


def ci95(x) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    t = _T975.get(n - 1, 2.0)
    return float(t * x.std(ddof=1) / np.sqrt(n))


def agg(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    return float(v.mean()), ci95(v)


def paired(a, b) -> dict:
    """Paired comparison of ``a`` against reference ``b`` (same seeds)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rel = d / b
    return {"diff": float(d.mean()), "diff_ci": ci95(d),
            "rel": float(rel.mean()), "rel_ci": ci95(rel),
            "n_lower": int((d < 0).sum()), "n": int(len(d))}
