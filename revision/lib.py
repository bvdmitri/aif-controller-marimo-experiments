"""Shared machinery for the reviewer-response experiments.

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
WINDOW = 30  # steady-state window (last recorded days), as in the paper

BASE = {
    "days": 90, "n_agents": 2000, "seed": 42, "burn_in": 0,
    "controller": {"type": "aif"}, "info": [], "rt_penetration": 1.0,
    "stationary": True, "window": 15, "demand_scale": 1.0,
    "forecast": "oracle", "disruptions": [],
}


def cfg_of(**over) -> dict:
    c = json.loads(json.dumps(BASE))
    for k, v in over.items():
        c[k] = v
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
        p = p.with_realtime(True, cfg["rt_penetration"])
    if cfg["forecast"] != "oracle":
        p = p.with_controller_forecast(cfg["forecast"])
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


def run_one(cfg: dict) -> str:
    """Run one config (if not cached) and return its cache path."""
    path = run_path(cfg)
    if path.exists():
        return str(path)
    from aif_traffic.simulator import run_experiment
    t0 = time.time()
    res = run_experiment(build_params(cfg))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.to_pickle({"cfg": cfg, "step": res.step, "cohort": res.cohort,
                  "elapsed": time.time() - t0}, tmp, compression="gzip")
    tmp.rename(path)
    return str(path)


def run_cfgs(cfgs: list[dict], workers: int = 12, label: str = "") -> None:
    todo, seen = [], set()
    for c in cfgs:
        k = cfg_key(c)
        if k not in seen and not run_path(c).exists():
            todo.append(c)
            seen.add(k)
    if not todo:
        return
    print(f"[{label}] {len(todo)} runs to do ({len(cfgs)} requested)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_worker_env) as ex:
        futs = [ex.submit(run_one, c) for c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if i % max(1, len(todo) // 10) == 0 or i == len(todo):
                print(f"[{label}] {i}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)


def load(cfg: dict) -> dict:
    return pd.read_pickle(run_path(cfg), compression="gzip")


# --------------------------------------------------------------------------
#  Metrics
# --------------------------------------------------------------------------
def daily_metrics(step: pd.DataFrame) -> pd.DataFrame:
    """One row per recorded day."""
    g = step.sort_values(["day", "tau"]).groupby("day")
    d = pd.DataFrame({
        "SC": g["SC"].first(),
        "peak_queue": g.apply(lambda x: (x.L2 + x.L5 + x.L6).max()),
        "peak_L2": g["L2"].max(),
        "peak_L3": g["L3"].max(),
        "peak_L6": g["L6"].max(),
        "dphi": g["phi2"].apply(lambda x: float(np.abs(np.diff(x.values)).sum())),
        "share_alpha": g.apply(lambda x: x.Q_alpha.sum() / (x.Q_alpha + x.Q_beta).sum()),
        "mean_phi2": g["phi2"].mean(),
    })
    return d


def run_summary(run: dict, window: int = WINDOW, days: tuple[int, int] | None = None) -> dict:
    d = daily_metrics(run["step"])
    d = d.loc[days[0]:days[1]] if days is not None else d.tail(window)
    out = {f"{c}": float(d[c].mean()) for c in d.columns}
    out["SC_sd"] = float(d["SC"].std())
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
