"""Reviewer-response experiments (TRC-26-02745).

Usage (from the repo root)::

    uv run python revision/run_experiments.py              # everything, full scale
    uv run python revision/run_experiments.py --quick      # reduced-scale smoke
    uv run python revision/run_experiments.py --only E1,E5 # a subset

Every run is cached under ``revision/results/runs`` by a hash of its config,
so re-running only computes what is missing. The script ends by writing
``revision/results/summary.csv`` (one row per run: experiment, label, seed and
the steady-state metrics), which the figure and report scripts read.

Experiments
-----------
E1  information settings x 10 seeds (paper setting + within-day real time)
E2  population size x {BL, CG, SN} x 5 seeds, two evaluation windows
E3  disruptions (none / incidents / roadworks / signal glitch) x information
    settings x 5 seeds, non-stationary agents
E4  benchmarks: FT sweep, time-of-day FT (tuned), RF gain sweep, max-pressure,
    Webster-adaptive, AC, AIF at demand x1.0/1.2/1.4 (x 10 seeds), plus the
    oracle-free forecast for AC and AIF
E5  AIF ablation: smoothness weight kappa x {full EFE, point estimate} x 5 seeds
B1  long horizon (180 days), BL and CG x 3 seeds
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
from lib import SEEDS5, SEEDS10, cfg_of, load, run_cfgs, run_summary  # noqa: E402

INFO = {"BL": [], "CG": ["CG"], "SN": ["SN"], "CG+SN": ["CG", "SN"],
        "RT": ["RT"], "RT+SN": ["RT", "SN"], "ALL": ["CG", "SN", "RT"]}

INCIDENT_DAYS = [34, 43, 51, 62, 70, 81]
SCENARIOS = {
    "none": [],
    "incident": [{"kind": "capacity", "days": INCIDENT_DAYS, "t0_min": 60,
                  "t1_min": 150, "link_id": 3, "factor": 0.25}],
    "roadworks": [{"kind": "capacity", "days": list(range(40, 50)), "t0_min": 0,
                   "t1_min": 301, "link_id": 3, "factor": 0.3}],
    "glitch": [{"kind": "signal", "days": INCIDENT_DAYS, "t0_min": 60,
                "t1_min": 150, "phi2": 0.1}],
}
DEMANDS = [1.0, 1.2, 1.4]
FT_GRID = [round(x, 2) for x in np.arange(0.10, 0.751, 0.05)]
RF_GRID = [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3]
KAPPAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 32.0, 128.0, 512.0]
N_AGENTS = [500, 1000, 2000, 4000]


class Scale:
    """Full scale or the --quick smoke scale."""

    def __init__(self, quick: bool):
        self.quick = quick
        self.days = 12 if quick else 90
        self.n = 200 if quick else 2000
        self.s10 = SEEDS10[:2] if quick else SEEDS10
        self.s5 = SEEDS5[:2] if quick else SEEDS5
        self.ft_grid = FT_GRID[::4] if quick else FT_GRID
        self.kappas = [0.0, 1.0] if quick else KAPPAS

    def cfg(self, **over):
        base = {"days": self.days, "n_agents": self.n}
        base.update(over)
        return cfg_of(**base)


def _mean_cost(cfg) -> float:
    return run_summary(load(cfg))["SC"]


# ------------------------------------------------------------------ registry
def e1(S):
    return [("E1", s, S.cfg(info=INFO[s], seed=sd))
            for s in ["BL", "CG", "SN", "CG+SN", "RT", "RT+SN", "ALL"] for sd in S.s10]


def e2(S):
    ns = [100, 200] if S.quick else N_AGENTS
    return [("E2", f"{s}|N={n}", S.cfg(info=INFO[s], n_agents=n, seed=sd))
            for n in ns for s in ["BL", "CG", "SN"] for sd in S.s5]


def e3(S):
    out = []
    for sc, ev in SCENARIOS.items():
        if S.quick:
            ev = [{**e, "days": [d for d in range(3, 10)]} for e in ev]
        for s in ["BL", "CG", "SN", "RT", "RT+SN"]:
            for sd in S.s5:
                out.append(("E3", f"{sc}|{s}", S.cfg(
                    info=INFO[s], seed=sd, stationary=False, window=5 if S.quick else 15,
                    burn_in=5 if S.quick else 15, disruptions=ev)))
    return out


def e4_sweeps(S):
    out = []
    for dm in DEMANDS:
        for x in S.ft_grid:
            out.append(("E4a", f"FT{x:.2f}|x{dm}", S.cfg(controller={"type": "ft", "phi2": x},
                                                        demand_scale=dm)))
        for k in (RF_GRID[1:4] if S.quick else RF_GRID):
            out.append(("E4c", f"RF{k:g}|x{dm}", S.cfg(controller={"type": "rf", "k_L": k},
                                                      demand_scale=dm)))
        for m in ("proportional", "bangbang"):
            out.append(("E4c", f"MP-{m}|x{dm}", S.cfg(controller={"type": "mp", "mode": m},
                                                     demand_scale=dm)))
        out.append(("E4c", f"WA|x{dm}", S.cfg(controller={"type": "wa"}, demand_scale=dm)))
    return out


def e4_model_based(S):
    out = []
    for dm in DEMANDS:
        for name, ctrl in (("AC", {"type": "ac"}), ("AIF", {"type": "aif"})):
            for sd in S.s10:
                out.append(("E4d", f"{name}|x{dm}", S.cfg(controller=ctrl, demand_scale=dm,
                                                         seed=sd)))
    for name, ctrl in (("AC", {"type": "ac"}), ("AIF", {"type": "aif"})):
        for sd in S.s10:
            out.append(("E4e", f"{name}|prev", S.cfg(controller=ctrl, forecast="previous_day",
                                                    seed=sd)))
            for dm in DEMANDS[1:]:
                out.append(("E4e", f"{name}|prev|x{dm}", S.cfg(
                    controller=ctrl, forecast="previous_day", demand_scale=dm, seed=sd)))
    return out


def e5(S):
    out = []
    for kap in S.kappas:
        for pe in (False, True):
            name = "PE" if pe else "AIF"
            for sd in S.s5:
                out.append(("E5", f"{name}|k={kap:g}", S.cfg(
                    controller={"type": "aif", "kappa": kap, "point_estimate": pe}, seed=sd)))
    for sd in S.s5:
        out.append(("E5", "AIF|lambda=0", S.cfg(
            controller={"type": "aif", "info_gain_weight": 0.0}, seed=sd)))
    # Preference ablation: without the balanced-queue precision omega the
    # preference is "short queues" only (closer to total delay).
    for om in (0.0, 0.005):
        for sd in S.s5:
            out.append(("E5", f"AIF|omega={om:g}", S.cfg(
                controller={"type": "aif", "omega": om}, seed=sd)))
    return out


CHANGES = {
    "none": {},
    "bypass_maintenance": {"disruptions": [{"kind": "capacity", "days": list(range(40, 70)),
                                            "t0_min": 0, "t1_min": 301, "link_id": 5,
                                            "factor": 0.5}]},
    "cd_demand_drop": {"demand_changes": [{"day_from": 40, "day_to": 10**9,
                                           "ab_scale": 1.0, "cd_scale": 0.5}]},
}


def e6(S, chosen: dict | None = None):
    """Changed conditions: fixed plans stay tuned for nominal conditions; the
    model-based controllers use only the previous day's observed inflows."""
    ft = (chosen or {}).get("FT", 0.10)
    tod = (chosen or {}).get("TOD", [0.30, 0.15, 0.25])
    rf = (chosen or {}).get("RF", 4e-3)
    ctrls = {
        "FT": ({"type": "ft", "phi2": ft}, "oracle"),
        "TOD": ({"type": "tod", "phi2": tod}, "oracle"),
        "RF": ({"type": "rf", "k_L": rf}, "oracle"),
        "AC": ({"type": "ac"}, "previous_day"),
        "AIF": ({"type": "aif"}, "previous_day"),
        "PE": ({"type": "aif", "point_estimate": True}, "previous_day"),
    }
    out = []
    for sc, extra in CHANGES.items():
        if S.quick:
            extra = json.loads(json.dumps(extra).replace("40", "6").replace("70", "9"))
        for name, (ctrl, fc) in ctrls.items():
            for sd in S.s5:
                out.append(("E6", f"{sc}|{name}", S.cfg(
                    controller=ctrl, forecast=fc, seed=sd, stationary=False,
                    window=5 if S.quick else 15, burn_in=5 if S.quick else 15, **extra)))
    return out


def b1(S):
    days = 30 if S.quick else 180
    return [("B1", s, S.cfg(info=INFO[s], days=days, seed=sd))
            for s in ["BL", "CG"] for sd in (S.s5[:2] if S.quick else SEEDS5[:3])]


# ------------------------------------------------------------ tuned baselines
def tune_tod(S, ft_best: dict, workers: int) -> dict:
    """Coordinate descent over the three period splits (seed 42), all demand
    levels in parallel: a full grid pass, then up to two refinement passes over
    +/-2 grid neighbours, stopping when a pass changes nothing."""
    grid = S.ft_grid
    plan = {dm: [ft_best[dm]] * 3 for dm in DEMANDS}
    best = {dm: _mean_cost(S.cfg(controller={"type": "ft", "phi2": ft_best[dm]},
                                 demand_scale=dm)) for dm in DEMANDS}
    active = set(DEMANDS)
    for it in range(1 if S.quick else 3):
        changed = {dm: False for dm in DEMANDS}
        for per in range(3):
            batch = {}
            for dm in active:
                if it == 0:
                    cand = list(grid)
                else:
                    i = int(np.argmin([abs(g - plan[dm][per]) for g in grid]))
                    cand = grid[max(0, i - 2): i + 3]
                cfgs = []
                for x in cand:
                    p = list(plan[dm])
                    p[per] = x
                    cfgs.append(S.cfg(controller={"type": "tod", "phi2": p}, demand_scale=dm))
                batch[dm] = (cand, cfgs)
            run_cfgs([c for _, cs in batch.values() for c in cs], workers,
                     f"TOD pass{it} period{per}")
            for dm, (cand, cfgs) in batch.items():
                costs = [_mean_cost(c) for c in cfgs]
                j = int(np.argmin(costs))
                if costs[j] < best[dm] - 1e-9:
                    changed[dm] = changed[dm] or cand[j] != plan[dm][per]
                    plan[dm][per] = cand[j]
                    best[dm] = costs[j]
        if it > 0:
            active = {dm for dm in active if changed[dm]}
            if not active:
                break
    return plan


def tuned_baselines(S, workers: int) -> tuple[list, dict]:
    entries, chosen = [], {}
    ft_best = {}
    for dm in DEMANDS:
        ft = {x: _mean_cost(S.cfg(controller={"type": "ft", "phi2": x}, demand_scale=dm))
              for x in S.ft_grid}
        ft_best[dm] = min(ft, key=ft.get)
    tod_plans = tune_tod(S, ft_best, workers)
    for dm in DEMANDS:
        rf = {k: _mean_cost(S.cfg(controller={"type": "rf", "k_L": k}, demand_scale=dm))
              for k in (RF_GRID[1:4] if S.quick else RF_GRID)}
        rf_best = min(rf, key=rf.get)
        mp = {m: _mean_cost(S.cfg(controller={"type": "mp", "mode": m}, demand_scale=dm))
              for m in ("proportional", "bangbang")}
        mp_best = min(mp, key=mp.get)
        tod = tod_plans[dm]
        chosen[dm] = {"FT": ft_best[dm], "RF": rf_best, "MP": mp_best, "TOD": tod}
        ctrls = {
            "FT-paper": {"type": "ft", "phi2": 0.45},
            "FT": {"type": "ft", "phi2": ft_best[dm]},
            "TOD": {"type": "tod", "phi2": tod},
            "RF-paper": {"type": "rf", "k_L": 1e-3},
            "RF": {"type": "rf", "k_L": rf_best},
            "MP": {"type": "mp", "mode": mp_best},
            "WA": {"type": "wa"},
        }
        for name, ctrl in ctrls.items():
            for sd in S.s10:
                entries.append(("E4d", f"{name}|x{dm}", S.cfg(controller=ctrl, demand_scale=dm,
                                                             seed=sd)))
    return entries, chosen


# ---------------------------------------------------------------------- main
def summarise(entries) -> pd.DataFrame:
    rows = []
    for exp, label, cfg in entries:
        run = load(cfg)
        row = {"exp": exp, "label": label, "seed": cfg["seed"], "key": lib.cfg_key(cfg),
               "elapsed_s": run.get("elapsed", np.nan)}
        if exp == "E2":
            for tag, days in (("d31_45", (31, 45)), ("d61_90", (60, 89))):
                if cfg["days"] < 60:
                    days = (cfg["days"] // 2, cfg["days"] - 1)
                for k, v in run_summary(run, days=days).items():
                    row[f"{k}@{tag}"] = v
        row.update(run_summary(run))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", default="E1,E2,E3,E4,E5,B1,E6")
    a = ap.parse_args()
    S = Scale(a.quick)
    only = set(a.only.split(","))

    phase_a = []
    if "E1" in only:
        phase_a += e1(S)
    if "E2" in only:
        phase_a += e2(S)
    if "E3" in only:
        phase_a += e3(S)
    if "E4" in only:
        phase_a += e4_sweeps(S) + e4_model_based(S)
    if "E5" in only:
        phase_a += e5(S)
    if "B1" in only:
        phase_a += b1(S)
    if "E6" in only:
        phase_a += e6(S)
    run_cfgs([c for _, _, c in phase_a], a.workers, "phase A")

    entries = list(phase_a)
    if "E4" in only:
        tuned, chosen = tuned_baselines(S, a.workers)
        run_cfgs([c for _, _, c in tuned], a.workers, "phase B")
        entries += tuned
        out = lib.ROOT / "results" / ("chosen_quick.json" if S.quick else "chosen.json")
        pd.Series({str(k): v for k, v in chosen.items()}).to_json(out, indent=1)
        print("tuned baselines:", chosen, flush=True)

    df = summarise(entries)
    out = lib.ROOT / "results" / ("summary_quick.csv" if S.quick else "summary.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)", flush=True)


if __name__ == "__main__":
    main()
