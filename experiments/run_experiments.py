"""Extended experiments: stability, information, benchmarks and the smoothness prior.

Usage (from the repo root)::

    uv run python experiments/run_experiments.py               # all phases
    uv run python experiments/run_experiments.py --quick       # reduced-scale smoke
    uv run python experiments/run_experiments.py --only P,I    # a subset of phases

Every run is cached under ``experiments/results/runs`` by a hash of its config,
so re-running only computes what is missing (adding a controller to the
roster runs only that controller). The script ends by writing
``results/summary.csv`` (one row per run with its metadata and metrics) and
``results/daily.csv.gz`` (one row per run and day).

Defaults (see ``lib.BASE``): AC and AIF see only the previous
day's inflows; the AIF smoothness weight is fixed by Phase P.

Phases
------
P  smoothness prior: kappa x {AIF, point-estimate AIF} x 4 conditions on
   held-out tuning seeds; a pre-committed rule picks kappa*; then kappa in
   {0, paper, kappa*} on the 10 evaluation seeds.
I  information: README scale check, information settings,
   disruptions, real-time penetration, heavier and variable demand.
S  stability: day-to-day demand variation.
L  long horizon, 180 days (3 workers: compile memory grows with the window).
B  benchmarks: tuned baselines, static comparison at five demand
   levels, and dynamic environments where fixed plans are not retuned.
   Every free benchmark parameter is tuned for each demand level on
   the held-out tuning seeds (100-104, also used for kappa) and evaluated on
   the ten evaluation seeds (42-51): the perfect-information baseline PI (the
   best constant split or three-block plan, breakpoints 100/200 min, refined
   to 0.01, with the plans found at the other demand levels as further
   candidates; Taale 2008 uses such a benchmark), the RF gain and the real-time
   Webster window. The plans still know
   the demand profile exactly, which favours them. Max pressure is the cycle-based
   form of Anderson et al. (2018), real-time Webster the demand-based rule
   of Kouvelas et al. (2011). B1S repeats AC and AIF with the same-day
   (oracle) forecast. B1N applies the PI plan tuned at nominal demand,
   unchanged, at the other demand levels.

Adding a controller: implement its spec + class in
``src/aif_traffic/control`` and register it in ``build_controller``; map its
``type`` in ``lib._controller``; add one line to ``EXTRA_CONTROLLERS`` below.
Re-run ``--only B``.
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
from lib import SEEDS5, SEEDS10, TUNE_SEEDS, cfg_of, load, run_cfgs  # noqa: E402

RESULTS = lib.ROOT / "results"

INFO = {"BL": [], "CG": ["CG"], "SN": ["SN"], "CG+SN": ["CG", "SN"],
        "RT": ["RT"], "RT+SN": ["RT", "SN"], "ALL": ["CG", "SN", "RT"]}

INCIDENT = {"kind": "capacity", "t0_min": 60, "t1_min": 150, "link_id": 3, "factor": 0.25}
GLITCH = {"kind": "signal", "t0_min": 60, "t1_min": 150, "phi2": 0.1}
INCIDENT_DAYS = [34, 43, 51, 62, 70, 81]
ALL_DAY = (0, 10_000)

KAPPAS = [0.0, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
DEMANDS = [0.8, 1.0, 1.2, 1.4, 1.6]
FT_GRID = [round(x, 2) for x in np.arange(0.10, 0.751, 0.05)]
RF_GRID = [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3]
RW_WINDOWS = [5, 10, 15, 20, 30]  # real-time Webster lookback (min)
RW_DEFAULT = 10                   # default window: kept unless another is >1% cheaper
FT_AIF_MEAN = 0.28  # AIF's mean green split at nominal demand
HAND_SFT = [0.45, 0.35, 0.55]     # hand-picked scheduled plan, used as a start

# Additional controllers: name -> controller dict for lib.
EXTRA_CONTROLLERS: dict[str, dict] = {}


class Scale:
    """Full scale or the --quick smoke scale."""

    def __init__(self, quick: bool):
        self.quick = quick
        self.days = 12 if quick else 90
        self.n = 200 if quick else 2000
        self.s10 = SEEDS10[:2] if quick else SEEDS10
        self.s5 = SEEDS5[:2] if quick else SEEDS5
        self.tune = TUNE_SEEDS[:2] if quick else TUNE_SEEDS
        self.ft_grid = FT_GRID[::4] if quick else FT_GRID
        self.rf_grid = RF_GRID[1:4] if quick else RF_GRID
        self.kappas = [0.0, 1.0, 1000.0] if quick else KAPPAS
        self.demands = [1.0, 1.4] if quick else DEMANDS

    def d(self, day: int) -> int:
        """A full-scale day index mapped onto this scale."""
        return day if not self.quick else max(1, round(day * self.days / 90))

    def nonstat(self) -> dict:
        w = 5 if self.quick else 15
        return {"stationary": False, "window": w, "burn_in": w}

    def cfg(self, **over):
        base = {"days": self.days, "n_agents": self.n}
        base.update(over)
        return cfg_of(**base)


def E(exp, label, cfg, **meta) -> dict:
    return {"exp": exp, "label": label, "cfg": cfg, **meta}


def _days(S, a, b):
    return list(range(S.d(a), S.d(b) + 1))


def cap(link, days, factor, t=ALL_DAY):
    return {"kind": "capacity", "days": list(days), "t0_min": t[0], "t1_min": t[1],
            "link_id": int(link), "factor": float(factor)}


def change(day_from, ab=1.0, cd=1.0):
    return {"day_from": int(day_from), "day_to": 10**9, "ab_scale": float(ab),
            "cd_scale": float(cd)}


def random_incidents(S, seed, per_week, links=(3,), start=20, tag=0) -> list[dict]:
    """A fixed number of single-day incidents on random days (and links),
    drawn per seed from their own stream."""
    days = np.arange(S.d(start), S.days)
    n = max(1, int(round(per_week * len(days) / 7)))
    rng = np.random.default_rng([int(seed), 9_100 + tag, int(per_week * 10)])
    picked = np.sort(rng.choice(days, size=min(n, len(days)), replace=False))
    return [{**INCIDENT, "days": [int(d)], "link_id": int(links[rng.integers(len(links))])}
            for d in picked]


def event_days(disruptions) -> list[int]:
    return sorted({int(d) for ev in disruptions for d in ev["days"]})


# ================================================================== Phase P
def p_conditions(S) -> dict:
    return {
        "nominal": {},
        "noisy": {"noise_regime": "high"},
        "dayvar": {"demand_cv": 0.1},
        "incident": {**S.nonstat(),
                     "disruptions": [{**INCIDENT, "days": [S.d(d) for d in INCIDENT_DAYS]}]},
    }


def aif_ctrl(kappa=None, pe=False) -> dict:
    c = {"type": "aif"}
    if kappa is not None:
        c["kappa"] = float(kappa)
    if pe:
        c["point_estimate"] = True
    return c


def p_entries(S, kappas, seeds, exp) -> list[dict]:
    out = []
    for cond, extra in p_conditions(S).items():
        for k in kappas:
            for pe in (False, True):
                v = "PE" if pe else "AIF"
                for sd in seeds:
                    cfg = S.cfg(controller=aif_ctrl(k, pe), seed=sd, **extra)
                    out.append(E(exp, f"{v}|k={k:g}|{cond}", cfg, variant=v, kappa=k,
                                 cond=cond, events=event_days(cfg["disruptions"])))
    return out


RULE = {"smoother_by": 0.20, "max_cost_rise": 0.01, "max_event_cost_rise": 0.01}


def decide_kappa(S, entries) -> dict:
    """The pre-committed rule, applied to the AIF variant on the tuning seeds.

    kappa qualifies if, relative to kappa = 0 (pure EFE): the nominal split
    variation falls by at least 20%, the steady-state cost rises by at most 1%
    in every condition, and the incident-day cost rises by at most 1%.
    kappa* is the qualifying value with the lowest mean relative cost across
    conditions; with none qualifying the paper value (1) is kept."""
    df = summarise(entries)
    df = df[df.variant == "AIF"]
    ref = df[df.kappa == 0.0].set_index(["cond", "seed"])
    table, qualifying = [], []
    for k in sorted(df.kappa.unique()):
        if k == 0.0:
            continue
        cur = df[df.kappa == k].set_index(["cond", "seed"])
        rel = (cur.SC / ref.SC - 1.0).groupby(level=0).mean()
        ev = cur.xs("incident").SC_event / ref.xs("incident").SC_event - 1.0
        dphi = (cur.xs("nominal").dphi / ref.xs("nominal").dphi - 1.0).mean()
        ok = (dphi <= -RULE["smoother_by"] and (rel <= RULE["max_cost_rise"]).all()
              and ev.mean() <= RULE["max_event_cost_rise"])
        row = {"kappa": float(k), "dphi_rel_nominal": float(dphi),
               "event_cost_rel": float(ev.mean()), "mean_cost_rel": float(rel.mean()),
               **{f"cost_rel_{c}": float(v) for c, v in rel.items()}, "qualifies": bool(ok)}
        table.append(row)
        if ok:
            qualifying.append(row)
    best = min(qualifying, key=lambda r: r["mean_cost_rel"]) if qualifying else None
    return {"rule": RULE, "table": table, "adopted": best is not None,
            "kappa": best["kappa"] if best else 1.0}


# ================================================================== Phase I
def disruption_set(S) -> dict:
    inc = [S.d(d) for d in INCIDENT_DAYS]
    return {
        "none": [],
        "incident": [{**INCIDENT, "days": inc}],
        "roadworks": [cap(3, _days(S, 40, 49), 0.3)],
        "glitch": [{**GLITCH, "days": inc}],
    }


def i_entries(S) -> list[dict]:
    out = []
    # I0: the README's configuration (800 travellers, 45 days).
    for s in ("BL", "CG", "SN"):
        for sd in S.s10:
            cfg = S.cfg(info=INFO[s], n_agents=200 if S.quick else 800,
                        days=S.days if S.quick else 45, seed=sd)
            out.append(E("I0", s, cfg, setting=s))
    # I1: information settings, paper configuration.
    for s in INFO:
        for sd in S.s10:
            out.append(E("I1", s, S.cfg(info=INFO[s], seed=sd), setting=s))
    # I2: non-recurrent disruptions (rolling-window beliefs).
    for sc, ev in disruption_set(S).items():
        for s in ("BL", "CG", "SN", "RT", "RT+SN"):
            for sd in S.s10:
                cfg = S.cfg(info=INFO[s], seed=sd, disruptions=ev, **S.nonstat())
                out.append(E("I2", f"{sc}|{s}", cfg, scenario=sc, setting=s,
                             events=event_days(ev)))
        # Event-triggered alerts: the real-time channel is active only on the
        # disrupted days (as a traffic centre would broadcast an incident).
        if ev:
            for s, info in (("RT-alert", ["RT"]), ("SN+RT-alert", ["SN", "RT"])):
                for sd in S.s10:
                    cfg = S.cfg(info=info, seed=sd, disruptions=ev, rt_days=event_days(ev),
                                **S.nonstat())
                    out.append(E("I2", f"{sc}|{s}", cfg, scenario=sc, setting=s,
                                 events=event_days(ev)))
    # I3: real-time penetration (1.0 lives in I1/I2).
    for pen in (0.1, 0.25, 0.5):
        for sc in ("none", "incident", "glitch"):
            ev = disruption_set(S)[sc]
            for sd in S.s10:
                extra = {} if sc == "none" else {"disruptions": ev, **S.nonstat()}
                cfg = S.cfg(info=["RT"], rt_penetration=pen, seed=sd, **extra)
                out.append(E("I3", f"{sc}|RT{pen:g}", cfg, scenario=sc, setting="RT",
                             pen=pen, events=event_days(ev)))
    # I6: the paper's same-day ("oracle") inflow forecast, used in Section 5.3;
    # RT is the live-congestion channel (LC in the paper).
    for s in ("BL", "CG", "SN", "CG+SN", "RT", "RT+SN"):
        for sd in S.s10:
            out.append(E("I6", f"oracle|{s}", S.cfg(info=INFO[s], seed=sd, forecast="oracle"),
                         setting=s))
    for sd in S.s10:
        out.append(E("I6", "oracle|AC", S.cfg(controller={"type": "ac"}, seed=sd,
                                              forecast="oracle"), setting="AC"))
    # I4: heavier and variable demand.
    for cond, extra in (("x1.2", {"demand_scale": 1.2}), ("x1.4", {"demand_scale": 1.4}),
                        ("dayvar0.1", {"demand_cv": 0.1})):
        for s in ("BL", "CG", "SN", "RT"):
            for sd in S.s10:
                out.append(E("I4", f"{cond}|{s}", S.cfg(info=INFO[s], seed=sd, **extra),
                             cond=cond, setting=s))
    return out


# ================================================================== Phase S
def s_entries(S) -> list[dict]:
    out = []
    for cv in (0.05, 0.1, 0.2):
        for sd in S.s10:
            out.append(E("S3", f"dayvar{cv:g}", S.cfg(demand_cv=cv, seed=sd), cv=cv))
    return out


def l_entries(S) -> list[dict]:
    days = 30 if S.quick else 180
    return [E("L", s, S.cfg(info=INFO[s], days=days, seed=sd), setting=s)
            for s in ("BL", "CG", "SN") for sd in S.s5]


# ================================================================== Phase B
def _cost(cfg) -> float:
    return lib.run_summary(load(cfg))["SC"]


def _mean_cost(S, ctrl: dict, dm: float, seeds) -> float:
    return float(np.mean([_cost(S.cfg(controller=ctrl, demand_scale=dm, seed=sd))
                          for sd in seeds]))


def _evaluate(S, batch: dict, seeds, workers: int, label: str) -> dict:
    """Mean cost over ``seeds`` of each candidate controller, per demand.
    ``batch``: {demand: [controller dict, ...]} -> {demand: [cost, ...]}."""
    run_cfgs([S.cfg(controller=c, demand_scale=dm, seed=sd)
              for dm, cs in batch.items() for c in cs for sd in seeds], workers, label)
    return {dm: [_mean_cost(S, c, dm, seeds) for c in cs] for dm, cs in batch.items()}


def _bounded(xs, lo, hi):
    return sorted({round(float(x), 2) for x in xs if lo - 1e-9 <= x <= hi + 1e-9})


def coord_descent(S, start: dict, cand_fn, seeds, workers: int, label: str,
                  max_pass: int) -> tuple[dict, dict]:
    """Coordinate descent over the three SFT splits, all demands in parallel.
    ``cand_fn(pass, value)`` lists the candidates for one period; a split is
    replaced only by a strictly cheaper one; stops when a pass changes nothing."""
    plan = {dm: [round(float(x), 2) for x in p] for dm, p in start.items()}
    best = {dm: c[0] for dm, c in _evaluate(
        S, {dm: [{"type": "tod", "phi2": p}] for dm, p in plan.items()},
        seeds, workers, f"{label} start").items()}
    active = set(plan)
    for it in range(max_pass):
        changed = {dm: False for dm in plan}
        for per in range(3):
            batch, cands = {}, {}
            for dm in active:
                cands[dm] = cand_fn(it, plan[dm][per])
                batch[dm] = [{"type": "tod", "phi2": [x if i == per else plan[dm][i]
                                                      for i in range(3)]}
                             for x in cands[dm]]
            costs = _evaluate(S, batch, seeds, workers, f"{label} pass{it} period{per}")
            for dm in active:
                j = int(np.argmin(costs[dm]))
                if costs[dm][j] < best[dm] - 1e-9:
                    changed[dm] = changed[dm] or cands[dm][j] != plan[dm][per]
                    plan[dm][per] = cands[dm][j]
                    best[dm] = costs[dm][j]
        active = {dm for dm in active if changed[dm]}
        if not active:
            break
    return plan, best


def tune_baselines(S, workers: int) -> tuple[dict, dict]:
    """Tuning at each demand level on the mean cost over the held-out tuning
    seeds; the comparison is then reported on the evaluation seeds, which the
    tuning never sees. Returns (tuned settings, search log)."""
    seeds, dms, grid = S.tune, list(S.demands), S.ft_grid
    lo, hi = grid[0], grid[-1]
    log: dict = {"tuning_seeds": list(seeds)}
    one = [seeds[0]]
    # FT*: coarse grid on one seed, the +/-2 grid neighbours of its optimum on
    # all seeds, then +/-0.04 in steps of 0.01.
    coarse = _evaluate(S, {dm: [{"type": "ft", "phi2": x} for x in grid] for dm in dms},
                       one, workers, "FT grid (one seed)")
    near = {}
    for dm in dms:
        i = int(np.argmin(coarse[dm]))
        near[dm] = grid[max(0, i - 2): i + 3]
    c = _evaluate(S, {dm: [{"type": "ft", "phi2": x} for x in near[dm]] for dm in dms},
                  seeds, workers, "FT near optimum")
    ft0 = {dm: near[dm][int(np.argmin(c[dm]))] for dm in dms}
    fine = {dm: _bounded(ft0[dm] + np.arange(-0.04, 0.0401, 0.01), lo, hi) for dm in dms}
    c = _evaluate(S, {dm: [{"type": "ft", "phi2": x} for x in fine[dm]] for dm in dms},
                  seeds, workers, "FT fine")
    ft = {dm: fine[dm][int(np.argmin(c[dm]))] for dm in dms}
    log["FT"] = {f"{dm:g}": {"fine": dict(zip(map(str, fine[dm]), c[dm]))} for dm in dms}

    # PI: coarse coordinate descent on one tuning seed from two starts (the
    # constant FT*, a hand-picked plan), the better end plan on all tuning
    # seeds, then a 0.01 refinement on all tuning seeds. (An earlier plan tuned
    # on an evaluation seed is not used as a start.)
    def coarse_c(it, v):
        if it == 0:
            return list(grid)
        i = int(np.argmin([abs(g - v) for g in grid]))
        return grid[max(0, i - 2): i + 3]

    starts = {"FT*": {dm: [ft[dm]] * 3 for dm in dms},
              "hand": {dm: list(HAND_SFT) for dm in dms}}
    ends = {}
    for name, st in starts.items():
        plan, _ = coord_descent(S, st, coarse_c, one, workers, f"SFT coarse from {name}",
                                1 if S.quick else 3)
        ends[name] = plan
    cand = {dm: [ends[n][dm] for n in ends if dm in ends[n]] for dm in dms}
    # The constant FT* plan is itself a candidate, so the perfect-information
    # baseline (PI) is never worse than the best constant split on the tuning
    # seeds: PI covers both the constant and the three-block plans.
    for dm in dms:
        const = [round(float(ft[dm]), 2)] * 3
        if const not in [[round(float(x), 2) for x in p] for p in cand[dm]]:
            cand[dm].append(const)
    c = _evaluate(S, {dm: [{"type": "tod", "phi2": p} for p in cand[dm]] for dm in dms},
                  seeds, workers, "SFT coarse ends")
    sft0 = {dm: cand[dm][int(np.argmin(c[dm]))] for dm in dms}
    log["SFT_coarse_ends"] = {f"{dm:g}": [[p, float(x)] for p, x in zip(cand[dm], c[dm])]
                              for dm in dms}

    def fine_c(it, v):
        d = np.arange(-0.04, 0.0401, 0.01) if it == 0 else np.arange(-0.02, 0.0201, 0.01)
        return _bounded(v + d, lo, hi)

    sft, sft_cost = coord_descent(S, sft0, fine_c, seeds, workers, "SFT fine",
                                  1 if S.quick else 4)
    # Coordinate descent changes one period at a time, so it can stop short of
    # a plan that differs in all three periods. The plans found at the other
    # demand levels are therefore also candidates at each level; where one is
    # cheaper on the tuning seeds, it is refined again and replaces the plan.
    key = lambda q: tuple(round(float(x), 2) for x in q)
    cross = {dm: sorted({key(sft[d2]) for d2 in dms} - {key(sft[dm])}) for dm in dms}
    cc = _evaluate(S, {dm: [{"type": "tod", "phi2": list(q)} for q in cross[dm]]
                       for dm in dms if cross[dm]}, seeds, workers, "PI cross-demand")
    log["PI_cross"] = {f"{dm:g}": [[list(q), float(x)] for q, x in zip(cross[dm], cc.get(dm, []))]
                       for dm in dms}
    better = {dm: list(cross[dm][int(np.argmin(cc[dm]))]) for dm in cc
              if min(cc[dm]) < sft_cost[dm] - 1e-9}
    if better:
        ref, ref_cost = coord_descent(S, better, fine_c, seeds, workers, "PI cross refine",
                                      1 if S.quick else 4)
        for dm in better:
            if ref_cost[dm] < sft_cost[dm] - 1e-9:
                sft[dm], sft_cost[dm] = ref[dm], ref_cost[dm]
    log["SFT"] = {f"{dm:g}": {"plan": sft[dm], "cost": sft_cost[dm]} for dm in dms}

    # RF gain and real-time Webster window on all seeds.
    rf_c = _evaluate(S, {dm: [{"type": "rf", "k_L": k} for k in S.rf_grid] for dm in dms},
                     seeds, workers, "RF gain")
    rw_c = _evaluate(S, {dm: [{"type": "rw", "window_min": w} for w in RW_WINDOWS]
                         for dm in dms}, seeds, workers, "RW window")
    tuned = {}
    for dm in dms:
        rw_best = RW_WINDOWS[int(np.argmin(rw_c[dm]))]
        w10 = rw_c[dm][RW_WINDOWS.index(RW_DEFAULT)]
        rw = RW_DEFAULT if w10 <= 1.01 * min(rw_c[dm]) else rw_best
        tuned[dm] = {"FT": ft[dm], "SFT": sft[dm],
                     "RF": S.rf_grid[int(np.argmin(rf_c[dm]))], "RW": rw}
    log["RF"] = {f"{dm:g}": dict(zip(map(str, S.rf_grid), rf_c[dm])) for dm in dms}
    log["RW"] = {f"{dm:g}": dict(zip(map(str, RW_WINDOWS), rw_c[dm])) for dm in dms}
    return tuned, log


def roster(t: dict) -> dict:
    """All controllers, with the hindsight-tuned settings ``t`` of one demand.
    FT-paper, FT-0.28 and FT-0.65 are the constant plans FT1, FT2 and FT3. PI is the
    perfect-information baseline: the best constant or three-block plan, tuned
    with knowledge of the demand (it replaces the tuned constant plan FT3)."""
    r = {
        "FT-paper": {"type": "ft", "phi2": 0.45},
        f"FT-{FT_AIF_MEAN:.2f}": {"type": "ft", "phi2": FT_AIF_MEAN},
        "FT-0.65": {"type": "ft", "phi2": 0.65},
        "PI": {"type": "tod", "phi2": list(t["SFT"])},
        "RF-paper": {"type": "rf", "k_L": 1e-3},
        "RF-tuned": {"type": "rf", "k_L": t["RF"]},
        "MP": {"type": "cbmp"},
        "RW-tuned": {"type": "rw", "window_min": int(t["RW"])},
        "AC": {"type": "ac"},
        "AIF": {"type": "aif"},
    }
    r.update(EXTRA_CONTROLLERS)
    return r


DYNAMIC_CTRLS = ["PI", "RF-tuned", "MP", "RW-tuned", "AC", "AIF"]


def b2_scenarios(S, seed) -> dict:
    """Dynamic environments. Each value: (config overrides, change window)."""
    D = S.d
    maint = (D(40), D(49))
    sc = {"static": ({}, (D(60), S.days - 1))}
    for f in (0.7, 0.5, 0.3):
        sc[f"bypass-maint-x{f:g}"] = ({"disruptions": [cap(5, _days(S, 40, 49), f)]}, maint)
    for f in (0.5, 0.3):
        sc[f"route-maint-x{f:g}"] = ({"disruptions": [cap(3, _days(S, 40, 49), f)]}, maint)
    for r in (1, 2, 4):
        sc[f"incidents-{r}pw"] = (
            {"disruptions": random_incidents(S, seed, r, links=(3, 5))}, (D(20), S.days - 1))
    for name, kw in (("cd-x0.5", {"cd": 0.5}), ("cd-x1.3", {"cd": 1.3}),
                     ("ab-x1.3", {"ab": 1.3})):
        sc[name] = ({"demand_changes": [change(D(40), **kw)]}, (D(40), S.days - 1))
    for cv in (0.1, 0.2):
        sc[f"dayvar-{cv:g}"] = ({"demand_cv": cv}, (D(20), S.days - 1))
    g = 1.2 ** (1 / 6)
    sc["season"] = ({
        "demand_cv": 0.1,
        "disruptions": random_incidents(S, seed, 2, links=(3, 5), tag=1)
        + [cap(5, _days(S, 50, 59), 0.5)],
        "demand_changes": [change(D(x), ab=g, cd=g) for x in range(30, 90, 10)],
    }, (D(20), S.days - 1))
    return sc


def b_entries(S, tuned: dict) -> list[dict]:
    out = []
    # B0: whole-period FT curve over 10 seeds at nominal demand.
    for x in S.ft_grid:
        for sd in S.s10:
            out.append(E("B0", f"FT{x:.2f}", S.cfg(controller={"type": "ft", "phi2": x}, seed=sd),
                         phi2=x))
    # B1: static comparison at five demand levels.
    for dm in S.demands:
        for name, ctrl in roster(tuned[dm]).items():
            for sd in S.s10:
                out.append(E("B1", f"{name}|x{dm:g}", S.cfg(controller=ctrl, demand_scale=dm,
                                                            seed=sd), ctrl=name, demand=dm))
    # B1N: PI tuned at nominal demand, applied unchanged at the other levels.
    pi_nom = {"type": "tod", "phi2": list(tuned[1.0]["SFT"])}
    for dm in [d for d in S.demands if d != 1.0]:
        for sd in S.s10:
            out.append(E("B1N", f"PI-nominal|x{dm:g}", S.cfg(controller=pi_nom, demand_scale=dm,
                                                              seed=sd), ctrl="PI-nominal", demand=dm))
    # B1S: AC and AIF with the same-day (oracle) forecast, for the appendix.
    for dm in S.demands:
        for name in ("AC", "AIF"):
            for sd in S.s10:
                out.append(E("B1S", f"{name}|x{dm:g}",
                             S.cfg(controller={"type": name.lower()}, demand_scale=dm,
                                   seed=sd, forecast="oracle"), ctrl=name, demand=dm))
    # B2: dynamic environments; plans stay tuned for static nominal demand.
    r = roster(tuned[1.0])
    for sd in S.s10:
        for sc, (extra, win) in b2_scenarios(S, sd).items():
            for name in DYNAMIC_CTRLS + list(EXTRA_CONTROLLERS):
                cfg = S.cfg(controller=r[name], seed=sd, **S.nonstat(), **extra)
                out.append(E("B2", f"{sc}|{name}", cfg, scenario=sc, ctrl=name,
                             win=list(win), events=event_days(cfg["disruptions"])))
    return out


# ===================================================================== main
DAILY_COLS = ["SC", "c_alpha", "c_beta", "c_cd", "c_ab", "tt_ab", "tt_cd", "peak_queue",
              "peak_L2", "peak_L5", "peak_L6", "dphi", "dphi_unc", "n_switch", "n_switch_unc",
              "n_unc", "share_alpha", "mean_phi2"]


def _window(d, a, b):
    return d.loc[(d.index >= a) & (d.index <= b)]


def summarise(entries, daily_out: list | None = None) -> pd.DataFrame:
    rows = []
    for e in entries:
        cfg = e["cfg"]
        run = load(cfg)
        d = lib.daily_metrics(run["step"])
        row = {k: v for k, v in e.items() if k != "cfg"}
        row.update({"seed": cfg["seed"], "key": lib.cfg_key(cfg),
                    "elapsed_s": run.get("elapsed", np.nan)})
        row.update(lib.run_summary(run, daily=d))
        ev = e.get("events") or []
        last = int(d.index.max())
        if ev:
            after = {x + 1 for x in ev} - set(ev)
            evd = d.loc[d.index.isin(ev)]
            nxt = d.loc[d.index.isin(after)]
            norm = d.loc[(d.index >= min(ev) - 5) & ~d.index.isin(ev) & ~d.index.isin(after)]
            for tag, dd in (("event", evd), ("next", nxt), ("normal", norm)):
                for c in ("SC", "c_ab", "c_cd", "dphi"):
                    row[f"{c}_{tag}"] = float(dd[c].mean()) if len(dd) else np.nan
        if "win" in e:
            a, b = e["win"]
            for c in ("SC", "c_ab", "c_cd", "dphi", "peak_queue"):
                row[f"{c}_win"] = float(_window(d, a, b)[c].mean())
            after = _window(d, b + 1, min(b + 10, last))
            row["SC_after"] = float(after.SC.mean()) if len(after) else np.nan
        row["SC_all"] = float(d.SC.mean())
        rows.append(row)
        if daily_out is not None:
            dd = d[DAILY_COLS].copy()
            dd.insert(0, "key", row["key"])
            daily_out.append(dd.reset_index())
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", default="P,I,S,L,B")
    a = ap.parse_args()
    S = Scale(a.quick)
    only = set(a.only.split(","))
    tag = "_quick" if S.quick else ""
    chosen_path = RESULTS / f"chosen{tag}.json"
    chosen = json.loads(chosen_path.read_text()) if chosen_path.exists() else {}

    entries: list[dict] = []
    # ---- Phase P first: it fixes kappa for everything else.
    p1 = p_entries(S, S.kappas, S.tune, "P1")
    if "P" in only or "kappa" not in chosen:
        run_cfgs([e["cfg"] for e in p1], a.workers, "P1 kappa sweep (tuning seeds)")
        chosen["kappa"] = decide_kappa(S, p1)
        chosen_path.write_text(json.dumps(chosen, indent=1))
        print("kappa decision:", json.dumps(chosen["kappa"], indent=1), flush=True)
    lib.AIF_KAPPA = float(chosen["kappa"]["kappa"])
    if "P" in only:
        ks = sorted({0.0, 1.0, lib.AIF_KAPPA})
        entries += p1 + p_entries(S, ks, S.s10, "P2")

    if "I" in only:
        entries += i_entries(S)
    if "S" in only:
        entries += s_entries(S)
    if "B" in only:
        # Version 2: the PI search includes the constant plans; version 3 also the
        # plans found at the other demand levels (see tune_baselines).
        if chosen.get("tuned_version") != 3:
            if "tuned" in chosen:  # keep the earlier tuning on record
                key = (f"tuned_v{chosen.get('tuned_version', 1)}"
                       if "SFT" in next(iter(chosen["tuned"].values())) else "tuned_previous")
                chosen[key] = chosen.pop("tuned")
                if "tuning_log" in chosen:
                    chosen[key + "_log"] = chosen.pop("tuning_log")
            tuned, log = tune_baselines(S, a.workers)
            chosen["tuned_version"] = 3
            chosen["tuned"] = {f"{k:g}": v for k, v in tuned.items()}
            chosen["tuning_log"] = log
            chosen_path.write_text(json.dumps(chosen, indent=1))
            print("tuned baselines:", chosen["tuned"], flush=True)
        tuned = {float(k): v for k, v in chosen["tuned"].items()}
        entries += b_entries(S, tuned)
    run_cfgs([e["cfg"] for e in entries], a.workers, "main")
    if "L" in only:
        long = l_entries(S)
        run_cfgs([e["cfg"] for e in long], min(a.workers, 3), "L long horizon")
        entries += long

    daily: list = []
    df = summarise(entries, daily)
    for col in ("events", "win"):
        if col in df:
            df[col] = df[col].apply(lambda v: json.dumps(v) if isinstance(v, list) else v)
    df.to_csv(RESULTS / f"summary{tag}.csv", index=False)
    pd.concat(daily, ignore_index=True).drop_duplicates(["key", "day"]).to_csv(RESULTS / f"daily{tag}.csv.gz", index=False)
    print(f"wrote summary{tag}.csv ({len(df)} rows) and daily{tag}.csv.gz", flush=True)


if __name__ == "__main__":
    main()
