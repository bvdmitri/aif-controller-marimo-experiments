"""Derived tables for the revision report, computed from the run cache.

Every function returns a tidy ``pandas.DataFrame``; ``figures.py`` and
``build_report.py`` only format them.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
from lib import agg, ci95, daily_metrics, paired  # noqa: E402
from run_experiments import INCIDENT_DAYS  # noqa: E402

QUICK = False

# Paper values (main.tex sections, seed 42) used by the reproduction check.
PAPER_T3 = {  # Table 3, last 30 days
    "BL": {"L_alpha_belief": 57.1, "phi_alpha_belief": 0.278, "share": 0.295,
           "peak_L2": 59.7, "SC": 56120},
    "CG": {"L_alpha_belief": 30.0, "phi_alpha_belief": 0.280, "share": 0.324,
           "peak_L2": 63.2, "SC": 60885},
    "SN": {"L_alpha_belief": 44.9, "phi_alpha_belief": 0.264, "share": 0.287,
           "peak_L2": 57.5, "SC": 54791},
    "CG+SN": {"L_alpha_belief": 30.3, "phi_alpha_belief": 0.273, "share": 0.323,
              "peak_L2": 63.1, "SC": 60990},
}
PAPER_T5 = {  # Table 5, last 30 days
    "FT-paper": {"SC": 223844, "SC_sd": 4092, "peak_queue": 1083, "peak_L6": 1063, "dphi": 0.00},
    "RF-paper": {"SC": 87886, "SC_sd": 4568, "peak_queue": 358, "peak_L6": 319, "dphi": 0.61},
    "AC": {"SC": 59248, "SC_sd": 4381, "peak_queue": 159, "peak_L6": 98, "dphi": 2.32},
    "AIF": {"SC": 56120, "SC_sd": 2966, "peak_queue": 134, "peak_L6": 70, "dphi": 0.57},
}


@lru_cache(maxsize=1)
def summary() -> pd.DataFrame:
    name = "summary_quick.csv" if QUICK else "summary.csv"
    return pd.read_csv(lib.ROOT / "results" / name)


def chosen() -> dict:
    import json
    name = "chosen_quick.json" if QUICK else "chosen.json"
    return json.loads((lib.ROOT / "results" / name).read_text())


@lru_cache(maxsize=None)
def run(key: str) -> dict:
    return pd.read_pickle(lib.RUNS / f"{key}.pkl.gz", compression="gzip")


@lru_cache(maxsize=None)
def daily(key: str) -> pd.DataFrame:
    return daily_metrics(run(key)["step"])


def rows(exp: str, label: str) -> pd.DataFrame:
    s = summary()
    return s[(s.exp == exp) & (s.label == label)].sort_values("seed")


def _paired_col(exp, label, ref, col="SC"):
    a, b = rows(exp, label), rows(exp, ref)
    m = a.merge(b, on="seed", suffixes=("", "_ref"))
    return paired(m[col].values, m[f"{col}_ref"].values)


# ------------------------------------------------------------------- E0
def e0_check() -> pd.DataFrame:
    out = []
    for s, ref in PAPER_T3.items():
        r = rows("E1", s)
        r = r[r.seed == 42].iloc[0]
        new = {"L_alpha_belief": r.L_alpha_belief, "phi_alpha_belief": r.phi_alpha_belief,
               "share": r.frac_chose_alpha, "peak_L2": r.peak_L2, "SC": r.SC}
        for k, v in ref.items():
            out.append({"table": "T3", "row": s, "metric": k, "paper": v, "rerun": new[k]})
    for c, ref in PAPER_T5.items():
        r = rows("E4d", f"{c}|x1.0")
        r = r[r.seed == 42].iloc[0]
        d = daily(r.key)
        alld = {"SC": float(d.SC.mean()), "SC_sd": float(d.SC.std()),
                "peak_queue": float(d.peak_queue.mean()), "peak_L6": float(d.peak_L6.mean()),
                "dphi": float(d.dphi.mean())}
        for k, v in ref.items():
            out.append({"table": "T5", "row": c, "metric": k, "paper": v, "rerun": float(r[k]),
                        "rerun_all90": alld[k]})
    df = pd.DataFrame(out)
    df["rel_err"] = (df.rerun - df.paper) / df.paper.replace(0, np.nan)
    df["rel_err_all90"] = (df.rerun_all90 - df.paper) / df.paper.replace(0, np.nan)
    return df


# ------------------------------------------------------------------- E1
E1_SETTINGS = ["BL", "CG", "SN", "CG+SN", "RT", "RT+SN", "ALL"]


def e1_table() -> pd.DataFrame:
    out = []
    for s in E1_SETTINGS:
        r = rows("E1", s)
        row = {"setting": s, "n": len(r)}
        for col in ("SC", "SC_sd", "peak_L2", "share_alpha", "L_alpha_belief"):
            row[col], row[f"{col}_ci"] = agg(r[col])
        if s != "BL":
            p = _paired_col("E1", s, "BL")
            row.update({"rel": p["rel"], "rel_ci": p["rel_ci"], "n_lower": p["n_lower"]})
            p2 = _paired_col("E1", s, "BL", "SC_sd")
            row.update({"sd_rel": p2["rel"], "sd_rel_ci": p2["rel_ci"]})
        out.append(row)
    return pd.DataFrame(out)


def e1_seed_rel() -> pd.DataFrame:
    """Per-seed relative cost change vs BL (for the strip plot)."""
    b = rows("E1", "BL").set_index("seed").SC
    out = []
    for s in E1_SETTINGS[1:]:
        r = rows("E1", s).set_index("seed").SC
        for sd in r.index.intersection(b.index):
            out.append({"setting": s, "seed": sd, "rel": r[sd] / b[sd] - 1.0})
    return pd.DataFrame(out)


# ------------------------------------------------------------------- E2
def e2_table() -> pd.DataFrame:
    s = summary()
    e2 = s[s.exp == "E2"].copy()
    e2["setting"] = e2.label.str.split("|").str[0]
    e2["N"] = e2.label.str.split("N=").str[1].astype(int)
    out = []
    for N in sorted(e2.N.unique()):
        for win in ("d31_45", "d61_90"):
            col = f"SC@{win}"
            base = e2[(e2.N == N) & (e2.setting == "BL")].set_index("seed")[col]
            for st in ("CG", "SN"):
                r = e2[(e2.N == N) & (e2.setting == st)].set_index("seed")[col]
                idx = r.index.intersection(base.index)
                p = paired(r[idx].values, base[idx].values)
                out.append({"N": N, "window": win, "setting": st, **p})
    return pd.DataFrame(out)


# ------------------------------------------------------------------- E3
def _e3_day_groups(scenario: str, days: np.ndarray) -> dict[str, np.ndarray]:
    if scenario in ("incident", "glitch"):
        ev = np.array(INCIDENT_DAYS)
        nxt = ev + 1
        other = np.array([d for d in days if d >= 30 and d not in ev and d not in nxt])
        return {"event": ev, "next": nxt, "other": other}
    if scenario == "roadworks":
        return {"before": np.arange(30, 40), "event": np.arange(40, 50),
                "after": np.arange(50, 60), "late": np.arange(60, 90)}
    return {"other": np.array([d for d in days if d >= 60])}


def e3_table() -> pd.DataFrame:
    s = summary()
    e3 = s[s.exp == "E3"].copy()
    e3["scenario"] = e3.label.str.split("|").str[0]
    e3["setting"] = e3.label.str.split("|").str[1]
    out = []
    for sc in ["none", "incident", "roadworks", "glitch"]:
        sub = e3[e3.scenario == sc]
        if sub.empty:
            continue
        costs = {}
        for _, r in sub.iterrows():
            d = daily(r.key)
            for g, days in _e3_day_groups(sc, d.index.values).items():
                days = [x for x in days if x in d.index]
                costs[(r.setting, int(r.seed), g)] = float(d.loc[days, "SC"].mean())
        groups = sorted({g for (_, _, g) in costs})
        for st in ["BL", "CG", "SN", "RT", "RT+SN"]:
            for g in groups:
                seeds = sorted({sd for (s_, sd, g_) in costs if s_ == st and g_ == g})
                a = [costs[(st, sd, g)] for sd in seeds]
                b = [costs[("BL", sd, g)] for sd in seeds]
                row = {"scenario": sc, "setting": st, "group": g}
                row["SC"], row["SC_ci"] = agg(a)
                if st != "BL":
                    row.update(paired(a, b))
                out.append(row)
    return pd.DataFrame(out)


def e3_series(scenario: str) -> pd.DataFrame:
    """Daily cost per setting, mean over seeds (for the time-series panel)."""
    s = summary()
    e3 = s[(s.exp == "E3") & s.label.str.startswith(f"{scenario}|")]
    frames = []
    for _, r in e3.iterrows():
        d = daily(r.key)[["SC"]].copy()
        d["setting"] = r.label.split("|")[1]
        d["seed"] = r.seed
        frames.append(d.reset_index())
    df = pd.concat(frames)
    return df.groupby(["setting", "day"]).SC.mean().reset_index()


# ------------------------------------------------------------------- E4
E4_CTRLS = ["FT-paper", "FT", "TOD", "RF-paper", "RF", "MP", "WA", "AC", "AIF"]


def e4_table(dm: float) -> pd.DataFrame:
    out = []
    for c in E4_CTRLS:
        r = rows("E4d", f"{c}|x{dm}")
        if r.empty:
            continue
        row = {"controller": c, "demand": dm, "n": len(r)}
        for col in ("SC", "SC_sd", "peak_queue", "peak_L2", "peak_L6", "dphi"):
            row[col], row[f"{col}_ci"] = agg(r[col])
        if c != "AIF":
            p = _paired_col("E4d", f"{c}|x{dm}", f"AIF|x{dm}")
            row.update({"rel_vs_aif": p["rel"], "rel_vs_aif_ci": p["rel_ci"],
                        "n_aif_lower": p["n"] - p["n_lower"]})
        out.append(row)
    return pd.DataFrame(out)


def e4_ft_curve() -> pd.DataFrame:
    s = summary()
    e = s[(s.exp == "E4a")].copy()
    e["phi2"] = e.label.str.slice(2, 6).astype(float)
    e["demand"] = e.label.str.split("|x", regex=False).str[1].astype(float)
    return e[["phi2", "demand", "SC", "dphi"]].sort_values(["demand", "phi2"])


def e4_sweep_table() -> pd.DataFrame:
    s = summary()
    e = s[s.exp == "E4c"][["label", "SC", "SC_sd", "dphi", "peak_queue"]]
    return e.sort_values("label")


def e4e_table() -> pd.DataFrame:
    out = []
    for c in ("AC", "AIF"):
        a, b = rows("E4e", f"{c}|prev"), rows("E4d", f"{c}|x1.0")
        m = a.merge(b, on="seed", suffixes=("", "_o"))
        row = {"controller": c}
        row["SC_oracle"], row["SC_oracle_ci"] = agg(m.SC_o)
        row["SC_prev"], row["SC_prev_ci"] = agg(m.SC)
        row["dphi_oracle"], _ = agg(m.dphi_o)
        row["dphi_prev"], _ = agg(m.dphi)
        row["SC_sd_prev"], _ = agg(m.SC_sd)
        p = paired(m.SC.values, m.SC_o.values)
        row.update({"rel": p["rel"], "rel_ci": p["rel_ci"]})
        out.append(row)
    # AIF vs AC, both without foresight
    a, b = rows("E4e", "AIF|prev"), rows("E4e", "AC|prev")
    m = a.merge(b, on="seed", suffixes=("", "_ac"))
    p = paired(m.SC.values, m.SC_ac.values)
    df = pd.DataFrame(out)
    df.attrs["aif_vs_ac_prev"] = p
    return df


# ------------------------------------------------------------------- E5
def e5_table() -> pd.DataFrame:
    s = summary()
    e = s[s.exp == "E5"].copy()
    e["variant"] = e.label.str.split("|").str[0]
    e["param"] = e.label.str.split("|").str[1]
    out = []
    for (v, p), g in e.groupby(["variant", "param"]):
        row = {"variant": v, "param": p, "n": len(g)}
        for col in ("SC", "SC_sd", "dphi", "peak_queue"):
            row[col], row[f"{col}_ci"] = agg(g[col])
        if p.startswith("k="):
            row["kappa"] = float(p[2:])
        out.append(row)
    df = pd.DataFrame(out)
    df["_k"] = df.get("kappa", pd.Series(np.nan, index=df.index)).fillna(1e9)
    return df.sort_values(["variant", "_k", "param"]).drop(columns="_k")


# ------------------------------------------------------------------- B1
def b1_table() -> pd.DataFrame:
    s = summary()
    e = s[s.exp == "B1"]
    out = []
    for _, r in e.iterrows():
        d = daily(r.key).SC
        last = d.loc[90:] if len(d) > 100 else d.iloc[len(d) // 2:]  # beyond day 90
        out.append({
            "setting": r.label, "seed": r.seed,
            "mean_60_89": float(d.loc[60:89].mean()),
            "mean_last100": float(last.mean()),
            "sd_last100": float(last.std()),
            "slope_last100_per_100d": float(np.polyfit(np.arange(len(last)), last.values, 1)[0] * 100),
            "max_dev_last100": float((last - last.mean()).abs().max() / last.mean()),
        })
    return pd.DataFrame(out)


def b1_series() -> pd.DataFrame:
    s = summary()
    e = s[s.exp == "B1"]
    frames = []
    for _, r in e.iterrows():
        d = daily(r.key)[["SC"]].reset_index()
        d["setting"], d["seed"] = r.label, r.seed
        frames.append(d)
    return pd.concat(frames)


# ------------------------------------------------------------- stability
def stability_stats() -> pd.DataFrame:
    """Linear trend (per 30 days, relative) and coefficient of variation of the
    daily cost over days 30-89, for every AIF-controlled run of E1, E2, E4d."""
    s = summary()
    sel = s[s.exp.isin(["E1", "E2"]) | ((s.exp == "E4d") & s.label.str.startswith("AIF"))]
    out = []
    for _, r in sel.iterrows():
        sc = daily(r.key).SC.loc[30:89]
        if len(sc) < 10:
            continue
        slope = np.polyfit(sc.index.values, sc.values, 1)[0] * 30 / sc.mean()
        out.append({"exp": r.exp, "label": r.label, "seed": r.seed,
                    "trend30": float(slope), "cv": float(sc.std() / sc.mean())})
    return pd.DataFrame(out)


# ------------------------------------------------------------------- E6
E6_CTRLS = ["FT", "TOD", "RF", "AC", "AIF", "PE"]
E6_PERIODS = {"before": (25, 39), "during": (40, 69), "after": (70, 89)}


def e6_table() -> pd.DataFrame:
    """Mean daily cost per period, scenario and controller (5 seeds), with the
    paired difference relative to AIF in the same scenario and period."""
    s = summary()
    e = s[s.exp == "E6"].copy()
    e["scenario"] = e.label.str.split("|").str[0]
    e["controller"] = e.label.str.split("|").str[1]
    cost = {}
    for _, r in e.iterrows():
        d = daily(r.key).SC
        for per, (a, b) in E6_PERIODS.items():
            cost[(r.scenario, r.controller, int(r.seed), per)] = float(d.loc[a:b].mean())
    out = []
    for sc in e.scenario.unique():
        for c in E6_CTRLS:
            for per in E6_PERIODS:
                seeds = sorted(sd for (s_, c_, sd, p_) in cost if s_ == sc and c_ == c and p_ == per)
                if not seeds:
                    continue
                a = [cost[(sc, c, sd, per)] for sd in seeds]
                b = [cost[(sc, "AIF", sd, per)] for sd in seeds]
                row = {"scenario": sc, "controller": c, "period": per}
                row["SC"], row["SC_ci"] = agg(a)
                if c != "AIF":
                    p = paired(a, b)
                    row.update({"rel_vs_aif": p["rel"], "rel_vs_aif_ci": p["rel_ci"],
                                "n_aif_lower": p["n"] - p["n_lower"], "n": p["n"]})
                out.append(row)
    return pd.DataFrame(out)


def e6_series(scenario: str) -> pd.DataFrame:
    s = summary()
    e = s[(s.exp == "E6") & s.label.str.startswith(f"{scenario}|")]
    frames = []
    for _, r in e.iterrows():
        d = daily(r.key)[["SC"]].reset_index()
        d["controller"] = r.label.split("|")[1]
        frames.append(d)
    return pd.concat(frames).groupby(["controller", "day"]).SC.mean().reset_index()


# ------------------------------------------------- realistic benchmark
def _prev_label(c: str, dm: float) -> str:
    return f"{c}|prev" if dm == 1.0 else f"{c}|prev|x{dm}"


def e4_real_table(dm: float) -> pd.DataFrame:
    """Benchmark in which AIF and AC only see the previous day's inflows
    (the other controllers use no forecast); paired against AIF."""
    def get(c):
        if c in ("AIF", "AC"):
            return rows("E4e", _prev_label(c, dm))
        return rows("E4d", f"{c}|x{dm}")
    ref = get("AIF")
    out = []
    for c in ["FT", "TOD", "RF", "MP", "WA", "AC", "AIF"]:
        r = get(c)
        if r.empty:
            continue
        row = {"controller": c, "demand": dm, "n": len(r)}
        for col in ("SC", "SC_sd", "peak_queue", "peak_L2", "peak_L6", "dphi"):
            row[col], row[f"{col}_ci"] = agg(r[col])
        if c != "AIF":
            m = r.merge(ref, on="seed", suffixes=("", "_ref"))
            p = paired(m.SC.values, m.SC_ref.values)
            row.update({"rel_vs_aif": p["rel"], "rel_vs_aif_ci": p["rel_ci"],
                        "n_aif_lower": p["n"] - p["n_lower"]})
        out.append(row)
    return pd.DataFrame(out)
