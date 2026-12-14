"""Derived tables for the extended experiments, from the run cache.

Every function returns a tidy ``pandas.DataFrame`` (or a dict); the table and
figure scripts only format them. Conventions: steady state = last 30
recorded days; across seeds we report mean and SD; comparisons are paired by
seed (same seed = same noise streams), with a 95% CI and win counts.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
from lib import ci95  # noqa: E402

QUICK = False
CONDS = ["nominal", "noisy", "dayvar", "incident"]
COND_LABEL = {"nominal": "nominal", "noisy": "noisy detectors", "dayvar": "day-to-day demand",
              "incident": "incident days"}

# Values of the original paper (one seed), for comparison.
PAPER_T3 = {  # Table 3, last 30 days
    "BL": {"L_alpha_belief": 57.1, "phi_alpha_belief": 0.278, "frac_chose_alpha": 0.295,
           "peak_L2": 59.7, "SC": 56120},
    "CG": {"L_alpha_belief": 30.0, "phi_alpha_belief": 0.280, "frac_chose_alpha": 0.324,
           "peak_L2": 63.2, "SC": 60885},
    "SN": {"L_alpha_belief": 44.9, "phi_alpha_belief": 0.264, "frac_chose_alpha": 0.287,
           "peak_L2": 57.5, "SC": 54791},
    "CG+SN": {"L_alpha_belief": 30.3, "phi_alpha_belief": 0.273, "frac_chose_alpha": 0.323,
              "peak_L2": 63.1, "SC": 60990},
}
PAPER_T5 = {  # Table 5
    "FT-paper": {"SC": 223844, "SC_sd": 4092, "peak_queue": 1083, "peak_L6": 1063, "dphi": 0.00},
    "RF-paper": {"SC": 87886, "SC_sd": 4568, "peak_queue": 358, "peak_L6": 319, "dphi": 0.61},
    "AC": {"SC": 59248, "SC_sd": 4381, "peak_queue": 159, "peak_L6": 98, "dphi": 2.32},
    "AIF": {"SC": 56120, "SC_sd": 2966, "peak_queue": 134, "peak_L6": 70, "dphi": 0.57},
}


# --------------------------------------------------------------------- data
@lru_cache(maxsize=1)
def summary() -> pd.DataFrame:
    df = pd.read_csv(lib.ROOT / "results" / ("summary_quick.csv" if QUICK else "summary.csv"))
    for c in ("events", "win"):
        if c in df:
            df[c] = df[c].apply(lambda v: json.loads(v) if isinstance(v, str) else v)
    return df


@lru_cache(maxsize=1)
def daily() -> pd.DataFrame:
    d = pd.read_csv(lib.ROOT / "results" / ("daily_quick.csv.gz" if QUICK else "daily.csv.gz"))
    return d.drop_duplicates(["key", "day"])


def chosen() -> dict:
    return json.loads((lib.ROOT / "results" /
                       ("chosen_quick.json" if QUICK else "chosen.json")).read_text())


def kappa_star() -> float:
    return float(chosen()["kappa"]["kappa"])


def has_run(key: str) -> bool:
    return (lib.RUNS / f"{key}.pkl.gz").exists()


@lru_cache(maxsize=None)
def run(key: str) -> dict:
    return pd.read_pickle(lib.RUNS / f"{key}.pkl.gz", compression="gzip")


def sel(exp: str, **kw) -> pd.DataFrame:
    df = summary()
    df = df[df.exp == exp]
    for k, v in kw.items():
        df = df[np.isclose(df[k], v)] if isinstance(v, float) else df[df[k] == v]
    return df.sort_values("seed")


def pair(a: pd.DataFrame, b: pd.DataFrame, col: str = "SC") -> dict:
    """Paired relative change of ``a`` against reference ``b`` (same seeds)."""
    m = a[["seed", col]].merge(b[["seed", col]], on="seed", suffixes=("", "_ref"))
    rel = (m[col] / m[f"{col}_ref"] - 1.0).to_numpy(float)
    rel = rel[np.isfinite(rel)]
    if len(rel) == 0:
        return {"rel": np.nan, "rel_ci": np.nan, "n_lower": 0, "n": 0,
                "rel_min": np.nan, "rel_max": np.nan}
    return {"rel": float(rel.mean()), "rel_ci": ci95(rel), "n_lower": int((rel < 0).sum()),
            "n": int(len(rel)), "rel_min": float(rel.min()), "rel_max": float(rel.max())}


def ms(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan")


# ================================================================= Phase P
def p_curves(exp: str = "P1") -> pd.DataFrame:
    """kappa sweep: cost relative to pure-EFE AIF (kappa = 0) and split variation."""
    rows = []
    for c in CONDS:
        ref = sel(exp, variant="AIF", cond=c, kappa=0.0)
        for v in ("AIF", "PE"):
            df = sel(exp, variant=v, cond=c)
            for k in sorted(df.kappa.unique()):
                cur = df[np.isclose(df.kappa, k)]
                p = pair(cur, ref)
                r = {"variant": v, "cond": c, "kappa": float(k), "cost_rel": p["rel"],
                     "cost_rel_ci": p["rel_ci"], "dphi": cur.dphi.mean(),
                     "dphi_sd": cur.dphi.std(ddof=1), "SC_sd": cur.SC_sd.mean(),
                     "switch_unc_share": cur.n_switch_unc.sum() / max(cur.n_switch.sum(), 1e-9),
                     "n": len(cur)}
                if c == "incident":
                    pe = pair(cur, ref, "SC_event")
                    r.update(event_rel=pe["rel"], event_rel_ci=pe["rel_ci"])
                rows.append(r)
    return pd.DataFrame(rows)


def p2_table() -> pd.DataFrame:
    """Evaluation seeds: kappa in {0, paper, kappa*} for both variants."""
    rows = []
    for c in CONDS:
        ref = sel("P2", variant="AIF", cond=c, kappa=0.0)
        for v in ("AIF", "PE"):
            df = sel("P2", variant=v, cond=c)
            for k in sorted(df.kappa.unique()):
                cur = df[np.isclose(df.kappa, k)]
                p = pair(cur, ref)
                d = pair(cur, ref, "dphi")
                r = {"cond": c, "variant": v, "kappa": float(k), "n": len(cur),
                     "SC": ms(cur.SC)[0], "SC_seed_sd": ms(cur.SC)[1], "cost_rel": p["rel"],
                     "cost_rel_ci": p["rel_ci"], "dphi": ms(cur.dphi)[0],
                     "dphi_seed_sd": ms(cur.dphi)[1], "dphi_rel": d["rel"],
                     "SC_sd": cur.SC_sd.mean(), "peak_queue": cur.peak_queue.mean(),
                     "switches": cur.n_switch.mean(),
                     "switch_unc_share": cur.n_switch_unc.sum() / max(cur.n_switch.sum(), 1e-9)}
                if c == "incident":
                    pe = pair(cur, ref, "SC_event")
                    r.update(event_rel=pe["rel"], event_rel_ci=pe["rel_ci"])
                rows.append(r)
    return pd.DataFrame(rows)


# ================================================================= Phase I
INFO_SETTINGS = ["BL", "CG", "SN", "CG+SN", "RT", "RT+SN", "ALL"]


def i0_table() -> pd.DataFrame:
    ref = sel("I0", setting="BL")
    out = []
    for s in ("CG", "SN"):
        p = pair(sel("I0", setting=s), ref)
        out.append({"setting": s, **p})
    return pd.DataFrame(out)


def i1_table() -> pd.DataFrame:
    ref = sel("I1", setting="BL")
    out = []
    for s in INFO_SETTINGS:
        cur = sel("I1", setting=s)
        r = {"setting": s, "n": len(cur)}
        for col in ("SC", "SC_sd", "peak_L2", "share_alpha", "frac_chose_alpha",
                    "L_alpha_belief", "phi_alpha_belief", "tt_ab", "tt_cd", "c_ab", "c_cd",
                    "c_alpha", "c_beta", "mean_phi2", "dphi"):
            r[col], r[f"{col}_sd"] = ms(cur[col])
        if s != "BL":
            for col, tag in (("SC", ""), ("SC_sd", "sd_"), ("tt_ab", "ab_"), ("tt_cd", "cd_"),
                             ("c_cd", "ccd_")):
                p = pair(cur, ref, col)
                r.update({f"{tag}rel": p["rel"], f"{tag}rel_ci": p["rel_ci"],
                          f"{tag}n_lower": p["n_lower"], f"{tag}rel_min": p["rel_min"],
                          f"{tag}rel_max": p["rel_max"]})
        out.append(r)
    return pd.DataFrame(out)


def i1_corr_share_cost() -> float:
    df = sel("I1")
    return float(np.corrcoef(df.share_alpha, df.SC)[0, 1])


I2_SETTINGS = ["CG", "SN", "RT", "RT+SN", "RT-alert", "SN+RT-alert"]


def i2_table() -> pd.DataFrame:
    out = []
    for sc in ("none", "incident", "roadworks", "glitch"):
        ref = sel("I2", scenario=sc, setting="BL")
        for s in I2_SETTINGS:
            cur = sel("I2", scenario=sc, setting=s)
            if cur.empty:  # alerts exist only where something happens
                continue
            groups = (("steady", "SC"),) if sc == "none" else \
                (("event", "SC_event"), ("next", "SC_next"), ("normal", "SC_normal"))
            for g, col in groups:
                p = pair(cur, ref, col)
                out.append({"scenario": sc, "setting": s, "group": g,
                            "bl": float(ref[col].mean()), **p})
    return pd.DataFrame(out)


def i3_table() -> pd.DataFrame:
    """Real-time information by penetration (1.0 from I1/I2)."""
    out = []
    for sc in ("none", "incident", "glitch"):
        if sc == "none":
            ref, full = sel("I1", setting="BL"), sel("I1", setting="RT")
            cols = (("steady", "SC"),)
        else:
            ref = sel("I2", scenario=sc, setting="BL")
            full = sel("I2", scenario=sc, setting="RT")
            cols = (("event", "SC_event"), ("normal", "SC_normal"))
        for pen in (0.1, 0.25, 0.5, 1.0):
            cur = full if pen == 1.0 else sel("I3", scenario=sc, pen=pen)
            for g, col in cols:
                p = pair(cur, ref, col)
                out.append({"scenario": sc, "pen": pen, "group": g, **p})
    return pd.DataFrame(out)


def i6_table() -> pd.DataFrame:
    """Forecast sensitivity: the same comparisons with the paper's same-day
    ("oracle") inflow forecast, next to the previous-day default (I1)."""
    out = []
    for exp, fc in (("I6", "same-day"), ("I1", "previous-day")):
        ref = sel(exp, setting="BL")
        for s in ("CG", "SN", "CG+SN"):
            cur = sel(exp, setting=s)
            if cur.empty:
                continue
            out.append({"forecast": fc, "setting": s, "share": float(cur.share_alpha.mean()),
                        "share_bl": float(ref.share_alpha.mean()),
                        "phi2": float(cur.mean_phi2.mean()),
                        "phi2_bl": float(ref.mean_phi2.mean()), **pair(cur, ref)})
    ac = sel("I6", setting="AC")
    if not ac.empty:
        out.append({"forecast": "same-day", "setting": "AIF vs AC",
                    **pair(sel("I6", setting="BL"), ac)})
    ac1 = sel("B1", ctrl="AC", demand=1.0)
    if not ac1.empty:
        out.append({"forecast": "previous-day", "setting": "AIF vs AC",
                    **pair(sel("B1", ctrl="AIF", demand=1.0), ac1)})
    return pd.DataFrame(out)


def i4_table() -> pd.DataFrame:
    out = []
    for cond in ("x1.2", "x1.4", "dayvar0.1"):
        ref = sel("I4", cond=cond, setting="BL")
        for s in ("CG", "SN", "RT"):
            p = pair(sel("I4", cond=cond, setting=s), ref)
            out.append({"cond": cond, "setting": s, **p})
    return pd.DataFrame(out)


# ================================================================= Phase S
def stability_stats() -> pd.DataFrame:
    """All stationary 90-day runs with the AIF controller (previous-day and
    same-day forecast): drift of the daily cost over the last 30 days (% of the mean per
    30 days), its significance (OLS slope t-test), and the day-to-day CV."""
    s = summary()
    m = (s.exp.isin(["I1", "S3"]) | (s.exp.isin(["B1", "B1S"]) & (s.ctrl == "AIF"))
         | ((s.exp == "I6") & (s.setting != "AC"))
         | ((s.exp == "P2") & (s.variant == "AIF") & (s.cond != "incident")
            & (s.kappa == 1.0)))
    df = s[m & s.SC_trend30.notna()].drop_duplicates("key").copy()
    df["cv"] = df.SC_sd / df.SC
    df["dayvar"] = df.label.astype(str).str.contains("dayvar")
    d = daily()
    d = d[d.key.isin(df.key)]
    pvals = {}
    for k, g in d.groupby("key"):
        g = g.sort_values("day").tail(lib.WINDOW)
        x, y = g.day.values.astype(float), g.SC.values
        if len(x) < 5:
            continue
        b1, b0 = np.polyfit(x, y, 1)
        res = y - (b0 + b1 * x)
        se = np.sqrt(res.var(ddof=2) / ((x - x.mean()) ** 2).sum())
        t = abs(b1 / se) if se > 0 else np.inf
        pvals[k] = 2.0 * _t_sf(t, len(x) - 2)  # two-sided
    df["p_trend"] = df.key.map(pvals)
    return df[["exp", "label", "key", "seed", "SC_trend30", "cv", "dayvar", "p_trend"]]


def _t_sf(t: float, nu: int) -> float:
    """Survival function of Student's t (numerical integration, adequate here)."""
    from math import gamma, pi, sqrt
    xs = np.linspace(t, t + 60, 20001)
    c = gamma((nu + 1) / 2) / (sqrt(nu * pi) * gamma(nu / 2))
    f = c * (1 + xs ** 2 / nu) ** (-(nu + 1) / 2)
    return float(np.trapz(f, xs))


def seed_spread() -> pd.DataFrame:
    """Across-seed spread of the AIF system at the paper's setting."""
    cur = sel("I1", setting="BL")
    out = []
    for col in ("SC", "SC_sd", "peak_queue", "peak_L2", "peak_L6", "dphi", "share_alpha"):
        m, sd = ms(cur[col])
        out.append({"metric": col, "mean": m, "sd": sd, "cv": sd / m if m else np.nan,
                    "min": cur[col].min(), "max": cur[col].max(), "n": len(cur)})
    return pd.DataFrame(out)


def s3_table() -> pd.DataFrame:
    out = []
    base = sel("I1", setting="BL").assign(cv=0.0)
    for cv in (0.0, 0.05, 0.1, 0.2):
        cur = base if cv == 0 else sel("S3", cv=cv)
        out.append({"cv": cv, "n": len(cur), "SC": ms(cur.SC)[0], "SC_seed_sd": ms(cur.SC)[1],
                    "day_cv": float((cur.SC_sd / cur.SC).mean()),
                    "trend_abs": float(cur.SC_trend30.abs().mean()),
                    "dphi": float(cur.dphi.mean()), "peak_queue": float(cur.peak_queue.mean())})
    return pd.DataFrame(out)


def long_table() -> pd.DataFrame:
    s = sel("L")
    d = daily()
    out = []
    for r in s.itertuples():
        x = d[d.key == r.key].set_index("day").SC
        if x.index.max() < 120:
            continue
        late = x.loc[90:]
        slope = np.polyfit(late.index.values.astype(float), late.values, 1)[0]
        out.append({"setting": r.setting, "seed": r.seed,
                    "mean_60_89": float(x.loc[60:89].mean()), "mean_late": float(late.mean()),
                    "trend_late_pct_per100": float(100 * slope * 100 / late.mean()),
                    "shift_pct": float(late.mean() / x.loc[60:89].mean() - 1.0) * 100,
                    "cv_late": float(late.std() / late.mean())})
    return pd.DataFrame(out)


# ================================================================= Phase B
CTRL_NAME = {"FT-paper": "FT1 (paper, φ₂ = 0.45)", "FT-0.28": "FT2 (φ₂ = 0.28, AIF mean)",
             "FT-0.65": "FT3 (φ₂ = 0.65)",
             "PI": "Perfect information baseline (PI*)",
             "PI-nominal": "PI* tuned at nominal demand",
             "RF-paper": "RF (paper gain)", "RF-tuned": "RF (tuned gain*)",
             "MP": "Cycle-based max pressure", "RW-tuned": "Real-time Webster (tuned*)",
             "AC": "AC", "AIF": "AIF"}
# Order of the benchmark rows in every table.
CTRL_ORDER = ["FT-paper", "FT-0.28", "FT-0.65", "PI", "RF-paper", "RF-tuned", "MP",
              "RW-tuned", "AC", "AIF"]


def b0_curve() -> pd.DataFrame:
    df = sel("B0")
    return df.groupby("phi2").SC.agg(["mean", "std", "count"]).reset_index()


def b1_table(dm: float, exp: str = "B1") -> pd.DataFrame:
    """One demand level; ``exp="B1S"`` gives the same-day forecast runs, each
    relative to the same-day AIF."""
    ref = sel(exp, ctrl="AIF", demand=dm)
    out = []
    df = sel(exp, demand=dm)
    order = [c for c in CTRL_ORDER if c in set(df.ctrl)] + \
        [c for c in df.ctrl.unique() if c not in CTRL_ORDER]
    for c in order:
        cur = df[df.ctrl == c]
        p = pair(cur, ref)
        r = {"ctrl": c, "n": len(cur), "rel_vs_aif": p["rel"], "rel_ci": p["rel_ci"],
             "aif_wins": p["n"] - p["n_lower"], "n_pair": p["n"]}
        for col in ("SC", "SC_sd", "peak_queue", "peak_L2", "peak_L5", "peak_L6", "dphi"):
            r[col], r[f"{col}_seed_sd"] = ms(cur[col])
        out.append(r)
    return pd.DataFrame(out)


def b2_table() -> pd.DataFrame:
    """Dynamic environments, relative to AIF in the scenario's change window.
    ``binding`` is False when a scenario left every run unchanged (a capacity
    cut that never binds reproduces the static runs exactly)."""
    out = []
    df = sel("B2")
    static = df[(df.scenario == "static")].set_index(["ctrl", "seed"]).SC_all
    for sc in df.scenario.unique():
        cur_all = df[df.scenario == sc].set_index(["ctrl", "seed"]).SC_all
        common = cur_all.index.intersection(static.index)
        binding = sc == "static" or not np.allclose(cur_all.loc[common], static.loc[common],
                                                    rtol=1e-12, atol=0)
        ref = df[(df.scenario == sc) & (df.ctrl == "AIF")]
        for c in df.ctrl.unique():
            cur = df[(df.scenario == sc) & (df.ctrl == c)]
            p = pair(cur, ref, "SC_win")
            pa = pair(cur, ref, "SC_all")
            out.append({"scenario": sc, "ctrl": c, "SC_win": cur.SC_win.mean(),
                        "rel_win": p["rel"], "rel_win_ci": p["rel_ci"],
                        "aif_wins": p["n"] - p["n_lower"], "n": p["n"],
                        "rel_all": pa["rel"], "aif_wins_all": pa["n"] - pa["n_lower"],
                        "binding": binding})
    return pd.DataFrame(out)


def link_storage() -> dict[int, float]:
    """Vehicles a link can hold (7 m per vehicle per lane)."""
    from aif_traffic.parameters import NetworkParams
    return {ln.link_id: ln.length_m * ln.lanes / 7.0 for ln in NetworkParams().links}


def queue_profiles(ctrls=("PI", "RF-tuned", "AC", "AIF"),
                   seed: int = 42) -> pd.DataFrame:
    """Within-day queues L2, L5, L6 (mean over the last 30 days) per controller
    and demand level, for the Figure-12-style panel."""
    out = []
    df = summary()
    df = df[(df.exp == "B1") & (df.seed == seed) & df.ctrl.isin(ctrls)]
    for r in df.itertuples():
        st = run(r.key)["step"]
        st = st[st.day >= st.day.max() - 29]
        g = st.groupby("tau")[["L2", "L5", "L6"]].mean().reset_index()
        g["ctrl"], g["demand"] = r.ctrl, r.demand
        out.append(g)
    return pd.concat(out, ignore_index=True)
