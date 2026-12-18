"""Data for the benchmark notebook (paper Section 5.5), from either source.

* :func:`paper_benchmark_data`: the paper's ten-seed benchmark runs, as stored
  by ``experiments/controllers_xyupd.py`` in
  ``experiments/paper/controllers_xyupd_data.pkl.gz`` (daily system cost for
  seeds 42-51, the seed-42 green split, the last-day queues at 0.8x to 1.4x)
  and the run summaries (``experiments/results/summary.csv``, experiment B1);
* :func:`run_benchmark_data`: the notebook's own run, one seed.

Both return a :class:`BenchData` keyed by the roster keys of
:mod:`aif_traffic.benchmark`, so colours and labels come from the shared palette.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import ROSTER

EXPERIMENTS_DIR = Path(__file__).resolve().parents[2] / "experiments"
PAPER_DATA = EXPERIMENTS_DIR / "paper" / "controllers_xyupd_data.pkl.gz"
SUMMARY = EXPERIMENTS_DIR / "results" / "summary.csv"
WINDOW = 30

# Experiment names of the stored runs -> roster keys.
PAPER_KEY: dict[str, str] = {
    "FT-paper": "fixed_time", "FT-0.28": "fixed_time_028",
    "FT-0.65": "fixed_time_065", "PI": "perfect_info", "RF-paper": "reactive",
    "RF-tuned": "reactive_tuned", "MP": "max_pressure", "RW-tuned": "webster",
    "AC": "anticipatory", "AIF": "aif",
}
DEMANDS: tuple[float, ...] = (0.8, 1.0, 1.2, 1.4)


@dataclass
class BenchData:
    """``series[ctrl][seed]``: daily frame with ``SC`` (system cost).
    ``metrics``: one row per (ctrl, seed), steady-state ``SC``, ``tt_ab``,
    ``tt_cd`` over the last ``WINDOW`` days. ``steps[ctrl]``: a step frame with
    at least ``day``, ``tau`` and ``phi2`` (the paper data holds only the green
    split of seed 42). ``lastday[(ctrl, demand)]``: the last day's ``tau``,
    ``L2``, ``L6``."""

    series: dict
    metrics: pd.DataFrame
    steps: dict
    lastday: dict
    n_seeds: int
    source: str

    @property
    def controllers(self) -> list[str]:
        return [k for k in ROSTER if k in self.series]


def _lib():
    d = str(EXPERIMENTS_DIR)
    if d not in sys.path:
        sys.path.insert(0, d)
    import lib  # noqa: PLC0415

    return lib


def paper_benchmark_data() -> BenchData:
    """The paper's ten-seed benchmark at nominal demand (raises if missing)."""
    d = pd.read_pickle(PAPER_DATA, compression="gzip")
    series = {}
    for name, by_seed in d["cost"].items():
        if name not in PAPER_KEY:
            continue  # AIF-20 (the horizon check) is not part of the roster
        series[PAPER_KEY[name]] = {
            int(s): pd.DataFrame({"SC": np.asarray(v, float)}) for s, v in by_seed.items()}
    s = pd.read_csv(SUMMARY)
    b = s[(s["exp"] == "B1") & (s["demand"] == 1.0) & s["ctrl"].isin(list(PAPER_KEY))]
    metrics = pd.DataFrame({"ctrl": b["ctrl"].map(PAPER_KEY), "seed": b["seed"],
                            "SC": b["SC"], "tt_ab": b["tt_ab"], "tt_cd": b["tt_cd"]})
    steps = {}
    for name, piv in d["phi2"].items():
        if name in PAPER_KEY:
            long = piv.stack().rename("phi2").reset_index()
            long.columns = ["tau", "day", "phi2"]
            steps[PAPER_KEY[name]] = long
    lastday = {(PAPER_KEY[n], float(dm)): v for (n, dm), v in d["lastday"].items()
               if n in PAPER_KEY}
    return BenchData(series, metrics.reset_index(drop=True), steps, lastday,
                     len(next(iter(series.values()))), "paper")


def run_benchmark_data(results_by_ctrl: dict, demand: float = 1.0) -> BenchData:
    """The same format from the notebook's runs (one seed each)."""
    lib = _lib()
    series, rows, steps, lastday = {}, [], {}, {}
    for name, res in results_by_ctrl.items():
        st = res.step
        seed = int(st["seed"].iloc[0]) if "seed" in st.columns else 0
        daily = lib.daily_metrics(st)
        series[name] = {seed: daily[["SC"]].reset_index(drop=True)}
        tail = daily.tail(WINDOW)
        rows.append({"ctrl": name, "seed": seed, "SC": tail.SC.mean(),
                     "tt_ab": tail.tt_ab.mean(), "tt_cd": tail.tt_cd.mean()})
        steps[name] = st
        last = st[st["day"] == st["day"].max()]
        lastday[(name, float(demand))] = last[["tau", "L2", "L6"]].reset_index(drop=True)
    return BenchData(series, pd.DataFrame(rows), steps, lastday, 1, "run")


def relative_to_pi_by_demand(path: Path | str = SUMMARY) -> pd.DataFrame:
    """The paper's Table 5 in long form: per controller and demand level, the
    seed-paired cost relative to PI* (%), mean and SD over the ten seeds."""
    s = pd.read_csv(path)
    b = s[(s["exp"] == "B1") & s["ctrl"].isin(list(PAPER_KEY))]
    rows = []
    for dm in sorted(b["demand"].dropna().unique()):
        sub = b[b["demand"] == dm]
        ref = sub[sub["ctrl"] == "PI"].set_index("seed")["SC"]
        for name in sub["ctrl"].unique():
            if name == "PI":
                continue
            cur = sub[sub["ctrl"] == name].set_index("seed")["SC"]
            common = cur.index.intersection(ref.index)
            rel = 100.0 * (cur.loc[common] / ref.loc[common] - 1.0)
            rows.append({"ctrl": PAPER_KEY[name], "demand": float(dm),
                         "mean": float(rel.mean()), "sd": float(rel.std(ddof=1))})
    return pd.DataFrame(rows)
