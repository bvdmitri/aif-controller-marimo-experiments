"""Data for the information-communication notebook (paper Section 5.3).

Two sources, one format, so every chart can draw from either:

* :func:`paper_information_data`: the paper's ten-seed runs, as stored by
  ``experiments/communication_xyupd.py`` in
  ``experiments/paper/communication_xyupd_data.pkl.gz`` (daily series and
  steady-state metrics for seeds 42-51, and the seed-42 queue ``L2``);
* :func:`run_information_data`: the notebook's own run(s).

Both return an :class:`InfoData`. The metrics reuse ``experiments/lib.py``
(``daily_metrics``, ``run_summary``), as :func:`aif_traffic.benchmark.paper_benchmark_tables`
reuses the benchmark scripts.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENTS_DIR = Path(__file__).resolve().parents[2] / "experiments"
PAPER_DATA = EXPERIMENTS_DIR / "paper" / "communication_xyupd_data.pkl.gz"

# The paper's six settings in its order; the stored runs call live congestion RT.
SETTINGS: tuple[str, ...] = ("BL", "CG", "SN", "CG+SN", "LC", "LC+SN")
BELIEF_SETTINGS: tuple[str, ...] = ("BL", "QB", "SP", "QB+SP")
_PAPER_NAME = {"RT": "LC", "RT+SN": "LC+SN"}
WINDOW = 30  # steady-state window: the last 30 recorded days, as in the paper


@dataclass
class InfoData:
    """Per-setting results in one format.

    ``series[setting][seed]``: one row per day with ``trav_sd`` (travellers'
    posterior SD on TT_alpha), ``ctrl_sd`` (controller's SD on the daily queue
    delay), ``SC`` (system cost), ``peak_L2``, ``tt_ab``, ``tt_cd``.
    ``metrics``: one row per (setting, seed), steady-state means over the last
    ``WINDOW`` days (``SC``, ``tt_ab``, ``tt_cd``, ``L_alpha_belief``,
    ``phi_alpha_belief``, ``frac_chose_alpha``, ...).
    ``steps[setting]``: the per-minute step frame of one run (the paper data
    holds only the ``L2`` column of seed 42).
    """

    series: dict
    metrics: pd.DataFrame
    steps: dict
    n_seeds: int
    source: str  # "paper" or "run"

    @property
    def settings(self) -> list[str]:
        return list(self.series)


def _lib():
    d = str(EXPERIMENTS_DIR)
    if d not in sys.path:
        sys.path.insert(0, d)
    import lib  # noqa: PLC0415

    return lib


def paper_information_data(path: Path | str = PAPER_DATA) -> InfoData:
    """The paper's ten-seed results for the six settings (raises if missing)."""
    d = pd.read_pickle(path, compression="gzip")
    ren = lambda s: _PAPER_NAME.get(s, s)  # noqa: E731
    series = {ren(k): v for k, v in d["series"].items()}
    metrics = d["metrics"].copy()
    metrics["setting"] = metrics["setting"].map(ren)
    steps = {ren(k): v for k, v in d["rep_steps"].items()}
    order = [s for s in SETTINGS if s in series]
    return InfoData({s: series[s] for s in order}, metrics,
                    {s: steps[s] for s in order if s in steps},
                    int(d.get("n_seeds", 10)), "paper")


def run_information_data(results_by_setting: dict) -> InfoData:
    """The same format from the notebook's runs (one ``ExperimentResult`` per
    setting, one seed each)."""
    lib = _lib()
    series, rows, steps = {}, [], {}
    for name, res in results_by_setting.items():
        step = res.step
        seed = int(step["seed"].iloc[0]) if "seed" in step.columns else 0
        daily = lib.daily_metrics(step)
        trav = res.cohort.groupby("day")["sigma_alpha_post"].mean()
        ctrl_df = res.controller
        if ctrl_df is not None and "SC_belief_sd" in getattr(ctrl_df, "columns", []):
            ctrl = ctrl_df.groupby("day")["SC_belief_sd"].last()
        else:
            ctrl = pd.Series(np.nan, index=daily.index)
        ser = pd.DataFrame({"trav_sd": trav, "ctrl_sd": ctrl, "SC": daily.SC,
                            "peak_L2": daily.peak_L2, "tt_ab": daily.tt_ab,
                            "tt_cd": daily.tt_cd}).sort_index()
        series[name] = {seed: ser}
        run = {"step": step, "cohort": res.cohort, "controller": ctrl_df}
        m = lib.run_summary(run, window=WINDOW, daily=daily)
        m.update(setting=name, seed=seed)
        rows.append(m)
        steps[name] = step
    return InfoData(series, pd.DataFrame(rows), steps, 1, "run")


# Table 2 of the paper: what travellers believe about route alpha, and how
# many take it (steady state).
BELIEF_ROWS: tuple[tuple[str, str, str], ...] = (
    ("L_alpha_belief", "Believed queue on α (veh)", "{:.1f}"),
    ("phi_alpha_belief", "Believed green split on α", "{:.3f}"),
    ("frac_chose_alpha", "Share choosing α", "{:.3f}"),
)


def belief_table(data: InfoData) -> pd.DataFrame:
    """Table 2 as a DataFrame: one row per quantity, one column per setting;
    "mean ± SD across seeds" for ten seeds, the plain value for one run."""
    m = data.metrics
    out = {}
    for s in data.settings:
        sub = m[m.setting == s]
        col = []
        for key, _label, fmt in BELIEF_ROWS:
            v = sub[key].to_numpy(float) if key in sub else np.array([np.nan])
            if len(v) > 1:
                col.append(f"{fmt.format(np.nanmean(v))} ± {fmt.format(np.nanstd(v, ddof=1))}")
            else:
                col.append(fmt.format(float(v[0])))
        out[s] = col
    return pd.DataFrame(out, index=[r[1] for r in BELIEF_ROWS]).rename_axis("quantity").reset_index()
