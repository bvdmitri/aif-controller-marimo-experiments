"""Matched prediction horizons for AC and AIF (fairness check for Section 5.5).

Usage (from the repo root)::

    uv run python experiments/horizon_xyupd.py --workers 12

In the benchmark runs AC looks 20 min ahead and AIF 10 min (one control
interval); both are code defaults, not tuned values. This script re-runs each
controller at the other's horizon, on the same ten evaluation seeds and four
demand levels, with every other setting unchanged (previous-day forecast,
20 candidate splits, 10-min control interval):

* AC-10:  AC with a 10-min horizon (same as AIF);
* AIF-20: AIF with a 20-min horizon (same as AC).

The default runs AC-20 and AIF-10 are read from results/summary.csv (B1).
Writes ``paper/horizon_xyupd.csv`` (one row per run) and prints the
steady-state cost of each variant and the seed-paired change of AC against AIF
for every horizon pairing, with the number of seeds in which AIF is cheaper.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib  # noqa: E402
import run_experiments as R  # noqa: E402

OUT = HERE / "paper"
DEMANDS = [0.8, 1.0, 1.2, 1.4]
NEW = {"AC-10": {"type": "ac", "horizon_min": 10},
       "AIF-20": {"type": "aif", "horizon_min": 20}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    ch = json.loads((R.RESULTS / "chosen.json").read_text())
    lib.AIF_KAPPA = float(ch["kappa"]["kappa"])
    S = R.Scale(False)
    cfgs = {(v, dm, sd): S.cfg(controller=c, demand_scale=dm, seed=sd)
            for v, c in NEW.items() for dm in DEMANDS for sd in S.s10}
    lib.run_cfgs(list(cfgs.values()), a.workers, "matched horizons")

    rows = []
    for (v, dm, sd), cfg in cfgs.items():
        m = lib.run_summary(lib.load(cfg))
        rows.append({"variant": v, "demand": dm, "seed": sd, **{k: m[k] for k in
                     ("SC", "SC_sd", "peak_queue", "peak_L6", "dphi", "tt_ab", "tt_cd")}})
    summ = pd.read_csv(R.RESULTS / "summary.csv")
    b1 = summ[(summ.exp == "B1") & summ.ctrl.isin(["AC", "AIF"]) & summ.demand.isin(DEMANDS)]
    for r in b1.itertuples():
        rows.append({"variant": {"AC": "AC-20", "AIF": "AIF-10"}[r.ctrl], "demand": r.demand,
                     "seed": r.seed, "SC": r.SC, "SC_sd": r.SC_sd, "peak_queue": r.peak_queue,
                     "peak_L6": r.peak_L6, "dphi": r.dphi, "tt_ab": r.tt_ab, "tt_cd": r.tt_cd})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "horizon_xyupd.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 160)
    print("\nSteady-state cost (k veh-min, mean +- SD over seeds):")
    tab = df.groupby(["variant", "demand"]).SC.agg(lambda x: f"{x.mean()/1e3:.2f} +- {x.std(ddof=1)/1e3:.2f}")
    print(tab.unstack("demand").to_string())
    print("\nAC relative to AIF (%, seed-paired mean +- SD; AIF cheaper in n of 10 seeds):")
    out = []
    for ac in ("AC-10", "AC-20"):
        for aif in ("AIF-10", "AIF-20"):
            row = {"pairing": f"{ac} vs {aif}"}
            for dm in DEMANDS:
                x = df[(df.variant == ac) & (df.demand == dm)].set_index("seed").SC
                y = df[(df.variant == aif) & (df.demand == dm)].set_index("seed").SC
                r = 100 * (x / y - 1)
                row[f"{dm:g}x"] = f"{r.mean():+.1f} +- {r.std(ddof=1):.1f} ({int((r > 0).sum())})"
            out.append(row)
    print(pd.DataFrame(out).to_string(index=False))
    print("\nwrote", OUT / "horizon_xyupd.csv")


if __name__ == "__main__":
    main()
