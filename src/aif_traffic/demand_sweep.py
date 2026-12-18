"""Stored ten-seed results by demand level, for the varying-demand notebook.

Reads the committed run summaries (``experiments/results/summary.csv``): the
AIF rows of the benchmark experiment (B1), seeds 42-51, steady state over the
last 30 of 90 days, at demand 0.8x to 1.4x. In those runs the controller
forecasts the day's inflows from the previous day, as in the paper's
benchmark (Section 5.5); the notebook's own runs use the same day's planned
inflows, as in Section 5.4, so the numbers are close but not identical.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SUMMARY = Path(__file__).resolve().parents[2] / "experiments" / "results" / "summary.csv"

DEMAND_ROWS: tuple[tuple[str, str, str], ...] = (
    ("SC", "System cost (veh-min)", "{:,.0f}"),
    ("SC_sd", "Day-to-day SD of the cost (veh-min)", "{:,.0f}"),
    ("share_alpha", "Share of A–B flow on α", "{:.3f}"),
    ("mean_phi2", "Mean green split φ2", "{:.3f}"),
    ("peak_queue", "Daily peak queue L2+L5+L6 (veh)", "{:.0f}"),
)


def paper_demand_table(path: Path | str = SUMMARY) -> pd.DataFrame:
    """One row per quantity, one column per demand level; mean ± SD over the
    ten seeds. Raises if the summaries are not available."""
    s = pd.read_csv(path)
    a = s[(s["exp"] == "B1") & (s["ctrl"] == "AIF")]
    out = {}
    for dem in sorted(a["demand"].dropna().unique()):
        sub = a[a["demand"] == dem]
        col = []
        for key, _label, fmt in DEMAND_ROWS:
            v = sub[key].to_numpy(float)
            col.append(f"{fmt.format(np.nanmean(v))} ± {fmt.format(np.nanstd(v, ddof=1))}")
        out[f"{dem:g}x ({len(sub)} seeds)"] = col
    return (pd.DataFrame(out, index=[r[1] for r in DEMAND_ROWS])
            .rename_axis("quantity").reset_index())
