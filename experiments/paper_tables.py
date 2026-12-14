"""LaTeX tables for the paper (benchmark section and its appendix).

Usage (from the repo root)::

    uv run python experiments/paper_tables.py           # writes experiments/paper/*.tex
    uv run python experiments/paper_tables.py --quick   # from the --quick results

Tables (all from the run cache via ``analysis``; ten evaluation seeds, last 30
of 90 days; AC and AIF forecast from the previous day's inflows):

* ``tab_controller_metrics.tex``  Table 5, nominal demand, every controller;
* ``tab_controller_demand.tex``   Table 6, cost relative to AIF at x0.8--x1.4;
* ``tab_tuned_params.tex``        appendix, settings tuned per demand on the tuning seeds;
* ``tab_sameday.tex``             appendix, AC and AIF with the same-day forecast.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402

OUT = Path(__file__).resolve().parent / "paper"
PAPER_DEMANDS = [0.8, 1.0, 1.2, 1.4]


def _thou(x: float, nd: int = 0) -> str:
    return f"{x:,.{nd}f}".replace(",", "{,}")


def _pct(x: float, nd: int = 1) -> str:
    v = 100 * x
    s = f"{abs(v):.{nd}f}"
    if float(s) == 0:
        return f"${s}$"
    return f"${'+' if v > 0 else '-'}{s}$"


def labels(dm: float = 1.0) -> dict[str, str]:
    return {
        "FT-paper": r"Fixed-time, $\bar\phi_2=0.45$ (FT1)",
        "FT-0.28": r"Fixed-time, $\bar\phi_2=0.28$ (FT2)",
        "FT-0.65": r"Fixed-time, $\bar\phi_2=0.65$ (FT3)",
        "PI": r"Perfect information baseline (PI)$^{*}$",
        "RF-paper": r"Reactive feedback, $k_L=10^{-3}$ (RF)",
        "RF-tuned": r"Reactive feedback, tuned $k_L$ (RF)$^{*}$",
        "MP": r"Cycle-based max pressure (MP)",
        "RW-tuned": r"Real-time Webster (RW)$^{*}$",
        "AC": r"Anticipatory (AC)",
        "AIF": r"AIF (proposed)",
    }


SHORT = {"FT-paper": "FT1", "FT-0.28": "FT2", "FT-0.65": "FT3",
         "PI": "PI$^{*}$", "RF-paper": "RF", "RF-tuned": "RF$^{*}$", "MP": "MP",
         "RW-tuned": "RW$^{*}$", "AC": "AC", "AIF": "AIF"}


def _rel_sd(ctrl: str, dm: float, exp: str = "B1", col: str = "SC",
            ref_exp: str | None = None) -> tuple[float, float, int]:
    cur = A.sel(exp, ctrl=ctrl, demand=dm)[["seed", col]]
    ref = A.sel(ref_exp or exp, ctrl="AIF", demand=dm)[["seed", col]]
    m = cur.merge(ref, on="seed", suffixes=("", "_ref"))
    rel = (m[col] / m[f"{col}_ref"] - 1.0).to_numpy(float)
    return float(rel.mean()), float(rel.std(ddof=1)), int((rel > 0).sum())


def tab_metrics() -> str:
    b = A.b1_table(1.0).set_index("ctrl")
    lab = labels(1.0)
    n = int(b.loc["AIF", "n"])
    rows = []
    for c in [c for c in A.CTRL_ORDER if c in b.index]:
        r = b.loc[c]
        if c == "AIF":
            vs = "--"
        else:
            rel, _, _ = _rel_sd(c, 1.0)
            vs = f"{_pct(rel)}\\,\\%"
        cells = [lab[c], f"{_thou(r.SC)} $\\pm$ {_thou(r.SC_seed_sd)}", vs,
                 _thou(r.SC_sd), _thou(r.peak_queue), _thou(r.peak_L6), f"{r.dphi:.2f}"]
        line = " & ".join(cells) + r" \\"
        if c == "AIF":
            line = r"\midrule" + "\n" + line
        rows.append(line)
    body = "\n".join(rows)
    return rf"""\begin{{table}}[ht!]
\centering
\caption{{Steady-state performance at nominal demand ($1.0\times$), averaged over the
last 30 of the 90 simulated days; mean over {n} seeds, with the standard deviation across
seeds for the cost. ``vs AIF'' is the mean paired cost difference relative to AIF (positive:
AIF is cheaper). Cost SD is the day-to-day
standard deviation of the daily system cost; peak queue and peak $L_6$ are the daily maxima
of the detected queue $L_2{{+}}L_5{{+}}L_6$ and of $L_6$, averaged over the same days; and
$\sum_t|\Delta\phi_2|$ is the total within-day variation of the green split. $^{{*}}$Tuned for this demand on five separate
seeds (\ref{{appendix:benchmark_params}}). PI is selected by simulating each candidate plan with
the true demand and the travellers' responses to it, information that no deployable controller
has. AC and AIF forecast from the previous day's inflows.}}
\label{{tab:controller_metrics}}
\small
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lrrrrrr@{{}}}}
\toprule
Controller & Cost (veh-min) & vs AIF & Cost SD & Peak queue & Peak $L_6$ & $\sum_t|\Delta\phi_2|$ \\
 & & & & (veh) & (veh) & \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def tab_demand() -> str:
    dms = [d for d in PAPER_DEMANDS if d in set(A.sel("B1").demand)]
    order = [c for c in A.CTRL_ORDER if c != "AIF" and c in set(A.sel("B1").ctrl)]
    n = len(A.sel("B1", ctrl="AIF", demand=1.0))
    head = " & ".join(rf"${d:.1f}\times$" for d in dms)
    aif = " & ".join(_thou(A.sel("B1", ctrl="AIF", demand=d).SC.mean()) for d in dms)
    rows = [rf"AIF cost (veh-min) & {aif} \\", r"\midrule"]
    for c in order:
        cells = []
        for d in dms:
            rel, sd, _ = _rel_sd(c, d)
            cells.append(f"{_pct(rel)}\\,\\% $\\pm$ {100 * sd:.1f}\\,\\%")
        rows.append(f"{SHORT[c]} & " + " & ".join(cells) + r" \\")
        if c == "PI" and len(A.sel("B1N")):
            # The plan tuned at nominal demand, applied unchanged at every level.
            cells = []
            for d in dms:
                rel, sd, _ = (_rel_sd("PI", d) if d == 1.0
                              else _rel_sd("PI-nominal", d, exp="B1N", ref_exp="B1"))
                cells.append(f"{_pct(rel)}\\,\\% $\\pm$ {100 * sd:.1f}\\,\\%")
            rows.append(r"PI tuned at $1.0\times$ & " + " & ".join(cells) + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[ht!]
\centering
\caption{{System cost of each benchmark relative to AIF at four demand levels (\%, mean
$\pm$ standard deviation of the paired difference over {n} seeds; positive: AIF is
cheaper). The first row gives the cost of AIF. $^{{*}}$Re-tuned at
every demand level on five separate seeds (\ref{{appendix:benchmark_params}}); ``PI tuned at
$1.0\times$'' applies the plan tuned at nominal demand unchanged at every level. Abbreviations as in
Table~\ref{{tab:controller_metrics}}.}}
\label{{tab:controller_demand}}
\small
\begin{{tabular}}{{@{{}}l{"r" * len(dms)}@{{}}}}
\toprule
Demand & {head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def tab_tuned() -> str:
    tuned = A.chosen()["tuned"]
    dms = [d for d in PAPER_DEMANDS if f"{d:g}" in tuned]
    rows = []
    for d in dms:
        t = tuned[f"{d:g}"]
        sft = ", ".join(f"{x:.2f}" for x in t["SFT"])
        k = t["RF"]
        e = int(np.floor(np.log10(k)))
        mant = k / 10**e
        kl = rf"$10^{{{e}}}$" if np.isclose(mant, 1) else rf"${mant:g}\times10^{{{e}}}$"
        rows.append(rf"${d:.1f}\times$ & {sft} & {kl} & {int(t['RW'])} \\")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[ht!]
\centering
\caption{{Benchmark settings tuned at each demand level by minimising the mean steady-state
cost over five tuning seeds, separate from the ten seeds on which the comparison is
reported: the three splits of the perfect information baseline PI (minutes $0$--$100$,
$100$--$200$, $200$--$300$; splits from $0.10$ to $0.75$, coordinate descent from two
starting plans, refined to $0.01$, with the best constant split and the plans found at the
other demand levels as further candidates; equal splits mean that a constant plan was best), the gain of RF (grid $2.5\times10^{{-4}}$--$8\times10^{{-3}}$, doubling) and the arrival
window of RW (grid $5$--$30$\,min; $5$\,min is one simulation step, the shortest possible
window).}}
\label{{tab:tuned_params}}
\small
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
Demand & PI $\bar\phi_{{2,1}},\bar\phi_{{2,2}},\bar\phi_{{2,3}}$ & RF $k_L$ (veh$^{{-1}}$) & RW $W$ (min) \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def tab_sameday() -> str:
    dms = [d for d in PAPER_DEMANDS if d in set(A.sel("B1S").demand)]
    n = len(A.sel("B1S", ctrl="AIF", demand=1.0))
    rows = []
    for d in dms:
        aif = A.sel("B1S", ctrl="AIF", demand=d).SC
        ac = A.sel("B1S", ctrl="AC", demand=d).SC
        rel_s, _, w_s = _rel_sd("AC", d, "B1S")
        rel_p, _, w_p = _rel_sd("AC", d, "B1")
        rows.append(rf"${d:.1f}\times$ & {_thou(aif.mean())} $\pm$ {_thou(aif.std(ddof=1))} & "
                    rf"{_thou(ac.mean())} $\pm$ {_thou(ac.std(ddof=1))} & "
                    rf"{_pct(rel_s)}\,({w_s}) & {_pct(rel_p)}\,({w_p}) \\")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[ht!]
\centering
\caption{{AC and AIF when both know the same day's planned inflows (same-day forecast)
instead of forecasting from the previous day: steady-state cost (mean $\pm$ standard
deviation over {n} seeds) and the cost of AC relative to AIF (\%), with the number of seeds in
which AIF is cheaper, under each forecast.}}
\label{{tab:sameday}}
\small
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Same-day forecast: cost (veh-min)}} & \multicolumn{{2}}{{c}}{{AC vs AIF}} \\
\cmidrule(lr){{2-3}}\cmidrule(l){{4-5}}
Demand & AIF & AC & same-day & previous-day \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    A.QUICK = a.quick
    out = OUT / "quick" if a.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("tab_controller_metrics", tab_metrics),
                     ("tab_controller_demand", tab_demand),
                     ("tab_tuned_params", tab_tuned), ("tab_sameday", tab_sameday)):
        (out / f"{name}.tex").write_text(fn())
        print("wrote", out / f"{name}.tex")


if __name__ == "__main__":
    main()
