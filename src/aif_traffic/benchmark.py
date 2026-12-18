"""The controller benchmark of the paper (Section 5.5) as controller specs.

The live benchmark notebook (``notebooks/04_benchmark_controllers.py``) runs any
subset of the paper's ten controllers on one seed. The roster and the settings
mirror the cached multi-seed runner in ``experiments/`` (``run_experiments.roster``
and ``lib._controller``):

* **FT1, FT2, FT3**: constant fixed-time plans with A--B split 0.45, 0.28, 0.65;
* **PI***: the perfect information baseline, the best constant or three-block
  fixed-time plan, chosen by simulating every candidate plan with the true demand
  and the travellers' responses (it replays the same situation, which no
  deployable controller can do), so it is a reference, not a benchmark to deploy;
* **RF** (paper gain ``k_L = 1e-3``) and **RF*** (tuned gain);
* **MP**: cycle-based max pressure (Anderson et al., 2018);
* **RW***: real-time Webster, the demand-based rule of Kouvelas et al. (2011),
  with a tuned arrival window;
* **AC** and **AIF**.

Starred settings were tuned per demand level on separate seeds; the tuned values
are read from ``experiments/results/chosen.json`` when the repository is
available and otherwise from :data:`TUNED_FALLBACK`, a copy of the same values.
"""

from __future__ import annotations

import json
from pathlib import Path

# Canonical order (matches ``plotting.palette.CTRL_ORDER``).
ROSTER: tuple[str, ...] = (
    "fixed_time", "fixed_time_028", "fixed_time_065", "perfect_info",
    "reactive", "reactive_tuned", "max_pressure", "webster", "anticipatory", "aif",
)
# The seven controllers the paper plots (FT2, FT3 and the paper-gain RF are in
# its tables only).
PAPER_FIGURE_SET: tuple[str, ...] = (
    "fixed_time", "perfect_info", "reactive_tuned", "max_pressure", "webster",
    "anticipatory", "aif",
)
# The reference of the paper's benchmark tables.
REFERENCE = "perfect_info"
# Absolute A--B green split of each constant fixed-time plan.
FIXED_TIME_PHI2: dict[str, float] = {
    "fixed_time": 0.45, "fixed_time_028": 0.28, "fixed_time_065": 0.65,
}
# Controllers that receive the inflow forecast; the others measure or ignore it.
MODEL_BASED: tuple[str, ...] = ("anticipatory", "aif")
# Paper reactive-feedback gain (RF).
RF_PAPER_GAIN = 1.0e-3
# Controller names used by the multi-seed runner in ``experiments/``.
EXPERIMENT_NAMES: dict[str, str] = {
    "FT-paper": "fixed_time", "FT-0.28": "fixed_time_028", "FT-0.65": "fixed_time_065",
    "PI": "perfect_info", "RF-paper": "reactive", "RF-tuned": "reactive_tuned",
    "MP": "max_pressure", "RW-tuned": "webster", "AC": "anticipatory", "AIF": "aif",
}

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
TUNED_FILE = EXPERIMENTS_DIR / "results" / "chosen.json"

# Settings tuned at each demand level (five tuning seeds): PI plan (splits for
# minutes 0-100, 100-200, 200-300), RF gain and RW window [min]. A copy of
# ``chosen.json["tuned"]``, used when that file is not shipped (pinned by a test).
TUNED_FALLBACK: dict[str, dict] = {
    "0.8": {"SFT": [0.38, 0.14, 0.38], "RF": 0.004, "RW": 5},
    "1": {"SFT": [0.29, 0.13, 0.28], "RF": 0.004, "RW": 5},
    "1.2": {"SFT": [0.22, 0.10, 0.10], "RF": 0.004, "RW": 5},
    "1.4": {"SFT": [0.10, 0.10, 0.10], "RF": 0.004, "RW": 5},
    "1.6": {"SFT": [0.10, 0.10, 0.10], "RF": 0.004, "RW": 5},
}


def tuned_table() -> dict[str, dict]:
    """The tuned settings per demand level (keys ``"0.8"``, ``"1"``, ...)."""
    try:
        return json.loads(TUNED_FILE.read_text())["tuned"]
    except (OSError, KeyError, ValueError):
        return TUNED_FALLBACK


def tuned_settings(demand_scale: float) -> tuple[float, dict]:
    """The tuned level nearest ``demand_scale`` and its settings."""
    table = tuned_table()
    level = min((float(k) for k in table),
                key=lambda x: (round(abs(x - float(demand_scale)), 6), x))
    return level, table[f"{level:g}"]


def is_constant_plan(key: str) -> bool:
    """True for the constant fixed-time plans FT1--FT3."""
    return key in FIXED_TIME_PHI2


def benchmark_specs(keys, *, demand_scale: float = 1.0, phi_sat: float = 0.9,
                    control_interval_min: int = 10, k_L: float = RF_PAPER_GAIN,
                    aif_spec=None, ac_spec=None) -> dict:
    """Controller specs for ``keys`` (a subset of :data:`ROSTER`), in roster order.

    PI*, RF* and RW* take the settings tuned at the level nearest ``demand_scale``;
    ``k_L`` is the gain of the untuned RF; ``aif_spec`` / ``ac_spec`` override
    the default AIF / AC specs (their control interval is set here)."""
    from dataclasses import replace

    from .parameters import (
        AIFControllerSpec, AnticipatoryControllerSpec, FixedTimeControllerSpec,
        MaxPressureControllerSpec, ReactiveControllerSpec,
        TimeOfDayFixedTimeControllerSpec, WebsterAdaptiveControllerSpec,
    )

    unknown = set(keys) - set(ROSTER)
    if unknown:
        raise KeyError(f"unknown benchmark controller(s): {sorted(unknown)}")
    ci = int(control_interval_min)
    _, t = tuned_settings(demand_scale)
    out = {}
    for key in [k for k in ROSTER if k in set(keys)]:
        if key in FIXED_TIME_PHI2:
            spec = FixedTimeControllerSpec(phi2_frac=FIXED_TIME_PHI2[key] / float(phi_sat),
                                           control_interval_min=ci)
        elif key == "perfect_info":
            spec = TimeOfDayFixedTimeControllerSpec(
                phi2=tuple(float(x) for x in t["SFT"]), control_interval_min=ci)
        elif key == "reactive":
            spec = ReactiveControllerSpec(k_L=float(k_L), control_interval_min=ci)
        elif key == "reactive_tuned":
            spec = ReactiveControllerSpec(k_L=float(t["RF"]), control_interval_min=ci)
        elif key == "max_pressure":
            spec = MaxPressureControllerSpec(mode="bangbang", feedback="interval_mean",
                                             control_interval_min=ci)
        elif key == "webster":
            spec = WebsterAdaptiveControllerSpec(window_min=int(t["RW"]), include_queue=False,
                                                 fallback="equal", control_interval_min=ci)
        elif key == "anticipatory":
            spec = replace(ac_spec or AnticipatoryControllerSpec(), control_interval_min=ci)
        else:  # aif
            spec = replace(aif_spec or AIFControllerSpec(), control_interval_min=ci)
        out[key] = spec
    return out


def paper_benchmark_tables(experiments_dir: Path | str = EXPERIMENTS_DIR):
    """Tables 5 and 6 of the paper as DataFrames, from the committed ten-seed
    summaries (``experiments/results/summary.csv``).

    Reuses ``experiments/analysis.py`` and ``experiments/paper_tables.py``: the
    nominal-demand metrics (``analysis.b1_table``) and the seed-paired cost
    difference relative to the perfect information baseline
    (``paper_tables._rel_sd``). Returns ``(nominal, by_demand)`` or raises if the
    experiment scripts or summaries are not available."""
    import sys

    import pandas as pd

    from .plotting.palette import controller_label

    d = str(Path(experiments_dir))
    if d not in sys.path:
        sys.path.insert(0, d)
    import analysis as A  # noqa: PLC0415
    import paper_tables as T  # noqa: PLC0415

    ref = T.REF
    b = A.b1_table(1.0).set_index("ctrl")
    order = [ref] + [c for c in A.CTRL_ORDER if c in b.index and c not in (ref, "AIF")] + ["AIF"]
    rows = []
    for c in order:
        r = b.loc[c]
        # PI* is the reference: a dash rather than an empty (NaN) cell.
        rel = "—" if c == ref else f"{100 * T._rel_sd(c, 1.0)[0]:.1f}"
        rows.append({
            "controller": controller_label(EXPERIMENT_NAMES.get(c, c)),
            "cost [veh-min]": round(float(r.SC)),
            "cost SD across seeds": round(float(r.SC_seed_sd)),
            "vs PI [%]": rel,
            "day-to-day cost SD": round(float(r.SC_sd)),
            "peak queue [veh]": round(float(r.peak_queue)),
            "peak L6 [veh]": round(float(r.peak_L6)),
            "sum |dphi2|": float(r.dphi),
        })
    nominal = pd.DataFrame(rows)

    present = set(A.sel("B1").ctrl)
    dms = [x for x in T.PAPER_DEMANDS if x in set(A.sel("B1").demand)]
    cols = [f"x{x:g}" for x in dms]
    rows = [{"controller": "PI* cost [veh-min]",
             **{col: f"{A.sel('B1', ctrl=ref, demand=x).SC.mean():,.0f}"
                for col, x in zip(cols, dms)}}]
    for c in [c for c in A.CTRL_ORDER if c != ref and c in present]:
        cells = {}
        for col, x in zip(cols, dms):
            m, s, _ = T._rel_sd(c, x)
            cells[col] = f"{100 * m:+.1f} ± {100 * s:.1f}"
        rows.append({"controller": controller_label(EXPERIMENT_NAMES.get(c, c)), **cells})
    return nominal, pd.DataFrame(rows)
