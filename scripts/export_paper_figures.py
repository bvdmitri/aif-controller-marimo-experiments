"""Render every figure of the paper that the code produces, in the paper style,
as vector PDFs under the file names the manuscript uses.

One command writes all of them to ``paper_figures/``, ready to drop into the
LaTeX ``pictures/`` folder::

    uv run python scripts/export_paper_figures.py            # paper figures, a few minutes
    uv run python scripts/export_paper_figures.py --rerun    # also re-run Sections 5.3 and 5.5
    uv run python scripts/export_paper_figures.py --quick    # fast smoke check, not results
    uv run python scripts/export_paper_figures.py --out DIR

* Figures 3, 4, 7 and 8 (Sections 5.2 and 5.4) are simulated here: one AIF run
  and one run per demand level, seed 42, at the notebook defaults.
* Figures 5 and 6 (Section 5.3) come from ``experiments/communication_xyupd.py``
  and Figures 9, 10 and D.1 (Section 5.5 and Appendix D) from
  ``experiments/controllers_xyupd.py``. By default they are drawn from the
  committed ten-seed data in ``experiments/paper/``; ``--rerun`` recomputes that
  data from the simulations first (cached per run in
  ``experiments/results/runs/``; about 190 runs when the cache is empty).

Figures 1 (network) and 2 (the two-layer model, TikZ) are drawings and are not
generated. ``INDEX.md`` in the output folder lists the files.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from aif_traffic import plotting as pl  # noqa: E402
from aif_traffic.parameters import (  # noqa: E402
    AIFControllerSpec,
    CohortSpec,
    DemandParams,
    Params,
    PopulationParams,
    SimParams,
)
from aif_traffic.simulator import run_experiment  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO / "experiments"

# --- experiment configuration ----------------------------------------------
SEED = 42
DEMAND_SCALES = (0.8, 1.0, 1.2, 1.4)

# Every generated figure of the paper: (figure, file, what it shows, producer).
FIGURES = [
    ("3", "across_day_profile.pdf", "day-to-day learning profiles", "scripts/export_paper_figures.py"),
    ("4", "within_day_profile.pdf", "within-day coupled profiles (last day)", "scripts/export_paper_figures.py"),
    ("5", "communication_cost_xyupd_1-4.pdf",
     "belief uncertainty and system cost by information setting (ten seeds)",
     "experiments/communication_xyupd.py"),
    ("6", "vary_observation_info_b_xyupd.pdf", "queue L2 heatmaps by information setting",
     "experiments/communication_xyupd.py"),
    ("7", "robustness_within_day_demand.pdf", "within-day adaptation by demand level",
     "scripts/export_paper_figures.py"),
    ("8", "robustness_across_day_demand.pdf", "day-to-day learning by demand level",
     "scripts/export_paper_figures.py"),
    ("9", "controller_comparison_AIF20_xyupd.pdf", "daily system cost by controller (ten seeds)",
     "experiments/controllers_xyupd.py"),
    ("10", "green_split_controllers_AIF20_xyupd.pdf", "green split heatmaps by controller",
     "experiments/controllers_xyupd.py"),
    ("D.1", "within_day_queue_controllers_only_xyupd.pdf",
     "last-day queues by controller and demand level", "experiments/controllers_xyupd.py"),
]


def _cfg(quick: bool) -> dict:
    """Scale knobs: real paper scale, or a fast subset for local/CI smoke."""
    if quick:
        return {"days": 10, "n_agents": 80}
    return {"days": 90, "n_agents": 2000}


def _profile_day(cfg: dict) -> int:
    """The single day the paper's within-day figures inspect: the last recorded
    day, matching the notebooks' ``day_sel`` default (``max(days-1, 0)``)."""
    return max(cfg["days"] - 1, 0)


def _base(cfg: dict, *, controller=None) -> Params:
    """An experiment at the notebook gold defaults (medium measurement noise,
    stationary continuous filtering) at the given scale; reproducible via the
    fixed seed. The noise regime and toggles are inherited from ``Params.default``
    (which already encodes the notebook ``"medium"`` regime), so the exported
    figures match what the notebooks render with their defaults."""
    return replace(
        Params.default(),
        sim=SimParams(days=cfg["days"], burn_in=0, seed=SEED),
        population=PopulationParams(
            cohorts=(CohortSpec(n_agents=cfg["n_agents"]),)),
        controller=controller if controller is not None else AIFControllerSpec(),
    ).with_stationary(True)


def _demand_scaled(p: Params, scale: float) -> Params:
    """Scale the peak A--B and C--D demand by ``scale`` (Experiment 5), the way
    the notebooks apply the ``demand_scale`` control: reset to the default
    ``DemandParams`` then multiply the two maxima."""
    base = DemandParams()
    return replace(p, demand=replace(
        base, d_AB_max=base.d_AB_max * scale, d_CD_max=base.d_CD_max * scale))


# --- Sections 5.2 and 5.4 ---------------------------------------------------
def export_simulated(out_dir: Path, cfg: dict) -> list[str]:
    """Figures 3, 4, 7 and 8: one AIF run, and one run per demand level."""
    pl.apply_style("paper")
    day = _profile_day(cfg)
    p1 = _base(cfg)
    r1 = run_experiment(p1, seeds=[SEED], snapshot_days=range(cfg["days"]))
    by_demand = {f"{s:g}x": run_experiment(_demand_scaled(_base(cfg), s), seeds=[SEED])
                 for s in DEMAND_SCALES}
    figures = {
        "across_day_profile": lambda: pl.plot_co_adaptation(r1.step, r1.controller),
        "within_day_profile": lambda: pl.plot_within_day_profile(
            r1.step, r1.snapshots, p1, day=day),
        "robustness_within_day_demand": lambda: pl.plot_within_day_by_demand(
            by_demand, day=day),
        "robustness_across_day_demand": lambda: pl.plot_across_day_by_demand(by_demand),
    }
    written = []
    for stem, render in figures.items():
        fig = render()
        fig.savefig(out_dir / f"{stem}.pdf", format="pdf")
        plt.close(fig)
        written.append(f"{stem}.pdf")
        print(f"  wrote {stem}.pdf")
    return written


# --- Sections 5.3 and 5.5 ---------------------------------------------------
def export_ten_seed(out_dir: Path, *, rerun: bool, workers: int) -> None:
    """Figures 5, 6, 9, 10 and D.1 from the scripts in ``experiments/``."""
    if str(EXPERIMENTS) not in sys.path:
        sys.path.insert(0, str(EXPERIMENTS))
    import communication_xyupd  # noqa: PLC0415
    import controllers_xyupd  # noqa: PLC0415

    communication_xyupd.make_figures(out_dir, rerun=rerun, workers=workers)
    controllers_xyupd.make_figures(out_dir, rerun=rerun, workers=workers)
    plt.rcdefaults()


def export_all(out_dir: Path, *, quick: bool = False, rerun: bool = False,
               workers: int = 12) -> list[str]:
    """Write every generated paper figure and ``INDEX.md`` into ``out_dir``.

    ``quick`` simulates Figures 3, 4, 7 and 8 at a reduced scale (a smoke check,
    not results); Figures 5, 6, 9, 10 and D.1 still come from the saved data.
    Returns the written PDF file names.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _cfg(quick)
    print(f"[export] paper figures | config={cfg} | seed={SEED} | rerun={rerun}")
    export_simulated(out_dir, cfg)
    export_ten_seed(out_dir, rerun=rerun and not quick, workers=workers)

    lines = ["# Paper figures", "",
             "Written by `uv run python scripts/export_paper_figures.py` "
             f"(config: {cfg}, seed {SEED}). The file names are those the manuscript's "
             "`\\includegraphics` uses; Figures 1 and 2 are drawings.", "",
             "| Figure | File | Shows | Produced by |", "| --- | --- | --- | --- |"]
    lines += [f"| {n} | `{f}` | {what} | `{src}` |" for n, f, what, src in FIGURES]
    (out_dir / "INDEX.md").write_text("\n".join(lines) + "\n")
    written = [f for _, f, _, _ in FIGURES]
    missing = [f for f in written if not (out_dir / f).exists()]
    if missing:
        raise RuntimeError(f"figures not written: {missing}")
    print(f"[export] {len(written)} figures + INDEX.md -> {out_dir}")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Export the paper's figures.")
    ap.add_argument("--out", default=REPO / "paper_figures", type=Path,
                    help="output directory (default: paper_figures/)")
    ap.add_argument("--quick", action="store_true",
                    help="fast reduced-scale render for a local/CI smoke check")
    ap.add_argument("--rerun", action="store_true",
                    help="recompute the ten-seed data of Sections 5.3 and 5.5 from the "
                         "simulations (run cache) instead of reading the saved data")
    ap.add_argument("--workers", type=int, default=12,
                    help="parallel simulations for --rerun")
    args = ap.parse_args()
    export_all(args.out, quick=args.quick, rerun=args.rerun, workers=args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
