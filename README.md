# Active Inference for Adaptive Traffic Management

Companion code for the paper

> **Active Inference for Adaptive Traffic Management: A Unified Framework for Route Choice and
> Signal Control**
> Xue Yao, Dmitry Bagaev, Yanan Xin, J.W.C. van Lint, Bert de Vries, Serge P. Hoogendoorn
> *Submitted to Transportation Research Part C.*

The paper models travellers and a traffic signal controller as instances of the *same* Active
Inference agent template, differing only in what their latent states represent, what they prefer, and
the timescale on which they act. Coordination is not imposed by a shared objective or a central
planner; it emerges from each agent repeatedly minimising its own free energy.

**Interactive version:** <https://aif-controller.experiments.bvdmitri.me/>: the notebooks served as a
read-only web app, with hyperparameters exposed as sliders and the simulation re-running live. No
installation needed.

## Quickstart

```bash
uv sync --extra dev
uv pip install -e .

uv run --extra dev pytest tests/ -q          # contract tests
uv run python scripts/smoke_notebooks.py     # headless pipeline smoke (10 smokes)
uv run marimo edit notebooks/00_introduction.py
```

Inference is closed-form and deterministic, so a given configuration and seed reproduces exactly.

## A first experiment

Why the Active Inference controller and not a simpler one? Run all four controllers on the same
network and compare what they cost. This is a deliberately reduced scale so it finishes in seconds:

```python
from dataclasses import replace
from aif_traffic.parameters import (
    Params, SimParams, PopulationParams, CohortSpec,
    FixedTimeControllerSpec, ReactiveControllerSpec,
    AnticipatoryControllerSpec, AIFControllerSpec,
)
from aif_traffic.simulator import run_experiment

controllers = {
    "fixed-time":     FixedTimeControllerSpec(),
    "reactive":       ReactiveControllerSpec(),
    "anticipatory":   AnticipatoryControllerSpec(),
    "active-inference": AIFControllerSpec(),
}

for name, spec in controllers.items():
    params = replace(
        Params.default(),
        sim=SimParams(days=20, burn_in=0, seed=42),
        population=PopulationParams(cohorts=(CohortSpec(n_agents=400),)),
        controller=spec,
    ).with_stationary(True)

    result = run_experiment(params, seeds=[42])
    daily_cost = result.step.groupby("day")["SC"].first()
    print(f"{name:>17}: {daily_cost.tail(5).mean():>9,.0f} veh-min")
```

```
       fixed-time:   226,839 veh-min
         reactive:    93,494 veh-min
     anticipatory:    60,812 veh-min
 active-inference:    59,078 veh-min
```

Fixed-time control with the default even split cannot serve the peak. Reactive feedback reacts to the
queue it already has. The anticipatory controller predicts ahead but optimises a single point estimate
of the split, so it chatters between near-equivalent settings; the Active Inference controller
propagates a full belief over the within-day queue trajectory and settles. At full paper scale (90
days, 2000 travellers) the same ordering holds and the last two separate further (see
`notebooks/04_benchmark_controllers.py`).

This ordering is for these four controllers only. The paper also reports a perfect information
baseline: the best constant or three-period fixed-time plan, tuned with knowledge of the demand. It
costs 1 to 10% less than the Active Inference controller (8% at nominal demand), because it can hold
the corner solution of sending the A–B traffic over the bypass, which never congests in this network.
Among the adaptive controllers the Active Inference controller is the cheapest at every demand level.
The baseline, max pressure and real-time Webster are compared over ten seeds in `experiments/` (see
[Reproducing the paper](#reproducing-the-paper)).

### A caution on information results

The information-communication results depend on the configuration, so compare settings over several
seeds rather than one run. Relaying realised queue lengths (CG) raises the system cost consistently: in
the paper configuration (90 days, 2000 travellers) and in the reduced one (45 days, 800 travellers) it
is costlier than no extra information in every one of ten seeds. The effect of relaying the green
split (SN) is setting-dependent: it lowers the cost in the reduced configuration and when the
controller forecasts from the same day's inflows, but is neutral in the paper configuration when the
controller forecasts from the previous day. `experiments/run_experiments.py` (phase I) runs these
comparisons.

## The model

* **Network**: a signalised intersection with a bypass (links 1–7). A–B travellers choose between the
  intersection route `alpha` (1-2-3-4) and the bypass `beta` (1-5-4); a competing C–D stream `gamma`
  (6-7) shares the junction. Links 2 (A–B) and 6 (C–D) are signalised, and their effective capacity is
  the controller's green-time split. Topology and link characteristics follow Taale (2008).
* **Traveller layer** (paper Section 4.2): decentralised AIF agents, each with a closed-form Gaussian
  belief over `(F, C, L, phi)` per route and Expected Free Energy route choice over predicted travel
  time. A traveller observes only the route it takes, so beliefs about the alternative go stale.
* **Controller layer** (paper Section 4.3): a pluggable family behind one interface
  (`src/aif_traffic/control/`): `fixed_time`, `time_of_day`, `reactive`, `max_pressure` (cycle-based,
  Anderson et al. 2018), `webster_adaptive` (real-time Webster, Kouvelas et al. 2011), `anticipatory`,
  and `aif`. The AIF controller
  infers the whole within-day queue *trajectory* and scores candidate splits by expected free energy.
* **Information relay** (paper Section 4.4): `src/aif_traffic/communication.py` relays the realised
  conditions of the route a traveller did *not* take, as queue lengths (CG), the green split (SN), or
  both, folded into the end-of-day belief update. With live congestion (LC) every traveller instead
  sees the current queues of both routes just before departing, for that day's choice only.

> **Scope note.** The codebase also contains a second, richer channel in which the controller shares
> its *beliefs* rather than observations, gated by a `compliance_fraction` per cohort
> (`build_belief_broadcast`, `BeliefSignal`). That channel and its experiment were **removed from the
> paper**; they are kept here because they work and may be of independent interest. Nothing reported
> in the manuscript uses them.

## Reproducing the paper

```bash
uv run python scripts/export_paper_figures.py            # full paper scale -> paper_figures/
uv run python scripts/export_paper_figures.py --quick    # fast reduced-scale check
```

This writes vector PDFs and an `INDEX.md` into `paper_figures/`; the PDFs drop straight into the LaTeX
`\includegraphics`. The full-scale run takes on the order of tens of minutes.

| Paper item | Produced by |
|---|---|
| Fig. 3 day-to-day learning profiles | `notebooks/01_coordination_mechanism.py` |
| Fig. 4 within-day coupled profiles | `scripts/export_paper_figures.py` (export-only) |
| Fig. 5 belief uncertainty by setting (BL, CG, SN, CG+SN, LC) | `scripts/export_paper_figures.py` (also in `notebooks/02_information_communication.py`) |
| Fig. 6 queue `L2` heatmaps by setting (BL, CG, SN, CG+SN, LC) | `scripts/export_paper_figures.py` (export-only) |
| Fig. 7 system cost by setting (ten seeds) | `experiments/paper_figures.py` |
| Figs. 8–9 robustness to demand | `notebooks/03_varying_demand.py` |
| Figs. 10–12 controller comparison | `experiments/paper_figures.py` |
| Table 3 belief-level mechanism (ten seeds) | `experiments/results/summary.csv` (I6 runs) |
| Table 5 controller metrics | `experiments/paper_tables.py` |
| Table 6 cost relative to the perfect information baseline by demand level | `experiments/paper_tables.py` |
| Tables B.2–B.3 tuned benchmark settings, same-day forecast | `experiments/paper_tables.py` |
| Table A.1 hyperparameters | `src/aif_traffic/parameters.py` (the single source of truth) |
| Not in the paper: tuned PI plans in isolation, plan transfer across demand levels, live plan search | `notebooks_extra/perfect_information.py` (exploratory; to be folded into `04_benchmark_controllers`) |

The controller comparison (Figs. 10–12, Tables 5, 6, B.2 and B.3) is computed by the cached
multi-seed runner in `experiments/`: ten evaluation seeds (42–51), every free benchmark parameter tuned
at each demand level on five separate seeds (100–104), and AC and AIF forecasting from the previous
day's inflows. The run summaries are committed, so the tables rebuild without re-running; the figures
need the per-run cache, which the runner writes to `experiments/results/runs/`:

```bash
uv run python experiments/run_experiments.py              # all runs (cached per run; hours)
uv run python experiments/paper_tables.py                 # Tables 5, 6, B.2, B.3 -> experiments/paper/
uv run python experiments/paper_figures.py                # Figs. 7, 10-12 -> experiments/paper/
```

Notebooks follow the paper's Section 5: `00_introduction`, `01_coordination_mechanism` (5.2),
`02_information_communication` (5.3), `03_varying_demand` (5.4) and `04_benchmark_controllers` (5.5).
`notebooks_extra/perfect_information` goes beyond the paper and is not in the menu. It shows the stored PI plans
(`experiments/results/chosen.json`) and runs PI against AIF at one demand level. It also runs a plan
tuned at one demand level at another, and repeats a reduced version of the plan search live
(`src/aif_traffic/pi_tuning.py`: one tuning seed and a separate evaluation seed, one start, a 0.05 or
0.10 grid, no 0.01 refinement and no cross-demand candidates). The plan transfer and the live search are exploratory; the paper reports
neither.

## Layout

```
src/aif_traffic/
  parameters.py     frozen dataclasses (network table, signal, controller specs, comm)
  network.py        incidence, queue dynamics, signal capacities, within-day loop
  demand.py         A--B and C--D shifted-sine demand
  inference/        traveller AIF: closed-form smoother (filter.py) + EFE (efe.py)
  control/          pluggable controllers + build_controller()
  communication.py  controller -> traveller relay
  simulator.py      coupled two-layer day loop + run_experiment()
  plotting/         pure Figure-returning helpers
notebooks/          00_introduction + experiment notebooks
scripts/            export_paper_figures.py, smoke_notebooks.py, usage_summary.py
experiments/        multi-seed runner, result summaries, controller-comparison tables and figures
tests/              pytest contract + behavioural characterization tests
```

## Figure styles

Plotting has two styles, switched centrally via `aif_traffic.plotting.apply_style(name)` (the single
style seam, in `plotting/style.py`):

- **`"marimo"`** (default): the on-screen notebook look, figures widened to the content column.
- **`"paper"`**: publication style (Elsevier `elsarticle` 3p, ~6.72 in text width, vector PDF,
  colourblind- and greyscale-safe palette). The same chart functions render in either style with no
  per-chart edits.

## Serving the notebooks

`docker compose up -d --build` serves every notebook read-only (`marimo run`) on port 2719. The
served notebooks log anonymous usage: one line when a notebook session opens and one when each run
starts and finishes, with the time (UTC), the notebook, the run's main settings and its duration. A
visitor appears only as a random per-session tag, the browser and OS family, and the country code
if the proxy in front of the server sends one; no IP addresses are recorded. The lines appear in
`docker compose logs` with the prefix `[usage]` and are appended to `usage-logs/usage-YYYY-MM.jsonl`;
`python3 scripts/usage_summary.py usage-logs/` prints sessions and runs per day.

## Tests

```bash
uv run --extra dev pytest tests/ -q            # fast contract tests
uv run --extra dev pytest --runslow -s         # full-scale behavioural characterization
```

The `--runslow` suite is the interesting one for readers of the paper: it asserts the reported
mechanisms rather than just the plumbing. `test_relaying_queue_lengths_backfires` pins the whole
causal chain behind the Experiment-3 result, and `test_peak_demand_queue_dip_is_route_diversion`
establishes that the intersection queue is low at the peak *because* travellers avoid it. Both print a
narrated summary with `-s`.

Per-push CI (`.github/workflows/ci.yml`) runs the fast tests and the notebook smoke.
`paper-figures.yml` (manual dispatch and version tags) renders the paper figures and uploads
`paper_figures/` as a downloadable artifact. The `--runslow` suite is not run in CI.

## Citation

```bibtex
@article{yao2026active,
  title  = {Active Inference for Adaptive Traffic Management: A Unified Framework
            for Route Choice and Signal Control},
  author = {Yao, Xue and Bagaev, Dmitry and Xin, Yanan and van Lint, J.W.C.
            and de Vries, Bert and Hoogendoorn, Serge P.},
  note   = {Submitted to Transportation Research Part C},
  year   = {2026}
}
```

## License

MIT; see [LICENSE](LICENSE).
