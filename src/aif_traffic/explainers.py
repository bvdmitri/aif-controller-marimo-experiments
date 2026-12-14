"""Simulation-mechanics explainers rendered at the end of simulation notebooks.

Centralised prose so the per-notebook "How the simulation actually works" cells
share one source of truth: a shared description of the coupled loop plus one
addendum per experiment notebook, kept in lockstep with the code paths they
describe.

Public API mirrors the IWAI companion repo:

* ``notebook_explainer(nb_id)``: full markdown for an end-of-notebook cell.
* ``explainer_pointer()``       : short top-of-notebook pointer.
* ``NOTEBOOK_IDS``              : the canonical set of simulation-notebook IDs.

Per-chart "how to read" guidance lives in one place too (CLAUDE.md hard rule):

* ``CHART_GUIDE``     : registry keyed by plotting-function name; each entry is
  ``{title, what, read, slider}`` (``slider`` in ``{None,"day","tod","day+tod"}``).
* ``NOTEBOOK_CHARTS`` : which charts each notebook shows, in display order.
* ``chart_caption(id)``-- short markdown rendered *next to* a figure (with a slider
  badge when the chart follows a day / time-of-day slider).
* ``charts_section(nb_id)``: the "How to read the charts" list appended to the
  end-of-notebook explainer, generated from the same registry so the two never drift.
"""

from __future__ import annotations

NOTEBOOK_IDS: tuple[str, ...] = (
    "coordination_mechanism",
    "controller_benchmark",
    "information_communication",
    "perfect_information",
    "robustness",
)


def explainer_pointer() -> str:
    return (
        "> **Implementation reference.** Scroll to *How the simulation actually "
        "works* at the end of this notebook for a concise spec of the coupled "
        "traveller and controller loop, against which the code can be verified."
    )




_SHARED = r"""
### How the simulation actually works

The network is a single signalised intersection with a bypass. Each **day** runs
in two stages.

1. **Route choice (once per day).** Every A--B traveller is an Active Inference
   agent that picks the intersection route $\alpha$ or the bypass $\beta$ by
   minimising expected free energy. The outcome it has preferences about is its
   predicted travel time $TT_r$. The pragmatic term is the divergence of that
   predicted travel time from a preference centred on the free-flow ideal; the
   epistemic term rewards resolving uncertainty in the belief (the IWAI
   rolling-window Gaussian smoother). Each route's latent is
   $(F, C, L, \phi)$: free-flow time, capacity, queue, and, extending the IWAI
   model, the **expected green split** $\phi$. On the signalised intersection
   route $C$ is the saturation flow and the effective capacity is $\phi\,C$, so
   $TT_\alpha = F + 60\,L/(\phi\,C)$; the bypass has no signal and keeps
   $TT_\beta = F + 60\,L/C$ with $\phi$ inert. The green split is observed
   *directly* only when the intersection is actually chosen (which is what
   separates $\phi$ from the saturation flow), and between observations it
   decays/widens like the other latents. The chosen shares set the route
   inflows; a competing C--D stream $\gamma$ is exogenous.

2. **Within-day control and queues.** Demand enters minute by minute. Every
   *control interval* the signal controller observes the junction queues and
   sets the green split $(\phi_2, \phi_6)$, held until the next decision. Link
   queues follow store-and-forward dynamics
   $L_\ell(t{+}1)=\max\!\big(0,\,L_\ell(t)+\tfrac{\Delta t}{60}\,[\,Q_\ell(t{-}N_\ell)-C_\ell(t)\,]\big)$,
   with the signalised capacities $C_2=\phi_2\bar C_2$, $C_6=\phi_6\bar C_6$.

At the end of the day travellers update their route beliefs from the realised
travel times. Across days the two layers co-adapt through the shared network.

**Stationary environment vs rolling window (default: stationary).** Both layers'
smoothers can run in two modes. With **"assume stationary environment"** on (the
default), they do *continuous filtering*: every observed day is kept (the window
spans the whole run), the prior is not re-widened, and beliefs simply accumulate
evidence, so posteriors **tighten monotonically toward convergence**. This suits a
fixed environment and removes the periodic cost spikes that appear when a rolling
window first drops its oldest day. Turning it **off** recovers the IWAI
**rolling-window** smoother, which keeps only the last *window* days and re-inflates
uncertainty on routes not seen recently, the right choice when the environment is
*non-stationary* (disruptions), at the cost of some forgetting-driven churn. While
stationary is on, the traveller/controller **window sliders have no effect**.

By default travellers also observe a *noisy* trip, a small measurement noise on
the realised travel time / queue / green split, and route choice is a finite
sample, so realised shares jitter day to day. Setting the **noise regime** to
*off* removes all of this (exact observations, deterministic route choice,
identical demand each day) for clean, reproducible convergence; the default is
*medium* (a realistic run is noisy).

**Controller$\to$traveller communication channels.** The controller has a
network-wide view and can share it in two distinct ways.

- *Extra observations* (CG / SN): travellers natively observe only the route
  they took. The controller relays the **true realised** route congestion
  $L_r$ (**CG**) and/or signal green split $\phi_r$ (**SN**) of the routes they
  did *not* take, folded into the end-of-day **belief update** for those routes
  (gated so first-hand experience stays authoritative). This reaches **every**
  traveller and works with **any** controller. The baseline (**BL**) relays
  nothing.
- *Live congestion* (LC): within the day, just before departing, every
  traveller sees the **current** queues of both routes, fuses them into a
  transient copy of its posterior and may re-choose its route. The live reading
  is never stored in the smoother, so it informs only that day's choice;
  **LC+SN** combines it with the relayed green split.
- *Controller-belief broadcast* (QB / SP, an exploratory option that is not part
  of the paper's experiments): the controller has its own
  *belief* (a probability distribution) about the upcoming day. Before
  travellers choose, it shares its forward-predicted queue belief
  $\mathcal N(\hat L,\widehat{\mathrm{var}})$ (**QB**) and/or its planned green
  split $\hat\phi$ (**SP**). A **compliant** traveller *fuses* that Gaussian into
  its own posterior (precision-weighted) to make the route decision; a
  non-compliant traveller uses only its own posterior. The fusion is
  **transient**; it shapes the choice but is never written back into the
  smoother. Requires an AIF controller (only it holds beliefs). At zero
  compliance every QB/SP setting collapses onto BL exactly.
"""

_CONTROLLER = r"""
### The Active Inference signal controller

The controller is the same kind of agent as the travellers, differing only in
its preferred observation, and, like them, it **learns with a rolling-window
Gaussian smoother**. Its latent is the **entire within-day queue trajectory** of
both signalised movements $(L_2(t), L_6(t))_t$ (one big state), which it estimates
from the per-interval queue observations over a window of the last few days, with
a full covariance capturing the temporal correlations. So the macro layer is one
big AIF agent and the micro layer is thousands of tiny ones, under the same
inference scheme. Within the day it acts at each control interval, using its
learned belief as the prior, and selects the split by minimising the expected
free energy

$$G(\phi)=\underbrace{\mathrm{KL}\!\big[q(o^c\mid\phi)\,\|\,\tilde p(o^c)\big]}_{\text{pragmatic (risk)}}
-\underbrace{\mathbb E\big[\mathrm{KL}(q(s^c\mid o^c,\phi)\,\|\,q(s^c\mid\phi))\big]}_{\text{epistemic (info gain)}},\qquad
\tilde p(o^c)=\mathcal N(\mathbf 0,\Sigma^c_{\mathrm{pref}}).$$

The only designed object is the preference $\tilde p(o^c)$ ("prefer empty
queues"); the *low and balanced* goal lives inside $\Sigma^c_{\mathrm{pref}}$
(extra precision $\omega$ along the **unit** capacity-normalised imbalance
direction, so $\omega$ is comparable to the isotropic precision and balance
genuinely matters), **not** in a hand-built cost. For each candidate split it
rolls the queue belief forward one control interval, scores the pragmatic risk,
subtracts the expected information gain, adds a smoothness prior on $\phi$, and
takes the most probable (MAP) split. The epistemic term is **live**: the
controller's detectors sample a movement more accurately the more green it
receives, so the predicted observation precision depends on the split and the
information gain pulls green toward the movement the controller is least certain
about. The travellers' exploration, by contrast, arises because a route is seen
only when chosen; both layers act under one expected-free-energy objective.

**Learning the observation noise (optional).** By default the queue
observation-noise SD $\sigma_{obs}$ is a fixed knob. With *learn observation
noise* on, it is instead **inferred**: a conjugate $\mathrm{Gamma}$ prior on the
precision $\tau=1/\sigma_{obs}^2$, fit by mean-field coordinate-ascent
variational Bayes inside the smoother (the controller learns one scale per
movement; each traveller learns one per observation channel). The split-dependent
structure is kept; only the magnitude is learned. The belief band below then
becomes *data-driven*, and the learned-noise chart shows how it settles over
days. (Off by default, so the fixed-noise model is unchanged.)

A per-chart "how to read" guide is appended automatically below (one entry per
figure shown in this notebook); it also flags which charts follow the day /
time-of-day inspection sliders.
"""

_COMPARISON = r"""
### The controllers in the benchmark

The same network and demand are run under the controllers of the paper's
benchmark (Section 5.5), swapping only `params.controller`
(`aif_traffic.benchmark.benchmark_specs`):

- **FT1, FT2, FT3** hold a constant split for the whole day, giving the A--B
  movement $\bar\phi_2 = 0.45$ (an even split of the usable green), $0.28$ and
  $0.65$; non-adaptive.
- **PI\*** (perfect information baseline) holds one split in each third of the
  day (minutes 0--100, 100--200, 200--300). The three splits are chosen by
  simulating every candidate plan with the true demand profile and the
  travellers' responses to it, i.e. by replaying the same situation over and
  over, which is not possible in practice. PI\* is therefore not a deployable
  controller but a reference for the lowest cost a fixed plan can attain; the
  paper's benchmark tables report every controller relative to it.
- **RF** (reactive, SCOOT-like) shifts green toward the longer queue each
  interval with the paper gain $k_L = 10^{-3}$; **RF\*** uses the gain tuned for
  the demand level.
- **MP** (cycle-based max pressure, Anderson et al. 2018) gives all green above
  the minimum to the movement with the higher pressure, computed from the mean
  queues over the previous interval.
- **RW\*** (real-time Webster, Kouvelas et al. 2011) splits green in proportion
  to the flow ratios measured over a past arrival window, tuned per demand level.
- **AC** (anticipatory, predictive) re-optimises each control interval: it
  grid-searches the constant split minimising predicted system cost over a
  rollout horizon from the current queues (receding horizon, point estimate).
- **AIF (proposed)** keeps a belief over the junction queues and minimises the
  Expected Free Energy (risk minus information gain) each control interval,
  the belief-propagated counterpart of the anticipatory controller.

Starred settings were tuned per demand level on separate seeds; the live run
uses the tuned level nearest the demand-scale slider. AC and AIF forecast their
inflows from the previous day's inflows by default, as in the paper's
benchmark; the forecast control switches them to the same day's planned
inflows. The other controllers do not forecast.

The *summary table* collects, per controller, mean cost (and, when PI\* runs,
its change relative to PI\*), day-to-day cost stability ($\mathrm{std}$ of
daily cost), mean signal variation, and mean peak queues. The two *paper* tables
at the end rebuild the paper's ten-seed results from the committed run
summaries. A per-chart "how to read" guide is appended automatically below.
"""

_COORDINATION = r"""
### Understanding the coordination mechanism

This experiment fixes the AIF controller and a single traveller population and
shows how the two layers **co-adapt** through the shared network, with no
external coordination signal. The within-day charts follow a representative day
after learning has converged: as demand rises the controller infers growing
queues on the signalised movements and reallocates green time, while travellers
shift between the intersection route $\alpha$ and the bypass $\beta$ in
response. The across-day charts trace the same coupling over the run: route
shares and the controller's green-split policy change rapidly during early
learning, then stabilise as both agent types build accurate beliefs, and the
total system cost and the controller's posterior uncertainty fall together.

Read the two views as one story: coordinated behaviour emerges from repeated
Active Inference belief updates between the travellers and the controller, not
from any centralised optimisation.
"""

_COMMUNICATION = r"""
### What information should travellers receive?

This experiment fixes the controller and a single traveller population, and
varies only **what travellers learn about the network**. The *communication
mechanism* dropdown selects which of two channels is swept.

**Extra observations (the default channel).** A traveller natively has only a
**partial view**: it observes the realised travel time / queue (and, on the
intersection, the green split) of the route it actually took that day, and learns
nothing first-hand about the other route. This channel relays the **true realised
values** of the routes the traveller did *not* take, folded into its end-of-day
belief update (its rolling-window smoother); the settings compared are:

- **BL (baseline)**: nothing relayed; each traveller keeps its partial view.
- **CG (route congestion)**: the realised route queue $L_r(d,t)$ of the
  non-chosen route is relayed.
- **SN (signal control)**: the realised green split $\phi_r(d,t)$ is relayed to
  travellers who did not take the intersection.
- **CG+SN**: both.
- **LC (live congestion)**: within the day, a traveller sees the *current*
  queues of both routes just before departing, fuses them into a transient copy
  of its posterior and may re-choose its route. Unlike CG and SN this
  information is not folded into the smoother, so it informs only that day's
  choice. **LC+SN** combines it with the relayed green split.

The relayed value is the day's true reading; the smoother folds it in with the
same observation variance the traveller uses for its own first-hand readings,
gated so it only informs the route the traveller did *not* take (its own
experience stays authoritative, no double counting). This channel reaches
**every** traveller and works with **any** controller (it does not require the
controller to hold beliefs); it simply lifts each traveller from a partial view
toward a fuller one.

**Belief sharing (the optional channel).** Instead of realised values, the AIF
controller can share its **own forward-predicted belief** before travellers
choose: its queue belief $\mathcal N(\hat L,\widehat{\mathrm{var}})$ (**QB**)
and/or its *planned* green split $\hat\phi$ (**SP**), settings BL/QB/SP/QB+SP. The
controller is itself **one big Active-Inference agent** whose latent is the whole
within-day queue trajectory, estimated by a rolling-window smoother; QB is that
**smoother posterior** (a genuine inference object, not a forward guess). A
*compliant* traveller **fuses** the shared Gaussian into its own posterior at
decision time (precision-weighted: a confident belief pulls harder); the fusion is
transient and never enters the traveller's smoother. Unlike extra observations,
this channel requires an AIF controller and reaches only compliant travellers; it
is studied at full compliance. The **Both** setting runs each channel alone and
combined.

A per-chart "how to read" guide is appended automatically below (one entry per
figure shown in this notebook), including which chart follows the inspect-day
slider.

A caveat the model makes explicit: both channels sharpen each traveller's
*private* travel-time anticipation, which drives behaviour toward the **user
equilibrium**; neither carries an externality/social term, so there is no
guarantee that fuller information alone reaches the lowest *system* cost. Better
anticipation can still help by reducing over-/under-reaction; read the
value-of-information question as empirical, not assumed.
"""

_ROBUSTNESS = r"""
### How do the coupled agents behave under different traffic demand?

This experiment fixes the AIF controller and re-runs the coupled system at
several **traffic-demand scales**,
multiplying the peak A--B and C--D demand by $\{0.8, 1.0, 1.2, 1.4\}$. It asks
whether the two-layer Active Inference framework keeps coordinating rather than
relying on a single fixed operating point as the network fills up.

Two views, one coloured line per demand scale:

* **Within-day.** At a representative day after learning, the intersection-route
  flow $Q_\alpha$, the bypass-route flow $Q_\beta$ and the controller's green
  split $\phi_2$ across the day. As the load grows, more travellers divert to the
  bypass at the peak while the controller allocates more green time to the
  congested approach; the two adapt together rather than independently.
* **Across-day.** The daily route share $P_\alpha$, the daily mean green split
  $\phi_2$, and the daily total system cost (with the controller's cost-belief SD
  on a right axis). Each load should re-settle to its own stable route split and
  signal policy, with cost and controller uncertainty falling together as before.

Settling here is an empirical observation for this network and the loads
tested, not a guarantee: the paper repeats the runs over ten seeds and a wider
range of demand (up to 1.6x) and reports the residual drift of the daily cost.

A per-chart "how to read" guide is appended automatically below.
"""

_PERFECT_INFO = r"""
### The perfect information plans

The perfect information baseline **PI\*** is a fixed-time plan with three
blocks: one A--B green split $\phi_2$ for minutes 0--100, one for 100--200 and
one for 200--300 (`aif_traffic.pi_tuning.pi_spec`). At each demand level from
0.8x to 1.6x the paper searched for the plan with the lowest steady-state system
cost (mean daily cost over the last 30 of 90 days). Each candidate plan was
scored by simulating the same days with that plan, with the true demand and the
travellers' responses to the plan. A deployed controller has neither in advance,
so PI\* is a reference for the lowest cost a fixed plan reaches at a known
demand level, not a controller to deploy. The stored plans are read from
`experiments/results/chosen.json` (`aif_traffic.benchmark.tuned_table`).

**Plan search in the paper.** Coordinate descent over the three splits: the
best constant split first, then one period at a time on a grid from 0.10 to 0.75
in steps of 0.05, from two starting plans, followed by a refinement in steps of
0.01. The plans found at the other demand levels are also tried at each level.
Candidates are scored on five tuning seeds (100 to 104) of 90 days with 2000
travellers; the benchmark then compares the tuned plans on ten other seeds.

**Tune now.** The live search keeps the coarse stage from one start: every
constant split on the grid, then passes over the three periods (the full grid
in the first pass, the two grid values on each side of the current split after
that) until a pass changes nothing, at most three passes. It scores each plan on
a tuning seed (default 100) with the notebook's days and travellers. The best
constant split, the live plan and the stored plan are then compared on the
evaluation seed (the seed under *Simulation*), which the search has not seen;
with equal seeds the comparison is in sample. On the public server the grid step
is 0.10 and the search stops after two passes.

**Plan transfer (exploratory, not part of the paper).** A plan tuned at one
demand level is run at another (the test demand), next to the plan tuned at the
test demand and the AIF controller, all on the same seed. The change in
steady-state cost is day-paired over the last 30 days, so its confidence
interval reflects day-to-day variation within one run, not variation across
seeds.

A per-chart "how to read" guide is appended automatically below.
"""

_ADDENDA: dict[str, str] = {
    "coordination_mechanism": _CONTROLLER + "\n" + _COORDINATION,
    "controller_benchmark": _COMPARISON,
    "information_communication": _CONTROLLER + "\n" + _COMMUNICATION,
    "perfect_information": _PERFECT_INFO,
    "robustness": _CONTROLLER + "\n" + _ROBUSTNESS,
}


def notebook_explainer(nb_id: str) -> str:
    if nb_id not in NOTEBOOK_IDS:
        raise KeyError(
            f"Unknown notebook id {nb_id!r}. Known ids: {NOTEBOOK_IDS}. "
            "Add an entry here when you add the corresponding simulation notebook."
        )
    return _SHARED + "\n" + _ADDENDA[nb_id] + "\n" + charts_section(nb_id)


# ---------------------------------------------------------------------------
# Per-chart "how to read" guide: single source of truth (CLAUDE.md hard rule)
# ---------------------------------------------------------------------------
#
# Every figure rendered in an experiment notebook is captioned from this registry
# via ``chart_caption`` (rendered next to the figure by
# ``notebook_io.figure_block``) and listed in the end-of-notebook guide via
# ``charts_section``. Keep captions **descriptive**: say what is on screen and how
# to read it ("if you see X, that is Y"); do NOT assert the experiment's
# conclusion. The ``slider`` field drives an automatic affordance badge so it is
# obvious which charts can be re-pointed with a day / time-of-day slider.

_SLIDER_BADGE: dict[str, str] = {
    "day": (
        "🎚️ **Shows a single day, whichever the _inspect day_ slider is set "
        "to.** Move the slider to inspect any other day."
    ),
    "tod": (
        "🎚️ **Shows a single time of day, whichever the _time of day_ slider "
        "is set to.** Move it to scan across the day."
    ),
    "day+tod": (
        "🎚️ **Shows a single day _and_ time of day, set by the _inspect day_ "
        "and _time of day_ sliders.** Move either to look elsewhere."
    ),
}

_VALID_SLIDERS = (None, "day", "tod", "day+tod")

CHART_GUIDE: dict[str, dict] = {
    "plot_demand_profile": {
        "title": "Demand profile",
        "slider": None,
        "what": "The two demand streams over the time of day: A--B (blue) and "
        "the exogenous C--D (orange), in veh/h.",
        "read": "This is the model's input, identical every day; both rise to a "
        "midday peak and A--B is the larger stream. Use the peak's position here as "
        "the reference for when queues build in the within-day charts.",
    },
    "plot_signal_day": {
        "title": "Within-day queues & green split",
        "slider": "day",
        "what": "Top: within-day queues on the two signalised links, L_2 (A--B, "
        "blue) and L_6 (C--D, orange), in veh. Bottom: the green split phi_2, phi_6 "
        "they receive (the two sum to a fixed total below 1; the rest is lost time).",
        "read": "Read the panels together: a queue grows whenever its movement's "
        "green time (capacity) sits below its arrival rate, and drains when it sits "
        "above. The Y-axis is fixed across all days, so a lower curve is a genuinely "
        "lower-queue day rather than a rescaling.",
    },
    "plot_queue_belief_day": {
        "title": "Controller belief vs realised queue",
        "slider": "day",
        "what": "Per link (L_2 top, L_6 bottom): the realised queue (solid) and the "
        "controller's belief: its smoother posterior mean (dashed) with a +/-1 sigma "
        "band.",
        "read": "The belief is the controller's estimate of a typical day after "
        "folding this day into its window. A wide band means it is still uncertain; "
        "the band narrows on later days as the window fills. Where the dashed line "
        "sits away from the solid line, the typical-day estimate differs from this "
        "particular day. The Y-axis is fixed across days.",
    },
    "plot_route_flows": {
        "title": "Per-route traveller flow",
        "slider": "day",
        "what": "Within-day flow (veh/h) on each route: the A--B intersection route "
        "alpha (blue) and bypass beta (green), the exogenous C--D stream gamma "
        "(orange), and total A--B demand (dashed) for reference.",
        "read": "alpha and beta together make up the A--B demand. If alpha dips "
        "while beta rises at some time, travellers shifted from the intersection to "
        "the bypass then. The Y-axis is fixed across days.",
    },
    "plot_network_state": {
        "title": "Network state",
        "slider": "day+tod",
        "what": "The seven-link network as a graph at one day and one time of day; "
        "each link is coloured and labelled by traveller flow or queue (a toggle), "
        "with the green split shown on the two signalised links.",
        "read": "More intense colour means more of the selected metric. The colour "
        "scale is fixed to the global maximum across all days, so snapshots are "
        "comparable both across the time of day and across days.",
    },
    "plot_learned_obs_noise": {
        "title": "Learned observation noise",
        "slider": None,
        "what": "The controller's learned queue observation-noise SD per movement "
        "(L_2 blue, L_6 orange) over days, with the fixed default as a dashed "
        "reference.",
        "read": "These lines only move when observation-noise learning is on; "
        "otherwise they sit on the dashed default. A gap between the two lines means "
        "the controller observes one movement less precisely than the other.",
    },
    "plot_green_split_heatmap": {
        "title": "Green-split / queue heatmap",
        "slider": None,
        "what": "A within-day quantity over (day x time-of-day): the green split "
        "phi_2 by default, or a queue L_2 / L_6, depending on the panel. X = day, "
        "Y = minute, colour = value.",
        "read": "Each column is one day's within-day profile: scan left-to-right to "
        "see how the daily pattern changes over the run, and top-to-bottom for the "
        "within-day shape.",
    },
    "plot_daily_system_cost": {
        "title": "Daily system cost",
        "slider": None,
        "what": "Total daily system cost (summed travel time, veh-min) against day.",
        "read": "One point per day. A downward trend means the coupled system is "
        "settling into a cheaper state; a flat line means it has converged.",
    },
    "plot_route_share_over_days": {
        "title": "Route share over days",
        "slider": None,
        "what": "The demand-weighted share of travellers taking the intersection "
        "route alpha, against day (in [0, 1]).",
        "read": "One point per day. Drift over days shows route choice re-adapting; "
        "a flat line means the split between intersection and bypass has settled.",
    },
    "plot_controller_metrics": {
        "title": "Controller metrics",
        "slider": None,
        "what": "Three stacked day-series, one line per controller: daily system "
        "cost, daily peak total queue L_2+L_5+L_6, and daily green-split variation "
        "sum_t|phi_2(t)-phi_2(t-1)|. The cost and queue panels switch to a "
        "logarithmic axis when the controllers differ by more than a factor of "
        "five; with more than four controllers the legend uses the abbreviations "
        "(FT1, PI*, RF*, MP, RW*, AC, AIF, ...).",
        "read": "Compare the lines within each panel. Lower cost and lower peak "
        "queue are better, and lower variation means a steadier signal; read the "
        "cost/queue panels together with the variation panel.",
    },
    "plot_green_split_heatmaps_by_controller": {
        "title": "Green split by controller",
        "slider": None,
        "what": "One square green-split heatmap per controller (phi_2 over day x "
        "time-of-day) on a shared colour scale, at most three per row. Constant "
        "fixed-time plans (FT1 to FT3), which would be a single flat colour, are "
        "left out.",
        "read": "Panels are controllers, so the policies can be read side by side; "
        "within each, X = day and Y = minute. The shared scale makes intensities "
        "comparable between controllers. Horizontal bands are a plan that changes "
        "only at fixed times of day; speckle or stripes that change from one "
        "interval or day to the next are a split that switches often.",
    },
    "plot_sweep_metrics": {
        "title": "Sweep metrics",
        "slider": None,
        "what": "Stacked day-series panels, one line per swept variant: by "
        "default daily system cost, mean intersection route share, peak total "
        "queue, and traveller belief uncertainty over the intersection travel "
        "time (some views swap the last panel for the daily mean green split "
        "phi_2).",
        "read": "Each variant is one line (the colour ramp follows the sweep order). "
        "Compare lines within a panel across days; the belief-uncertainty panel "
        "shows how sure travellers are about the intersection travel time.",
    },
    "plot_belief_sd_sweep": {
        "title": "Belief uncertainty by setting",
        "slider": None,
        "what": "Two side-by-side day-series, one line per swept variant (the "
        "information settings BL/CG/SN/CG+SN/LC/LC+SN by default): (a) the "
        "travellers' daily mean posterior SD on the intersection travel time "
        "TT_alpha, and (b) the controller's posterior SD on its believed daily "
        "junction queueing delay on L_2 and L_6 (its system-cost belief SD, in "
        "veh-min).",
        "read": "Falling curves mean that agent layer is getting surer of that "
        "quantity. Compare each variant with the baseline on both panels: a "
        "setting can sharpen one layer's belief while widening the other's, so "
        "read (a) and (b) together rather than as a single value-of-information "
        "score.",
    },
    "plot_communication_cost": {
        "title": "System cost by setting",
        "slider": None,
        "what": "Two panels for the communication settings (BL/CG/SN/CG+SN/LC/LC+SN, "
        "palette colours + dash patterns): (a) the daily total system cost over "
        "the run, with the steady-state window (the last days the summary "
        "averages) shaded; (b) a bar chart of the post-convergence mean daily "
        "cost per setting with a +/- 1 SD error bar, the mean and SD annotated on "
        "each bar and a dashed line drawn at the baseline (BL) mean.",
        "read": "Panel (a) shows how noisy or stable each setting's cost is day to "
        "day; a flatter line is a steadier setting. In panel (b) a shorter bar is "
        "a lower average cost and a shorter error bar is smaller day-to-day "
        "variation; a bar below the dashed baseline line beats the baseline mean, "
        "one above it does not.",
    },
    "plot_change_vs_reference": {
        "title": "Change against the reference: who pays",
        "slider": None,
        "what": "Grouped bars, one cluster per setting (information notebook, "
        "reference BL) or per controller (benchmark and perfect information "
        "notebooks, reference AIF, without the constant fixed-time plans). "
        "Within a cluster: the change in daily system cost (dark grey) and in the "
        "mean travel time of the A-B travellers (blue) and of the C-D stream "
        "(orange), in percent of the reference, averaged over the steady-state "
        "window (the last 30 days). Whiskers are 95% confidence intervals of the "
        "day-paired differences; the horizontal line at 0 is the reference.",
        "read": "A bar above 0 is worse than the reference, below 0 better. "
        "Comparing the blue and orange bars shows which stream carries a change "
        "in system cost: a large orange bar with a small blue one means the C-D "
        "stream pays. Whiskers that cross 0 mean the run does not separate the "
        "two; one run gives day-to-day intervals, not seed-to-seed ones.",
    },
    "plot_within_day_communication": {
        "title": "Within-day realised vs belief by setting",
        "slider": "day",
        "what": "A 4x2 grid for one inspected day, one line per communication "
        "setting (full names in the legend). Columns are realised (left) and "
        "belief (right); rows are route-alpha travel time (via L_2), route-beta "
        "travel time (via L_5), and the signalised queues L_2 and L_6. The "
        "travel-time belief is the travellers' mean predictive-TT per departure "
        "minute; the queue belief is the controller's mean. Each row shares its "
        "y-scale between the realised and belief columns.",
        "read": "Read a row left-to-right: where a setting's belief (right) matches "
        "its realised (left), that agent layer holds an accurate picture under that "
        "setting. Comparing colours within a panel shows how the settings shift "
        "both what happens and what is believed. Travellers hold beliefs per route "
        "(alpha/beta), so the two travel-time rows cover the A--B routes, not the "
        "exogenous L_6.",
    },
    "plot_controller_queue_comparison": {
        "title": "Controller day-series: cost & total queue",
        "slider": None,
        "what": "Two day-series panels, one line per controller (full names in "
        "the legend): (a) daily system cost, and (b) the daily total network "
        "queue L_2+L_5+L_6, as the within-day mean. With at most four "
        "controllers on a linear axis, the within-day min--max range is shaded. "
        "Either panel switches to a logarithmic axis when the controllers differ "
        "by more than a factor of five.",
        "read": "Compare controllers within each panel: lower cost and lower "
        "total queue are better; where bands are shown, a narrower band on (b) "
        "means the total queue varies less within the day.",
    },
    "plot_within_day_queue_by_controller": {
        "title": "Within-day queue by controller",
        "slider": None,
        "what": "Two panels for the last recorded day, one line per controller: "
        "the within-day queue on the A--B intersection approach L_2 (a) and on "
        "the C--D approach L_6 (b), as read by the detectors the controllers "
        "observe. The bypass L_5 is not drawn: its capacity exceeds the A--B "
        "demand, so it does not queue under any controller.",
        "read": "Compare the lines within each panel: a controller whose L_2 and "
        "L_6 both stay low through the demand peak serves the two competing "
        "movements; a line that keeps rising on one panel is a movement that is "
        "starved of green.",
    },
    "plot_pi_plans": {
        "title": "Three-block plans over the time of day",
        "slider": None,
        "what": "The A--B green split phi_2 of each three-block fixed-time plan "
        "as a step line over minutes 0 to 300, changing at minutes 100 and 200. "
        "One line per plan (one per demand level for the stored plans), coloured "
        "from dark (lowest demand) to light. Earlier lines are drawn wider, so "
        "plans that coincide remain visible as a wide line with a narrow one on "
        "top. Dotted horizontal lines mark the bounds of the searched grid, 0.10 "
        "and 0.75.",
        "read": "A higher line gives more green to the A--B movement and less to "
        "C--D in that block. A line on a dotted bound is a split the search could "
        "not move further. The table below the chart lists the values.",
    },
    "plot_pi_transfer_sweep": {
        "title": "Plan transfer across test demands",
        "slider": None,
        "what": "The change in steady-state system cost against test demand for "
        "the plan tuned at the tuning demand (TP). Panel (a) is relative to AIF "
        "and also shows the plan tuned at each test demand (PI*); panel (b) is TP "
        "relative to PI*. Markers are means of the day-paired relative "
        "differences over the last 30 days, whiskers their 95% confidence "
        "intervals; the dotted vertical line is the tuning demand. Exploratory, "
        "not part of the paper.",
        "read": "Above 0 is more expensive than the reference. In (b), TP is 0 at "
        "the tuning demand when it is the stored plan, and the distance from 0 at "
        "the other levels is the extra cost of keeping that plan instead of "
        "re-tuning. One seed: the intervals show day-to-day variation, not "
        "seed-to-seed variation.",
    },
    "plot_pi_search_trace": {
        "title": "Live plan search",
        "slider": None,
        "what": "The steady-state cost of every plan the live search simulated, "
        "in the order it ran them: grey points are the constant splits, coloured "
        "points the passes over the three periods, and the black step line the "
        "cheapest plan found so far, all on the tuning seed. The dashed line is "
        "the stored plan for the tuning demand on the tuning seed, when one is "
        "stored. Panel (a) shows every "
        "plan, on a logarithmic axis when the costs span more than a factor of "
        "five; panel (b) repeats the plans within 5% of the cheapest on a linear "
        "axis.",
        "read": "The black line drops each time the search finds a cheaper plan "
        "and is flat at the end, when a pass changes nothing. A black line below "
        "the dashed one is a plan that is cheaper than the stored plan on the "
        "tuning seed, which the search optimises; the result table shows whether "
        "it is also cheaper on the evaluation seed.",
    },
    "plot_route_choice_heatmaps": {
        "title": "Route-choice heatmaps",
        "slider": None,
        "what": "One heatmap per swept variant (the information settings "
        "BL/CG/SN/CG+SN/LC/LC+SN by default): the intersection-route share "
        "P_alpha over (day x time-of-day), on a shared colour scale pinned to "
        "[0, 1], or the queue L_2 on a shared scale from zero.",
        "read": "Columns are variants; X = day and Y = minute. The colour shows when "
        "within the day travellers pick the intersection and how that pattern settles "
        "across the run.",
    },
    "plot_day_overview_grid": {
        "title": "Multi-day overview",
        "slider": None,
        "what": "A 4x3 grid: columns are three representative days (first, middle, "
        "last); rows are the queues (L_2,L_6), the green split (phi_2,phi_6), and "
        "belief-vs-realised for L_2 then L_6. The Y-axis is shared across each row.",
        "read": "Scan a row left-to-right to compare the same quantity on the first, "
        "middle and last day on one scale, e.g. whether queues shrink over the run. "
        "The inspect-day slider below drills into any single day.",
    },
    "animate_days": {
        "title": "Within-day animation",
        "slider": None,
        "what": "An animation, one frame per day, of the within-day queues (L_2, "
        "L_6) and the green split; axis limits are fixed across frames.",
        "read": "Play it to watch the within-day profile change day by day; because "
        "the axes are fixed, shrinking curves mean genuinely smaller queues over the "
        "run.",
    },
    "animate_route_flows": {
        "title": "Within-day traveller-flow animation",
        "slider": None,
        "what": "An animation, one frame per day, of the within-day per-route "
        "traveller flow: the A--B total (Q_AB) and its split into the intersection "
        "route (Q_alpha) and the bypass (Q_beta), with the exogenous C--D stream "
        "(Q_CD); axis limits are fixed across frames.",
        "read": "Play it to watch the population redistribute between routes day by "
        "day; because the axes are fixed, a Q_alpha dip with a matching Q_beta rise "
        "means travellers have shifted from the intersection to the bypass.",
    },
    "animate_network_state": {
        "title": "Network-flow animation",
        "slider": "day",
        "what": "An animation, one frame per time of day within the inspected day, "
        "of the seven-link network graph; each link is coloured by traveller flow "
        "(or queue) and labelled with flow, queue and the green split.",
        "read": "Play it to watch the flow (or congestion) wave build up and clear "
        "across the junction over the day; the colour scale is fixed across frames "
        "and days, so brighter links mean genuinely more of the metric. The "
        "inspect-day slider re-points the animation at another day.",
    },
    "animate_controller_comparison": {
        "title": "Controller comparison animation",
        "slider": None,
        "what": "An animation, one frame per day, with one column per controller "
        "(abbreviated titles when more than four): within-day queues L_2 and L_6 "
        "(top) and green split (bottom), on shared axes across frames and "
        "controllers.",
        "read": "Play it to compare how the controllers' within-day behaviour "
        "evolves over the run on a common scale.",
    },
    "plot_within_day_tt_vs_belief": {
        "title": "Within-day travel time: realised vs belief",
        "slider": None,
        "what": "A grid with one column per representative day and two rows (route "
        "alpha top, beta bottom). In each panel: the realised within-day travel "
        "time (line) and the travellers' mean predictive-TT belief (dots), against "
        "the within-day departure minute.",
        "read": "The line is what actually happened; the dots are what travellers "
        "expected. Read a row left-to-right (earliest to latest day): the dots "
        "should settle onto the line as the travellers learn the within-day "
        "travel-time profile of the route they take.",
    },
    "plot_belief_reality_queues": {
        "title": "Belief vs realised queue",
        "slider": "day",
        "what": "Rows are the route-carrying links (L_2, L_5, L_6); columns are the "
        "inspected day(s): the paper figure shows the first, middle, and last "
        "recorded day so the beliefs sharpening over days is visible, while the "
        "notebook's day slider re-points a single-day view. Each panel: the "
        "realised within-day queue (solid) and, on the signalised L_2/L_6, the "
        "controller's queue belief (dashed mean + band; it holds no belief over "
        "the unsignalised bypass L_5). On L_2 and L_5, the queue belief of the "
        "traveller route that traverses the link (alpha and beta) is a dotted "
        "line + band with markers: each A--B traveller that took the route "
        "placed at the minute it meets the queue (its arrival minute), agents in "
        "a minute averaged, the band their across-agent spread. L_6 (exogenous "
        "C--D) shows the controller only.",
        "read": "Where the belief lines/bands sit on the realised curve, that agent "
        "type has a consistent picture of the queue. Across columns (days) the "
        "belief closes onto the realised queue as it is learned. The traveller line "
        "forms a within-day profile because travellers departing at different "
        "minutes meet and learn different queues; the band width is how much they "
        "disagree, and the markers show which minutes had takers of that route "
        "(sparse at the peak on L_2). L_6 shows the controller alone. Rows share a "
        "y-axis so the days are directly comparable.",
    },
    "plot_coupled_within_day": {
        "title": "Coupled within-day: flow & green split",
        "slider": None,
        "what": "A grid with one column per representative day and two rows. Top: "
        "within-day traveller flow on the intersection route alpha (blue) and "
        "bypass beta (green). Bottom: the controller's green split phi_2: "
        "realised (solid) vs planned/believed (dots).",
        "read": "Read with the travel-time belief chart: it shows the *controller* "
        "half of the coupled decision, day by day across the columns. Where "
        "realised and believed phi_2 diverge, the controller reacted within the "
        "day to queues that differed from its typical-day belief.",
    },
    "plot_co_adaptation": {
        "title": "Day-to-day co-adaptation",
        "slider": None,
        "what": "A compact grid grouped (a)-(b). (a) side-by-side heatmaps of the "
        "intersection share P_alpha(d,t) and the green split phi_2(d,t) over "
        "(day x time-of-day), with their colourbars on top; (b) total system cost "
        "(full width), with the controller's cost-belief SD as a red dashed line "
        "on a right axis when recorded.",
        "read": "Scan the heatmaps left-to-right to see the daily route-choice and "
        "signal patterns settle, and read (b) to see whether system cost falls "
        "while the controller's uncertainty (red dashed) shrinks. Together they "
        "show the two layers co-adapting over days.",
    },
    "plot_learning_uncertainty": {
        "title": "Learning uncertainty over days",
        "slider": None,
        "what": "Top: traveller posterior SD on the route travel times TT_alpha "
        "(blue) and TT_beta (green). Bottom: the controller's learned queue "
        "observation-noise SD per movement (L_2, L_6). (Its cost-belief SD is "
        "shown in the co-adaptation figure's system-cost panel.)",
        "read": "Falling curves mean the agents are getting surer. The top panel is "
        "traveller uncertainty, the bottom controller uncertainty; compare how fast "
        "each layer's confidence grows over the run.",
    },
    "plot_within_day_by_setting": {
        "title": "Within-day belief vs reality by setting",
        "slider": None,
        "what": "One panel per communication setting (BL/CG/SN/CG+SN, and LC/LC+SN when run): the "
        "realised within-day travel time on the intersection route (line) vs the "
        "travellers' mean predictive-TT belief (dots), a few learning days "
        "overlaid as a shade gradient.",
        "read": "Compare panels: the setting whose belief dots sit closest to the "
        "realised line is the one that best resolves travellers' uncertainty about "
        "what they will actually face. Darker (later) days should track the line "
        "more tightly as learning proceeds.",
    },
    "plot_within_day_by_demand": {
        "title": "Within-day adaptation by demand",
        "slider": None,
        "what": "Three panels at a representative day, one coloured line per "
        "traffic-demand scale: (a) the intersection-route flow Q_alpha, (b) the "
        "bypass-route flow Q_beta, and (c) the controller's green split phi_2, "
        "across the within-day time axis.",
        "read": "Compare the lines within each panel: as the demand scale grows, a "
        "lower Q_alpha with a higher Q_beta at the peak means more travellers "
        "divert to the bypass, and a shifting phi_2 shows the controller "
        "re-allocating green time in step with them.",
    },
    "plot_across_day_by_demand": {
        "title": "Across-day learning by demand",
        "slider": None,
        "what": "Three day-series panels, one coloured line per traffic-demand "
        "scale: (a) the daily route share P_alpha, (b) the daily mean green split "
        "phi_2, and (c) the daily total system cost (left axis) with the "
        "controller's cost-belief SD (dashed, matching colour) on a shared right "
        "axis.",
        "read": "Read each scale's line across days: a route share and green split "
        "that flatten out mean the coupled system re-settled at that load, and on "
        "(c) a falling cost tracked by a falling dashed SD means cost and "
        "controller uncertainty shrink together as before.",
    },
}

# Which charts each notebook shows, in display order. Drives both the generated
# end-of-notebook guide and the enforcing test (tests/test_chart_captions.py).
NOTEBOOK_CHARTS: dict[str, tuple[str, ...]] = {
    "coordination_mechanism": (
        "plot_demand_profile",
        "plot_day_overview_grid",
        "plot_within_day_tt_vs_belief",
        "plot_coupled_within_day",
        "plot_signal_day",
        "plot_queue_belief_day",
        "plot_belief_reality_queues",
        "plot_learned_obs_noise",
        "plot_learning_uncertainty",
        "plot_route_flows",
        "plot_network_state",
        "plot_green_split_heatmap",
        "plot_daily_system_cost",
        "plot_route_share_over_days",
        "plot_co_adaptation",
        "animate_days",
        "animate_route_flows",
        "animate_network_state",
    ),
    "controller_benchmark": (
        "plot_controller_metrics",
        "plot_change_vs_reference",
        "plot_controller_queue_comparison",
        "plot_within_day_queue_by_controller",
        "plot_learned_obs_noise",
        "plot_green_split_heatmaps_by_controller",
        "animate_controller_comparison",
    ),
    "information_communication": (
        "plot_sweep_metrics",
        "plot_belief_sd_sweep",
        "plot_communication_cost",
        "plot_change_vs_reference",
        "plot_within_day_by_setting",
        "plot_within_day_communication",
        "plot_day_overview_grid",
        "plot_queue_belief_day",
        "plot_route_choice_heatmaps",
    ),
    "perfect_information": (
        "plot_pi_plans",
        "plot_controller_queue_comparison",
        "plot_change_vs_reference",
        "plot_green_split_heatmaps_by_controller",
        "plot_within_day_queue_by_controller",
        "plot_pi_transfer_sweep",
        "plot_pi_search_trace",
    ),
    "robustness": (
        "plot_within_day_by_demand",
        "plot_across_day_by_demand",
    ),
}

# --- summary-table registry (the quantitative companions to the charts) -----
# Parallel to CHART_GUIDE but for the DataFrame summary tables; no slider field
# (tables are static steady-state summaries). Rendered via
# ``notebook_io.table_block`` with a caption from :func:`table_caption`.
TABLE_GUIDE: dict[str, dict] = {
    "run_summary_table": {
        "title": "Run summary",
        "what": "Steady-state values (mean over the last recorded days, with "
        "their day-to-day std) for this single run: system cost, peak queue "
        "L_2+L_5+L_6, intersection share P_alpha, green-split variation, and the "
        "traveller / controller belief SDs.",
        "read": "The numbers behind the day-series charts above: `mean` is the "
        "level the run settles at, `std` how much it still wobbles day to day "
        "(smaller = more converged).",
    },
    "controller_summary": {
        "title": "Controller summary",
        "what": "One row per controller: mean and day-to-day std of the daily "
        "system cost (and, when PI* is selected, the mean cost relative to PI* "
        "in percent, `dSC_vs_PI_pct`), the green-split variation (mean and std, "
        "signal stability), the mean daily peak queue L_2+L_5+L_6, and the mean "
        "daily peak on the C--D movement L_6.",
        "read": "Compare controllers row by row: lower `mean_SC` is cheaper, "
        "lower `*_signal_variation` is a steadier signal, lower peak-queue "
        "columns mean less congestion. Pairs with the controller-metrics chart.",
    },
    "paper_benchmark_nominal": {
        "title": "Paper results at nominal demand (ten seeds)",
        "what": "The paper's steady-state benchmark table at nominal demand, from "
        "the committed ten-seed run summaries: per controller the mean cost and "
        "its SD across seeds, the mean seed-paired cost difference relative to the "
        "perfect information baseline PI* (`vs PI [%]`, empty for PI* itself), "
        "the day-to-day cost SD, the mean daily peak queue L_2+L_5+L_6 and peak "
        "L_6, and the within-day green-split variation sum|dphi2|.",
        "read": "A positive `vs PI [%]` is the extra cost over the reference that "
        "no deployable controller can match; compare the deployable controllers "
        "with one another on that column and on the stability columns.",
    },
    "paper_benchmark_by_demand": {
        "title": "Paper results by demand level (ten seeds)",
        "what": "The paper's cost comparison at demand 0.8x to 1.4x: the first row "
        "is the cost of PI* (re-tuned at every level), each other row a "
        "controller's mean seed-paired cost difference relative to PI* in percent, "
        "plus or minus its SD across the ten seeds.",
        "read": "Read a row across the columns to see how a controller's distance "
        "from the reference changes with the load; compare rows within a column "
        "to rank the controllers at that demand.",
    },
    "pi_plans": {
        "title": "Stored three-block plans",
        "what": "One row per demand level: the A--B green split of the stored PI* "
        "plan for minutes 0--100, 100--200 and 200--300, as tuned by the paper's "
        "search on five tuning seeds.",
        "read": "Read a column down to see how a block's split changes with "
        "demand; 0.10 is the lower bound of the searched grid.",
    },
    "pi_transfer_summary": {
        "title": "Plan transfer at the test demand",
        "what": "One row per run at the test demand: the plan tuned at the "
        "tuning demand (TP), the plan tuned at the test demand (PI*, when one is "
        "stored) and AIF, with each plan's splits, its steady-state cost (mean "
        "over the last 30 days) and the day-paired change in that cost against "
        "AIF and against PI*, mean and 95% confidence interval in percent. "
        "Exploratory, not part of the paper.",
        "read": "A positive change is a higher cost than the reference. The "
        "difference between the TP and PI* rows is what is lost by keeping a plan "
        "tuned for another demand.",
    },
    "pi_transfer_sweep": {
        "title": "Plan transfer across test demands",
        "what": "One row per test demand: the day-paired change in steady-state "
        "cost of TP against AIF, of PI* against AIF, and of TP against PI*, mean "
        "and 95% confidence interval in percent. Exploratory, not part of the "
        "paper.",
        "read": "The numbers behind the transfer chart; the last column is 0 at "
        "the tuning demand when TP is the stored plan.",
    },
    "pi_search_result": {
        "title": "Live plan search result",
        "what": "The best constant split, the plan the live search found and the "
        "stored plan for the tuning demand (when one is stored), each with its "
        "three splits, its steady-state cost on the tuning seed (the search run) "
        "and on the evaluation seed, and the change against the best constant "
        "split on each, in percent.",
        "read": "On the tuning seed the live plan is never more expensive than "
        "the best constant split, because the search starts from it. The "
        "evaluation columns are out of sample: a live plan that is cheaper on the "
        "tuning seed but not on the evaluation seed is fitted to the tuning "
        "seed's days. One evaluation seed is one sample; the paper compares on "
        "ten.",
    },
    "communication_summary_table": {
        "title": "Communication summary",
        "what": "One row per information setting (BL/CG/SN/CG+SN/LC/LC+SN): mean system "
        "cost and its change vs the baseline (%), the traveller belief SD on "
        "TT_alpha and TT_beta (uncertainty), and the mean intersection share.",
        "read": "Lower `mean_SC` / more-negative `dSC_vs_BL_pct` is better; lower "
        "`belief_SD_*` means sharper beliefs. Read against the sweep chart to see "
        "which channel helps cost vs which sharpens beliefs.",
    },
    "communication_cost_table": {
        "title": "Communication system-cost summary",
        "what": "One row per information setting (BL/CG/SN/CG+SN/LC/LC+SN): the average, "
        "best (lowest), worst (highest) and standard deviation of the daily "
        "system cost over the steady-state window.",
        "read": "The numbers behind the day-by-day cost curves: lower `mean_SC` is "
        "cheaper on average, a smaller gap between `best_SC` and `worst_SC` (and a "
        "smaller `std_SC`) is a steadier day-to-day cost.",
    },
}

# Which tables each notebook renders, in display order (drives the table test
# and the end-of-notebook guide).
NOTEBOOK_TABLES: dict[str, tuple[str, ...]] = {
    "coordination_mechanism": ("run_summary_table",),
    "controller_benchmark": ("controller_summary", "paper_benchmark_nominal",
                             "paper_benchmark_by_demand"),
    "information_communication": ("communication_cost_table",
                                  "communication_summary_table"),
    "perfect_information": ("pi_plans", "controller_summary", "pi_transfer_summary",
                            "pi_transfer_sweep", "pi_search_result"),
    "robustness": (),
}

_SLIDER_NOTE: dict[str, str] = {
    "day": " *(follows the inspect-day slider)*",
    "tod": " *(follows the time-of-day slider)*",
    "day+tod": " *(follows the inspect-day and time-of-day sliders)*",
}


def chart_caption(chart_id: str, *, extra: str | None = None) -> str:
    """Short markdown for the caption rendered next to a figure.

    Leads with a slider-affordance badge when the chart follows a day /
    time-of-day slider, then ``**title.** what read``, then any ``extra`` note.
    Raises ``KeyError`` for an unregistered ``chart_id`` (forces registration)."""
    g = CHART_GUIDE[chart_id]
    parts: list[str] = []
    badge = _SLIDER_BADGE.get(g["slider"])
    if badge:
        parts.append("> " + badge)
    parts.append(f"**{g['title']}.** {g['what']} {g['read']}")
    if extra:
        parts.append(extra)
    return "\n\n".join(parts)


def charts_section(nb_id: str) -> str:
    """The "How to read the charts" markdown list for an end-of-notebook cell,
    generated from CHART_GUIDE so it stays in sync with the per-figure captions."""
    ids = NOTEBOOK_CHARTS[nb_id]
    lines = ["### How to read the charts", ""]
    for cid in ids:
        g = CHART_GUIDE[cid]
        note = _SLIDER_NOTE.get(g["slider"], "")
        lines.append(f"- **{g['title']}**{note}: {g['what']} {g['read']}")
    return "\n".join(lines)


def table_caption(table_id: str, *, extra: str | None = None) -> str:
    """Short markdown for the caption rendered above a summary table.

    ``**title.** what read`` then any ``extra`` note. Raises ``KeyError`` for an
    unregistered ``table_id`` (forces registration in ``TABLE_GUIDE``)."""
    g = TABLE_GUIDE[table_id]
    parts = [f"**{g['title']}.** {g['what']} {g['read']}"]
    if extra:
        parts.append(extra)
    return "\n\n".join(parts)


def tables_section(nb_id: str) -> str:
    """The "Summary tables" markdown list for an end-of-notebook cell, generated
    from TABLE_GUIDE. Empty string when the notebook has no tables."""
    ids = NOTEBOOK_TABLES.get(nb_id, ())
    if not ids:
        return ""
    lines = ["### Summary tables", ""]
    for tid in ids:
        g = TABLE_GUIDE[tid]
        lines.append(f"- **{g['title']}**: {g['what']} {g['read']}")
    return "\n".join(lines)
