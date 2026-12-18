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
    "benchmark_controllers",
    "information_communication",
    "perfect_information",
    "varying_demand",
)


def explainer_pointer() -> str:
    return (
        "> **How the model works.** The last section of this notebook describes "
        "the coupled traveller and controller loop that the code implements."
    )


_SHARED = r"""
### How the simulation works

The network has one signalised junction and a bypass. Each simulated day has two
stages.

1. **Route choice, once a day.** Each A--B traveller is an Active Inference
   agent. It takes the intersection route $\alpha$ or the bypass $\beta$,
   whichever has the lower expected free energy over its predicted travel time
   $TT_r$. The pragmatic term is the divergence of that prediction from a
   preference centred on free flow; the epistemic term rewards resolving
   uncertainty. Each route's latent state is $(F, C, L, \phi)$: free-flow time,
   capacity, queue and, extending the IWAI model, the expected green split
   $\phi$. On the intersection route $C$ is the saturation flow, so the
   effective capacity is $\phi\,C$ and $TT_\alpha = F + 60\,L/(\phi\,C)$. The
   bypass has no signal: $TT_\beta = F + 60\,L/C$. A traveller observes the
   green split only on days it takes the intersection, which is what separates
   $\phi$ from the saturation flow. The route shares set the inflows; the
   competing C--D stream $\gamma$ is exogenous.

2. **Signal control and queues, within the day.** Demand enters minute by
   minute. At every control interval the controller observes the junction
   queues and sets the green split $(\phi_2, \phi_6)$, which holds until the
   next decision. Link queues follow store-and-forward dynamics
   $L_\ell(t{+}1)=\max\!\big(0,\,L_\ell(t)+\tfrac{\Delta t}{60}\,[\,Q_\ell(t{-}N_\ell)-C_\ell(t)\,]\big)$,
   with the signalised capacities $C_2=\phi_2\bar C_2$ and $C_6=\phi_6\bar C_6$.

At the end of the day the travellers update their beliefs from the travel times
they experienced. Over the days, the two layers adapt to each other through the
queues they share.

**Stationary environment or rolling window.** With *assume stationary
environment* on (the default), both layers' smoothers keep every observed day and
never re-widen the prior, so their beliefs accumulate evidence and tighten over
the run. Turned off, they keep only the last *window* days and re-widen the
uncertainty about routes not seen recently: the IWAI smoother, suited to an
environment that changes (disruptions, for example), at the cost of some churn
when old days drop out. The window sliders act only in this mode.

**Noise.** At the default *medium* level, travellers observe their trips with a
small measurement noise and route choice is a finite sample, so the route shares
vary from day to day. *off* gives exact observations and deterministic route
choice; *low* and *high* halve and double the noise. The demand is the same
every day in all regimes.

**Information for travellers.** The controller sees the whole junction and can
pass information on in three ways.

- *Extra observations* (**CG**, **SN**). A traveller observes only the route it
  took. After the day, the controller relays the realised queue $L_r$ (CG)
  and/or green split $\phi_r$ (SN) of the route it did not take, and the
  traveller folds it into its belief update; it never overrides what the
  traveller saw itself. This reaches every traveller and works with any
  controller. The baseline **BL** relays nothing.
- *Live congestion* (**LC**). Just before departing, each traveller sees the
  current queues of both routes, fuses them into a temporary copy of its belief
  and may switch route. The reading is not stored, so it affects only that day's
  choice. **LC+SN** adds the relayed green split.
- *Controller-belief broadcast* (**QB**, **SP**; exploratory, not in the paper).
  Before travellers choose, the AIF controller shares its predicted queue belief
  $\mathcal N(\hat L,\widehat{\mathrm{var}})$ (QB) and/or its planned green
  split $\hat\phi$ (SP). A compliant traveller fuses it with its own belief,
  weighted by precision, for that day's choice only. At zero compliance every
  QB/SP setting equals BL.
"""

_CONTROLLER = r"""
### The Active Inference signal controller

The controller is the same kind of agent as the travellers, with a different
preference. Its latent state is the whole within-day queue trajectory of the two
signalised movements, $(L_2(t), L_6(t))_t$. It estimates this trajectory from the
queue readings of past days with a Gaussian smoother whose full covariance
captures how the queues at different times of day are correlated. The macro
layer is thus one large Active Inference agent and the micro layer thousands of
small ones, with the same inference scheme.

At each control interval the controller uses this belief as its prior and scores
every candidate split by its expected free energy

$$G(\phi)=\underbrace{\mathrm{KL}\!\big[q(o^c\mid\phi)\,\|\,\tilde p(o^c)\big]}_{\text{pragmatic (risk)}}
-\underbrace{\mathbb E\big[\mathrm{KL}(q(s^c\mid o^c,\phi)\,\|\,q(s^c\mid\phi))\big]}_{\text{epistemic (info gain)}},\qquad
\tilde p(o^c)=\mathcal N(\mathbf 0,\Sigma^c_{\mathrm{pref}}).$$

For each split it predicts the queues one control interval ahead, scores the risk
against the preference and subtracts the expected information gain. It then
takes the mode of the posterior $q(\phi)\propto p(\phi)\exp(-\gamma^c G(\phi))$,
where the policy prior $p(\phi)$ favours staying near the current split.

The preference $\tilde p(o^c)$ is the only designed object. It prefers empty
queues, and its covariance $\Sigma^c_{\mathrm{pref}}$ adds precision $\omega$
along the unit direction of capacity-normalised imbalance, so the controller also
prefers balanced queues; there is no hand-built cost function. The information
gain matters because a detector reads a movement more precisely the more green
that movement receives. The predicted observation precision therefore depends on
the split, and the epistemic term favours green for the movement the controller
is least certain about. Travellers explore for a different reason: they see a
route only when they take it.

**Learning the observation noise.** With *learn observation noise* on (the
default), the queue observation-noise SD $\sigma_{obs}$ is inferred instead of
fixed: a conjugate Gamma prior on the precision $1/\sigma_{obs}^2$, updated by
mean-field variational Bayes inside the smoother (one precision per movement for
the controller, one per observation channel for each traveller). The
split-dependent structure stays; only its scale is learned, and the learned-noise
chart shows it settling over the days.
"""

_COMPARISON = r"""
### The benchmark controllers (paper Section 5.5)

The network and demand stay the same; only `params.controller` changes
(`aif_traffic.benchmark.benchmark_specs`).

- **FT1, FT2, FT3**: fixed-time plans that give the A--B movement
  $\bar\phi_2 = 0.45$ (an even split of the usable green), $0.28$ (the mean split
  of AIF at nominal demand) and $0.65$.
- **PI\*** (perfect information baseline): one split for each third of the day
  (minutes 0--100, 100--200, 200--300), chosen by simulating every candidate plan
  with the true demand and the travellers' responses to it. No real controller
  can replay the same days, so PI\* is a reference for the lowest cost a fixed
  plan can reach. The paper's tables report every controller relative to it.
- **RF** (reactive, SCOOT-like): shifts green towards the longer queue at each
  interval, with the paper's gain $k_L = 10^{-3}$; **RF\*** uses the gain tuned
  for the demand level.
- **MP** (cycle-based max pressure, Anderson et al. 2018): gives all green above
  the minimum to the movement with the higher pressure, computed from the mean
  queues over the last interval.
- **RW\*** (real-time Webster, Kouvelas et al. 2011): splits the green in
  proportion to the flow ratios measured over a past arrival window, tuned for
  the demand level.
- **AC** (anticipatory): at each interval, takes the split with the lowest
  predicted system cost over a rollout horizon from the current queues, using a
  point estimate.
- **AIF**: the Active Inference controller. It uses the same queue model and
  candidate splits as AC, but propagates a belief instead of a point estimate and
  minimises expected free energy instead of predicted cost.

Starred settings are tuned for each demand level on separate seeds; the live run
uses the tuned level closest to the demand slider. AC and AIF forecast the day's
inflows from the previous day's, as in the paper's benchmark; the forecast
control switches them to the same day's planned inflows.

**What the paper finds (ten seeds).** AIF is cheaper than every adaptive
benchmark (RF, MP, RW, AC) in all ten seeds at every demand level from 0.8× to
1.4×. At nominal demand it also has the lowest day-to-day cost variability, the
lowest peak queues and the smoothest split among them. Only PI\* is cheaper, by 1
to 10%. Most of the benchmarks' extra cost falls on the C--D stream, which has no
other route. The two tables at the end of the notebook rebuild these results from
the committed runs.
"""

_COORDINATION = r"""
### Coordination without a coordinator (paper Section 5.2)

This experiment runs the AIF controller with one traveller population and no
information channel, so the two layers interact only through the queues. Within
a day, the controller sees queues build on the signalised movements and shifts
green towards them, while travellers move between the intersection route
$\alpha$ and the bypass $\beta$. Across days, route shares and the green-split
policy change quickly while both layers learn, then settle, and system cost
falls together with the controller's uncertainty. No agent optimises the system
cost and no central policy is imposed: the coordination comes from each agent
updating its own beliefs about a network the others shape.
"""

_COMMUNICATION = r"""
### Is more information better? (paper Section 5.3)

The controller and the traveller population are fixed; only what travellers learn
about the network changes. The *communication mechanism* dropdown picks the
channel.

**Extra observations: the paper's experiment.** A traveller observes only the
route it took. The settings are:

- **BL**: nothing relayed.
- **CG** (route congestion): the realised queue $L_r$ of the route not taken,
  relayed after the day.
- **SN** (signal control): the realised green split $\phi_r$, relayed to
  travellers who did not take the intersection.
- **CG+SN**: both.
- **LC** (live congestion): the current queues of both routes, seen just before
  departure; they inform that day's choice only. **LC+SN** adds the relayed split.

A relayed value enters the end-of-day update with the same observation variance
as the traveller's own readings, and only for the route it did not take.

**What the paper finds (ten seeds).** More information does not mean lower cost
here. Relaying the queue raises system cost by 5.0% against BL and live queues
raise it by 8.8%, while relaying the green split lowers it by 3.2%. The
intersection route is uncongested at the peak only because travellers expect
congestion there and avoid it. Told that its queue is short, they return and
rebuild it; live queues do the same within the day, so the one-day delay of the
relay is not the cause. The green split, in contrast, is set by the controller and
stays true when travellers act on it. The C--D stream, which has no other route,
carries most of the extra cost. None of the channels carries a social cost: each
sharpens travellers' private predictions, which moves route choice towards the
user equilibrium, not the system optimum.

**Belief sharing (exploratory, not in the paper).** Instead of realised values,
the AIF controller shares its own forecast before travellers choose: its queue
belief (QB, the posterior of its smoother) and/or its planned green split (SP). A
compliant traveller fuses it with its own belief for that day's choice. This
channel needs an AIF controller and runs at full compliance here. **Both** runs
each channel alone and combined.
"""

_ROBUSTNESS = r"""
### Robustness to demand (paper Section 5.4)

The AIF controller is re-run with the peak A--B and C--D demand scaled by 0.8,
1.0, 1.2 and 1.4, one coloured line per level.

* **Within the day**, on a representative day after learning: the flows on the
  intersection route $Q_\alpha$ and on the bypass $Q_\beta$, and the green split
  $\phi_2$. As demand rises, more travellers take the bypass at the peak and the
  split shifts with them.
* **Across days**: the daily share of travellers on $\alpha$, the daily mean
  green split, and the daily system cost with the controller's uncertainty about
  it on a right axis. Each level settles to its own route split and signal policy.

The paper tests this beyond the runs shown. Over the last 30 days of 270
ninety-day runs (ten seeds; demand from 0.8× to 1.6×; all information settings;
with and without day-to-day demand variation), a linear trend in the daily cost
was significant at the 5% level in 2 of the 230 runs with identical daily demand
and in 4 of the 40 runs with demand variation. The median drift was 1.9% per 30
days, against day-to-day fluctuations of about 5%. This is an empirical finding
for this network, not a proof of stability.
"""

_PERFECT_INFO = r"""
### The perfect information plans

PI\* is a fixed-time plan with three blocks: one A--B green split $\phi_2$ each
for minutes 0--100, 100--200 and 200--300 (`aif_traffic.pi_tuning.pi_spec`). For
each demand level from 0.8× to 1.6×, the paper kept the plan with the lowest
steady-state system cost (the mean daily cost over the last 30 of 90 days). It
scored each candidate by simulating the same days with the true demand and the
travellers' responses to that plan. A deployed controller has neither, so PI\* is
a reference, not a controller to deploy. The stored plans come from
`experiments/results/chosen.json`.

**The paper's search.** Coordinate descent over the three splits on a grid from
0.10 to 0.75 in steps of 0.05, from two starting plans (the best constant split
and a hand-picked plan), refined to steps of 0.01, with the plans found at the
other demand levels as extra candidates. Candidates are scored on five tuning
seeds (100 to 104) with 90 days and 2000 travellers; the benchmark then compares
the plans on ten other seeds.

**Tune now** keeps the coarse stage from one start: every constant split on the
grid, then passes over the three blocks (the whole grid in the first pass, the two
grid values either side of the current split after that) until a pass changes
nothing, at most three passes. It scores plans on a tuning seed (default 100),
then runs the best constant split, the live plan and the stored plan on the
evaluation seed under *Simulation*, which the search has not seen. With equal
seeds the comparison is in sample. On the public server the grid step is 0.10
and the search stops after two passes.

**Plan transfer (exploratory, not in the paper).** A plan tuned at one demand
level runs at another, next to the plan tuned there and AIF, all on one seed. The
change in steady-state cost is paired by day over the last 30 days, so its
interval reflects day-to-day variation within one run, not variation across
seeds.
"""

_ADDENDA: dict[str, str] = {
    "coordination_mechanism": _CONTROLLER + "\n" + _COORDINATION,
    "benchmark_controllers": _COMPARISON,
    "information_communication": _CONTROLLER + "\n" + _COMMUNICATION,
    "perfect_information": _PERFECT_INFO,
    "varying_demand": _CONTROLLER + "\n" + _ROBUSTNESS,
}


# Short end-of-page model summaries, shown collapsed at the bottom of a
# notebook (replacing the long explainer page by page). Each one covers only
# what that experiment needs and points to the paper for the full model.
_BRIEF: dict[str, str] = {
    "benchmark_controllers": r"""
The network, the demand and the travellers are those of Experiment 1; only the
signal controller changes.

- **FT1, FT2, FT3**: fixed plans that give A–B a green split of 0.45, 0.28 and 0.65.
- **PI\***: a three-block plan chosen by simulating every candidate with the true
  demand and the travellers' responses: a reference no real controller can have.
- **RF / RF\***: reactive feedback, more green to the longer queue (RF\* with the
  gain tuned for the demand level). **MP**: cycle-based max pressure. **RW\***:
  real-time Webster, green in proportion to the measured flow ratios.
- **AC**: predicts the queues over a horizon with a point estimate and picks the
  split with the lowest predicted cost.
- **AIF**: uses the same queue model and candidate splits as AC, but keeps a full
  belief over the queues and picks the split with the lowest expected free energy.

AC and AIF forecast the day's inflows from the previous day. Starred controllers
are tuned per demand level on separate seeds. Details are in Section 5.5 and
Appendix B of the paper.
""",
    "varying_demand": r"""
The model is the one of Experiment 1, with no information for travellers. Only
the demand changes: the peak of the A–B and of the C–D demand is multiplied by
the demand level, while the demand at the start and the end of the day stays
the same. Nothing is retuned: the controller's preference, its prediction model
and the travellers' settings are identical at every level, so whatever differs
between levels is how the two layers adapt to the load. The full model is in
Section 4 of the paper.
""",
    "information_communication": r"""
A traveller observes only the route it took that day. The information settings
add observations:

- **CG** and **SN**: after the day, the realised queue $L_r$ (CG) or green split
  $\phi_r$ (SN) of the route the traveller did *not* take. It enters the
  end-of-day belief update like the traveller's own readings, with the same
  observation noise, and stays in its memory.
- **LC**: just before departing, the current queues of both routes. The traveller
  combines them with a temporary copy of its belief for that day's choice only;
  the reading is not stored.
- **QB** and **SP** (beyond the paper): before travellers choose, the controller
  shares its own belief about the day's queue (QB) or its planned green split
  (SP). A traveller who trusts the controller (set by *compliance*) combines it
  with a temporary copy of its belief, for that day's choice only.

Everything else, including the controller, is the same as in Experiment 1. The
full model is in Section 4 of the paper, with the information channels in
Section 4.4.
""",
    "coordination_mechanism": r"""
Each simulated day has two stages.

- **Route choice, once a day.** Each A--B traveller takes the intersection
  route $\alpha$ or the bypass $\beta$, whichever has the lower expected free
  energy: how far its predicted travel time is from a preference near free
  flow, minus what it expects to learn by taking that route. It holds a belief
  about each route's free-flow time, capacity, queue and, on $\alpha$, the green
  split $\phi_2$. After the day it updates that belief from the travel time it
  experienced, on the route it took only.
- **Signal control, within the day.** At every control interval the controller
  sets the green split $(\phi_2, \phi_6)$. Its belief is the whole within-day
  queue trajectory on $L_2$ and $L_6$, learned from past days, and it takes the
  split that minimises
  $G(\phi)=\mathrm{KL}\big[q(o\mid\phi)\,\|\,\tilde p(o)\big]-\text{expected information gain}$,
  where the preference $\tilde p(o)$ favours short and balanced queues.

The two layers exchange no information: they meet only in the queues. The full
model is in Section 4 of the paper and the implementation details in
Appendix A.
""",
}


def model_in_brief(nb_id: str) -> str:
    """Short model summary for the collapsed box at the end of a notebook."""
    return _BRIEF[nb_id]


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
        "what": "The model's input: the A--B demand (blue) and the exogenous "
        "C--D stream (amber) over the time of day, in veh/h.",
        "read": "Both peak at midday and A--B is the larger stream; the queues in "
        "the within-day charts build around this peak.",
    },
    "plot_signal_day": {
        "title": "Within-day queues & green split",
        "slider": "day",
        "what": "Top: within-day queues on the two signalised links, L_2 (A--B, "
        "blue) and L_6 (C--D, amber), in veh. Bottom: the green split phi_2, phi_6 "
        "they receive (the two sum to a fixed total below 1; the rest is lost time).",
        "read": "A queue grows while its movement's capacity (green split times "
        "saturation flow) is below its arrival rate and drains when it is above. "
        "The y-axis is fixed across days, so heights compare between days.",
    },
    "plot_queue_belief_day": {
        "title": "Controller belief vs realised queue",
        "slider": "day",
        "what": "Per link (L_2 top, L_6 bottom): the realised queue (solid) and the "
        "controller's belief: its smoother posterior mean (dashed) with a +/-1 sigma "
        "band.",
        "read": "The belief is the controller's estimate of a typical day after "
        "adding this day to its smoother. A wide band is an uncertain estimate; it "
        "narrows as evidence accumulates. A gap between the dashed and solid lines "
        "is where this day differed from the typical day. The y-axis is fixed "
        "across days.",
    },
    "plot_route_flows": {
        "title": "Per-route traveller flow",
        "slider": "day",
        "what": "Within-day flow (veh/h) on each route: the A--B intersection route "
        "alpha (blue) and bypass beta (coral), the exogenous C--D stream gamma "
        "(amber), and total A--B demand (dashed) for reference.",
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
        "(L_2 blue, L_6 amber) over days, with the fixed default as a dashed "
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
        "read": "One point per day. A downward trend is the coupled system "
        "settling into a cheaper state; a flat line is a settled system.",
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
        "read": "Lower cost and lower peak queue are better; lower variation is a "
        "steadier signal.",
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
        "read": "The colour ramp follows the sweep order. In the last panel a "
        "lower line means travellers are more certain about the intersection "
        "travel time.",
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
        "read": "A falling curve is a layer becoming more certain. Compare each "
        "setting with the baseline on both panels: a setting can sharpen one "
        "layer's belief and widen the other's.",
    },
    "plot_communication_cost": {
        "title": "System cost by setting",
        "slider": None,
        "what": "Two panels, one colour and dash pattern per information setting "
        "(BL/CG/SN/CG+SN/LC/LC+SN): (a) the daily system cost over the run, with "
        "the steady-state window shaded; (b) the mean daily cost in that window "
        "per setting, with a +/- 1 SD error bar, the values on each bar and a "
        "dashed line at the BL mean.",
        "read": "In (a) a flatter line is a steadier cost. In (b) a bar below the "
        "dashed line is cheaper than BL on average, and a shorter error bar is "
        "less day-to-day variation.",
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
        "what": "An animation, one frame per day. Left: the within-day queues on "
        "L_2 (blue) and L_6 (amber). Right: the green split phi_2 (green). Axis "
        "limits are fixed across frames.",
        "read": "Play it to watch the within-day profile change from day to day; "
        "the axes are fixed, so shrinking curves are shrinking queues.",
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
        "read": "Play it to watch the flow (or queue) build up and clear across "
        "the junction during the day. The colour scale is fixed across frames and "
        "days, so a brighter link carries more of the metric. The inspect-day "
        "slider re-points the animation at another day.",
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
        "what": "Rows are the links that carry a route (L_2, L_5, L_6); columns "
        "are the inspected days (the paper figure shows the first, middle and "
        "last day; the notebook's day slider picks one). Each panel shows the "
        "realised within-day queue (solid). On the signalised L_2 and L_6 it adds "
        "the controller's queue belief (dashed mean and band); the controller has "
        "no belief about the bypass L_5. On L_2 and L_5 it adds the belief of the "
        "travellers on the route through that link (alpha, beta): a dotted line "
        "and band with markers, each traveller placed at the minute it reaches "
        "the queue, averaged per minute, the band their spread. L_6 carries the "
        "exogenous C--D stream, so it shows the controller only.",
        "read": "Where a belief sits on the realised curve, that agent has a "
        "consistent picture of the queue; across the columns the beliefs close in "
        "on it. The traveller line has a within-day shape because travellers who "
        "depart at different minutes meet different queues. A wide band means "
        "they disagree, and missing markers are minutes when nobody took the "
        "route (often the peak on L_2). Rows share a y-axis, so the days compare "
        "directly.",
    },
    "plot_coupled_within_day": {
        "title": "Coupled within-day: flow & green split",
        "slider": None,
        "what": "A grid with one column per representative day and two rows. Top: "
        "within-day traveller flow on the intersection route alpha (blue) and "
        "bypass beta (coral). Bottom: the controller's green split phi_2: "
        "realised (solid) vs planned/believed (dots).",
        "read": "The controller's half of the coupled decision; the travel-time "
        "chart above is the travellers' half. Where the realised and believed "
        "phi_2 differ, the controller reacted to queues that differed from its "
        "typical-day belief.",
    },
    "plot_information_cost": {
        "title": "System cost by information setting",
        "slider": None,
        "what": "(a) The daily system cost, one line per setting in its colour "
        "(with ten seeds: the mean and a 95% band). (b) The change against BL, in "
        "percent, of the steady-state system cost (slate), the mean A-B travel "
        "time (sage) and the mean C-D travel time (terracotta), over the last 30 "
        "days (with ten seeds: 95% intervals of the seed-paired difference).",
        "read": "A line below BL in (a), or a bar below zero in (b), is a "
        "setting that is cheaper than telling travellers nothing. Compare the "
        "sage and terracotta bars to see which stream gains or pays.",
    },
    "plot_information_uncertainty": {
        "title": "How certain each layer becomes",
        "slider": None,
        "what": "(a) The travellers' mean posterior SD on the travel time of the "
        "intersection route alpha. (b) The controller's posterior SD on the daily "
        "queueing delay at the junction. One line per setting.",
        "read": "A lower line is a more certain agent. Compare the order of the "
        "settings here with their order in system cost above.",
    },
    "plot_information_beliefs": {
        "title": "What travellers believe about the intersection",
        "slider": None,
        "what": "One panel per quantity, over the last 30 days: (a) the believed "
        "queue on the intersection route alpha, (b) the believed green split it "
        "receives, (c) the share of travellers choosing it. Each setting is a dot "
        "in its colour (with ten seeds, whiskers are the SD across seeds); BL is "
        "the dashed line, with its SD as a grey band.",
        "read": "A dot left of the dashed line is lower than under BL. A shorter "
        "believed queue makes alpha look better and a smaller believed green "
        "split makes it look worse; see in (c) whether the share choosing alpha "
        "follows.",
    },
    "animate_information_pair": {
        "title": "BL next to another setting, day by day",
        "slider": None,
        "what": "An animation, one frame per day, of two settings side by side: "
        "the flow on the intersection route alpha (blue) and the bypass beta "
        "(coral, dashed) on top, and the queue L_2 below. Axes are fixed across "
        "frames and settings.",
        "read": "Watch whether the flow on alpha and the queue L_2 move together "
        "from day to day: travellers returning to the intersection rebuild its "
        "queue.",
    },
    "animate_information_settings": {
        "title": "The settings day by day",
        "slider": None,
        "what": "An animation, one frame per day: the flow on the intersection "
        "route alpha (left) and on the bypass beta (right), one line per setting "
        "in its colour from the key at the top of the page. With *All* every "
        "setting is drawn; pick one setting to see it next to BL. Axes are fixed "
        "across frames.",
        "read": "Watch how far the alpha lines rise above BL around the peak: "
        "that is travellers returning to the intersection.",
    },
    "plot_information_day": {
        "title": "One day, all settings",
        "slider": "day",
        "what": "The realised travel time on the intersection route alpha "
        "(left) and the travellers' mean predicted travel time on it, by "
        "departure minute (right), one line per setting in its colour.",
        "read": "Compare the two panels for one colour: where the believed line "
        "sits below the realised one, travellers expected alpha to be quicker "
        "than it was.",
    },
    "plot_demand_levels": {
        "title": "The demand levels",
        "slider": None,
        "what": "The A-B demand (left) and the C-D demand (right) over the time "
        "of day at each demand level, in the colour every chart on this page "
        "uses for that level.",
        "read": "Only the peaks grow with the level; the demand at the start and "
        "the end of the day stays the same.",
    },
    "animate_demand_levels": {
        "title": "The demand levels day by day",
        "slider": None,
        "what": "An animation, one frame per day: the flow on the intersection "
        "route alpha (left), on the bypass beta (middle) and the green split "
        "phi_2 (right), one line per demand level in its colour. Axes are fixed "
        "across frames.",
        "read": "Watch each level settle from day to day, and how far apart the "
        "levels end up.",
    },
    "plot_benchmark_cost": {
        "title": "System cost by controller",
        "slider": None,
        "what": "(a) The daily system cost per controller on a log scale, in its "
        "colour and line style (with ten seeds: the mean and a 95% band). (b) The "
        "change against AIF, in percent, of the steady-state system cost (slate), "
        "the mean A-B travel time (sage) and the mean C-D travel time "
        "(terracotta), over the last 30 days; the fixed-time plans are left out, "
        "as in the paper (with ten seeds: 95% intervals of the seed-paired "
        "difference). With the paper's data this is Figure 9.",
        "read": "A line below AIF in (a), or a bar below zero in (b), is cheaper "
        "than AIF. Compare the sage and terracotta bars to see which stream pays.",
    },
    "plot_benchmark_heatmaps": {
        "title": "Green split by controller",
        "slider": None,
        "what": "The green split phi_2 for A-B as a day x time-of-day heatmap, one "
        "panel per controller, on one colour scale: white is an even split "
        "(0.45), blue less green for A-B, red more. Constant fixed-time plans are "
        "left out. With the paper's data this is Figure 10 (seed 42).",
        "read": "Smooth colour from one cell to the next is a steady signal; "
        "speckle is a controller switching the split back and forth.",
    },
    "plot_benchmark_queues": {
        "title": "Queues on the last day",
        "slider": None,
        "what": "The queue on the A-B approach L_2 (left) and on the C-D approach "
        "L_6 (right) over the last simulated day, one line per controller. With "
        "the paper's data this is one demand column of Figure 11 (seed 42).",
        "read": "The C-D stream has no other route, so a high L_6 is a controller "
        "that gives C-D too little green.",
    },
    "plot_benchmark_by_demand": {
        "title": "Cost relative to PI* across demand levels",
        "slider": None,
        "what": "For each adaptive controller, its system cost relative to the "
        "perfect information baseline PI* (%) at each demand level, mean over ten "
        "seeds with the SD as whiskers (the paper's Table 5 as a chart; fixed-time "
        "plans omitted).",
        "read": "A lower line is closer to the best a fixed plan can reach with "
        "perfect information.",
    },
    "animate_benchmark_queues": {
        "title": "The controllers day by day",
        "slider": None,
        "what": "An animation, one frame per day: the queue on L_2 (left) and on "
        "L_6 (right), one line per controller. Axes are fixed across frames.",
        "read": "Watch which controllers let the C-D queue L_6 grow, and which "
        "settle into a steady daily pattern.",
    },
    "plot_benchmark_day": {
        "title": "One day, by controller",
        "slider": "day",
        "what": "On the inspected day, one line per controller: the green split "
        "phi_2 (left), the queue on L_2 (middle) and on L_6 (right).",
        "read": "Read the three panels at the same time of day: a change in the "
        "split should show up in the queues shortly after.",
    },
    "plot_co_adaptation": {
        "title": "Across days",
        "slider": None,
        "what": "(a) The share of travellers taking the intersection route, "
        "P_alpha, and (b) the green split phi_2, each as a day x time-of-day "
        "heatmap: a column is one day, read from the bottom (start of the day) "
        "up. For phi_2, white is an even split of the usable green (0.45), blue "
        "less green for A--B and red more. (c) The daily system cost (black) and, "
        "on the right axis, the controller's uncertainty about the daily queueing "
        "delay (red dashed). This is Figure 3 of the paper.",
        "read": "If the columns stop changing from one day to the next, route "
        "choice and the signal policy have settled. Compare the slope of the two "
        "lines in (c) to see how cost and uncertainty change over the run.",
    },
    "plot_within_day_profile": {
        "title": "Within one day",
        "slider": "day",
        "what": "(a) Top: the flow on the intersection route alpha (blue) and the "
        "bypass beta (coral, dashed). Bottom: the green split phi_2 the controller "
        "applied (line) and the split its belief alone would give (dots). "
        "(b) The realised travel time (line) and the travellers' mean predicted "
        "travel time (dots), route alpha on top and beta below. (c) The realised "
        "queue on L_2 (top) and L_6 (bottom) with the controller's belief (black "
        "dashed, band +/-1 SD). The dotted vertical line marks the time of day "
        "chosen with the time slider, the moment the network view below shows. "
        "With the last day selected this is Figure 4 of the paper.",
        "read": "Read each column from top to bottom at the same time of day. "
        "Where dots sit away from their line, that agent's belief differs from "
        "what happened on this day.",
    },
    "plot_learning_uncertainty": {
        "title": "Learning uncertainty over days",
        "slider": None,
        "what": "(a) The travellers' mean posterior SD on the travel time of route "
        "alpha (blue) and beta (coral). (b) The controller's learned queue "
        "observation-noise SD on L_2 (blue) and L_6 (amber); these lines stay flat "
        "when observation-noise learning is off.",
        "read": "A falling curve is an agent becoming more certain. Compare how "
        "fast the two layers get there.",
    },
    "plot_within_day_by_setting": {
        "title": "Within-day belief vs reality by setting",
        "slider": None,
        "what": "One panel per communication setting (BL/CG/SN/CG+SN, and LC/LC+SN when run): the "
        "realised within-day travel time on the intersection route (line) vs the "
        "travellers' mean predictive-TT belief (dots), a few learning days "
        "overlaid as a shade gradient.",
        "read": "The closer the dots sit to the line, the better travellers "
        "predict the travel time they meet under that setting. Darker shades are "
        "later days.",
    },
    "plot_within_day_by_demand": {
        "title": "Within one day, by demand level",
        "slider": "day",
        "what": "One line per demand level in its colour: (a) the flow on the "
        "intersection route alpha, (b) the flow on the bypass beta, (c) the "
        "green split phi_2, over the time of day. With the last day selected "
        "this is Figure 7 of the paper.",
        "read": "Compare the levels at the peak: a lower alpha line with a higher "
        "beta line is more travellers on the bypass, and a lower phi_2 is more "
        "green for the C-D stream.",
    },
    "plot_across_day_by_demand": {
        "title": "Across days, by demand level",
        "slider": None,
        "what": "One line per demand level in its colour: (a) the daily share of "
        "travellers on the intersection route alpha, (b) the daily mean green "
        "split phi_2, (c) the daily system cost (solid, left axis) and the "
        "controller's uncertainty about the daily queueing delay (dashed, right "
        "axis). This is Figure 8 of the paper.",
        "read": "Lines that flatten out are a level that has settled. In (c), "
        "compare how fast each dashed line falls.",
    },
}

# Which charts each notebook shows, in display order. Drives both the generated
# end-of-notebook guide and the enforcing test (tests/test_chart_captions.py).
NOTEBOOK_CHARTS: dict[str, tuple[str, ...]] = {
    "coordination_mechanism": (
        "plot_demand_profile",
        "plot_co_adaptation",
        "plot_within_day_profile",
        "plot_learning_uncertainty",
        "plot_green_split_heatmap",
        "plot_network_state",
        "animate_days",
        "animate_route_flows",
        "animate_network_state",
    ),
    "benchmark_controllers": (
        "plot_benchmark_cost",
        "plot_benchmark_heatmaps",
        "plot_benchmark_queues",
        "plot_benchmark_by_demand",
        "animate_benchmark_queues",
        "plot_benchmark_day",
        "plot_pi_plans",
        "plot_pi_search_trace",
    ),
    "information_communication": (
        "plot_information_cost",
        "plot_information_uncertainty",
        "plot_information_beliefs",
        "plot_route_choice_heatmaps",
        "animate_information_settings",
        "plot_within_day_communication",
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
    "varying_demand": (
        "plot_demand_levels",
        "plot_within_day_by_demand",
        "plot_across_day_by_demand",
        "animate_demand_levels",
        "plot_network_state",
    ),
}

# --- summary-table registry (the quantitative companions to the charts) -----
# Parallel to CHART_GUIDE but for the DataFrame summary tables; no slider field
# (tables are static steady-state summaries). Rendered via
# ``notebook_io.table_block`` with a caption from :func:`table_caption`.
TABLE_GUIDE: dict[str, dict] = {
    "demand_ten_seed_table": {
        "title": "Ten seeds by demand level (stored runs)",
        "what": "Per demand level, over the last 30 of 90 days, mean +/- SD over "
        "seeds 42 to 51: the system cost and its day-to-day spread, the share of "
        "A-B flow on the intersection route alpha, the mean green split phi_2 "
        "and the daily peak queue. From the paper's benchmark runs, in which the "
        "controller forecasts from the previous day.",
        "read": "Read across a row to see how each quantity changes as the "
        "demand grows.",
    },
    "information_beliefs_table": {
        "title": "Travellers' beliefs and route choice (the paper's Table 2)",
        "what": "Per setting, over the last 30 days: the believed queue and the "
        "believed green split on the intersection route alpha, and the share of "
        "travellers choosing it. With ten seeds each cell is mean +/- SD across "
        "seeds.",
        "read": "Read across a row to compare settings with BL in the first "
        "column.",
    },
    "run_summary_table": {
        "title": "Run summary",
        "what": "Steady-state values (mean over the last recorded days, with "
        "their day-to-day std) for this single run: system cost, peak queue "
        "L_2+L_5+L_6, intersection share P_alpha, green-split variation, and the "
        "traveller / controller belief SDs.",
        "read": "`mean` is the level the run settles at and `std` how much it "
        "still varies from day to day.",
    },
    "controller_summary": {
        "title": "Controller summary",
        "what": "One row per controller: mean and day-to-day std of the daily "
        "system cost (and, when PI* is selected, the mean cost relative to PI* "
        "in percent, `dSC_vs_PI_pct`), the green-split variation (mean and std, "
        "signal stability), the mean daily peak queue L_2+L_5+L_6, and the mean "
        "daily peak on the C--D movement L_6.",
        "read": "Lower `mean_SC` is cheaper, lower `*_signal_variation` a "
        "steadier signal and lower peak-queue columns less congestion.",
    },
    "paper_benchmark_nominal": {
        "title": "Paper results at nominal demand (ten seeds)",
        "what": "The paper's steady-state benchmark table at nominal demand, from "
        "the committed ten-seed run summaries: per controller the mean cost and "
        "its SD across seeds, the mean seed-paired cost difference relative to the "
        "perfect information baseline PI* (`vs PI [%]`, a dash for PI* itself), "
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
        "read": "Lower `mean_SC` and a more negative `dSC_vs_BL_pct` are cheaper; "
        "lower `belief_SD_*` is a sharper belief. A setting can sharpen beliefs "
        "without lowering cost.",
    },
    "communication_cost_table": {
        "title": "Communication system-cost summary",
        "what": "One row per information setting (BL/CG/SN/CG+SN/LC/LC+SN): the average, "
        "best (lowest), worst (highest) and standard deviation of the daily "
        "system cost over the steady-state window.",
        "read": "Lower `mean_SC` is cheaper on average; a smaller gap between "
        "`best_SC` and `worst_SC`, or a smaller `std_SC`, is a steadier cost.",
    },
}

# Which tables each notebook renders, in display order (drives the table test
# and the end-of-notebook guide).
NOTEBOOK_TABLES: dict[str, tuple[str, ...]] = {
    "coordination_mechanism": ("run_summary_table",),
    "benchmark_controllers": ("controller_summary", "paper_benchmark_nominal",
                             "paper_benchmark_by_demand"),
    "information_communication": ("information_beliefs_table",),
    "perfect_information": ("pi_plans", "controller_summary", "pi_transfer_summary",
                            "pi_transfer_sweep", "pi_search_result"),
    "varying_demand": ("demand_ten_seed_table",),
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
