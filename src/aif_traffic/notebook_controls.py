"""Single source of truth for the experiment notebooks' parameter controls.

Every experiment notebook (``notebooks/0[1-5]_*.py``) builds its parameter panel
from this module instead of hand-defining ``mo.ui`` widgets inline, so the
controls stay **consistent across experiments**: the same control always has the
same range, default, label and one-line description, and the panel always renders
in the same order and grouping.

Usage in a notebook controls cell::

    from aif_traffic import notebook_controls as nc

    days = nc.days(); seed = nc.seed(); control_interval = nc.control_interval()
    ...                                   # build the controls this experiment needs
    run_btn = mo.ui.run_button(label="Run experiment")
    controls = nc.standard_panel({
        "days": days, "seed": seed, "control_interval": control_interval, ...
    }, run_btn)
    controls

Each control is created as a named global in the cell (so downstream cells read
``days.value`` etc. and marimo's reactivity works); :func:`standard_panel` lays out
whichever subset was passed.

Convention (see CLAUDE.md): do **not** hand-define ``mo.ui`` sliders/checkboxes for
the parameter panel in a notebook: add or change a control here. ``compliance`` is
only meaningful where a controller->traveller channel is gated (the belief-sharing
option of Experiment 3). The per-notebook ``day_sel`` / ``tod_sel`` day-inspection
sliders are *not* parameter controls and are exempt.
"""

from __future__ import annotations

import marimo as mo


# ---------------------------------------------------------------------------
# Canonical one-line descriptions (channel-agnostic, reused verbatim everywhere).
# ---------------------------------------------------------------------------
DESCRIPTIONS: dict[str, str] = {
    "days": "Recorded days to simulate (after any warm-up days).",
    "warmup": (
        "Days run before recording starts, so the output skips the cold start. "
        "0 by default: the whole run is recorded."
    ),
    "seed": "Master seed for every random element of the run.",
    "n_agents": (
        "Simulated travellers in the A--B population. The demand profile does not "
        "change; fewer travellers make the route shares coarser and the runs "
        "faster. The paper uses 2000."
    ),
    "time_step": (
        r"Simulation time step $\Delta t$ in minutes (default $5$). Smaller steps "
        r"resolve the within-day dynamics better and run slower. It also sets the "
        r"free-flow delays $\lfloor F_\ell/\Delta t\rfloor$."
    ),
    "control_interval": (
        "Minutes between green-split decisions, and the controller's prediction "
        "horizon for scoring each split."
    ),
    "demand_scale": (
        r"Scales peak A--B and C--D demand. $>1$ pushes the junction toward "
        r"saturation and makes the control problem harder."
    ),
    "demand_levels": (
        r"The peak-demand levels to run, each a separate run (about 3 minutes "
        r"each the first time). The paper uses $0.8$, $1.0$, $1.2$ and $1.4$."
    ),
    "bypass_capacity_scale": (
        r"Scales the capacity of the bypass (link 5). Below $1$ the bypass can "
        r"congest, which makes the intersection route relatively more attractive; "
        r"$1$ is the default network."
    ),
    "traveller_window": (
        "Days each traveller's smoother keeps when *assume stationary "
        "environment* is off. Shorter reacts faster; longer is steadier."
    ),
    "controller_window": (
        "Days of queue readings the AIF controller's smoother keeps when "
        "*assume stationary environment* is off. Shorter adapts faster but is "
        "noisier."
    ),
    "learn_noise": (
        "Infer the observation-noise SD instead of fixing it (a conjugate Gamma "
        "posterior on each precision, fit by variational Bayes). On by default; "
        "the belief band is then set by the data, not by `sigma_obs`."
    ),
    "stationary": (
        "Both layers' smoothers keep every observed day, so beliefs accumulate "
        "evidence and converge. On by default, and the window sliders are then "
        "ignored. Off: rolling-window smoothers, for an environment that changes."
    ),
    "noise_regime": (
        "Measurement noise on what travellers observe (travel time, queue, green "
        "split). **off**: exact observations and deterministic route choice. "
        "**medium** (default) is the realistic level; **low** and **high** halve "
        "and double it."
    ),
    "comm_mechanism": (
        "Which information channel to sweep. **Extra observations**, the paper's "
        "experiment: the realised queue (CG) or green split (SN) of the route not "
        "taken, and the live queues (LC). **Belief sharing**: the AIF "
        "controller's own forecast (QB, SP), fused by compliant travellers. "
        "**Both**: each channel alone and combined. **Disable**: BL only."
    ),
    "compliance": (
        "Fraction of travellers that fuse the controller's shared belief. At $0$ "
        "the shared belief is ignored and the setting collapses onto the baseline."
    ),
    "gamma": (
        r"AIF action precision $\gamma^c$. Higher $\to$ a sharper preference for "
        r"the lowest-EFE split (more decisive control)."
    ),
    "omega": (
        r"AIF balance weight in the preference $\Sigma^c_{\mathrm{pref}}$: "
        r"penalises capacity-normalised queue imbalance between the two movements. "
        r"$0$ = only total queue matters."
    ),
    "sigma_pref": (
        r"AIF preferred-queue tolerance (veh): the SD of the *empty queues* "
        r"preference. Smaller $\to$ less tolerant of any residual queue."
    ),
    "phi_grid": "Number of candidate green splits the AIF controller scores each decision.",
    "k_L": (
        "Gain of the reactive (SCOOT-like) feedback RF on the queue imbalance "
        r"$L_2-L_6$ ($10^{-3}$ in the paper). The tuned RF* ignores it and uses "
        "the gain tuned for the demand level."
    ),
    "controllers": (
        "Which controllers of the paper's benchmark to run. The default is the "
        "set the paper plots (FT1, PI*, RF*, MP, RW*, AC, AIF); FT2, FT3 and the "
        "paper-gain RF appear in its tables only. Each added controller is "
        "another full run."
    ),
    "forecast": (
        "Inflow forecast of the model-based controllers AC and AIF. The paper's "
        "benchmark forecasts from the **previous day's** inflows; the **same "
        "day's** planned inflows are the setting of its appendix comparison and "
        "of the other experiments. The other controllers do not forecast."
    ),
    "pi_level": (
        r"Demand level of the PI\* run: the stored plan tuned at this level runs "
        "against AIF at the same demand. The levels are those at which the paper "
        "tuned a plan."
    ),
    "tuning_demand": (
        "Demand level whose plan is transferred to the test demand; **Tune now** "
        "also searches at this level."
    ),
    "test_demand": (
        r"Demand at which the transferred plan, the plan tuned there (PI\*, when "
        "one is stored for this level) and AIF run."
    ),
    "pi_plan_source": (
        "Which plan for the tuning demand is transferred: the stored plan from the "
        "paper's search, or the plan from the last **Tune now** run."
    ),
    "pi_grid_step": (
        "Step of the split grid from 0.10 to 0.75 that **Tune now** searches. "
        "0.05 is the paper's coarse grid; 0.10 needs about half the runs."
    ),
    "tuning_seed": (
        "Seed on which **Tune now** scores the candidate plans. The live plan, "
        "the stored plan and the best constant split are then compared on the "
        "seed under *Simulation*, so the comparison is out of sample unless the "
        "two seeds are equal. The paper tunes on seeds 100 to 104."
    ),
}


# ---------------------------------------------------------------------------
# Control builders, one per control, returning a fresh widget with the
# canonical range / default / label. (marimo needs a new element per cell run.)
# ---------------------------------------------------------------------------
def days():
    return mo.ui.slider(10, 180, value=90, label="days", debounce=True)


def warmup():
    return mo.ui.slider(0, 90, value=0, label="warm-up days", debounce=True)


def seed():
    return mo.ui.slider(0, 100, value=42, label="seed", debounce=True)


def n_agents():
    return mo.ui.slider(200, 2000, step=100, value=2000, label="travellers", debounce=True)


def time_step():
    return mo.ui.slider(1, 10, value=5, label="time step [min]", debounce=True)


def control_interval():
    return mo.ui.slider(1, 30, value=10, label="control interval [min]", debounce=True)


def demand_levels():
    return mo.ui.multiselect(
        options=["0.6x", "0.8x", "1.0x", "1.2x", "1.4x", "1.6x"],
        value=["0.8x", "1.0x", "1.2x", "1.4x"],
        label="demand levels",
    )


def demand_scale():
    return mo.ui.slider(0.5, 2.5, step=0.1, value=1.0, label="demand scale", debounce=True)


def bypass_capacity_scale():
    return mo.ui.slider(0.1, 1.5, step=0.05, value=1.0,
                        label="bypass capacity scale", debounce=True)


def traveller_window(disabled: bool = False):
    return mo.ui.slider(0, 60, value=30, label="traveller window [days]",
                        disabled=disabled, debounce=True)


def controller_window(disabled: bool = False):
    return mo.ui.slider(0, 60, value=30, label="controller window [days]",
                        disabled=disabled, debounce=True)


def learn_noise():
    return mo.ui.checkbox(value=True, label="learn observation noise (VB)")


def stationary():
    return mo.ui.checkbox(value=True, label="assume stationary environment")


def noise_regime():
    return mo.ui.dropdown(
        options=["off", "low", "medium", "high"],
        value="medium",
        label="noise regime",
    )


def comm_mechanism():
    return mo.ui.dropdown(
        options=["Disable", "Extra observations", "Belief sharing", "Both"],
        value="Extra observations",
        label="communication mechanism",
    )


def compliance():
    return mo.ui.slider(0.0, 1.0, step=0.05, value=1.0, label="compliance", debounce=True)


def gamma():
    return mo.ui.slider(0.5, 20.0, step=0.5, value=4.0, label="AIF gamma", debounce=True)


def omega():
    return mo.ui.slider(0.0, 0.2, step=0.005, value=0.02, label="AIF omega", debounce=True)


def sigma_pref():
    return mo.ui.slider(5.0, 60.0, step=1.0, value=20.0, label="AIF sigma_pref [veh]", debounce=True)


def phi_grid():
    return mo.ui.slider(3, 40, value=20, label="candidate splits K", debounce=True)


def k_L():
    return mo.ui.slider(1e-4, 5e-3, step=1e-4, value=1e-3, label="reactive k_L", debounce=True)


def controllers():
    """Benchmark controllers to run: options map the paper abbreviations to the
    roster keys of :mod:`aif_traffic.benchmark` (``.value`` is a list of keys)."""
    from .benchmark import PAPER_FIGURE_SET, ROSTER
    from .plotting.palette import controller_label

    options = {controller_label(k): k for k in ROSTER}
    return mo.ui.multiselect(
        options=options,
        value=[controller_label(k) for k in PAPER_FIGURE_SET],
        label="controllers",
    )


def forecast():
    return mo.ui.dropdown(
        options={"previous day's inflows": "previous_day",
                 "same day's planned inflows": "oracle"},
        value="previous day's inflows",
        label="AC / AIF inflow forecast",
    )


def _tuned_levels() -> dict[str, float]:
    from .pi_tuning import stored_plans

    return {f"{lvl:.1f}×": lvl for lvl in stored_plans()}


def pi_level():
    levels = _tuned_levels()
    return mo.ui.dropdown(options=levels, value="1.0×" if "1.0×" in levels else next(iter(levels)),
                          label=r"PI\* demand level")


def tuning_demand():
    levels = _tuned_levels()
    return mo.ui.dropdown(options=levels, value="1.0×" if "1.0×" in levels else next(iter(levels)),
                          label="tuning demand")


def test_demand():
    return mo.ui.slider(0.5, 2.5, step=0.1, value=1.4, label="test demand", debounce=True)


def pi_plan_source():
    return mo.ui.dropdown(
        options={"stored plan (paper search)": "stored",
                 "plan from Tune now": "live"},
        value="stored plan (paper search)",
        label="transferred plan",
    )


def pi_grid_step():
    return mo.ui.dropdown(options={"0.05": 0.05, "0.10": 0.10}, value="0.05",
                          label="search grid step")


def tuning_seed():
    return mo.ui.slider(0, 200, value=100, label="tuning seed", debounce=True)


# ---------------------------------------------------------------------------
# Canonical layout: fixed order + grouping. ``standard_panel`` renders only the
# controls that were passed, so notebooks select a subset but the structure,
# order and descriptions are identical across experiments.
# ---------------------------------------------------------------------------
_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Run setup", ("days", "warmup", "seed", "n_agents", "time_step")),
    ("Traffic scenario", ("demand_scale", "demand_levels", "bypass_capacity_scale")),
    ("Signal controller", ("control_interval", "gamma", "omega", "sigma_pref",
                           "phi_grid")),
    # The window sliders sit under (and are disabled by) the stationary toggle;
    # they only bite in the rolling-window (non-stationary) mode.
    ("Learning and observation", ("learn_noise", "noise_regime", "stationary",
                                  "traveller_window", "controller_window")),
    ("Information for travellers", ("comm_mechanism", "compliance")),
    ("Benchmark", ("controllers", "forecast", "k_L")),
    ("Perfect information", ("pi_level", "tuning_demand", "test_demand",
                             "pi_plan_source", "pi_grid_step",
                             "tuning_seed")),
)

# One line per group: what this set of controls changes in the experiment.
GROUP_NOTES: dict[str, str] = {
    "Run setup": "How long and how finely the simulation runs, and which random "
                 "seed it uses. Seed 42 is the run shown in the paper.",
    "Traffic scenario": "The traffic the network faces: how heavy the demand is "
                        "and how much the bypass can carry.",
    "Signal controller": "How often the controller acts, and the Active Inference "
                         "controller's preferences and choices.",
    "Learning and observation": "What the agents observe, how noisy it is, and "
                                "how much of the past their beliefs keep.",
    "Information for travellers": "What the controller tells travellers about the "
                                  "network, and who listens.",
    "Benchmark": "Which controllers to compare, and how they forecast demand.",
    "Perfect information": "How the perfect-information baseline is tuned and "
                           "tested.",
}

_BOX_STYLE = {
    "border": "1px solid #e2e8f0",
    "border-radius": "12px",
    "padding": "12px 16px",
    "background": "#fbfcfd",
}


def _row(widget, desc: str):
    """A control row: the widget beside its one-line explanation."""
    return mo.hstack([widget, mo.md(desc)], widths=[2, 3], align="center", gap=1)


def standard_panel(widgets: dict, run_btn, *, title: str = "## Parameters"):
    """Render the parameter panel for the controls in ``widgets`` (name -> widget).

    Lays out the controls in the canonical :data:`_GROUPS` order with group
    headers, each paired with its :data:`DESCRIPTIONS` text via :func:`_row`, and
    appends ``run_btn`` last. Only groups with at least one present control are
    shown, so every notebook gets an identically-structured panel for whatever
    subset it uses. Raises ``KeyError`` if an unknown control name is passed."""
    unknown = set(widgets) - set(DESCRIPTIONS)
    if unknown:
        raise KeyError(f"unknown control(s) not defined in notebook_controls: {sorted(unknown)}")
    boxes = [mo.md(title)]
    for header, names in _GROUPS:
        present = [(n, widgets[n]) for n in names if n in widgets]
        if not present:
            continue
        head = mo.md(f"**{header}**  \n<span style='color:#64748b'>"
                     f"{GROUP_NOTES[header]}</span>")
        rows = [head] + [_row(w, DESCRIPTIONS[n]) for n, w in present]
        boxes.append(mo.vstack(rows, gap=0.5).style(_BOX_STYLE))
    boxes.append(run_btn)
    return mo.vstack(boxes, gap=0.8)
