"""The benchmark roster used by the live benchmark notebook.

Pins that the notebook's controllers are the paper's (Section 5.5): the roster
matches the palette order, the specs map as in the multi-seed runner
(``experiments/lib.py``), the embedded tuned settings equal the committed
``chosen.json``, and the comparison helpers handle the full roster (constant
plans left out of the green-split heatmaps, the PI-relative summary column).
"""

from __future__ import annotations

import json
from dataclasses import replace

import matplotlib
import pytest

matplotlib.use("Agg")

from aif_traffic import benchmark as bm  # noqa: E402
from aif_traffic.parameters import (  # noqa: E402
    AIFControllerSpec,
    CohortSpec,
    FixedTimeControllerSpec,
    MaxPressureControllerSpec,
    Params,
    PopulationParams,
    ReactiveControllerSpec,
    SimParams,
    TimeOfDayFixedTimeControllerSpec,
    WebsterAdaptiveControllerSpec,
)
from aif_traffic.plotting import palette  # noqa: E402


def test_roster_matches_palette_and_labels():
    assert bm.ROSTER == palette.CTRL_ORDER
    assert set(bm.PAPER_FIGURE_SET) <= set(bm.ROSTER)
    for k in bm.ROSTER:
        assert k in palette.CTRL_LABELS and k in palette.CTRL_ABBR
    assert set(bm.EXPERIMENT_NAMES.values()) == set(bm.ROSTER)


def test_tuned_fallback_matches_committed_settings():
    if not bm.TUNED_FILE.exists():
        pytest.skip("chosen.json not available")
    tuned = json.loads(bm.TUNED_FILE.read_text())["tuned"]
    assert set(tuned) == set(bm.TUNED_FALLBACK)
    for level, t in bm.TUNED_FALLBACK.items():
        assert tuned[level]["SFT"] == pytest.approx(t["SFT"])
        assert tuned[level]["RF"] == pytest.approx(t["RF"])
        assert int(tuned[level]["RW"]) == int(t["RW"])


def test_tuned_level_is_nearest():
    assert bm.tuned_settings(1.0)[0] == 1.0
    assert bm.tuned_settings(0.5)[0] == 0.8
    assert bm.tuned_settings(2.5)[0] == 1.6
    assert bm.tuned_settings(1.1)[0] == 1.0  # ties go to the lower level


def test_specs_follow_the_runner_mapping():
    phi_sat = Params().signal.phi_sat
    specs = bm.benchmark_specs(bm.ROSTER, demand_scale=1.0, phi_sat=phi_sat,
                               control_interval_min=10)
    assert list(specs) == list(bm.ROSTER)
    _, t = bm.tuned_settings(1.0)
    for key, phi2 in bm.FIXED_TIME_PHI2.items():
        assert isinstance(specs[key], FixedTimeControllerSpec)
        assert specs[key].phi2_frac * phi_sat == pytest.approx(phi2)
    assert specs["fixed_time"] == FixedTimeControllerSpec()  # FT1 is the default plan
    pi = specs["perfect_info"]
    assert isinstance(pi, TimeOfDayFixedTimeControllerSpec)
    assert pi.phi2 == pytest.approx(tuple(t["SFT"]))
    assert specs["reactive"] == ReactiveControllerSpec(k_L=bm.RF_PAPER_GAIN)
    assert specs["reactive_tuned"].k_L == pytest.approx(t["RF"])
    assert specs["max_pressure"] == MaxPressureControllerSpec(
        mode="bangbang", feedback="interval_mean")
    assert specs["webster"] == WebsterAdaptiveControllerSpec(
        window_min=int(t["RW"]), include_queue=False, fallback="equal")
    with pytest.raises(KeyError):
        bm.benchmark_specs(["not_a_controller"])


def _small(controller):
    return replace(
        Params.default(),
        sim=SimParams(days=4, h_min=40, dt_min=1, burn_in=0, seed=3),
        population=PopulationParams(cohorts=(CohortSpec(n_agents=30),)),
        controller=controller,
    ).with_noise_regime("off").with_stationary(True)


@pytest.fixture(scope="module")
def small_results():
    from aif_traffic.simulator import run_experiment

    specs = bm.benchmark_specs(["fixed_time", "perfect_info", "max_pressure"],
                               control_interval_min=10)
    specs["aif"] = AIFControllerSpec(control_interval_min=10, horizon_min=10)
    return {k: run_experiment(_small(s), seeds=[3]) for k, s in specs.items()}


def test_summary_reports_cost_relative_to_reference(small_results):
    from aif_traffic.plotting import controller_summary

    plain = controller_summary(small_results)
    assert "dSC_vs_PI_pct" not in plain.columns
    df = controller_summary(small_results, reference="perfect_info")
    assert "dSC_vs_PI_pct" in df.columns
    ref_row = df[df["controller"] == palette.controller_label("perfect_info")]
    assert float(ref_row["dSC_vs_PI_pct"].iloc[0]) == pytest.approx(0.0)


def test_green_split_heatmaps_skip_constant_plans(small_results):
    import matplotlib.pyplot as plt

    from aif_traffic.plotting import plot_green_split_heatmaps_by_controller

    fig = plot_green_split_heatmaps_by_controller(small_results)
    titles = {ax.get_title() for ax in fig.axes if ax.get_visible() and ax.get_title()}
    assert palette.controller_label("fixed_time", abbr=True) not in titles
    assert palette.controller_label("aif", abbr=True) in titles
    plt.close(fig)
    only_ft = {"fixed_time": small_results["fixed_time"]}
    fig = plot_green_split_heatmaps_by_controller(only_ft)  # falls back to showing it
    plt.close(fig)
