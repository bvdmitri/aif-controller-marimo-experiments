"""Landing page for the AIF-controller traffic experiments.

Markdown only (no simulation, no controls): the two-layer model, the
controllers, the information channels for travellers, and the experiment
notebooks in the order of the paper.
"""

import marimo

__generated_with = "0.23.7"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from aif_traffic.usage_log import usage_log

    _usage = usage_log("00_introduction")
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # Active Inference traffic control: experiment companion

        These notebooks accompany our paper on a two-layer Active Inference model of
        traffic, which extends our IWAI route-choice model with a signal controller.
        Travellers choose routes and the controller allocates green time; both are
        Active Inference agents, and neither sees the whole picture. The notebooks rerun
        the paper's experiments and let you change their settings.

        Three questions run through them. How do travellers and the controller
        coordinate without a coordinator? Which information helps travellers, and which
        makes things worse? How does the Active Inference controller compare with
        established signal control?

        **The network.** Travellers from $A$ to $B$ choose between

        * the **intersection route** $\alpha$, through a signalised junction, and
        * the **bypass** $\beta$, longer but with enough capacity that it does not queue,

        while a $C\to D$ stream $\gamma$ crosses the junction and competes for green
        time. The controller splits the green between the two movements: link 2 for
        A--B and link 6 for C--D.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Two layers

        * **Travellers (micro layer).** Each A--B traveller holds a Gaussian belief
          over its route's free-flow time, capacity, queue and green split
          $(F, C, L, \phi)$, observes only the route it took, and chooses by minimising
          expected free energy over its predicted travel time. This is the IWAI model,
          extended with the green split.

        * **Controller (macro layer).** All controllers share one interface, so they
          can be swapped:

          * **fixed-time** FT1, FT2, FT3: a constant split;
          * **perfect information baseline** PI\*: one split for each third of the day,
            chosen by replaying the same days with the true demand and the travellers'
            responses; a reference no real controller can match;
          * **reactive** RF, RF\*: shifts green towards the longer queue (SCOOT-like);
          * **max pressure** MP and **real-time Webster** RW\*: rules based on queues
            and on measured arrivals;
          * **anticipatory** AC: takes the split with the lowest predicted cost;
          * **AIF**: the Active Inference controller. It keeps a belief over the
            junction queues $(L_2, L_6)$ and takes the split that minimises expected free
            energy against a preference for low, balanced queues.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Information for travellers

        The controller sees the whole junction and can tell travellers about it:

        * **extra observations** (CG, SN): after the day, the realised queue (CG) or
          green split (SN) of the route a traveller did not take, folded into its
          belief;
        * **live congestion** (LC, LC+SN): the current queues of both routes just
          before departure, for that day's choice only;
        * **controller-belief broadcast** (QB, SP; exploratory, not in the paper): the
          AIF controller's own forecast, which compliant travellers fuse with their
          beliefs at decision time. The compliance fraction applies to this channel
          only.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## The experiments, in the paper's order

        1. **`01_coordination_mechanism`** (Section 5.2): the AIF controller and one
           traveller population with no information channel. How the two layers adapt
           to each other within a day and across days.
        2. **`03_information_communication`** (Section 5.3): what travellers are told.
           In the paper, relaying the queue of the route not taken raises the system
           cost, showing live queues raises it more, and relaying the green split
           lowers it. The notebook shows why.
        3. **`05_robustness`** (Section 5.4): the same coupled system at demand from
           0.8× to 1.4× the nominal peak.
        4. **`02_controller_benchmark`** (Section 5.5): AIF against the benchmark
           controllers. In the paper AIF is the cheapest adaptive controller at every
           demand level, and only the non-deployable PI\* is cheaper, by 1 to 10%.
        5. **`04_perfect_information`** (partly beyond the paper): the PI\* plans on
           their own, what a plan costs at a demand it was not tuned for, and a live
           version of the plan search.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## How to run

        * **Tests**: `uv run --extra dev pytest tests/ -q`
        * **Headless smoke test** of every notebook: `uv run python scripts/smoke_notebooks.py`
        * **A notebook**: `uv run marimo edit notebooks/00_introduction.py`

        Runs are reproducible: the inference is closed form (Gaussian smoothers and
        expected free energy, no sampling), and every random element of the simulation
        follows the seed.
        """
    )
    return


if __name__ == "__main__":
    app.run()
