"""Landing page for the AIF-controller traffic experiments.

Markdown only (no simulation, no controls): the two-layer model, the
controllers, the information channels for travellers, and the experiment
notebooks in the order of the paper.
"""

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium", css_file="assets/custom.css")


@app.cell
def _():
    import marimo as mo

    from aif_traffic.usage_log import usage_log

    _usage = usage_log("00_introduction")
    return (mo,)


@app.cell
def _(mo):
    from aif_traffic.notebook_io import nav_bar as _nav_bar

    mo.vstack([
        _nav_bar("00_introduction.py"),
        mo.md("# Active Inference for Adaptive Traffic Management: interactive experiments"),
        mo.Html(
            "<p class='lead'>This dashboard accompanies the paper <em>Active "
            "Inference for Adaptive Traffic Management: A Unified Framework for "
            "Route Choice and Signal Control</em>. Travellers choose routes and a "
            "signal controller allocates green time; both are Active Inference "
            "agents, and neither sees the whole picture. Here you can rerun the "
            "paper's experiments in your browser, check its key findings yourself, "
            "and change the settings to explore beyond them.</p>"
        ),
        mo.md(r"""
    Each notebook follows one subsection of the paper's Section 5. Its default
    settings are those of the paper, so a single click reproduces the result for
    one seed (the paper averages ten seeds, so the numbers differ slightly but the
    findings hold). Each notebook states the finding it reproduces, tells you which
    chart or number to check, and suggests what to try next.
    """),
    ])
    return


@app.cell
def _(mo):
    mo.vstack([
        mo.md("## The network"),
        mo.image(
            src=mo.notebook_dir() / "assets" / "network_diagram.png",
            alt="The network: travellers from A to B take the intersection route "
                "or the bypass; a C to D stream crosses the signalised junction.",
            width="85%",
            style={"display": "block", "margin": "0 auto"},
        ),
        mo.md(r"""
    Travellers from $A$ to $B$ choose between

    * the **intersection route** $\alpha$, through a signalised junction, and
    * the **bypass** $\beta$, longer but with enough capacity that it does not queue,

    while a $C\to D$ stream $\gamma$ crosses the junction and competes for green
    time. The controller splits the green between the two movements: link 2 for
    A--B and link 6 for C--D.
    """),
    ])
    return


@app.cell
def _(mo):
    _traveller = mo.md(r"""
    Thousands of A--B travellers each choose a route once a day: the
    intersection route $\alpha$ or the bypass $\beta$. A traveller prefers a short
    travel time, believes it can predict each route's travel time from that route's
    conditions (including the green split at the junction), and observes only the
    route it takes. Its beliefs improve from day to day.
    """).text
    _controller = mo.md(r"""
    One controller at the junction sets the green split every 10 minutes. It
    prefers short, balanced queues on the two approaches (links 2 and 6), and
    believes it can predict how these queues develop over the day from the queues it
    has observed on earlier days.
    """).text
    mo.vstack([
        mo.md(r"""
    ## Two types of agents

    Both types of agent follow the same loop: they hold a belief about the parts of
    the network they care about, update it from what they observe, and choose the
    action that minimises expected free energy. That balances reaching what they
    prefer against learning what they are unsure about.
    """),
        mo.Html(
            "<div class='card-grid'>"
            "<div class='card traveller'><span class='tag'>MICRO LAYER</span>"
            f"<h4>Traveller agents</h4>{_traveller}</div>"
            "<div class='card controller'><span class='tag'>MACRO LAYER</span>"
            f"<h4>Controller agent</h4>{_controller}</div>"
            "</div>"
        ),
        mo.md(r"""
    The two types interact only through the traffic they share: travellers' route
    choices create the queues the controller responds to, and the controller's green
    splits shape the travel times travellers experience.
    """),
    ])
    return


@app.cell
def _(mo):
    _experiments = [
        ("01_coordination_mechanism.py", "01 Coordination Mechanism", "Section 5.2",
         "How do travellers and the controller adapt to each other, within a day "
         "and from day to day?"),
        ("02_information_communication.py", "02 Information Communication",
         "Section 5.3",
         "Does telling travellers more about the network help? Relaying queues "
         "raises the system cost; relaying the green split lowers it."),
        ("03_varying_demand.py", "03 Varying Demand", "Section 5.4",
         "Does the coupled system stay stable from 0.8 to 1.4 times the nominal "
         "demand, without retuning?"),
        ("04_benchmark_controllers.py", "04 Benchmark Controllers", "Section 5.5",
         "How does the Active Inference controller compare with established "
         "signal control?"),
    ]
    _cards = "".join(
        f"<a class='card experiment' href='?file={_f}'>"
        f"<div class='head'><h4>{_title}</h4>"
        f"<span class='tag'>{_sec.upper()}</span></div>"
        f"<p>{_q} <span class='open'>Open &rarr;</span></p></a>"
        for _f, _title, _sec, _q in _experiments
    )
    mo.vstack([
        mo.md("## The experiments"),
        mo.md("Open them in the order of the paper's Section 5:"),
        mo.Html(f"<div class='card-grid two-col'>{_cards}</div>"),
    ])
    return


@app.cell
def _(mo):
    mo.vstack([
        mo.md("## Using the notebooks"),
        mo.callout(
            mo.md(r"""
    In each notebook, keep the default settings to reproduce the paper, or change
    them in the parameter panel, then click **Run** and read the charts below it.
    A full run can take several minutes. Runs are reproducible: the same settings
    and seed always give the same result.

    To run the notebooks on your own computer, use the code repository linked in the
    paper; its README explains the setup.
    """),
            kind="info",
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
