#import "style.typ": *
#import "generated/tables.typ": *
#import "generated/numbers.typ": nums
#show: setup

#align(center)[
  #text(font: "Helvetica Neue", size: 15pt, weight: "bold")[TRC-26-02745: proposed manuscript changes]
  #v(0.1em)
  #text(size: 9pt, fill: luma(80))[Internal companion to the revision summary · code: branch `revision/reviewer-response`]
]
#v(0.5em)
#text(size: 9.5pt)[Left: current text with #highlight(fill: c-del)[#strike[removed words]]; right: proposed text with #highlight(fill: c-ins)[added words]. Every quoted sentence is checked automatically against the Overleaf source, and the numbers in the proposed text are filled in from the experiments. Part B lists the detailed results behind them.]

= Part A: text changes

== Reviewer 1, Q1–Q2: scope of the stability claim
#show-change("R1-Q1")
#show-change("R1-Q2")
#show-change("R1-Q2b")
#show-change("R1-Q2c")
#show-change("R1-Q2d")
#show-change("SEEDS")

== Reviewer 1, Q3: information, historical versus real-time
#show-change("R1-Q3")
#show-change("R1-Q3b")
#show-change("R1-Q3c")
#show-change("R1-Q3d")
#show-change("R1-Q3e")
#show-change("R1-Q3f")
#field("Also needed")[The new information figure (summary, Figure 1) in the new subsection.]

== Reviewer 1, Q4: benchmarks
#show-change("R1-Q4")
#show-change("R1-Q4b")
#show-change("R1-Q4c")
#show-change("R1-Q4d")
#show-change("T5-NUMS")
#show-change("R1-Q4e")
#show-change("FORECAST")
#field("Also needed")[An Appendix B subsection describing the added controllers, the tuning and the changed-conditions experiment, with @tab-r10 and @tab-e6; Table 5 regenerated over ten seeds with the previous-day forecast, using the last 30 days in every column. The current Table 5 averages its peak-queue, peak-$L_6$ and $sum_t|Delta phi_2|$ columns over all 90 days, although the caption says the last 30 (@tab-e0).]

== Reviewer 2
#show-change("R2-1")
#show-change("R2-3")
#show-change("R2-4")
#field("R2-2")[Answered by the new subsection R1-Q3e.]

#pagebreak()
= Part B: detailed results

All values: mean ± 95% CI over seeds, last 30 of 90 days, paired comparisons by seed, paper settings unless stated. \*Tuned with hindsight at each demand level (seed 42), then evaluated over 10 seeds.

#figure(t_r_10, caption: [Benchmark at nominal demand, 10 seeds; AIF and AC use the previous day's inflows.]) <tab-r10>
#figure(t_e6, caption: [Changed conditions from day 40 (5 seeds, rolling-window beliefs): mean daily cost (k veh-min) and, in brackets, the paired difference relative to AIF. Fixed plans stay tuned for nominal conditions; AIF and AC use the previous day's inflows.]) <tab-e6>
#figure(t_r_12, caption: [Benchmark at demand ×1.2, as @tab-r10.])
#figure(t_r_14, caption: [Benchmark at demand ×1.4, as @tab-r10.])
#figure(t_e1, caption: [Information settings at the paper's configuration, 10 seeds. RT: real-time queue information before departure; ALL: CG + SN + RT.]) <tab-e1>
#figure(image("figures/fig_info.pdf", width: 100%), caption: [(a) Paired change in cost relative to BL per seed and mean ± 95% CI; top: seeds below BL. (b) CG and SN against population size, over days 31–45 and 61–90.])
#figure(t_e2, caption: [Paired change relative to BL by population size (5 seeds; seeds below BL in brackets). The README's claim that the CG effect inverts at small scale is not supported.]) <tab-e2>
#figure(t_e3, caption: [Disruption scenarios (5 seeds, rolling-window beliefs): BL cost and paired change relative to BL by group of days.]) <tab-e3>
#figure(image("figures/fig_disruption.pdf", width: 100%), caption: [Disruptions by group of days, and daily cost around the 10-day roadworks.])
#figure(t_e4e, caption: [Model-based controllers with the morning's planned inflows (current code) and with the previous day's inflows, 10 seeds.]) <tab-e4e>
#figure(t_e4_10, caption: [Benchmark at nominal demand with the morning's planned inflows for AIF and AC (current code), 10 seeds; includes the paper's FT and RF settings.])
#figure(image("figures/fig_ft.pdf", width: 62%), caption: [Whole-period fixed-time plans (seed 42). Dashed: tuned time-of-day plan; dotted: AIF (10-seed means).])
#figure(t_e5, caption: [Ablation of the AIF controller (5 seeds; $kappa$ = 0.25–32 match $kappa = 1$ and are omitted).]) <tab-e5>
#figure(image("figures/fig_ablation.pdf", width: 100%), caption: [Ablation at nominal demand (5 seeds).])
#figure(t_b1, caption: [180-day runs (3 seeds).]) <tab-b1>
#figure(t_e0, caption: [Reproduction of the paper's Table 5 at seed 42 (bold: not reproduced within 0.5% over the stated last 30 days). Table 3 is reproduced within 0.2% in all 20 entries.]) <tab-e0>

#v(0.5em)
*Reproduce.* `uv run python revision/run_experiments.py` (all runs, cached), then `uv run python revision/build_report.py` (tables, figures, both PDFs). Code changes are additive and off by default; a default run is bit-identical to `main`.
