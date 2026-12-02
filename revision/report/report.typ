#import "style.typ": *
#import "generated/tables.typ": *
#import "generated/numbers.typ": nums
#show: setup

#align(center)[
  #text(font: "Helvetica Neue", size: 15pt, weight: "bold")[TRC-26-02745: reviewer concerns, \ new experiments and proposed changes]
  #v(0.2em)
  #text(size: 9pt, fill: luma(80))[Internal note for the authors · 2 December 2026 · code: branch `revision/reviewer-response` of `aif-controller-marimo-experiments`]
]

#v(0.6em)
#text(size: 9.5pt)[
*How to read this note.* Each reviewer concern is quoted, followed by what the paper already contains, what was run, a verdict, and the proposed wording as a diff (left: current text with #highlight(fill: c-del)[#strike[removed words]]; right: proposed text with #highlight(fill: c-ins)[added words]). Every quoted sentence is checked automatically against the Overleaf source; the paper itself is unchanged. All numbers are means over seeds with 95% confidence intervals, over the last 30 of 90 days, at the paper's settings unless stated; comparisons are paired by seed. #nums.n_runs distinct simulation runs in total.
]

= Summary

#table(columns: (auto, 1fr, auto), align: (left, left, left), stroke: none,
  inset: (x: 4pt, y: 3pt), table.hline(),
  [*Concern*], [*Finding*], [*Verdict*], table.hline(stroke: 0.5pt),
  [R1-Q1, Q2 \ "can emerge", no stability proof], [Daily cost bounded and trend-free after the learning phase in every configuration: 10 seeds, 500–4000 travellers, demand ×1.0–1.4, 180 days. No proof is offered; the wording should say what was observed.], [#tag("supports")],
  [R1-Q3 \ hedge, "withholding information"], [CG raises cost in #nums.e1_cg_nhigher/#nums.e1_nseeds seeds and SN lowers it in #nums.e1_sn_nlower/#nums.e1_nseeds, at every population size. But real-time queue information *helps* under incidents and signal faults; the rule holds for recurrent congestion only.], [#tag("partly")],
  [R1-Q4a, b \ fixed-time plans], [A fixed plan tuned with hindsight is *cheaper than AIF* at every demand level. "Dominates every benchmark" cannot stay.], [#tag("change")],
  [R1-Q4c, d \ other controllers, demand], [AIF has the lowest cost and peak queue and the smoothest policy of all adaptive controllers (tuned RF, max-pressure, Webster-adaptive, AC) at ×1.0, 1.2, 1.4; its day-to-day variability is not the lowest at ×1.2.], [#tag("supports")],
  [R2-1 novelty], [Three sentences added to the literature review.], [#tag("text")],
  [R2-2 practice], [New paragraph built on the disruption and real-time results.], [#tag("new")],
  [R2-3 prior vs uncertainty], [Neither is the source of the stability: the prior is inert, and a point-estimate variant is #nums.e5_pe_vs_aif% cheaper. The paper's sentence must be replaced.], [#tag("change")],
  [R2-4 dashboard], [Short guide added to the supplementary materials.], [#tag("text")],
  [Beyond], [Seed 42 is representative (except the CG effect, which is largest at seed 42). The AC and AIF controllers see the day's planned inflows; AIF does not need them, AC does. The README's caution that the CG effect "inverts" at small scale does not reproduce.], [#tag("new")],
  table.hline())

*Reproduction check.* Re-running the paper configuration at seed 42 reproduces all of Table 3 and the cost columns of Table 5 within 0.2%, so all new results share the paper's code path. The peak-queue, peak-$L_6$ and $sum_t|Delta phi_2|$ columns of Table 5 are reproduced exactly only when averaged over *all 90 days* (cold start included), although the caption states the last 30 days (Appendix A). The multi-seed tables proposed below use the last 30 days throughout; the AIF-versus-AC percentages quoted in Section 5.5 change accordingly (change T5-NUMS).

= Reviewer 1

#concern("R1-Q1, Q2", ["While worth stating this is an extremely weak statement: that something CAN occur." · "This applies to a very limited set of tests. There is no proof of stability, even for this network. The word 'may' or 'can' should occur."], verdict: "supports")[
  #field("In the paper")[One seed; four demand levels (Section 5.4); 90 days.]
  #field("New")[Ten seeds of every headline configuration (E1), population sizes 500–4000 (E2), demand ×1.0–1.4 for all controllers (E4), and 180-day runs (B1). In all #nums.stab_n runs with the AIF controller the daily cost stayed bounded after the initial learning phase: over days 30–89 its linear trend is #nums.stab_trend_med% per 30 days in the median run (largest #nums.stab_trend_max%), against day-to-day fluctuations of about #nums.stab_cv_med%. The 180-day runs show no late drift (@tab-b1; largest trend over days 90–179: #nums.b1_maxslope% per 100 days). "Stable" therefore means bounded fluctuation around a constant level, not convergence to a fixed point.]
  #field("Response")[We agree that no proof is offered. The reviewer's "can" is a weak claim, so rather than adding "may", the wording below replaces it by what was observed and states the scope.]
]
#show-change("R1-Q1")
#show-change("R1-Q2")
#show-change("R1-Q2b")
#show-change("R1-Q2c")
#show-change("R1-Q2d")
#show-change("SEEDS")

#concern("R1-Q3", ["'is' ... should both be replaced by 'may be' or 'is in this particular case' ... The whole paper seems to suggest that information which is of the greatest interest to car drivers should be withheld ... If there is (perhaps because of an accident or a temporary signal control glitch) a long queue on the short route then unconstrained accurate timely delay or queue information to drivers will help drivers very substantially."], verdict: "partly")[
  #field("In the paper")[One seed; the relay is day-to-day (yesterday's realised queue or split); no disruptions.]
  #field("New")[(i) BL, CG, SN, CG+SN plus a within-day real-time channel (RT: a traveller departing at $t$ sees the current queues of both routes before choosing) over 10 seeds; (ii) the same at 500–4000 travellers; (iii) four scenarios with a rolling-window (non-stationary) belief: none, six single-day incidents on link 3 (capacity ×0.25, 60–150 min), 10-day roadworks on link 3 (×0.3), six single-day signal glitches ($phi_2 = 0.1$, 60–150 min).]
  #field("Result")[The paper's result is robust: CG raised cost by #nums.e1_cg% (#nums.e1_cg_min–#nums.e1_cg_max%, higher in every seed) and SN lowered it by #nums.e1_sn% (#nums.e1_sn_min–#nums.e1_sn_max%, lower in every seed), at every population size (@fig-info). Real-time queue information also *raised* the cost of the recurrent scenario, by #nums.e1_rt%, so the backfire is not an artefact of the day lag. The reviewer is right about disruptions, however: on incident and glitch days real-time information cut the cost by #nums.e3_incident_rt_event% and #nums.e3_glitch_rt_event%, while the day-to-day CG relay did not help (@fig-dis). On the day *after* an incident real-time users paid #nums.e3_incident_rt_next% more than BL travellers, many of whom had sat in the incident queue and avoided the route the next day, which illustrates the mechanism below. With rolling-window beliefs SN's benefit is much larger than in the paper's stationary setting (#nums.e3_none_sn% even without disruptions).]
  #field("Mechanism")[Across all settings and seeds the mean cost is nearly a linear function of the share of A–B travellers on the intersection route (correlation #nums.corr_share_cost). Each such traveller claims green from the C–D stream, a cost they do not perceive, so any information that makes the intersection look better raises system cost, and any that makes it look worse lowers it. "Transient vs structural" is one instance of this. We suggest stating the externality explicitly; it also answers R2-2.]
]

#figure(image("figures/fig_info.pdf", width: 100%),
  caption: [(a) Paired change in system cost relative to BL, per seed (dots) and mean ± 95% CI; numbers on top: seeds with lower cost than BL. (b) The same for CG and SN against population size, evaluated over days 31–45 and 61–90.]) <fig-info>

#figure(image("figures/fig_disruption.pdf", width: 100%),
  caption: [Disruptions (5 seeds, rolling-window beliefs). (a–c) Paired change in cost relative to BL in the same scenario, by group of days. (d) Daily cost around the roadworks. RT: within-day real-time route queues before departure.]) <fig-dis>

#show-change("R1-Q3")
#show-change("R1-Q3b")
#show-change("R1-Q3c")
#show-change("R1-Q3d")
#show-change("R1-Q3e")
#show-change("R1-Q3f")

#concern("R1-Q4", ["These are very limited comparisons. (a) three whole-period Fixed Time settings; (b) Fixed Time settings which vary over time [three periods]; (c) two other responsive controls in the literature; (d) at least one higher demand. (The queue in the paper seems often to be very small indeed!)"], verdict: "change")[
  #field("In the paper")[FT with an even split ($phi_2 = 0.45$), RF with an untuned gain, AC and AIF; one seed; nominal demand.]
  #field("New")[(a) whole-period FT over $phi_2 in {0.10, ..., 0.75}$; (b) a three-period plan (0–100, 100–200, 200–300 min) tuned by coordinate descent; (c) max-pressure (Varaiya, 2013; proportional and slot-based variants, the better one reported) and Webster-adaptive equisaturation from measured arrivals; the RF gain tuned over $2.5 dot 10^(-4)$–$8 dot 10^(-3)$; (d) all controllers at demand ×1.0, 1.2, 1.4. Fixed plans and gains are tuned *with hindsight* at each demand (seed 42), which favours them; all are then evaluated over 10 seeds.]
  #field("Result")[Among adaptive controllers the paper's claim largely holds: at every demand AIF has the lowest cost and peak queue and the smoothest policy (@tab-e4, @fig-bench); its day-to-day variability is the lowest at ×1.0 and ×1.4 but not at ×1.2, where the tuned RF and AC vary less. But the cheapest strategy overall is a fixed plan that gives A–B little green: the tuned time-of-day plan $phi_2 = (#nums.tod_10)$ is #nums.e4_10_tod% cheaper than AIF at ×1.0 and, with less variability, a lower peak queue and almost no control activity, better on every metric; the best whole-period plan ($phi_2 = #nums.ft_best_10$) is #nums.e4_10_ft% cheaper. At ×1.2 and ×1.4 the tuned fixed plans are #nums.e4_12_ft% and #nums.e4_14_ft% cheaper than AIF. It pushes A–B travellers onto the bypass, which costs them about 0.8 min of free-flow time and releases green for C–D (@fig-ft). Because travellers learn the intersection is slow, the junction queues under this plan are also short. AIF reacts to every A–B queue by granting green and never induces the diversion; removing its balance term ($omega = 0$) does not change this.]
  #field("Queue size (Q4d)")[At ×1.0 the AIF peak queue on link 2 is about 60 veh, a quarter of its storage (1570 m, one lane, ≈ 224 veh). At ×1.4 the C–D queue reaches several hundred vehicles, beyond the storage of link 6 (≈ 134 veh): the point-queue model then omits spillback, which should be stated with the higher-demand results.]
]

#figure(t_e4_10, caption: [Benchmark at nominal demand, 10 seeds. "vs AIF": paired cost difference. Demand ×1.2 and ×1.4 in Appendix A.]) <tab-e4>

#figure(image("figures/fig_bench.pdf", width: 100%),
  caption: [Efficiency against control activity at three demand levels (mean ± 95% CI, 10 seeds; activity axis is logarithmic above 1). Hollow marker: the paper's RF gain; the paper's even-split FT is off the chart (@tab-e4). Lower left is better.]) <fig-bench>

#figure(image("figures/fig_ft.pdf", width: 62%),
  caption: [Whole-period fixed-time plans (seed 42) at three demand levels. Dashed: tuned time-of-day plan; dotted: AIF (both 10-seed means). The paper's FT uses $phi_2 = 0.45$.]) <fig-ft>

#show-change("R1-Q4")
#show-change("R1-Q4b")
#show-change("R1-Q4c")
#show-change("R1-Q4d")
#show-change("T5-NUMS")
#show-change("R1-Q4e")
#field("Also needed")[A new Appendix B subsection describing the added controllers and the tuning, with the tables of this section.]

#pagebreak(weak: true)
= Reviewer 2

#concern("R2-1", ["The authors could further emphasise what distinguishes the proposed unified framework from previous applications focusing on individual drivers or traffic signal controllers."], verdict: "text")[]
#show-change("R2-1")

#concern("R2-2", ["Briefly discuss how this insight might inform the design of practical traveller information services, and under what conditions the observed benefits could be expected."], verdict: "new")[
  Answered by the new paragraph R1-Q3e above, which states the conditions found in the experiments (recurrent congestion; an externality on a competing stream) and the practical recommendation (report disruptions in real time, report signal allocations where a route is metered, do not withhold queue information).
]

#concern("R2-3", ["A brief clarification of how this prior and uncertainty-aware inference jointly contribute to the observed stability improvements would strengthen the interpretation."], verdict: "change")[
  #field("In the paper")[Section 5.5 attributes the smooth policy to uncertainty propagation, "without the loss of responsiveness that a smoothness penalty alone would impose". No ablation.]
  #field("New")[Smoothness weight $kappa in {0, ..., 512}$ for the full controller and for a point-estimate variant that scores the same preference by the predicted mean only (no covariance, log-determinant or information gain); plus $lambda_c = 0$ and $omega = 0$ (5 seeds each).]
  #field("Result")[The prior is inert: the full controller's policy variation is #nums.e5_aif0_dphi at $kappa = 0$ and #nums.e5_aif_dphi at $kappa = 1$, essentially unchanged up to $kappa = 512$, because $gamma_c$ times the EFE dominates the score. Removing uncertainty does not make the controller worse: the point-estimate variant is #nums.e5_pe_vs_aif% *cheaper* (in #nums.e5_pe_nlower paired seeds), with lower day-to-day variability and, for any $kappa > 0$, a smoother policy (#nums.e5_pe_dphi). Without the prior the point-estimate variant chatters (#nums.e5_pe0_dphi): in uncongested periods every split predicts empty queues, and something must break the tie. In the full controller the split-dependent observation precision does so; in the point-estimate variant the prior does. Neither mechanism makes the controller more efficient.]
]
#figure(image("figures/fig_ablation.pdf", width: 100%),
  caption: [Ablation at nominal demand (5 seeds; bands: 95% CI across seeds, the paired difference between the two curves is consistent in every seed).]) <fig-abl>
#show-change("R2-3")

#concern("R2-4", ["Consider providing a short example or guidance on which parameters readers can adjust to reproduce one of the key findings."], verdict: "text")[]
#show-change("R2-4")

= Beyond the reviews

#field("Single seed")[Seed 42 is representative for every headline number except the size of the CG effect: +8.5% at seed 42 against a 10-seed mean of +#nums.e1_cg%. The proposed SEEDS change replaces the single-seed tables (@tab-e1).]
#field("Oracle inflows")[Both model-based controllers receive the day's route inflows planned from that morning's choices, which the paper does not state. With the previous day's realised inflows instead, AIF is #nums.e4e_aif% cheaper (unchanged within noise) whereas AC is #nums.e4e_ac% more expensive (@tab-e4e). This strengthens the AIF result; it should be disclosed (change ORACLE).]
#field("Code repository")[The README's warning that "at 800 travellers over 45 days the CG effect inverts" is not supported: at 500 and 1000 travellers CG raised the cost in every seed, over days 31–45 as well as 61–90 (@tab-e2). It should be removed before the repository is cited in the revision.]

#figure(t_e1, caption: [Information settings at the paper's configuration, 10 seeds (replaces the single-seed Table 3 numbers).]) <tab-e1>

#figure(t_e4e, caption: [Model-based controllers with and without foresight of the day's planned inflows, 10 seeds.]) <tab-e4e>

#show-change("ORACLE")

#pagebreak()
= Appendix A: supporting tables

#figure(t_e2, caption: [Paired change in cost relative to BL by population size (5 seeds; seeds below BL in brackets).]) <tab-e2>
#figure(t_e3, caption: [Disruption scenarios: BL cost and paired change relative to BL by group of days (5 seeds).]) <tab-e3>
#figure(t_e4_12, caption: [Benchmark at demand ×1.2, 10 seeds.])
#figure(t_e4_14, caption: [Benchmark at demand ×1.4, 10 seeds.])
#figure(t_e5, caption: [Ablation of the AIF controller (5 seeds; $kappa$ = 0.25–32 omitted, they match $kappa = 1$).]) <tab-e5>
#figure(t_b1, caption: [180-day runs (3 seeds).]) <tab-b1>
#figure(image("figures/fig_long.pdf", width: 62%), caption: [Daily cost over 180 days.])
#figure(t_e0, caption: [Reproduction of the paper's Table 5 at seed 42 (bold: not reproduced within 0.5% on the stated last-30-day window). Table 3 is reproduced within 0.2% in all 20 entries.]) <tab-e0>

= Appendix B: code and reproduction

All changes are on branch `revision/reviewer-response`; they are additive and off by default, and a default run is bit-identical to `main` (checked). New: time-of-day fixed-time, max-pressure and Webster-adaptive controllers (`src/aif_traffic/control/`); disruptions and the within-day real-time channel (`network.py`, `simulator.py`, `inference/population.py`); a previous-day inflow forecast; the point-estimate ablation switch of the AIF controller; tests in `tests/test_revision_hooks.py`. To reproduce this note:

```
uv run python revision/run_experiments.py     # all runs, cached (about 2.5 h on 10 cores)
uv run python revision/build_report.py        # tables, figures, diffs, this PDF
```
Proposed wording lives in `revision/text_changes.toml`; numbers in the proposed text are filled from the results.
