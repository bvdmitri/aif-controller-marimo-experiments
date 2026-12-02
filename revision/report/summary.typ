#import "style.typ": *
#import "generated/numbers.typ": nums
#show: setup

#align(center)[
  #text(font: "Helvetica Neue", size: 15pt, weight: "bold")[Additional analyses for the revision of TRC-26-02745]
  #v(0.1em)
  #text(size: 9.5pt, fill: luma(70))[Active Inference for Adaptive Traffic Management: A Unified Framework for Route Choice and Signal Control]
]
#v(0.5em)

To address the reviewers' comments we extended the simulation study substantially (#nums.n_runs runs in total): every main result was replicated over ten random seeds and traveller populations from 500 to 4000; four further signal controllers and fixed-time plans tuned with hindsight were compared at three demand levels; and we added changed conditions (maintenance, a demand shift), non-recurrent disruptions (incidents, signal faults) and a real-time traveller information channel. The main conclusions hold, several statements become more precise, and two results are new.

= Main findings

+ *The results are robust.* Every headline result has the same sign in all ten seeds and at every population size, and the coupled system remains stable over 180 days.
+ *New: historical and real-time information work differently* (@fig-s-info). For recurrent congestion, relaying the previous day's queues raises the system cost (+#nums.e1_cg%, in #nums.e1_cg_nhigher of #nums.e1_nseeds seeds) and relaying the signal allocation lowers it (−#nums.e1_sn%, #nums.e1_sn_nlower of #nums.e1_nseeds). When something goes wrong, real-time queue information pays off: it reduces the cost of a day with an incident by #nums.e3_incident_rt_event% and of a day with a signal fault by #nums.e3_glitch_rt_event%.
+ *AIF is the best adaptive controller at every demand level* (@fig-s-bench a). Using only past observations, it has the lowest cost and peak queues and the smoothest signal plan of reactive, max-pressure, Webster-adaptive and anticipatory control; its margin over anticipatory control is #nums.r_ac_min–#nums.r_ac_max%.
+ *Fixed plans tuned with hindsight are cheaper only while their demand persists* (@fig-s-bench b). Tuned to the exact, unchanging demand, a fixed plan is #nums.r_fixed_min–#nums.r_fixed_max% cheaper than AIF. When the C–D demand halves, the tuned plans become #nums.e6_dd_min–#nums.e6_dd_max% more expensive than AIF in every seed; under maintenance on the bypass the whole-period plan becomes #nums.e6_bm_ft% more expensive, while the time-of-day plan remains #nums.e6_bm_tod% cheaper.
+ *Clarifications.* Stability is shown numerically, not proven; the smoothness of the AIF signal plan comes from its objective rather than from the smoothness prior; the controller forecast now uses only the previous day's observations.

#figure(image("figures/fig_s_information.pdf", width: 72%),
  caption: [Change in system cost caused by each kind of information, relative to no extra information. Recurrent congestion: paper setting, 10 seeds. Disrupted days: rolling-window beliefs, 5 seeds; the signal allocation also lowers the cost of normal days in this setting, so its bars partly reflect a general reduction of exposure to the intersection.]) <fig-s-info>

#figure(image("figures/fig_s_benchmark.pdf", width: 100%),
  caption: [(a) Cost of each controller relative to AIF at nominal demand; AIF and the anticipatory controller see only the previous day's inflows. \*Tuned with hindsight to the exact demand profile. (b) The same comparison when conditions change on day 40 and the fixed plans are not retuned (rolling-window beliefs, days 40–69).]) <fig-s-bench>

= Responses to the comments

== Reviewer 1

*Q1–Q2: "can emerge" is weak; no proof of stability.* We agree that no proof is offered. Instead of "may", the revised abstract, introduction and conclusion state what was observed and its scope: across #nums.stab_n runs with the AIF controller the daily cost settles after the learning phase (median trend #nums.stab_trend_med% per 30 days, against day-to-day fluctuations of about #nums.stab_cv_med%), and 180-day runs show no drift. All tables are now means over ten seeds with confidence intervals.

*Q3: "is" should read "may be"; withholding information seems counterproductive.* We adopted the suggested wording. The new experiments support the reviewer's point that accurate and timely information helps when there is an incident or a signal fault (@fig-s-info). The revised paper therefore separates two cases instead of recommending to withhold information. For recurrent congestion, the realised queue of an uncongested route is self-defeating, because that route is uncongested only while travellers avoid it. For disruptions, real-time queue information is valuable. A new subsection, "Historical versus real-time information", presents this result. We also make the underlying mechanism explicit: across all settings the system cost is almost a linear function of the share of A–B travellers on the intersection route (correlation #nums.corr_share_cost), because each of them claims green time from the competing C–D stream.

*Q4: limited comparisons.* We added all four requested comparisons:
(a) whole-period fixed plans over the full range of splits;
(b) a three-period time-of-day plan, tuned with hindsight;
(c) max-pressure control, Webster-style adaptive splits and a tuned reactive gain;
(d) demand at 1.2 and 1.4 times nominal.
AIF has the lowest cost among the adaptive controllers at every demand level. Fixed plans tuned with hindsight can be cheaper as long as the demand they were tuned for persists, and lose this advantage when it changes (@fig-s-bench).
On queue size: at nominal demand the peak queue on the intersection approach is about 60 vehicles, a quarter of its storage. At 1.4 times demand the C–D queue exceeds the storage of its link; the revision notes that the point-queue model does not represent spillback.

== Reviewer 2

*1: novelty with respect to earlier Active Inference studies.* The literature review now states three distinctions: two agent types as instances of one generative-model template, rather than a single decision-maker; interaction only through the shared environment, so that the coupling itself is studied; and the same template at two scales, from small traveller agents to one controller with a trajectory-valued state.

*2: practical implications.* The new subsection on historical and real-time information states when the benefit can be expected (recurrent congestion on a route whose users delay a competing stream) and what it implies (report disruptions in real time and signal allocations where a route is metered, rather than withholding queue information).

*3: policy prior versus uncertainty-aware inference.* An ablation shows that the smoothness prior is effectively inactive at the chosen weight, because the expected free energy dominates the score. The smooth plan follows from the controller's objective: when every candidate split predicts the same queues, as in the uncongested periods where the anticipatory controller chatters, the split-dependent observation precision still gives the expected free energy a unique minimum. A variant without uncertainty propagation performs on par (#nums.e5_pe_vs_aif% cheaper under stationary demand, within #nums.e6_pe_max% when conditions change), so the advantage over anticipatory control stems mainly from the objective. Section 5.5 is corrected accordingly.

*4: dashboard guidance.* The supplementary materials now give a step-by-step example: which notebook to open and which settings reproduce the information-communication result and the controller benchmark.

#v(0.4em)
#text(size: 8.5pt, fill: luma(80))[All experiments are reproducible from the public code repository; the companion document lists the proposed manuscript changes and the detailed results.]
