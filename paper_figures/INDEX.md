# Paper figures

Written by `uv run python scripts/export_paper_figures.py` (config: {'days': 90, 'n_agents': 2000}, seed 42). The file names are those the manuscript's `\includegraphics` uses; Figures 1 and 2 are drawings.

| Figure | File | Shows | Produced by |
| --- | --- | --- | --- |
| 3 | `across_day_profile.pdf` | day-to-day learning profiles | `scripts/export_paper_figures.py` |
| 4 | `within_day_profile.pdf` | within-day coupled profiles (last day) | `scripts/export_paper_figures.py` |
| 5 | `communication_cost_xyupd_1-4.pdf` | belief uncertainty and system cost by information setting (ten seeds) | `experiments/communication_xyupd.py` |
| 6 | `vary_observation_info_b_xyupd.pdf` | queue L2 heatmaps by information setting | `experiments/communication_xyupd.py` |
| 7 | `robustness_within_day_demand.pdf` | within-day adaptation by demand level | `scripts/export_paper_figures.py` |
| 8 | `robustness_across_day_demand.pdf` | day-to-day learning by demand level | `scripts/export_paper_figures.py` |
| 9 | `controller_comparison_AIF20_xyupd.pdf` | daily system cost by controller (ten seeds) | `experiments/controllers_xyupd.py` |
| 10 | `green_split_controllers_AIF20_xyupd.pdf` | green split heatmaps by controller | `experiments/controllers_xyupd.py` |
| D.1 | `within_day_queue_controllers_only_xyupd.pdf` | last-day queues by controller and demand level | `experiments/controllers_xyupd.py` |
