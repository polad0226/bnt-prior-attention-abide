# Final results (all six tasks)

Written by [`../tasks4-6_pipeline/code/task6_analysis.py`](../tasks4-6_pipeline/code/task6_analysis.py) from the per-fold result files of all tasks.

- **[RESULTS.md](RESULTS.md)**: every task with Input / Parameters / Output / Key result, with all numbers.

| Table | Content |
|---|---|
| `tables/T1_main_benchmark.csv` | task 3: AUROC / accuracy with CI per model, Δ vs BNT |
| `tables/T2_priors.csv`, `T2_priors_per_head.csv` | task 6: learned λ, μ per layer (and per head) |
| `tables/T3_switch_off.csv` | task 6: Δ when λ, μ or both are switched off |
| `tables/T4_leave_site_out.csv` | task 4: unseen-site AUROC, drop vs nested CV |
| `tables/T5_learning_curve.csv` | task 5: AUROC per training size |
| `tables/T6_reproduction.csv` | task 1: BNT on its own split vs 20 other splits |

| Figure (PNG + PDF) | Shows |
|---|---|
| `fig1_split_luck` | BNT's own split (0.789) against 20 equally valid splits (0.70–0.79); paper value 0.802 |
| `fig2_main_benchmark` | task 3: AUROC with CI per model, and Δ vs BNT |
| `fig3_priors_main` | learned λ, μ in every fold, by layer and head |
| `fig4_switch_off` | ΔAUROC / Δaccuracy when λ, μ or both are switched off |
| `fig5_leave_site_out` | AUROC per unseen site, BNT vs BNT + λ + μ, and the gain per site |
| `fig6_learning_curve` | AUROC vs training size for all models, and Δ vs BNT per size |
| `fig7_priors_vs_size` | learned λ, μ vs training size |
