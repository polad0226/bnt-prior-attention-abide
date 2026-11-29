# Task 5: learning curve (Polad)

**Question:** do the hints help most when there is little training data? This is the "BNT is data-hungry" claim.

## Input
- [`../folds/learning_curve.json`](../folds/learning_curve.json): one **fixed test set of 202 people**. Training subsets of **72, 150, 300, 600 and 807** people are drawn from the other 807, with 5 random draws per size, stratified by label.

## Parameters
- All 6 models: BNT, BNT + λ, BNT + μ, BNT + λ + μ, BrainNetCNN and logistic regression.
- Deep models: 3 training seeds per draw, so 15 runs per size. Logistic regression has 1 run per draw.
- 200 epochs at every size, with the same rules as task 3. With 72 people, 61 are used for training (batch 16, `drop_last`), which gives 3 batches per epoch.
- Code: [`../tasks4-6_pipeline`](../tasks4-6_pipeline) (`runner.py --task lc`, then `task5_summarize_lc.py`).

## Output
| File | What it holds |
|---|---|
| `results/<model>/s<seed>/fold_XX.json` | one file per (size, draw) and seed (25 per seed): metrics, scores, λ/μ, switch-off |
| `results/summary/per_run.csv` | AUROC / accuracy per run |
| `results/summary/curve.csv` | AUROC per model and size, with a 95% CI that resamples test people and draws |
| `results/summary/paired_vs_bnt.csv` | Δ vs BNT per size |
| `results/summary/gain_small_vs_large.csv` | (gain at 72) − (gain at 807). A value > 0 with a CI above 0 would mean "helps more with little data". |
| `results/summary/knockout.csv` | switch-off Δ per size |
| `results/summary/priors_per_run.csv`, `priors_by_size.csv` | learned λ/μ vs training size |

## Key result
| Model | n=72 | n=150 | n=300 | n=600 | n=807 |
|---|---|---|---|---|---|
| BNT | 0.660 | 0.697 | 0.687 | 0.730 | 0.733 |
| BNT + λ + μ | 0.658 | 0.698 | 0.687 | 0.731 | 0.734 |
| BrainNetCNN | 0.643 | 0.682 | 0.676 | 0.716 | 0.726 |
| Logistic regression | 0.647 | 0.709 | 0.696 | 0.760 | 0.770 |

- Δ (BNT + λ + μ − BNT) stays within ±0.002 at every size. All CIs include 0.
- Gain at 72 minus gain at 807 = **−0.003 [−0.010, +0.004]**, so the prior does **not** help more with little data.
- Logistic regression is best from 150 people up. BNT is slightly ahead only at n = 72.
- Figure: [`../final_results/figures/fig6_learning_curve.png`](../final_results/figures/fig6_learning_curve.png), table: [`../final_results/tables/T5_learning_curve.csv`](../final_results/tables/T5_learning_curve.csv)
