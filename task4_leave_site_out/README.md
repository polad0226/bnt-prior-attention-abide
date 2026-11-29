# Task 4: leave-site-out (Polad)

**Question:** does the prior help on scanners the model has never seen?

## Input
- [`../folds/leave_site_out.json`](../folds/leave_site_out.json): 16 folds. Each holds out one physical site and trains on the other 15. Test sites range from 27 people (CMU) to 175 (NYU). UM_1+UM_2 and LEUVEN_1+2 are merged.

## Parameters
- Models: BNT and BNT + λ + μ, each with **3 training seeds per site** (paired: the same seed gives the same initial weights). Logistic regression is the reference.
- Training rules are the same as task 3: BNT defaults, 200 epochs, last epoch, 85% train_fit / 15% monitor.
- Every BNT + λ + μ run is also scored with λ, μ or both set to 0 (switch-off, used in task 6).
- Code: [`../tasks4-6_pipeline`](../tasks4-6_pipeline) (`runner.py --task lso`, then `task4_summarize_lso.py`).

## Output
| File | What it holds |
|---|---|
| `results/<model>/s<seed>/fold_XX.json` | one file per site and seed: metrics, test scores, learned λ/μ, switch-off scores |
| `results/summary/per_site.csv` | AUROC / accuracy per model, seed and site |
| `results/summary/site_means.csv` | the same, averaged over the 3 seeds |
| `results/summary/summary.csv` | mean over the 16 sites (each site counts once), 95% CI, pooled AUROC |
| `results/summary/paired_vs_bnt.csv` | Δ vs BNT, sites won, Wilcoxon p over sites, subject-bootstrap 95% CI |
| `results/summary/knockout.csv` | switch-off Δ (λ, μ, both set to 0) |
| `results/summary/priors.csv` | learned λ/μ per site, seed, layer and head |

## Key result
| Model | AUROC, mean of 16 sites [95% CI] | Pooled | Drop vs nested CV | Δ vs BNT |
|---|---|---|---|---|
| BNT | 0.707 [0.669, 0.743] | 0.721 | −0.047 | – |
| BNT + λ + μ | 0.707 [0.669, 0.743] | 0.722 | −0.046 | +0.000 [−0.004, +0.005], better on 7/16 sites, p = 0.86 |
| Logistic regression | **0.750** [0.714, 0.787] | 0.754 | **−0.012** | +0.043 [+0.018, +0.069], better on **16/16** sites |

- **The prior makes no difference on unseen sites.**
- BNT loses 0.047 AUROC when moving to a new scanner, but logistic regression loses only 0.012. Logistic regression beats BNT on every one of the 16 sites.
- Figure: [`../final_results/figures/fig5_leave_site_out.png`](../final_results/figures/fig5_leave_site_out.png), table: [`../final_results/tables/T4_leave_site_out.csv`](../final_results/tables/T4_leave_site_out.csv)
