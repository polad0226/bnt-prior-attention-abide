# Task 3: main benchmark, nested CV (Huseyin)

**Question:** does the prior make BNT more accurate at full sample size?

## Input
- 1,009 people, 50 outer folds from [`../folds/nested_cv.json`](../folds/nested_cv.json) (5-fold CV × 10 repeats, stratified by site × label). The same folds are used for every model.

## Models
| Name | Model |
|---|---|
| `bnt` | original BNT |
| `lam` | BNT + λ·FC |
| `mu` | BNT + μ·[same network] |
| `both` | BNT + λ·FC + μ·[same network] (primary comparison, fixed in advance) |
| `brainnetcnn` | BrainNetCNN baseline |
| `logreg` | logistic regression on the 19,900 upper-triangle edges, C picked by inner 3-fold CV |

## Parameters
- Deep models use BNT's defaults: 200 epochs, Adam lr 1e-4 with cosine decay, batch 16, mixup. The model from the last epoch is used.
- They train on 85% of the outer-training people (`train_fit`). The other 15% (`monitor`) are only watched and never used to choose anything. The test fold is touched once, after training.
- Paired seeds: seed = 12345 + fold. bnt, lam, mu and both start from the same weights and see the same batches.

## Code
| File | Does |
|---|---|
| `code/run_cv.py` | trains and tests one model on the folds → `results/<model>/fold_XX.json` (resumable) |
| `code/summarize_cv.py` | tables and confidence intervals → `results/summary/` |
| `slurm/run_cv_main.sh` | SLURM array: 5 deep models × 5 blocks of 10 folds, plus logreg |
| `slurm/run_cv_smoke*.sh` | 1 fold, 5 epochs (checks that the code runs) |

## Output
- `results/<model>/fold_XX.json`: metrics, test scores, learned λ/μ (prior models) per fold
- `results/summary/summary.csv`: mean, SD and 95% CI per model
- `results/summary/paired_vs_bnt.csv`: Δ vs BNT, folds won, corrected t-test
- `results/summary/per_fold.csv`: one row per model and fold
- `results/summary/priors.csv` and `priors_summary.csv`: learned λ/μ per fold, layer and head
- Uncertainty: the 95% CI comes from a **subject bootstrap** (resampling the 1,009 people). The p-value comes from the **Nadeau–Bengio corrected repeated-CV t-test** (the folds share training people).

## Key result
| Model | AUROC [95% CI] | Δ vs BNT |
|---|---|---|
| BNT | 0.754 [0.728, 0.781] | – |
| BNT + λ | 0.754 | −0.001, p = 0.80 |
| BNT + μ | 0.754 | −0.001, p = 0.71 |
| BNT + λ + μ | 0.753 [0.727, 0.779] | −0.001 [−0.002, +0.000], p = 0.51 |
| BrainNetCNN | 0.728 | −0.027, p = 0.02 |
| Logistic regression | **0.762** [0.734, 0.790] | +0.008, p = 0.46 |

- **No gain from the prior at full size.** BNT does not beat logistic regression.
- λ < 0 and μ > 0 are learned in almost every fold (analysed in task 6).
- Figure: [`../final_results/figures/fig2_main_benchmark.png`](../final_results/figures/fig2_main_benchmark.png)
