# Task 6: λ / μ analysis, switch-off test, final figures (Polad)

**Question:** how much does the trained model actually rely on each hint?

## Input
- Learned λ, μ from every prior-model run: the 50 task-3 folds (Huseyin's `priors.csv`), plus all task 4 and task 5 runs.
- BNT + λ + μ **retrained** on the 50 nested-CV folds with Huseyin's exact seeds. These runs are in `results/both/s0/fold_XX.json`.

## Parameters
- **Switch-off:** after training, the same model is scored on the same test people with λ = 0, with μ = 0, and with both = 0. Δ = (switched off) − (full model). A large drop would mean the model depends on that hint.
- λ/μ are summarised per layer as the mean over heads, then mean / SD over folds, with the share of folds where the value is > 0.
- Code: [`../tasks4-6_pipeline/code/task6_analysis.py`](../tasks4-6_pipeline/code/task6_analysis.py). It also writes every final table and figure in [`../final_results`](../final_results).

## Output
- `results/both/s0/fold_XX.json`: retrained model with metrics, learned λ/μ and the three switch-off scores (`knockout`)
- [`../final_results/tables/T2_priors.csv`](../final_results/tables/T2_priors.csv), `T2_priors_per_head.csv`, `T3_switch_off.csv`
- Figures `fig3_priors_main`, `fig4_switch_off`, `fig7_priors_vs_size`

## Key result
| Term (layer 0) | BNT + λ + μ, mean ± SD over 50 folds | Folds with value > 0 |
|---|---|---|
| λ (strong connection) | **−0.50 ± 0.14** | 0% |
| μ (same network) | **+0.36 ± 0.12** | 98% |

- The model uses the hints **consistently**. It attends *less* between strongly connected regions and *more* within the same network. Layer 1 values are smaller.
- The hints grow with data. μ in layer 0 goes from +0.04 (72 people) to +0.30 (807), and λ from −0.29 to −0.48.
- **Switch-off changes AUROC by less than 0.001** in nested CV, leave-site-out and at every learning-curve size. So the model learns to use the hints, but it does not *need* them. The rest of the network carries the same information.
- **Check:** the retrained AUROC is 0.754, against 0.753 in Huseyin's task-3 runs (per-fold |difference| mean 0.003, max 0.007; due to GPU and library versions).
