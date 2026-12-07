# Experiments

Each experiment is described by its question, input, parameters, output and result. All numbers come from [`../report/RESULTS.md`](../report/RESULTS.md), which is generated from the per-fold files in [`../results`](../results).

**Shared training rules** (fixed before any test result was seen):

- Deep models use BNT's default hyperparameters: 200 epochs, Adam (lr 1e-4) with cosine decay, batch 16, mixup. The model from the last epoch is used; there is no early stopping.
- Deep models train on 85% of the training people (`train_fit`). The other 15% (`monitor`) are only logged, never used to choose anything. The test fold is used once, after training.
- Prior models: λ and μ start at 0, with one value per layer and head (2 × 4 each, 16 parameters). They train at 100× the base learning rate with no weight decay.
- Logistic regression uses the 19,900 upper-triangle edges of the connectivity matrix, with C chosen by inner 3-fold CV.
- Paired seeds: seed = 12345 + 1000 · repeat + fold, so BNT and the prior models start from identical weights and see the same batches.

---

## Reproducing BNT and split sensitivity

**Question:** can BNT's published AUROC of 0.802 on ABIDE be reproduced, and how much does it depend on the train/test split?

- **Input:** BNT's `abide.npy` (1,009 people, CC200 200 × 200 correlation matrices, site and label per person).
- **Code:** `code/make_bnt_split.py` rebuilds BNT's split (`StratifiedShuffleSplit`, 706 train / 303 test, `random_state=42`, stratified by site); `code/make_random_splits.py` applies the same recipe with seeds 0–19. `scripts/reproduce_bnt.sbatch` runs BNT through its own entry point; `scripts/split_sensitivity.sbatch` runs it on both split files.
- **Output:** `results/reproduction/bnt_split/bnt/fold_XX.json` (5 seeds on BNT's split) and `results/reproduction/random_splits/bnt/fold_XX.json` (20 other splits). Each file holds the test metrics, per-person scores, the training-loss curve and the run time.

**Result:** BNT's split gives **AUROC 0.789** (5 seeds, 0.784–0.792), close to the published 0.802. The 20 other equally valid splits give **0.704–0.793** (mean 0.740), and BNT's split ranks **2nd of 21**. The published number is reproducible but reflects a favourable split; the nested CV below is the fair estimate.
Figure: `report/figures/fig1_split_luck.png`, table: `report/tables/T6_reproduction.csv`.

---

## Prior-biased attention

BNT learns all 200 × 200 attention weights from data alone. PriorBNT adds two terms to every attention score:

```
score(i, j)  +  λ[layer, head] · FC(i, j)  +  μ[layer, head] · [i and j in the same network]
```

- `FC(i, j)`: this person's correlation between regions i and j.
- `[same network]`: 1 if both regions belong to the same functional network ([`../folds/community_200.npy`](../folds/community_200.npy)), else 0.

**Code:** [`../BrainNetworkTransformer/source/models/BNT/bnt_prior.py`](../BrainNetworkTransformer/source/models/BNT/bnt_prior.py). All changes to BNT are listed in [`../BrainNetworkTransformer/CHANGES.md`](../BrainNetworkTransformer/CHANGES.md) and collected as one patch in [`prior_attention.diff`](prior_attention.diff). The terms are switched with `model.use_lambda` and `model.use_mu`, giving four variants: `bnt`, `lam` (λ only), `mu` (μ only) and `both`.

**Tests** (`code/test_prior.py`): λ = μ = 0 reproduces BNT's output exactly; λ = μ = 0.5 changes it; the gradient at 0 is non-zero, so λ and μ can learn; the mask row order (batch × heads) matches PyTorch's layout; exactly 16 parameters are added; the prior parameters receive the 100× learning rate. `scripts/prior_smoke.sbatch` runs a 20-epoch end-to-end check through BNT's entry point.

---

## Main benchmark (5 × 10 nested CV)

**Question:** does the prior make BNT more accurate at full sample size?

- **Input:** 1,009 people; 50 outer folds from `folds/nested_cv.json` (5-fold CV × 10 repeats, stratified by site × label), identical for every model.
- **Models:** `bnt`, `lam`, `mu`, `both` (primary comparison, fixed in advance), `brainnetcnn` and `logreg`.
- **Code:** `code/run_cv.py` (one model per call, one file per fold, resumable), `scripts/benchmark.sbatch` (SLURM array), `code/summarize_cv.py` (tables and intervals).
- **Uncertainty:** 95% CIs from a subject bootstrap (resampling the 1,009 people); p-values from the Nadeau–Bengio corrected repeated-CV t-test, because the folds share training people.
- **Output:** `results/benchmark/<model>/fold_XX.json` and `results/benchmark/summary/` (`summary.csv`, `paired_vs_bnt.csv`, `per_fold.csv`, `priors.csv`, `priors_summary.csv`).

| Model | AUROC [95% CI] | Δ vs BNT |
|---|---|---|
| BNT | 0.754 [0.728, 0.781] | – |
| BNT + λ | 0.754 | −0.001, p = 0.80 |
| BNT + μ | 0.754 | −0.001, p = 0.71 |
| BNT + λ + μ | 0.753 [0.727, 0.779] | −0.001 [−0.002, +0.000], p = 0.51 |
| BrainNetCNN | 0.728 | −0.027, p = 0.02 |
| Logistic regression | **0.762** [0.734, 0.790] | +0.008, p = 0.46 |

**Result:** no gain from the prior at full size, and BNT does not beat logistic regression.
Figure: `report/figures/fig2_main_benchmark.png`.

---

## Leave-site-out

**Question:** does the prior help on scanners the model has never seen?

- **Input:** `folds/leave_site_out.json`: 16 folds, each holding out one physical site and training on the other 15. Test sites range from 27 people (CMU) to 175 (NYU).
- **Parameters:** BNT and BNT + λ + μ with 3 training seeds per site (paired); logistic regression as reference. Every BNT + λ + μ run is also scored with λ, μ or both set to 0.
- **Code:** `code/runner.py --task lso`, then `code/summarize_leave_site_out.py`.
- **Output:** `results/lso/<model>/s<seed>/fold_XX.json`; `results/lso/summary/` (`per_site.csv`, `site_means.csv`, `summary.csv`, `paired_vs_bnt.csv`, `knockout.csv`, `priors.csv`).

| Model | AUROC, mean of 16 sites [95% CI] | Pooled | Drop vs nested CV | Δ vs BNT |
|---|---|---|---|---|
| BNT | 0.707 [0.669, 0.743] | 0.721 | −0.047 | – |
| BNT + λ + μ | 0.707 [0.669, 0.743] | 0.722 | −0.046 | +0.000 [−0.004, +0.005], better on 7/16 sites, p = 0.86 |
| Logistic regression | **0.750** [0.714, 0.787] | 0.754 | **−0.012** | +0.043 [+0.018, +0.069], better on **16/16** sites |

**Result:** the prior makes no difference on unseen sites. BNT loses 0.047 AUROC on a new scanner; logistic regression loses 0.012 and beats BNT on every site.
Figure: `report/figures/fig5_leave_site_out.png`, table: `report/tables/T4_leave_site_out.csv`.

---

## Learning curve

**Question:** do the priors help most when training data is scarce?

- **Input:** `folds/learning_curve.json`: one fixed test set of 202 people; training subsets of 72, 150, 300, 600 and 807 people, 5 random draws per size, stratified by label.
- **Parameters:** all six models; deep models with 3 training seeds per draw (15 runs per size), logistic regression with 1 run per draw. 200 epochs at every size.
- **Code:** `code/runner.py --task lc`, then `code/summarize_learning_curve.py`.
- **Output:** `results/lc/<model>/s<seed>/fold_XX.json`; `results/lc/summary/` (`per_run.csv`, `curve.csv`, `paired_vs_bnt.csv`, `gain_small_vs_large.csv`, `knockout.csv`, `priors_per_run.csv`, `priors_by_size.csv`).

| Model | n=72 | n=150 | n=300 | n=600 | n=807 |
|---|---|---|---|---|---|
| BNT | 0.660 | 0.697 | 0.687 | 0.730 | 0.733 |
| BNT + λ + μ | 0.658 | 0.698 | 0.687 | 0.731 | 0.734 |
| BrainNetCNN | 0.643 | 0.682 | 0.676 | 0.716 | 0.726 |
| Logistic regression | 0.647 | 0.709 | 0.696 | 0.760 | 0.770 |

**Result:** the difference between BNT + λ + μ and BNT stays within ±0.002 at every size, and every CI includes 0. Gain at 72 minus gain at 807 is **−0.003 [−0.010, +0.004]**, so the prior does not help more with little data. Logistic regression is best from 150 people up; BNT is slightly ahead only at n = 72.
Figure: `report/figures/fig6_learning_curve.png`, table: `report/tables/T5_learning_curve.csv`.

---

## What the model learns, and the switch-off test

**Question:** how much does the trained model rely on each prior?

- **Input:** the learned λ and μ from every prior-model run (benchmark, leave-site-out and learning curve), and BNT + λ + μ retrained on the 50 nested-CV folds with the benchmark's seeds (`results/nested/both/s0/fold_XX.json`).
- **Switch-off:** after training, the same model is scored on the same test people with λ = 0, with μ = 0, and with both = 0. Δ = switched off − full model; a large drop would mean the model depends on that term.
- **Code:** `code/analyze_results.py`, which also writes every table and figure in `report/`.

| Term (layer 0) | Mean ± SD over 50 folds | Folds with value > 0 |
|---|---|---|
| λ (strong connection) | **−0.50 ± 0.14** | 0% |
| μ (same network) | **+0.36 ± 0.12** | 98% |

**Result:** the model uses the priors consistently: it attends *less* between strongly connected regions and *more* within the same network (layer 1 values are smaller). Both terms grow with training size: μ in layer 0 rises from +0.04 at 72 people to +0.30 at 807, and λ from −0.29 to −0.48. Yet **switching them off changes AUROC by less than 0.001** in nested CV, leave-site-out and at every learning-curve size: the model learns to use the priors but does not need them, because the rest of the network carries the same information. The retrained model reaches AUROC 0.754 against 0.753 in the benchmark run (per-fold |difference| mean 0.003, max 0.007, from GPU and library versions).
Figures: `report/figures/fig3_priors_main.png`, `fig4_switch_off.png`, `fig7_priors_vs_size.png`; tables: `report/tables/T2_priors.csv`, `T2_priors_per_head.csv`, `T3_switch_off.csv`.
