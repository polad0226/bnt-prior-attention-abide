# Task 1: data, folds and BNT reproduction (Huseyin)

**Question:** can we reproduce BNT's published AUROC of 0.802 on ABIDE, and how much does it depend on the split?

## Input
- BNT's ABIDE file `abide.npy` (1,009 people, CC200 200 × 200 correlation matrices, site and label per person). Not included; see the main README.

## What the code does
| File | Does |
|---|---|
| `code/make_folds.py` | writes `summary_by_site.csv`, `nested_cv.json`, `leave_site_out.json`, `learning_curve.json` (all in [`../folds`](../folds)) |
| `code/make_bnt_split.py` | rebuilds BNT's own split (`StratifiedShuffleSplit`, train 706 / test 303, `random_state=42`, stratified by site) → `bnt_split.json` (5 seeds on that split) |
| `code/make_random_splits.py` | the same recipe with seeds 0–19 → `random_splits.json` |
| `slurm/run_pilot.sh`, `slurm/run_repro.sh` | BNT exactly as published (`python -m source ... dataset=ABIDE`), 1 and 5 repeats |
| `slurm/run_bnt_split.sh`, `slurm/run_random_splits.sh` | BNT on `bnt_split.json` / `random_splits.json` with `task3_main_benchmark/code/run_cv.py` |

## Parameters
BNT defaults: 200 epochs, Adam lr 1e-4 with cosine decay, batch 16, mixup. The model from the last epoch is used.

## Output
- `results/bnt_split/bnt/fold_XX.json`: 5 seeds on BNT's split
- `results/random_splits/bnt/fold_XX.json`: 20 other splits
- `logs/bnt-repro-4863933.out`: training log of the published-recipe reproduction
- Each `fold_XX.json` holds the test metrics (AUROC, accuracy, balanced accuracy, recall per class), the test scores per person, the training-loss curve and the run time.

## Key result
- BNT's split: **AUROC 0.789** (5 seeds, 0.784–0.792), against **0.802** in the paper. So it is reproduced.
- 20 other equally valid splits: **0.704–0.793** (mean 0.740). BNT's split ranks **2nd of 21**.
- So the published number is a favourable draw. The 5 × 10 nested CV of task 3 is the fair estimate.
- Figure: [`../final_results/figures/fig1_split_luck.png`](../final_results/figures/fig1_split_luck.png), table: [`../final_results/tables/T6_reproduction.csv`](../final_results/tables/T6_reproduction.csv)
