# Prior-biased attention for the Brain Network Transformer (ABIDE)

Does giving the Brain Network Transformer (BNT) prior knowledge about brain organisation help it distinguish people with autism from controls?

**Short answer: no.** The model learns to use the priors (λ and μ take a consistent sign in almost every fold), but test AUROC does not change, at full sample size, on scanners never seen in training, or with small training sets. A logistic regression on the same connectivity matrices performs as well as BNT or better, and generalises better to new sites.

---

## Method

BNT treats each of the 200 brain regions as a token, and attention decides which regions attend to each other. Two learned priors are added to every attention score:

```
score(i, j)  +  λ · FC(i, j)  +  μ · [i and j are in the same functional network]
```

- **λ term:** attend more (or less) between regions that are strongly connected in this person's scan.
- **μ term:** attend more (or less) between regions in the same functional network (visual, motor, default mode, ...).
- λ and μ **start at 0**, so the model starts as plain BNT and learns how much to use each prior. There is one value per layer and head (2 layers × 4 heads), which adds 16 parameters to BNT's 3.98 million.

## Data

- **ABIDE**, as preprocessed by the BNT authors: **1,009 people** (516 label 1 / 493 label 0), **16 physical sites**, CC200 atlas, one 200 × 200 correlation matrix per person.
- **The data file is not included.** Download `abide.npy` from the [BNT repository](https://github.com/Wayfear/BrainNetworkTransformer) ("Dataset" section) and place it at `data/abide.npy`, or set `ABIDE_DATA=/path/to/abide.npy`.
- Everything else is included: split files, network labels, code, per-fold results, tables and figures.

## Experiments

| Experiment | Question |
|---|---|
| Reproduction and split sensitivity | Can BNT's published 0.802 AUROC be reproduced, and how much does it depend on the split? |
| Main benchmark (5 × 10 nested CV) | Does the prior make BNT more accurate? |
| Leave-site-out (16 sites) | Does it help on scanners never seen in training? |
| Learning curve (72 → 807 people) | Does it help most with little data? |
| Prior analysis and switch-off test | What does the model learn, and does it depend on it? |

All models use the **same people, splits and training seeds** (paired comparisons) and are scored by AUROC and accuracy with 95% confidence intervals. Details for each experiment (input, parameters, output, result): [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Results

| Test | BNT | BNT + λ + μ | Δ (prior − BNT) | Logistic regression |
|---|---|---|---|---|
| Reproduction on BNT's own split | 0.789 (paper 0.802) | – | – | – |
| Same recipe, 20 other random splits | 0.704 – 0.793 | – | – | – |
| **Main benchmark** (50 nested-CV folds) | 0.754 | 0.753 | −0.001 [−0.002, +0.000] | **0.762** |
| **Leave-site-out** (mean of 16 sites) | 0.707 | 0.707 | +0.000 [−0.004, +0.005] | **0.750** (better than BNT on 16/16 sites) |
| **Learning curve**, n = 72 | 0.660 | 0.658 | −0.002 [−0.007, +0.003] | 0.647 |
| **Learning curve**, n = 807 | 0.733 | 0.734 | +0.001 [−0.004, +0.006] | **0.770** |

1. **BNT's published number reflects a favourable split.** BNT's own split ranks 2nd of 21 equally valid splits. The nested-CV estimate is 0.754, not 0.80.
2. **The prior does not raise AUROC:** not at full size, not on unseen sites, and not with little data (gain at 72 minus gain at 807 = −0.003 [−0.010, +0.004]).
3. **The model uses the priors consistently.** In layer 0 it learns λ ≈ −0.50 (negative in 100% of folds) and μ ≈ +0.36 (positive in 98% of folds): it attends *less* between strongly connected regions and *more* within the same network. Both grow with training size.
4. **It does not depend on them.** Setting λ, μ or both to 0 in a trained model changes test AUROC by less than 0.001.
5. **Logistic regression is at least as good as BNT** and generalises better to new sites: moving from nested CV to unseen sites costs BNT 0.047 AUROC and logistic regression 0.012.

All numbers: [report/RESULTS.md](report/RESULTS.md).

| | |
|---|---|
| ![main benchmark](report/figures/fig2_main_benchmark.png) | ![leave-site-out](report/figures/fig5_leave_site_out.png) |
| ![learning curve](report/figures/fig6_learning_curve.png) | ![learned priors](report/figures/fig3_priors_main.png) |

## Repository layout

```
BrainNetworkTransformer/   BNT source with PriorBNT and fixes (see BrainNetworkTransformer/CHANGES.md)
code/                      split generation, benchmark, robustness runner, summaries and analysis
scripts/                   environment setup and SLURM job scripts
folds/                     every train/test split used, plus the network label of each region
results/                   per-fold results of every run, with summary tables
  reproduction/            BNT on its own split and on 20 other splits
  benchmark/               nested-CV benchmark, 6 models × 50 folds
  lso/                     leave-site-out, 16 sites
  lc/                      learning curve, 5 sizes × 5 draws
  nested/                  BNT + λ + μ retrained for the switch-off test
report/                    RESULTS.md, tables and figures (PNG + PDF)
docs/                      experiment descriptions and the BNT patch
```

## Reproducing the results

The runs used a SLURM cluster with NVIDIA A40 GPUs; one BNT fold takes about 80 s.

1. **Environment** (Python 3.9, PyTorch 2.1.2 + CUDA 11.8): `bash scripts/setup_env.sh` creates `env/`. Alternatively, install [requirements.txt](requirements.txt) into an environment of your own and set `PYTHON=/path/to/python` for the SLURM scripts.
2. **Data:** place `abide.npy` in `data/` (see *Data*), then `mkdir -p logs`.
3. **Splits** (already included in `folds/`; regenerating gives the same files):
   `env/bin/python code/make_folds.py`, `code/make_bnt_split.py`, `code/make_random_splits.py`.
4. **Reproduction:** `sbatch scripts/reproduce_bnt.sbatch` and `sbatch scripts/split_sensitivity.sbatch`.
5. **Main benchmark:** `sbatch scripts/benchmark.sbatch` (26 array jobs), then `env/bin/python code/summarize_cv.py`. A 5-minute check first: `sbatch scripts/benchmark_smoke.sbatch`.
6. **Leave-site-out, learning curve and switch-off test:** `bash scripts/run_test.sh` (about 10 minutes, 2 epochs), then `bash scripts/run.sh`. It submits the GPU and CPU arrays and a final job that writes `report/`.

Submit every script from the repository root. Partition, GPU type and account are site-specific: pass `-p` / `-A` to `sbatch`, or set `GPU_PART`, `GPU_GRES`, `CPU_PART` and `ACCOUNT` for `scripts/run.sh`. Finished folds are skipped, so an interrupted job can simply be resubmitted.

## Notes

- **Label coding:** BNT's file has 516 label-1 people, matching the 516 autism participants reported in the BNT paper, so label 1 is most likely autism. This does not affect AUROC, only the per-class recall columns.
- **Sites:** ABIDE I lists 17 sites. BNT's file has 16 physical sites once UM_1+UM_2 and LEUVEN_1+LEUVEN_2 are merged (OHSU is not in the file).
- **Network labels:** `folds/community_200.npy` gives each CC200 region a functional-network id for the μ term; see [folds/README.md](folds/README.md) for its likely source.

## Acknowledgments

- Brain Network Transformer: X. Kan et al., *Brain Network Transformer*, NeurIPS 2022 ([code](https://github.com/Wayfear/BrainNetworkTransformer), MIT licence; see `BrainNetworkTransformer/LICENSE`).
- ABIDE: Autism Brain Imaging Data Exchange, preprocessed by the BNT authors.
- The baseline pipeline (data splits, the prior-attention implementation and the nested-CV benchmark) was developed together with a collaborator.

## License

This repository is released under the [MIT License](LICENSE) (© 2026 Polad Yunisov). The modified Brain Network Transformer code in `BrainNetworkTransformer/` remains under its original MIT License (© 2022 Xuan Kan); see [BrainNetworkTransformer/LICENSE](BrainNetworkTransformer/LICENSE). The ABIDE data are not included and are subject to ABIDE's own terms of use.
