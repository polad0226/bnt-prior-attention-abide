# Prior-biased attention for the Brain Network Transformer (ABIDE)

Course project, CSC 8260, Group 2 (Huseyin and Polad).

**Question:** does giving the Brain Network Transformer (BNT) some prior knowledge about the brain help it tell people with autism from controls?

**Short answer:** no. The model learns to use the hints (λ and μ come out with a consistent sign in almost every fold), but test AUROC does not change. This holds on the main benchmark, on scanners it has never seen, and with small training sets. A plain logistic regression on the same connectivity matrices does as well as BNT, or better.

---

## The idea in one line

BNT treats each of the 200 brain regions as a token, and attention decides which regions look at each other. We add two hints to every attention score:

```
score(i, j)  +  λ · FC(i, j)  +  μ · [i and j are in the same brain network]
```

- **λ term:** attend more (or less) between regions that are strongly connected in *this person's* scan.
- **μ term:** attend more (or less) between regions in the same known functional network (visual, motor, default mode, ...).
- λ and μ **start at 0**, so the model starts as plain BNT and learns how much to use each hint. There is one value per layer and head (2 layers × 4 heads), which adds only 16 parameters.

## Data

- **ABIDE**, the BNT authors' preprocessed file: **1,009 people** (516 label 1 / 493 label 0), **16 physical sites**, CC200 atlas → one 200 × 200 correlation matrix per person.
- **The scans and the matrix file are not in this repository.** Get `abide.npy` from the original BNT repo ([Wayfear/BrainNetworkTransformer](https://github.com/Wayfear/BrainNetworkTransformer), "Dataset" section).
- Everything else is here: split files, network labels, code, per-fold results, tables, figures and slides.

## The six tasks

| # | Task | Question | Who | Folder |
|---|---|---|---|---|
| 1 | Data, folds, BNT reproduction | Can we reproduce BNT's published 0.802 AUROC? | Huseyin | [task1_data_folds_and_reproduction](task1_data_folds_and_reproduction/) |
| 2 | Prior-biased attention | Add λ·FC + μ·[same network] to BNT | Huseyin | [task2_prior_biased_attention](task2_prior_biased_attention/) |
| 3 | Main benchmark (5 × 10 nested CV) | Does the prior make BNT more accurate? | Huseyin | [task3_main_benchmark](task3_main_benchmark/) |
| 4 | Leave-site-out | Does it help on scanners never seen in training? | Polad | [task4_leave_site_out](task4_leave_site_out/) |
| 5 | Learning curve (72 → 807 people) | Does it help most with little data? | Polad | [task5_learning_curve](task5_learning_curve/) |
| 6 | λ / μ analysis, switch-off, final figures | How much does BNT actually rely on each hint? | Polad | [task6_prior_analysis](task6_prior_analysis/) |

All models use the **same people, the same splits and the same training seeds** (paired comparison), and are scored with AUROC and accuracy with 95% confidence intervals.

## Key results

Full numbers are in [final_results/RESULTS.md](final_results/RESULTS.md).

| Test | BNT | BNT + λ + μ | Δ (prior − BNT) | Logistic regression |
|---|---|---|---|---|
| Reproduction on BNT's own split | 0.789 (paper 0.802) | – | – | – |
| Same recipe, 20 other random splits | 0.704 – 0.793 | – | – | – |
| **Main benchmark** (50 nested-CV folds) | 0.754 | 0.753 | −0.001 [−0.002, +0.000] | **0.762** |
| **Leave-site-out** (mean of 16 sites) | 0.707 | 0.707 | +0.000 [−0.004, +0.005] | **0.750** (beats BNT on 16/16 sites) |
| **Learning curve**, n = 72 | 0.660 | 0.658 | −0.002 [−0.007, +0.003] | 0.647 |
| **Learning curve**, n = 807 | 0.733 | 0.734 | +0.001 [−0.004, +0.006] | **0.770** |

What this means:

1. **BNT's published number reflects a favourable split.** BNT's own split ranks 2nd of 21 equally valid splits. The fair estimate from nested CV is 0.754, not 0.80.
2. **The prior does not raise AUROC:** not at full size, not on unseen sites, and not with little data (gain at 72 minus gain at 807 = −0.003 [−0.010, +0.004]).
3. **The model does use the hints, consistently.** In layer 0 it learns λ ≈ −0.50 (negative in 100% of folds) and μ ≈ +0.36 (positive in 98% of folds). So it attends *less* between strongly connected regions and *more* within the same network. Both grow in size as the training set grows.
4. **But it does not depend on them.** Setting λ, μ or both to 0 in a trained model changes test AUROC by less than 0.001.
5. **Logistic regression is at least as good as BNT.** It also generalises better to new sites: going from nested CV to unseen sites costs BNT 0.047 AUROC, but logistic regression only 0.012.

| | |
|---|---|
| ![main benchmark](final_results/figures/fig2_main_benchmark.png) | ![leave-site-out](final_results/figures/fig5_leave_site_out.png) |
| ![learning curve](final_results/figures/fig6_learning_curve.png) | ![learned priors](final_results/figures/fig3_priors_main.png) |

## Repository layout

```
BrainNetworkTransformer/            BNT source with our changes (PriorBNT, optimizer/scheduler/BrainNetCNN fixes,
                                    PyTorch 2.x fixes). See BrainNetworkTransformer/CHANGES.md
folds/                              every train/test split used in the project (+ network labels per region)
task1_data_folds_and_reproduction/  split-making scripts, BNT reproduction runs        (Huseyin)
task2_prior_biased_attention/       the attention change: diff, unit tests, smoke run  (Huseyin)
task3_main_benchmark/               nested-CV benchmark code + 6 models x 50 folds     (Huseyin)
tasks4-6_pipeline/                  one shared pipeline that runs tasks 4, 5, 6        (Polad)
task4_leave_site_out/               results: 16 unseen sites                           (Polad)
task5_learning_curve/               results: 72 ... 807 training people                (Polad)
task6_prior_analysis/               results: nested-CV retrain with λ/μ switched off   (Polad)
final_results/                      RESULTS.md, tables T1-T6, figures fig1-fig7 (PNG + PDF)
presentation/                       ABIDE_presentation.pptx (24 slides) + the scripts that build it
```

Each task folder has its own README with **Input / Parameters / Output / Key result**.

## How to reproduce

Everything ran on a SLURM cluster with NVIDIA A40 GPUs. A BNT fold takes about 80 s.

1. Get `abide.npy` (see *Data*). Install the packages in [requirements.txt](requirements.txt) (Python 3.9, PyTorch 2.1.2 + CUDA 11.8).
2. **Tasks 1–3:** see [task1](task1_data_folds_and_reproduction/README.md) and [task3](task3_main_benchmark/README.md). `run_cv.py` reads the data, folds and BNT from the paths at the top of the file.
3. **Tasks 4–6:** see [tasks4-6_pipeline/README.md](tasks4-6_pipeline/README.md): `setup_env.sh` → `run_test.sh` → `run.sh`.

**Paths:** the scripts are kept exactly as they were run, so they still contain our cluster paths (`~/Projects/...` for tasks 1–3, `/data/users4/pyunisov1/abide` for tasks 4–6). Change those few constants at the top of each script, or set `ABIDE_DATA=/path/to/abide.npy` for the task 4–6 runner. The pipeline README shows the folder layout the scripts expect.

## Notes and open points

- **Label coding:** BNT's file has 516 label-1 people, which matches the 516 autism patients reported in the BNT paper, so label 1 is most likely autism. This does not change AUROC, but it matters for the per-class recall columns.
- **Sites:** the plan said 17 sites. BNT's file has 16 physical sites once UM_1+UM_2 and LEUVEN_1+LEUVEN_2 are merged (OHSU is not in the file).
- **`folds/community_200.npy`** gives each CC200 region a network id. It is used for the μ term. It most likely comes from `node_clus_map.pickle` in the public [Com-BrainTF](https://github.com/ubc-tea/Com-BrainTF) repo (MICCAI 2023, built on BNT). That file assigns the 200 ABIDE ROIs to the Yeo 7-network template, and Huseyin had a clone of the repo. This still needs to be confirmed with Huseyin.

## Credits

- Brain Network Transformer: Kan et al., *Brain Network Transformer*, NeurIPS 2022, [code](https://github.com/Wayfear/BrainNetworkTransformer) (MIT licence; see `BrainNetworkTransformer/LICENSE`).
- ABIDE: Autism Brain Imaging Data Exchange, preprocessed by the BNT authors.
