# Pipeline for tasks 4, 5 and 6 (Polad)

One pipeline runs all three tasks. It uses Huseyin's fold files, his modified BNT and the same training rules as the task-3 benchmark, so all numbers are comparable.

## Files
| File | Does |
|---|---|
| `setup_env.sh` | one-time Python 3.9 environment (torch 2.1.2 + CUDA 11.8, numpy, scikit-learn, hydra, ...) |
| `run_test.sh` | smoke test, ~10 min on one GPU: every code path with 2 epochs → `results_test/` |
| `run.sh` | full run: 23 GPU jobs (≤ 10 at a time) + 2 CPU jobs + 1 report job that waits for all of them |
| `job.sbatch` | the SLURM worker that the two scripts above submit |
| `code/runner.py` | trains and tests one model on a set of folds (adapted from Huseyin's `run_cv.py`) |
| `code/task4_summarize_lso.py` | task 4 tables → `results/lso/summary/` |
| `code/task5_summarize_lc.py` | task 5 tables → `results/lc/summary/` |
| `code/task6_analysis.py` | task 6 analysis + all final tables, figures and `RESULTS.md` |
| `code/common.py` | bootstrap metrics (copied from Huseyin's `summarize_cv.py`), model names and colours |

## Run order
| Step | Command | Time | What you should see |
|---|---|---|---|
| 1 | `bash setup_env.sh` | ~10 min, once | last line `OK. Next: bash run_test.sh` |
| 2 | `bash run_test.sh` | ~10 min GPU | `logs/test_<id>.out` ends with `TEST DONE` |
| 3 | `bash run.sh` | ~1–2 h wall clock | the report job writes `RESULTS.md`, `tables/`, `figures/` |

- `bash run.sh lso | lc | nested` submits one task only. `bash run.sh report` rebuilds the report from whatever has finished.
- Finished folds are skipped, so a crashed or timed-out job can simply be resubmitted.

## Folder layout the scripts expect
The scripts were run from **one flat folder** on the cluster (`ABIDE=/data/users4/pyunisov1/abide` at the top of each `.sh`). In this repository the pieces are split up by task for readability. To run again, rebuild the flat layout:

```
<ABIDE>/
  setup_env.sh run_test.sh run.sh job.sbatch   <- tasks4-6_pipeline/*
  code/                                        <- tasks4-6_pipeline/code/
  BrainNetworkTransformer/                     <- ../BrainNetworkTransformer/
  folds/                                       <- ../folds/
  results/{lso,lc,nested}/                     written by the jobs  (= ../task4…, task5…, task6…/results here)
  tables/ figures/ RESULTS.md                  written by the report (= ../final_results here)
```

Then set `ABIDE=` in the four `.sh` files, and point `ABIDE_DATA` to your `abide.npy` (default: Huseyin's copy). `task6_analysis.py` also reads Huseyin's task 1/3 results through `HUSEYIN` in `code/common.py`: point it to a folder that holds `abide/results/` (= `task1…/results` + `task3…/results` as `main/`) and `share/abide/main_summary/` (= `task3…/results/summary`).

## Training rules (fixed before seeing any test result)
- BNT default hyperparameters: 200 epochs, Adam lr 1e-4 with cosine decay, batch 16, mixup. The model from the last epoch is used.
- Prior models: λ and μ start at 0, with one value per layer and head (2 × 4 each). They train at 100× the learning rate, with no weight decay.
- Deep models train on 85% of the training people. The other 15% (`monitor`) are only watched, never used to choose anything.
- Logistic regression uses the 19,900 upper-triangle edges, with C picked by inner 3-fold CV.
- Paired seeds: seed = 12345 + 1000 · repeat + fold. So repeat 0 uses exactly Huseyin's seeds, and BNT and the prior models start from identical weights.

## PyTorch 2.x fixes (2026-11-15)
BNT was written for PyTorch 1.x. There are three fixes, described in [`../BrainNetworkTransformer/CHANGES.md`](../BrainNetworkTransformer/CHANGES.md): accept `is_causal`, pass the layer arguments by name (otherwise the attention layers have no biases), and no `torch.no_grad()` for the final test prediction (otherwise the fused kernel returns NaN with PriorBNT's mask).
**Check:** `#model params` = 3,980,890 (BNT) and 3,980,906 (BNT + λ + μ), the same as Huseyin's runs.
