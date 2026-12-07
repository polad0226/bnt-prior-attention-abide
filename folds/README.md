# Split files

Every split is generated once by the scripts in [`../code`](../code) and shared by all models, so every comparison is paired (same people, same folds). Indices are row numbers in BNT's `abide.npy` (1,009 people).

| File | Made by | Used for | Contents |
|---|---|---|---|
| `nested_cv.json` | `make_folds.py` | main benchmark, switch-off test | 50 outer folds = 5-fold CV × 10 repeats, stratified by physical site × label. Each fold has `train`, `train_fit` (85% of train, used by the deep models), `monitor` (15%, only watched) and `test`. |
| `leave_site_out.json` | `make_folds.py` | leave-site-out | 16 folds, each holding out one physical site (27 to 175 people). UM_1+UM_2 and LEUVEN_1+2 are merged. |
| `learning_curve.json` | `make_folds.py` | learning curve | One fixed test set of 202 people, and training subsets of 72, 150, 300, 600 and 807 people with 5 random draws per size (25 runs). |
| `bnt_split.json` | `make_bnt_split.py` | reproduction | BNT's own split (`StratifiedShuffleSplit`, `random_state=42`): 706 train / 303 test. 5 entries = 5 seeds on that one split. |
| `random_splits.json` | `make_random_splits.py` | reproduction | The same recipe with 20 other seeds (0–19), to measure how much the published split matters. |
| `community_200.npy` | – | the μ term | One functional-network id per CC200 region (200 integers), used for μ · [same network]. Most likely the Yeo 7-network assignment of the ABIDE CC200 ROIs distributed with [Com-BrainTF](https://github.com/ubc-tea/Com-BrainTF) (`node_clus_map.pickle`); the exact source is not confirmed. |
| `summary_by_site.csv` | `make_folds.py` | data description | Number of people per physical site and label (16 sites; 493 label 0, 516 label 1). |
