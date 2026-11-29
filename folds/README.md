# Split files (shared by all tasks)

Made once in task 1 (`task1_data_folds_and_reproduction/code/`), so every model sees exactly the same people. Indices are row numbers in BNT's `abide.npy` (1,009 people).

| File | Used in | What it holds |
|---|---|---|
| `nested_cv.json` | task 3, task 6 | 50 outer folds = 5-fold CV × 10 repeats, stratified by physical site × label. Each fold has `train`, `train_fit` (85% of train, used by deep models), `monitor` (15%, only watched) and `test`. |
| `leave_site_out.json` | task 4 | 16 folds. Each one holds out one physical site (27 to 175 people). UM_1+UM_2 and LEUVEN_1+2 are merged. |
| `learning_curve.json` | task 5 | One fixed test set of 202 people. Training subsets of 72, 150, 300, 600 and 807 people, with 5 random draws per size (25 runs). |
| `bnt_split.json` | task 1 | BNT's own split (`StratifiedShuffleSplit`, `random_state=42`): 706 train / 303 test. 5 entries = 5 seeds on that one split. |
| `random_splits.json` | task 1 | The same recipe with 20 other seeds (0–19). Shows how lucky split 42 is. |
| `community_200.npy` | task 2+ | One network id per CC200 region (200 integers). Used for the μ · [same network] term. Most likely taken from Com-BrainTF's `node_clus_map.pickle` (Yeo 7-network assignment of the ABIDE CC200 ROIs, [ubc-tea/Com-BrainTF](https://github.com/ubc-tea/Com-BrainTF)). |
| `summary_by_site.csv` | task 1 | Number of people per physical site and label (16 sites, 493 label 0 / 516 label 1). |
