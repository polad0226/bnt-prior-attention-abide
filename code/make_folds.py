"""Write every split once so all models use identical folds. Indices refer to row order in abide.npy."""
import json, re
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit, train_test_split

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = os.environ.get("ABIDE_DATA", str(ROOT / "data" / "abide.npy"))
OUT = str(ROOT / "folds")
d = np.load(DATA, allow_pickle=True).item()
y = np.asarray(d["label"]).astype(int)
site_label = np.asarray(d["site"]).astype(str)
phys = np.array([re.sub(r"_(1|2)$", "", s) for s in site_label])   # UM_1/UM_2 -> UM, etc.
n = len(y); idx = np.arange(n)
strata = np.array([f"{s}|{l}" for s, l in zip(phys, y)])          # label x physical site

def monitor_split(train_idx, seed):
    """Hold out 15% of the training people for monitoring (deep models only)."""
    tr, mon = train_test_split(train_idx, test_size=0.15, stratify=y[train_idx], random_state=seed)
    return sorted(tr.tolist()), sorted(mon.tolist())

# 1) data summary per physical site
summ = pd.crosstab(phys, y).rename(columns={0: "label_0", 1: "label_1"})
summ["total"] = summ.sum(axis=1)
summ.sort_values("total", ascending=False).to_csv(f"{OUT}/summary_by_site.csv")

# 2) nested CV: 5 folds x 10 repeats, stratified by label x site
folds = []
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
for k, (tr, te) in enumerate(rskf.split(idx, strata)):
    tr_fit, mon = monitor_split(tr, seed=k)
    folds.append({"fold": k, "repeat": k // 5, "train": sorted(tr.tolist()), "train_fit": tr_fit,
                  "monitor": mon, "test": sorted(te.tolist())})
json.dump({"n": n, "folds": folds}, open(f"{OUT}/nested_cv.json", "w"))

# 3) leave-site-out: one physical site held out per fold
lso = []
for k, s in enumerate(sorted(set(phys))):
    te = idx[phys == s]; tr = idx[phys != s]
    tr_fit, mon = monitor_split(tr, seed=k)
    lso.append({"fold": k, "site": s, "train": sorted(tr.tolist()), "train_fit": tr_fit,
                "monitor": mon, "test": sorted(te.tolist())})
json.dump({"n": n, "folds": lso}, open(f"{OUT}/leave_site_out.json", "w"))

# 4) learning curve: fixed 20% test set, growing training subsets, 5 draws each
pool, test = train_test_split(idx, test_size=0.2, stratify=strata, random_state=0)
sizes, draws, lc = [72, 150, 300, 600, len(pool)], 5, []
for size in sizes:
    for r in range(draws):
        if size < len(pool):
            sub, _ = train_test_split(pool, train_size=size, stratify=y[pool], random_state=100 * size + r)
        else:
            sub = pool
        tr_fit, mon = monitor_split(sub, seed=100 * size + r)
        lc.append({"size": int(size), "draw": r, "train": sorted(sub.tolist()), "train_fit": tr_fit, "monitor": mon})
json.dump({"n": n, "test": sorted(test.tolist()), "runs": lc}, open(f"{OUT}/learning_curve.json", "w"))

# report
print(summ.sort_values("total", ascending=False).to_string())
print(f"\nphysical sites: {len(set(phys))} | nested CV folds: {len(folds)} (test sizes {min(len(f['test']) for f in folds)}-{max(len(f['test']) for f in folds)})")
print(f"leave-site-out folds: {len(lso)} (test sizes {min(len(f['test']) for f in lso)}-{max(len(f['test']) for f in lso)})")
print(f"learning curve: fixed test {len(test)}, pool {len(pool)}, sizes {sizes}, {draws} draws each")
for f in folds[:5]:   # sanity: no overlap between train and test
    assert not set(f["train"]) & set(f["test"])
print("no train/test overlap: OK")
