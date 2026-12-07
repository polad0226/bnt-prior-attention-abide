"""Control experiment: rebuild BNT's own ABIDE split and save it in nested_cv.json format.

BNT (source/dataset/dataloader.py, init_stratified_dataloader) does:
  StratifiedShuffleSplit(n_splits=1, train_size=706, test_size=303, random_state=42)
  stratified by SITE  ->  706 training subjects, fixed for every repeat;
  the other 303 are split again (no seed) into 100 "test" + 203 "val".
Here: train = train_fit = BNT's 706; test = all 303 others (same expected AUROC as a
random 100 of them, less noise); monitor = 30 training subjects (only watched, never used).
5 entries = 5 seeds on the identical split -> seed-only variability.
"""
import json
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
data = np.load(os.environ.get("ABIDE_DATA", ROOT / "data" / "abide.npy"), allow_pickle=True).item()
site, y = data["site"], data["label"].astype(int)
n = len(y)
train_len = int(n * 0.7 * 1.0)            # 706, same formula as BNT
val_len = int(n * 0.1)                    # 100
test_len = n - train_len - val_len        # 203

split = StratifiedShuffleSplit(n_splits=1, test_size=val_len + test_len,
                               train_size=train_len, random_state=42)
tr, rest = next(split.split(data["timeseires"], site))
assert len(tr) == 706 and len(rest) == 303 and not set(tr) & set(rest)

rng = np.random.default_rng(0)
folds = []
for r in range(5):
    mon = np.sort(rng.choice(tr, 30, replace=False))
    folds.append({"fold": 0, "repeat": r, "train": tr.tolist(), "train_fit": tr.tolist(),
                  "monitor": mon.tolist(), "test": rest.tolist()})
out = ROOT / "folds" / "bnt_split.json"
json.dump({"n": n, "folds": folds, "note": "BNT's own split (random_state=42, by site)"}, open(out, "w"))
print(f"wrote {out}: train {len(tr)} (label1 {y[tr].mean():.3f}), test {len(rest)} (label1 {y[rest].mean():.3f})")
print("first 10 train indices:", tr[:10].tolist())
