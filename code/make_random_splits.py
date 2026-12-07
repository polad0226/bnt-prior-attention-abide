"""How lucky is BNT's random_state=42?  Rebuild BNT's split procedure with 20 other seeds.

Same call as BNT's dataloader (StratifiedShuffleSplit, train 706 / rest 303, stratified by
site), only random_state changes (0..19; 42 is not among them, so it can be compared
against them). Test = all 303 non-training subjects. Output in nested_cv.json format.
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
train_len = int(n * 0.7)                  # 706
rest_len = n - train_len                  # 303

rng = np.random.default_rng(0)
folds = []
for s in range(20):
    sp = StratifiedShuffleSplit(n_splits=1, test_size=rest_len, train_size=train_len, random_state=s)
    tr, rest = next(sp.split(data["timeseires"], site))
    mon = np.sort(rng.choice(tr, 30, replace=False))
    folds.append({"fold": 0, "repeat": s, "split_seed": s, "train": tr.tolist(), "train_fit": tr.tolist(),
                  "monitor": mon.tolist(), "test": rest.tolist()})
out = ROOT / "folds" / "random_splits.json"
json.dump({"n": n, "folds": folds, "note": "BNT split procedure, random_state 0-19"}, open(out, "w"))
print(f"wrote {out}: {len(folds)} splits, train {len(folds[0]['train'])}, test {len(folds[0]['test'])}")
