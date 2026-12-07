"""Main nested-CV benchmark on ABIDE (5-fold CV x 10 repeats).

One variant per call; one JSON file per outer fold (resumable).

  bnt          original BrainNetworkTransformer (no prior)
  lam          PriorBNT, lambda*FC only
  mu           PriorBNT, mu*[same network] only
  both         PriorBNT, lambda*FC + mu*[same network]
  brainnetcnn  BrainNetCNN baseline
  logreg       logistic regression on the 19,900 upper-triangle edges
               (C tuned by an inner 3-fold loop on the outer training set)

Rules (fixed before seeing any test result):
  * outer folds come from nested_cv.json (same 50 folds for every variant)
  * deep models: train on train_fit, BNT default hyperparameters, mixup,
    final-epoch rule; the monitor set is only watched (curves), never used to
    choose anything; the test set is touched once, after training
  * the seed depends on the fold only, so bnt/lam/mu/both start from the same
    weights and see the same batches and mixup draws (paired comparison)

Example:
  python code/run_cv.py --variant both --limit-folds 1 --epochs 5
"""
import argparse
import json
import logging
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BNT_ROOT = ROOT / "BrainNetworkTransformer"
DATA = Path(os.environ.get("ABIDE_DATA", ROOT / "data" / "abide.npy"))
FOLDS = ROOT / "folds" / "nested_cv.json"
COMMUNITY = ROOT / "folds" / "community_200.npy"
OUT = ROOT / "results" / "benchmark"

DEEP = {  # variant -> (model config, optimizer config, extra overrides)
    "bnt": ("bnt", "adam", []),
    "lam": ("bnt_prior", "adam_prior", ["model.use_lambda=true", "model.use_mu=false"]),
    "mu": ("bnt_prior", "adam_prior", ["model.use_lambda=false", "model.use_mu=true"]),
    "both": ("bnt_prior", "adam_prior", ["model.use_lambda=true", "model.use_mu=true"]),
    "brainnetcnn": ("brainnetcnn", "adam", []),
}
VARIANTS = list(DEEP) + ["logreg"]


# ----------------------------------------------------------------------------- helpers
def load_folds(path):
    obj = json.load(open(path))
    if isinstance(obj, dict):
        obj = obj.get("folds", list(obj.values()))
    return obj


def pick_folds(n, ids, limit):
    if ids:
        a, _, b = ids.partition("-")
        sel = list(range(int(a), int(b or a) + 1))
    else:
        sel = list(range(n))
    return sel[:limit] if limit else sel


def metrics(y, score, pred):
    """y: 1 = label 1 (control, presumed), 0 = label 0 (autism, presumed).
    score: higher = more likely label 1. pred: hard 0/1 prediction."""
    from sklearn.metrics import roc_auc_score
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    rec1 = float(np.mean(pred[y == 1] == 1))   # recall of label 1
    rec0 = float(np.mean(pred[y == 0] == 0))   # recall of label 0
    return {
        "auroc": float(roc_auc_score(y, score)),
        "acc": float(np.mean(pred == y)),
        "bacc": (rec0 + rec1) / 2,
        "recall_label0": rec0,
        "recall_label1": rec1,
    }


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EveryNthEpoch(logging.Filter):
    """Keep BNT's per-epoch log line only every n epochs (and the last)."""
    def __init__(self, n, total):
        super().__init__()
        self.n, self.total = n, total

    def filter(self, record):
        msg = record.getMessage()
        if not msg.startswith("Epoch["):
            return True
        e = int(msg[6:msg.index("/")])
        return (e + 1) % self.n == 0 or e + 1 == self.total


# ----------------------------------------------------------------------------- deep models
def run_deep(variant, f, data, args, log):
    import torch
    import torch.nn.functional as F
    import torch.utils.data as tud
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from source.models import model_factory
    from source.components import lr_scheduler_factory, optimizers_factory
    from source.training import training_factory
    import source.training.training as bnt_training

    bnt_training.wandb = types.SimpleNamespace(log=lambda *a, **k: None)  # no wandb

    model_name, opt_name, extra = DEEP[variant]
    overrides = [f"dataset=ABIDE", f"model={model_name}", f"optimizer={opt_name}",
                 "preprocess=mixup", "datasz=100p", f"training.epochs={args.epochs}",
                 f"dataset.path={DATA}", "log_path=" + str(args.out / "_bnt_logs")] + extra
    if model_name == "bnt_prior":
        overrides.append(f"model.community_path={COMMUNITY}")
    with initialize_config_dir(config_dir=str(BNT_ROOT / "source/conf"), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)

    ts, fc, y = data["timeseires"], data["corr"], data["label"].astype(int)
    tr = np.asarray(f[args.train_key]); mon = np.asarray(f["monitor"]); te = np.asarray(f["test"])
    assert not (set(tr) & set(te)) and not (set(mon) & set(te)), "test overlaps training"

    mean, sd = ts[tr].mean(), ts[tr].std()  # time-series scaling from training subjects only

    def loader(idx, shuffle, drop_last):
        t = torch.from_numpy((ts[idx] - mean) / sd).float()
        c = torch.from_numpy(fc[idx]).float()
        lab = F.one_hot(torch.from_numpy(y[idx]).long(), 2)
        return tud.DataLoader(tud.TensorDataset(t, c, lab), batch_size=cfg.dataset.batch_size,
                              shuffle=shuffle, drop_last=drop_last)

    with open_dict(cfg):
        cfg.dataset.node_sz, cfg.dataset.node_feature_sz = fc.shape[1:]
        cfg.dataset.timeseries_sz = ts.shape[2]
        cfg.steps_per_epoch = (len(tr) - 1) // cfg.dataset.batch_size + 1  # same formula as BNT
        cfg.total_steps = cfg.steps_per_epoch * cfg.training.epochs
        cfg.unique_id = f"{variant}_fold{f['_id']:02d}"
        cfg.save_learnable_graph = False

    seed_all(args.seed + f["_id"])
    train_dl = loader(tr, True, cfg.dataset.drop_last)
    mon_dl = loader(mon, False, False)
    test_dl = loader(te, False, False)

    model = model_factory(cfg)
    optimizers = optimizers_factory(model=model, optimizer_configs=cfg.optimizer)
    schedulers = lr_scheduler_factory(lr_configs=cfg.optimizer, cfg=cfg)
    # the monitor set fills BOTH evaluation slots during training,
    # so the real test set is never seen until training is over
    trainer = training_factory(cfg, model, optimizers, schedulers, [train_dl, mon_dl, mon_dl], log)
    history = []
    trainer.save_result = lambda res: history.extend(res)  # keep curves; don't write model.pt
    trainer.train()

    model.eval()
    logits = []
    with torch.no_grad():
        for t, c, _ in test_dl:
            logits.append(model(t.cuda(), c.cuda()).float().cpu())
    logits = torch.cat(logits)
    prob1 = torch.softmax(logits, 1)[:, 1].numpy()
    pred = logits.argmax(1).numpy()

    out = {"metrics": metrics(y[te], prob1, pred), "score": prob1.tolist(),
           "monitor_auc": [h["Val AUC"] for h in history],
           "train_loss": [h["Train Loss"] for h in history],
           "n_params": int(sum(p.numel() for p in model.parameters()))}
    if hasattr(model, "prior_values"):
        out["priors"] = model.prior_values()
    return out


# ----------------------------------------------------------------------------- logistic regression
def run_logreg(f, data, args, log):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fc, y = data["corr"], data["label"].astype(int)
    iu = np.triu_indices(fc.shape[1], k=1)
    X = fc[:, iu[0], iu[1]]                       # 1009 x 19,900 Fisher-z edges
    tr = np.asarray(f["train"]); te = np.asarray(f["test"])  # LR has no monitor set
    assert not set(tr) & set(te)

    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=5000))
    grid = {"logisticregression__C": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]}
    inner = StratifiedKFold(3, shuffle=True, random_state=args.seed + f["_id"])
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                          n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    search.fit(X[tr], y[tr])                     # scaler + C chosen on training only
    prob1 = search.predict_proba(X[te])[:, 1]
    pred = search.predict(X[te])
    return {"metrics": metrics(y[te], prob1, pred), "score": prob1.tolist(),
            "best_C": search.best_params_["logisticregression__C"],
            "inner_auc": float(search.best_score_)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--folds", type=Path, default=FOLDS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fold-ids", default="", help="e.g. 0-24 (default: all)")
    ap.add_argument("--limit-folds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--train-key", default="train_fit", choices=["train_fit", "train"],
                    help="deep models: train_fit (85%%, default) or train (100%%)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(BNT_ROOT))
    log = logging.getLogger("run_cv")
    log.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
    h.addFilter(EveryNthEpoch(50, args.epochs))
    log.addHandler(h)
    log.propagate = False

    folds = load_folds(args.folds)
    data = np.load(DATA, allow_pickle=True).item()
    y = data["label"].astype(int)
    vdir = args.out / args.variant
    vdir.mkdir(parents=True, exist_ok=True)
    log.info(f"variant={args.variant}  folds={len(folds)}  subjects={len(y)}  "
             f"label1={int(y.sum())}  epochs={args.epochs}")

    for i in pick_folds(len(folds), args.fold_ids, args.limit_folds):
        f = dict(folds[i]); f["_id"] = i
        path = vdir / f"fold_{i:02d}.json"
        if path.exists() and not args.overwrite:
            log.info(f"fold {i:02d}: exists, skipped")
            continue
        t0 = time.time()
        if args.variant == "logreg":
            res = run_logreg(f, data, args, log)
        else:
            res = run_deep(args.variant, f, data, args, log)
        res.update({"variant": args.variant, "fold_id": i, "repeat": f.get("repeat"),
                    "fold": f.get("fold"), "test": [int(j) for j in f["test"]],
                    "y_test": y[f["test"]].tolist(), "epochs": args.epochs,
                    "train_key": "train" if args.variant == "logreg" else args.train_key,
                    "seconds": round(time.time() - t0, 1)})
        tmp = path.with_suffix(".tmp")
        json.dump(res, open(tmp, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        tmp.replace(path)  # atomic: a killed job never leaves half a file
        m = res["metrics"]
        extra = ""
        if "priors" in res:
            extra = f"  lambda={np.round(np.asarray(res['priors']['lambda'], dtype=float), 3).tolist()}  " \
                    f"mu={np.round(np.asarray(res['priors']['mu'], dtype=float), 3).tolist()}"
        if "best_C" in res:
            extra = f"  C={res['best_C']}"
        log.info(f"fold {i:02d}: AUROC={m['auroc']:.3f} acc={m['acc']:.3f} "
                 f"bacc={m['bacc']:.3f} ({res['seconds']}s){extra}")

    done = sorted(vdir.glob("fold_*.json"))
    a = np.array([json.load(open(p))["metrics"]["auroc"] for p in done])
    b = np.array([json.load(open(p))["metrics"]["bacc"] for p in done])
    log.info(f"{args.variant}: {len(done)} folds done  AUROC {a.mean():.3f} ± {a.std(ddof=1) if len(a) > 1 else 0:.3f}"
             f"  bacc {b.mean():.3f}")


if __name__ == "__main__":
    main()
