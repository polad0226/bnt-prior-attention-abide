"""Tasks 4-6 runner: train + test one model on one set of folds (CSC 8260, Group 2).

Adapted from Huseyin's task-3 script (share/abide/run_cv.py). Training rules are unchanged so
the numbers are comparable with the main benchmark:
  * BNT default hyperparameters, mixup, 200 epochs, final-epoch rule
  * deep models train on `train_fit` (85 %); the `monitor` set (15 %) is only watched
  * the test set is touched once, after training
  * the seed depends on (fold, seed repeat) only -> bnt / lam / mu / both start from the same
    weights and see the same batches and mixup draws (paired comparison)

What is new here:
  --task lso      leave-site-out folds (16 physical sites)                      -> task 4
  --task lc       learning-curve runs (72 ... 807 people, fixed 202-person test) -> task 5
  --task nested   the 50 nested-CV folds again (for the task-6 switch-off test)
  --seed-rep k    repeat the same folds with another training seed (seed = 12345 + 1000*k + fold)
                  k = 0 reproduces Huseyin's seeds exactly.
  switch-off      every prior-biased model is ALSO scored with lambda = 0, with mu = 0 and with
                  both = 0 (same trained weights, test set only) -> "knockout" in the output JSON

Output: results/<task>/<variant>/s<k>/fold_XX.json  (one file per fold; finished folds are skipped)

Example:  python code/runner.py --task lso --variant both --seed-rep 0
          python code/runner.py --task lc --variant bnt --fold-ids 0-4 --epochs 2 --out results_test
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

ABIDE = Path(__file__).resolve().parents[1]                 # /data/users4/pyunisov1/abide
BNT_ROOT = ABIDE / "BrainNetworkTransformer"                # copy of Huseyin's modified BNT
DATA = Path(os.environ.get("ABIDE_DATA", "/home/users/hdemirhan1/Projects/data/abide.npy"))
FOLDS = ABIDE / "folds"
COMMUNITY = FOLDS / "community_200.npy"
FOLD_FILES = {"lso": FOLDS / "leave_site_out.json",
              "lc": FOLDS / "learning_curve.json",
              "nested": FOLDS / "nested_cv.json"}

PRIOR = [f"model.community_path={COMMUNITY}"]
DEEP = {  # variant -> (model config, optimizer config, extra overrides)   (same as run_cv.py)
    "bnt": ("bnt", "adam", []),
    "lam": ("bnt_prior", "adam_prior", PRIOR + ["model.use_lambda=true", "model.use_mu=false"]),
    "mu": ("bnt_prior", "adam_prior", PRIOR + ["model.use_lambda=false", "model.use_mu=true"]),
    "both": ("bnt_prior", "adam_prior", PRIOR + ["model.use_lambda=true", "model.use_mu=true"]),
    "brainnetcnn": ("brainnetcnn", "adam", []),
}
VARIANTS = list(DEEP) + ["logreg"]


# ----------------------------------------------------------------------------- folds
def load_units(task):
    """List of dicts with train / train_fit / monitor / test (+ site, size, draw when present)."""
    obj = json.load(open(FOLD_FILES[task]))
    if task == "lc":   # one shared test set, many training subsets
        return [dict(r, test=obj["test"]) for r in obj["runs"]]
    return obj["folds"]


def pick(n, ids):
    if not ids:
        return list(range(n))
    out = []
    for part in ids.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [i for i in out if i < n]


# ----------------------------------------------------------------------------- helpers
def metrics(y, score, pred):
    """y: 1 = label 1, 0 = label 0 (BNT's coding). score: P(label 1). pred: hard 0/1."""
    from sklearn.metrics import roc_auc_score
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    rec1 = float(np.mean(pred[y == 1] == 1))
    rec0 = float(np.mean(pred[y == 0] == 0))
    return {"auroc": float(roc_auc_score(y, score)), "acc": float(np.mean(pred == y)),
            "bacc": (rec0 + rec1) / 2, "recall_label0": rec0, "recall_label1": rec1}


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
def predict(model, dl):
    import torch
    model.eval()
    out = []
    # No torch.no_grad() on purpose: under no_grad PyTorch 2.x switches the transformer layers to its
    # fused "fast path", which returns NaN with the 3-D float attention mask of PriorBNT. With grad
    # enabled the standard path is used, exactly as in BNT's own evaluation loop (training.py).
    # Nothing is updated: outputs are detached and no optimizer step is taken.
    for t, c, _ in dl:
        out.append(model(t.cuda(), c.cuda()).detach().float().cpu())
    assert torch.isfinite(torch.cat(out)).all(), "non-finite model output on the test set"
    logits = torch.cat(out)
    return torch.softmax(logits, 1)[:, 1].numpy(), logits.argmax(1).numpy()


def knockouts(model, test_dl, y_te):
    """Score the SAME trained prior model with each active prior term set to 0 (test set only)."""
    import torch
    params = {"lambda": model.prior_lam, "mu": model.prior_mu}
    active = [n for n, on in (("lambda", model.use_lambda), ("mu", model.use_mu)) if on]
    combos = [[a] for a in active] + ([active] if len(active) > 1 else [])
    out = {}
    for combo in combos:
        saved = {n: p.detach().clone() for n, p in params.items()}
        with torch.no_grad():
            for n in combo:
                params[n].zero_()
        prob1, pred = predict(model, test_dl)
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(saved[n])
        out["no_" + "_".join(combo)] = {"metrics": metrics(y_te, prob1, pred), "score": prob1.tolist()}
    return out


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
    overrides = ["dataset=ABIDE", f"model={model_name}", f"optimizer={opt_name}",
                 "preprocess=mixup", "datasz=100p", f"training.epochs={args.epochs}",
                 f"dataset.path={DATA}", "log_path=" + str(args.out / "_bnt_logs")] + extra
    with initialize_config_dir(config_dir=str(BNT_ROOT / "source/conf"), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)

    ts, fc, y = data["timeseires"], data["corr"], data["label"].astype(int)
    tr = np.asarray(f["train_fit"]); mon = np.asarray(f["monitor"]); te = np.asarray(f["test"])
    assert not (set(tr) & set(te)) and not (set(mon) & set(te)), "test overlaps training"

    mean, sd = ts[tr].mean(), ts[tr].std()  # time-series scaling from training people only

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
        cfg.unique_id = f"{args.task}_{variant}_s{args.seed_rep}_fold{f['_id']:02d}"
        cfg.save_learnable_graph = False

    seed_all(f["_seed"])
    train_dl = loader(tr, True, cfg.dataset.drop_last)
    mon_dl = loader(mon, False, False)
    test_dl = loader(te, False, False)

    model = model_factory(cfg)
    n_par = sum(p.numel() for p in model.parameters())
    expected = {"bnt": 3980890, "lam": 3980906, "mu": 3980906, "both": 3980906, "brainnetcnn": 933277}[variant]
    assert n_par == expected, (f"{variant}: {n_par} parameters, Huseyin's runs had {expected} "
                               "(architecture differs, e.g. missing biases under a newer PyTorch)")
    optimizers = optimizers_factory(model=model, optimizer_configs=cfg.optimizer)
    schedulers = lr_scheduler_factory(lr_configs=cfg.optimizer, cfg=cfg)
    # the monitor set fills BOTH evaluation slots during training -> the test set is unseen
    trainer = training_factory(cfg, model, optimizers, schedulers, [train_dl, mon_dl, mon_dl], log)
    history = []
    trainer.save_result = lambda res: history.extend(res)  # keep curves; don't write model.pt
    trainer.train()

    prob1, pred = predict(model, test_dl)
    out = {"metrics": metrics(y[te], prob1, pred), "score": prob1.tolist(),
           "monitor_auc": [h["Val AUC"] for h in history],
           "train_loss": [h["Train Loss"] for h in history],
           "n_params": int(sum(p.numel() for p in model.parameters()))}
    if hasattr(model, "prior_values"):
        out["priors"] = model.prior_values()
        out["knockout"] = knockouts(model, test_dl, y[te])
    return out


# ----------------------------------------------------------------------------- logistic regression
def run_logreg(f, data, args, log):
    """Same as run_cv.py: L2 logistic regression on the 19,900 upper-triangle edges,
    C chosen by an inner 3-fold CV on the training people (train = train_fit + monitor)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fc, y = data["corr"], data["label"].astype(int)
    iu = np.triu_indices(fc.shape[1], k=1)
    X = fc[:, iu[0], iu[1]]
    tr = np.asarray(f["train"]); te = np.asarray(f["test"])
    assert not set(tr) & set(te)

    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
    grid = {"logisticregression__C": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]}
    inner = StratifiedKFold(3, shuffle=True, random_state=f["_seed"])
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                          n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    search.fit(X[tr], y[tr])
    prob1 = search.predict_proba(X[te])[:, 1]
    pred = search.predict(X[te])
    return {"metrics": metrics(y[te], prob1, pred), "score": prob1.tolist(),
            "best_C": search.best_params_["logisticregression__C"],
            "inner_auc": float(search.best_score_)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(FOLD_FILES))
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--seed-rep", type=int, default=0)
    ap.add_argument("--fold-ids", default="", help="e.g. 0-24 or 0,3,7 (default: all)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", type=Path, default=ABIDE / "results")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not args.out.is_absolute():
        args.out = ABIDE / args.out

    # BNT's training.py does `import wandb` at the top; we never log to it, so a stub is enough
    sys.modules.setdefault("wandb", types.SimpleNamespace(log=lambda *a, **k: None, init=lambda *a, **k: None))
    sys.path.insert(0, str(BNT_ROOT))

    log = logging.getLogger("runner")
    log.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
    h.addFilter(EveryNthEpoch(50, args.epochs))
    log.addHandler(h)
    log.propagate = False

    units = load_units(args.task)
    data = np.load(DATA, allow_pickle=True).item()
    y = data["label"].astype(int)
    vdir = args.out / args.task / args.variant / f"s{args.seed_rep}"
    vdir.mkdir(parents=True, exist_ok=True)
    log.info(f"task={args.task} variant={args.variant} seed_rep={args.seed_rep} units={len(units)} "
             f"subjects={len(y)} epochs={args.epochs} -> {vdir}")

    for i in pick(len(units), args.fold_ids):
        f = dict(units[i]); f["_id"] = i
        f["_seed"] = args.seed + 1000 * args.seed_rep + i      # seed_rep 0 == run_cv.py's seed
        path = vdir / f"fold_{i:02d}.json"
        if path.exists() and not args.overwrite:
            log.info(f"fold {i:02d}: exists, skipped")
            continue
        t0 = time.time()
        res = run_logreg(f, data, args, log) if args.variant == "logreg" else run_deep(args.variant, f, data, args, log)
        res.update({"task": args.task, "variant": args.variant, "seed_rep": args.seed_rep, "seed": f["_seed"],
                    "fold_id": i, "repeat": f.get("repeat"), "fold": f.get("fold"),
                    "site": f.get("site"), "size": f.get("size"), "draw": f.get("draw"),
                    "n_train": len(f["train"]), "n_train_fit": len(f["train_fit"]),
                    "test": [int(j) for j in f["test"]], "y_test": y[f["test"]].tolist(),
                    "epochs": args.epochs, "seconds": round(time.time() - t0, 1)})
        tmp = path.with_suffix(".tmp")
        json.dump(res, open(tmp, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        tmp.replace(path)  # atomic: a killed job never leaves half a file
        m = res["metrics"]
        extra = ""
        if "knockout" in res:
            extra = "  switch-off AUROC: " + ", ".join(
                f"{k} {v['metrics']['auroc']:.3f}" for k, v in res["knockout"].items())
        tag = f"site={f['site']} " if f.get("site") else (f"size={f['size']} draw={f['draw']} " if f.get("size") else "")
        log.info(f"fold {i:02d} {tag}AUROC={m['auroc']:.3f} acc={m['acc']:.3f} ({res['seconds']}s){extra}")

    done = sorted(vdir.glob("fold_*.json"))
    a = np.array([json.load(open(p))["metrics"]["auroc"] for p in done])
    log.info(f"{args.task}/{args.variant}/s{args.seed_rep}: {len(done)} folds done, mean AUROC {a.mean():.3f}")


if __name__ == "__main__":
    main()
