"""Shared helpers for the summaries: loading result files, weighted (bootstrap) metrics,
model names and colours. The weighted metrics are the same as in summarize_cv.py so all
confidence intervals in the project are computed the same way."""
import json
import os
from pathlib import Path

import numpy as np

ABIDE = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("ABIDE_RESULTS", ABIDE / "results"))   # results_test for run_test.sh
BENCHMARK = ABIDE / "results" / "benchmark"                   # nested-CV benchmark, per-fold files
BENCHMARK_SUMMARY = BENCHMARK / "summary"                     # nested-CV benchmark tables
REPRODUCTION = ABIDE / "results" / "reproduction"             # BNT split-sensitivity runs

ORDER = ["bnt", "lam", "mu", "both", "brainnetcnn", "logreg"]
PRIOR_VARIANTS = ["lam", "mu", "both"]
NAMES = {"bnt": "BNT", "lam": "BNT + λ", "mu": "BNT + μ", "both": "BNT + λ + μ",
         "brainnetcnn": "BrainNetCNN", "logreg": "Logistic regression"}
# fixed colour per model (validated categorical palette, slots 1-6), same in every figure
COLORS = {"bnt": "#2a78d6", "both": "#eb6834", "lam": "#1baf7a", "mu": "#eda100",
          "brainnetcnn": "#e87ba4", "logreg": "#008300"}
PARAM_COLORS = {"lambda": COLORS["lam"], "mu": COLORS["mu"]}
KO_NAMES = {"no_lambda": "λ switched off", "no_mu": "μ switched off", "no_lambda_mu": "both switched off"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_records(task_dir, variants=ORDER):
    """{variant: [record, ...]} from results/<task>/<variant>/s*/fold_*.json."""
    recs = {}
    for v in variants:
        files = sorted(Path(task_dir, v).glob("s*/fold_*.json"))
        if files:
            recs[v] = [json.load(open(p)) for p in files]
    return recs


def weighted_auc(y, s, W):
    """AUROC for every row of W (B x n multiplicities), ties counted as 1/2 (from summarize_cv.py)."""
    y = np.asarray(y).astype(bool)
    _, grp = np.unique(s, return_inverse=True)
    G = grp.max() + 1
    neg = np.zeros((W.shape[0], G)); pos = np.zeros((W.shape[0], G))
    np.add.at(neg.T, grp[~y], W[:, ~y].T)
    np.add.at(pos.T, grp[y], W[:, y].T)
    below = np.cumsum(neg, axis=1) - neg
    num = (pos * (below + 0.5 * neg)).sum(1)
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def weighted_metrics(y, score, W):
    """{'auroc': (B,), 'acc': (B,), 'bacc': (B,)} for bootstrap weights W (B x n)."""
    y = np.asarray(y).astype(int); s = np.asarray(score, dtype=float)
    ok = ((s > 0.5).astype(int) == y).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = (W * ok).sum(1) / W.sum(1)
        r1 = (W[:, y == 1] * ok[y == 1]).sum(1) / W[:, y == 1].sum(1)
        r0 = (W[:, y == 0] * ok[y == 0]).sum(1) / W[:, y == 0].sum(1)
    return {"auroc": weighted_auc(y, s, W), "acc": acc, "bacc": (r0 + r1) / 2}


def ci(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def subject_weights(n, B, seed):
    """B bootstrap draws over n people: how many times each person is drawn (B x n)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.edgecolor": "#b9b8b2", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2, "lines.markersize": 6,
    })
    return plt
