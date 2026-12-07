"""Summary tables and uncertainty for the nested-CV benchmark.

Reads  results/benchmark/<variant>/fold_XX.json  (written by run_cv.py)
Writes results/benchmark/summary/
  per_fold.csv        one row per (variant, fold): all metrics
  summary.csv         per variant: mean, SD over folds, 95% subject-bootstrap CI
  paired_vs_bnt.csv   per variant: mean fold-wise difference to bnt, bootstrap CI,
                      wins/folds, Nadeau-Bengio corrected repeated-CV t-test
  priors.csv          learned lambda/mu per (variant, fold, layer, head)
  priors_summary.csv  lambda/mu mean, SD, fraction of folds > 0 per (variant, layer, head)

Uncertainty, two complementary views:
  * bootstrap: resample the 1,009 SUBJECTS with replacement (one draw shared by all
    folds and variants, since the 10 repeats reuse the same people); each fold's metric
    is recomputed with the drawn multiplicities as weights, then averaged over folds.
    -> uncertainty from "which subjects happened to be in ABIDE" (test-set sampling).
  * corrected t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004): the 50 fold
    differences are not independent (training sets overlap), so the variance is
    inflated by (1/J + n_test/n_train) instead of 1/J.
Primary comparison (fixed in advance): both vs bnt. lam, mu = ablations.

Usage: python code/summarize_cv.py [--results DIR] [--boot 2000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ORDER = ["bnt", "lam", "mu", "both", "brainnetcnn", "logreg"]
METRICS = ["auroc", "acc", "bacc", "recall_label0", "recall_label1"]


# ----------------------------------------------------------------------------- weighted metrics
def weighted_auc(y, s, W):
    """AUROC for every row of W (B x n multiplicities), ties counted as 1/2.
    Equals sklearn roc_auc_score(y, s, sample_weight=w) for each row w."""
    y = np.asarray(y).astype(bool)
    _, grp = np.unique(s, return_inverse=True)          # tie groups, ascending score
    G = grp.max() + 1
    neg = np.zeros((W.shape[0], G)); pos = np.zeros((W.shape[0], G))
    np.add.at(neg.T, grp[~y], W[:, ~y].T)
    np.add.at(pos.T, grp[y], W[:, y].T)
    below = np.cumsum(neg, axis=1) - neg                # negatives strictly below each group
    num = (pos * (below + 0.5 * neg)).sum(1)
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def weighted_rates(y, pred, W):
    y = np.asarray(y).astype(int); pred = np.asarray(pred).astype(int)
    ok = (pred == y).astype(float)
    acc = (W * ok).sum(1) / W.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = (W[:, y == 1] * ok[y == 1]).sum(1) / W[:, y == 1].sum(1)
        r0 = (W[:, y == 0] * ok[y == 0]).sum(1) / W[:, y == 0].sum(1)
    return {"acc": acc, "bacc": (r0 + r1) / 2, "recall_label0": r0, "recall_label1": r1}


def fold_metrics(rec, W):
    """All metrics of one fold for each bootstrap row (W: B x n_test)."""
    y, s = np.asarray(rec["y_test"]), np.asarray(rec["score"], dtype=float)
    out = weighted_rates(y, (s > 0.5).astype(int), W)
    out["auroc"] = weighted_auc(y, s, W)
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "benchmark")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=807, help="outer training-set size")
    args = ap.parse_args()
    outdir = args.results / "summary"
    outdir.mkdir(exist_ok=True)

    recs = {}
    for v in ORDER:
        files = sorted((args.results / v).glob("fold_*.json"))
        if files:
            recs[v] = {json.load(open(p))["fold_id"]: json.load(open(p)) for p in files}
    if not recs:
        raise SystemExit(f"no results under {args.results}")
    n_subj = 1 + max(max(r["test"]) for d in recs.values() for r in d.values())

    # sanity: the saved hard metric must match score > 0.5 (argmax of 2 softmax outputs)
    for v, d in recs.items():
        for r in d.values():
            p = (np.asarray(r["score"]) > 0.5).astype(int)
            assert abs(np.mean(p == np.asarray(r["y_test"])) - r["metrics"]["acc"]) < 1e-6, (v, r["fold_id"])

    # ---- per-fold table
    rows = [{"variant": v, "fold_id": i, "repeat": r.get("repeat"), "fold": r.get("fold"),
             **r["metrics"], "seconds": r.get("seconds")} for v, d in recs.items() for i, r in d.items()]
    per_fold = pd.DataFrame(rows).sort_values(["variant", "fold_id"])
    per_fold.to_csv(outdir / "per_fold.csv", index=False)

    # ---- one subject bootstrap shared by everything
    rng = np.random.default_rng(args.seed)
    Wsubj = rng.multinomial(n_subj, np.full(n_subj, 1 / n_subj), size=args.boot).astype(float)
    boot = {}  # variant -> fold -> metric -> (B,)
    for v, d in recs.items():
        boot[v] = {i: fold_metrics(r, Wsubj[:, np.asarray(r["test"])]) for i, r in d.items()}

    def ci(x):
        x = x[np.isfinite(x)]
        return np.percentile(x, 2.5), np.percentile(x, 97.5)

    # ---- per-variant summary
    srows = []
    for v, d in recs.items():
        row = {"variant": v, "n_folds": len(d)}
        for m in METRICS:
            vals = np.array([r["metrics"][m] for r in d.values()])
            bm = np.nanmean(np.stack([boot[v][i][m] for i in d]), axis=0)
            lo, hi = ci(bm)
            row.update({f"{m}_mean": vals.mean(), f"{m}_sd": vals.std(ddof=1) if len(vals) > 1 else np.nan,
                        f"{m}_ci_lo": lo, f"{m}_ci_hi": hi})
        srows.append(row)
    summary = pd.DataFrame(srows)
    summary.to_csv(outdir / "summary.csv", index=False)

    # ---- paired comparison against bnt (same folds only)
    prows = []
    if "bnt" in recs:
        for v in [x for x in ORDER if x in recs and x != "bnt"]:
            common = sorted(set(recs[v]) & set(recs["bnt"]))
            if len(common) < 2:
                continue
            J = len(common)
            n_test = np.mean([len(recs[v][i]["test"]) for i in common])
            row = {"variant": v, "vs": "bnt", "n_folds": J,
                   "primary": v == "both"}
            for m in ["auroc", "bacc", "acc"]:
                dlt = np.array([recs[v][i]["metrics"][m] - recs["bnt"][i]["metrics"][m] for i in common])
                bd = np.nanmean(np.stack([boot[v][i][m] - boot["bnt"][i][m] for i in common]), axis=0)
                lo, hi = ci(bd)
                var = dlt.var(ddof=1)
                t = dlt.mean() / np.sqrt((1 / J + n_test / args.n_train) * var) if var > 0 else np.nan
                p = 2 * stats.t.sf(abs(t), df=J - 1) if np.isfinite(t) else np.nan
                row.update({f"d_{m}": dlt.mean(), f"d_{m}_sd": dlt.std(ddof=1),
                            f"d_{m}_ci_lo": lo, f"d_{m}_ci_hi": hi,
                            f"d_{m}_wins": int((dlt > 0).sum()),
                            f"d_{m}_t_corr": t, f"d_{m}_p_corr": p})
            prows.append(row)
    paired = pd.DataFrame(prows)
    paired.to_csv(outdir / "paired_vs_bnt.csv", index=False)

    # ---- learned priors
    ACTIVE = {"lam": ["lambda"], "mu": ["mu"], "both": ["lambda", "mu"]}
    qrows, off_moved = [], []
    for v, d in recs.items():
        for i, r in d.items():
            if "priors" not in r:
                continue
            for name in ("lambda", "mu"):
                a = np.asarray(r["priors"][name], dtype=float)
                if name not in ACTIVE.get(v, []):      # switched-off term must stay exactly 0
                    if np.abs(a).max() > 0:
                        off_moved.append((v, i, name))
                    continue
                for L in range(a.shape[0]):
                    for H in range(a.shape[1]):
                        qrows.append({"variant": v, "fold_id": i, "param": name,
                                      "layer": L, "head": H, "value": a[L, H]})
    if qrows:
        pri = pd.DataFrame(qrows)
        pri.to_csv(outdir / "priors.csv", index=False)
        g = pri.groupby(["variant", "param", "layer", "head"])["value"]
        ps = g.agg(mean="mean", sd="std", n="count").reset_index()
        ps["frac_pos"] = g.apply(lambda x: float((x > 0).mean())).values
        ps.to_csv(outdir / "priors_summary.csv", index=False)

    # ---- print
    pd.set_option("display.width", 200)
    print(f"\nsubjects={n_subj}  bootstrap draws={args.boot}  folds per variant: "
          + ", ".join(f"{v}={len(d)}" for v, d in recs.items()))
    print("\n== Per variant: mean ± SD over folds  [95% subject-bootstrap CI]")
    for _, r in summary.iterrows():
        print(f"{r.variant:12s} n={int(r.n_folds):2d}  " + "  ".join(
            f"{m.upper()} {r[f'{m}_mean']:.3f} ± {r[f'{m}_sd']:.3f} [{r[f'{m}_ci_lo']:.3f}, {r[f'{m}_ci_hi']:.3f}]"
            for m in ["auroc", "bacc"]))
    if len(paired):
        print("\n== Paired vs bnt (same folds): mean Δ [95% bootstrap CI]  wins/folds  corrected-t p")
        for _, r in paired.iterrows():
            tag = "  <- primary" if r.primary else ""
            print(f"{r.variant:12s} " + "  ".join(
                f"Δ{m.upper()} {r[f'd_{m}']:+.3f} [{r[f'd_{m}_ci_lo']:+.3f}, {r[f'd_{m}_ci_hi']:+.3f}] "
                f"{int(r[f'd_{m}_wins'])}/{int(r.n_folds)} p={r[f'd_{m}_p_corr']:.3f}"
                for m in ["auroc", "bacc"]) + tag)
    if off_moved:
        print(f"\nWARNING: switched-off prior moved away from 0 in {len(off_moved)} cases, e.g. {off_moved[:3]}")
    if qrows:
        print("\n== Learned priors: mean ± SD over folds (fraction of folds > 0)")
        for (v, name), sub in ps.groupby(["variant", "param"]):
            cells = "  ".join(f"L{int(r['layer'])}H{int(r['head'])} {r['mean']:+.2f}±{r['sd']:.2f}({r['frac_pos']:.0%})"
                              for _, r in sub.iterrows())
            print(f"{v:5s} {name:6s} {cells}")
    print(f"\nwrote {outdir}/per_fold.csv, summary.csv, paired_vs_bnt.csv"
          + (", priors.csv, priors_summary.csv" if qrows else ""))


if __name__ == "__main__":
    main()
