"""Task 5 summary: learning curve. Does the prior help most when there are few training people?

Input   results/lc/<variant>/s<k>/fold_XX.json   (runner.py --task lc)
        25 runs = 5 training sizes (72, 150, 300, 600, 807 people) x 5 random draws; every run is
        scored on the SAME fixed test set of 202 people.
Output  results/lc/summary/
  per_run.csv          one row per (variant, size, draw, seed)
  curve.csv            per (variant, size): mean AUROC / accuracy, SD over runs, 95% CI
  paired_vs_bnt.csv    per (variant, size): mean difference to BNT, 95% CI, runs won,
                       paired t-test over the 5 draws (p is rough: only 5 draws)
  gain_small_vs_large.csv  per variant: [gain at the smallest size] − [gain at the full size],
                       95% CI. > 0 means "the prior helps more when data is scarce".
  knockout.csv         prior models, per size: change when lambda / mu is set to 0 at test time
  priors_by_size.csv   learned lambda / mu (mean over heads) per variant, size, layer

How the CI is built (two sources of noise):
  1. which 202 people are in the test set -> resample test people with replacement
  2. which training people were drawn     -> resample the 5 draws with replacement
  Seeds within a draw are averaged first. Variants share the same resampling (paired).

Usage: python code/task5_summarize_lc.py [--results results/lc] [--boot 2000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import ABIDE, RESULTS, ORDER, ci, load_records, subject_weights, weighted_metrics

METRICS = ["auroc", "acc", "bacc"]
ACTIVE = {"lam": ["lambda"], "mu": ["mu"], "both": ["lambda", "mu"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS / "lc")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.results.is_absolute():
        args.results = ABIDE / args.results
    out = args.results / "summary"
    out.mkdir(parents=True, exist_ok=True)

    recs = load_records(args.results)
    if not recs:
        raise SystemExit(f"no results under {args.results}")
    test = next(iter(recs.values()))[0]["test"]
    assert all(r["test"] == test for rs in recs.values() for r in rs), "runs do not share one test set"
    B = args.boot
    W = subject_weights(len(test), B, args.seed)         # resample the 202 test people
    sizes = sorted({r["size"] for rs in recs.values() for r in rs})
    rng = np.random.default_rng(args.seed + 1)
    draws = {s: sorted({r["draw"] for rs in recs.values() for r in rs if r["size"] == s}) for s in sizes}
    D = {s: rng.integers(0, len(draws[s]), size=(B, len(draws[s]))) for s in sizes}  # resample draws

    # ---- per run
    rows, ko_rows, pri_rows = [], [], []
    point, bootm = {}, {}           # (variant, size, draw, seed) -> metric dict / bootstrap dict
    for v, rs in recs.items():
        for r in rs:
            k = (v, r["size"], r["draw"], r["seed_rep"])
            point[k] = r["metrics"]
            bootm[k] = weighted_metrics(r["y_test"], r["score"], W)
            rows.append({"variant": v, "size": r["size"], "draw": r["draw"], "seed_rep": r["seed_rep"],
                         "n_train_fit": r["n_train_fit"], **{m: r["metrics"][m] for m in METRICS}})
            for ko, kr in r.get("knockout", {}).items():
                kb = weighted_metrics(r["y_test"], kr["score"], W)
                kk = ("ko:" + ko + ":" + v, r["size"], r["draw"], r["seed_rep"])
                point[kk] = {m: kr["metrics"][m] - r["metrics"][m] for m in METRICS}
                bootm[kk] = {m: kb[m] - bootm[k][m] for m in METRICS}
                ko_rows.append({"variant": v, "knockout": ko, "size": r["size"], "draw": r["draw"],
                                "seed_rep": r["seed_rep"], **{f"d_{m}": point[kk][m] for m in METRICS}})
            for name, a in r.get("priors", {}).items():
                if name not in ACTIVE.get(v, []):          # switched-off term stays 0 -> skip
                    continue
                a = np.asarray(a, dtype=float)
                for L in range(a.shape[0]):
                    pri_rows.append({"variant": v, "size": r["size"], "draw": r["draw"], "seed_rep": r["seed_rep"],
                                     "param": name, "layer": L, "value_mean_heads": a[L].mean()})
    per_run = pd.DataFrame(rows).sort_values(["variant", "size", "draw", "seed_rep"])
    per_run.to_csv(out / "per_run.csv", index=False)

    def draw_level(v, s, m):
        """Per draw (seeds averaged): point (ndraw,) and bootstrap (ndraw, B); NaN if a draw is missing."""
        pt = np.full(len(draws[s]), np.nan); bt = np.full((len(draws[s]), B), np.nan)
        for j, d in enumerate(draws[s]):
            ks = [k for k in point if k[0] == v and k[1] == s and k[2] == d]
            if ks:
                pt[j] = np.mean([point[k][m] for k in ks])
                bt[j] = np.nanmean(np.stack([bootm[k][m] for k in ks]), axis=0)
        return pt, bt

    def boot_mean(bt, s):
        """Two-level bootstrap: resampled draws (D) x resampled test people (columns of bt)."""
        return np.nanmean(bt[D[s], np.arange(B)[:, None]], axis=1)

    variants = [v for v in ORDER if v in recs]

    # ---- curve
    crows = []
    for v in variants:
        for s in sizes:
            sub = per_run[(per_run.variant == v) & (per_run["size"] == s)]
            if sub.empty:
                continue
            row = {"variant": v, "size": s, "n_runs": len(sub), "n_draws": sub.draw.nunique()}
            for m in METRICS:
                pt, bt = draw_level(v, s, m)
                lo, hi = ci(boot_mean(bt, s))
                row.update({f"{m}_mean": np.nanmean(pt), f"{m}_sd_runs": sub[m].std(ddof=1),
                            f"{m}_ci_lo": lo, f"{m}_ci_hi": hi})
            crows.append(row)
    curve = pd.DataFrame(crows)
    curve.to_csv(out / "curve.csv", index=False)

    # ---- paired vs bnt, per size
    prows, gain_boot = [], {}
    if "bnt" in recs:
        for v in [x for x in variants if x != "bnt"]:
            for s in sizes:
                if not any(k[0] == v and k[1] == s for k in point) or not any(k[0] == "bnt" and k[1] == s for k in point):
                    continue
                row = {"variant": v, "vs": "bnt", "size": s, "primary": v == "both"}
                for m in METRICS:
                    pv, bv = draw_level(v, s, m); pb, bb = draw_level("bnt", s, m)
                    d, bd = pv - pb, boot_mean(bv - bb, s)
                    gain_boot[(v, s, m)] = (np.nanmean(d), bd)
                    lo, hi = ci(bd)
                    ok = np.isfinite(d)
                    p = stats.ttest_1samp(d[ok], 0).pvalue if ok.sum() > 1 and np.nanstd(d) > 0 else np.nan
                    # runs won: pair each seed with the same seed of BNT (logreg has one seed -> vs BNT mean)
                    wins, n = 0, 0
                    for k in [k for k in point if k[0] == v and k[1] == s]:
                        kb = ("bnt",) + k[1:]
                        ref = point[kb][m] if (v != "logreg" and kb in point) else np.mean(
                            [point[x][m] for x in point if x[0] == "bnt" and x[1] == s and x[2] == k[2]] or [np.nan])
                        if np.isfinite(ref):
                            wins += point[k][m] > ref; n += 1
                    row.update({f"d_{m}": np.nanmean(d), f"d_{m}_ci_lo": lo, f"d_{m}_ci_hi": hi,
                                f"d_{m}_runs_won": int(wins), f"d_{m}_runs": n, f"d_{m}_p_draws": p})
                prows.append(row)
    paired = pd.DataFrame(prows)
    paired.to_csv(out / "paired_vs_bnt.csv", index=False)

    # ---- does the gain shrink with more data?  gain(smallest) - gain(largest)
    grows = []
    s_lo, s_hi = sizes[0], sizes[-1]
    for v in [x for x in variants if x != "bnt"]:
        if (v, s_lo, "auroc") not in gain_boot or (v, s_hi, "auroc") not in gain_boot:
            continue
        row = {"variant": v, "size_small": s_lo, "size_full": s_hi}
        for m in METRICS:
            g_lo, b_lo = gain_boot[(v, s_lo, m)]; g_hi, b_hi = gain_boot[(v, s_hi, m)]
            lo, hi = ci(b_lo - b_hi)
            row.update({f"gain_small_{m}": g_lo, f"gain_full_{m}": g_hi,
                        f"diff_{m}": g_lo - g_hi, f"diff_{m}_ci_lo": lo, f"diff_{m}_ci_hi": hi})
        grows.append(row)
    gain = pd.DataFrame(grows)
    gain.to_csv(out / "gain_small_vs_large.csv", index=False)

    # ---- knockout per size
    krows = []
    if ko_rows:
        kdf = pd.DataFrame(ko_rows)
        for (v, ko, s), sub in kdf.groupby(["variant", "knockout", "size"]):
            row = {"variant": v, "knockout": ko, "size": s, "n_runs": len(sub)}
            for m in METRICS:
                pt, bt = draw_level("ko:" + ko + ":" + v, s, m)
                lo, hi = ci(boot_mean(bt, s))
                row.update({f"d_{m}": np.nanmean(pt), f"d_{m}_ci_lo": lo, f"d_{m}_ci_hi": hi})
            krows.append(row)
    knock = pd.DataFrame(krows)
    knock.to_csv(out / "knockout.csv", index=False)

    if pri_rows:
        pdf = pd.DataFrame(pri_rows)
        pdf.to_csv(out / "priors_per_run.csv", index=False)
        g = pdf.groupby(["variant", "param", "layer", "size"])["value_mean_heads"]
        pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n_runs": g.count(),
                      "frac_pos": g.apply(lambda x: float((x > 0).mean()))}).reset_index().to_csv(
            out / "priors_by_size.csv", index=False)

    # ---- print
    pd.set_option("display.width", 200)
    print(f"\nLearning curve: fixed test set of {len(test)} people, sizes {sizes}, bootstrap draws={B}")
    print("\n== AUROC per training size: mean [95% CI]")
    piv = curve.pivot(index="variant", columns="size", values="auroc_mean").reindex(variants)
    print(piv.round(3).to_string())
    if len(paired):
        print("\n== Δ AUROC vs BNT per size: mean [95% CI] (runs won)")
        for v, sub in paired.groupby("variant", sort=False):
            print(f"{v:12s} " + "  ".join(
                f"n={int(r['size'])}: {r.d_auroc:+.3f} [{r.d_auroc_ci_lo:+.3f}, {r.d_auroc_ci_hi:+.3f}] "
                f"({int(r.d_auroc_runs_won)}/{int(r.d_auroc_runs)})" for _, r in sub.iterrows()))
    if len(gain):
        print(f"\n== Gain at n={s_lo} minus gain at n={s_hi} (AUROC; > 0 = prior helps more with little data)")
        for _, r in gain.iterrows():
            print(f"{r.variant:12s} {r.diff_auroc:+.3f} [{r.diff_auroc_ci_lo:+.3f}, {r.diff_auroc_ci_hi:+.3f}]")
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
