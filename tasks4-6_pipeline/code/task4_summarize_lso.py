"""Task 4 summary: leave-site-out (LSO). Does the prior help on scanners never seen in training?

Input   results/lso/<variant>/s<k>/fold_XX.json   (16 sites x seed repeats, from runner.py --task lso)
Output  results/lso/summary/
  per_site.csv       one row per (variant, seed, site): AUROC, accuracy, balanced accuracy
  site_means.csv     per (variant, site): mean over seed repeats      <- the 16 numbers per model
  summary.csv        per variant: mean over the 16 sites (each site counts once), SD over sites,
                     95% subject-bootstrap CI; plus "pooled" AUROC (all 1,009 held-out scores ranked together)
  paired_vs_bnt.csv  per variant: mean per-site difference to BNT, bootstrap CI, sites won,
                     Wilcoxon signed-rank p over the 16 sites;  primary comparison = both vs bnt
  knockout.csv       prior models: change in AUROC / accuracy when lambda or mu is set to 0 at test time
  priors.csv         learned lambda / mu per (variant, seed, site, layer, head)

Uncertainty: one subject bootstrap (1,009 people resampled with replacement), shared by all
variants, so differences are paired. Each held-out person appears in exactly one site.

Usage: python code/task4_summarize_lso.py [--results results/lso] [--boot 2000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import ABIDE, RESULTS, ORDER, PRIOR_VARIANTS, ci, load_records, subject_weights, weighted_metrics

METRICS = ["auroc", "acc", "bacc"]
ACTIVE = {"lam": ["lambda"], "mu": ["mu"], "both": ["lambda", "mu"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS / "lso")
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
    n_subj = 1 + max(max(r["test"]) for rs in recs.values() for r in rs)
    W = subject_weights(n_subj, args.boot, args.seed)

    # ---- per record: point metrics + bootstrap arrays
    rows, boot, ko_rows, ko_boot, pri_rows = [], {}, [], {}, []
    for v, rs in recs.items():
        for r in rs:
            key = (v, r["seed_rep"], r["site"])
            Wr = W[:, np.asarray(r["test"])]
            boot[key] = weighted_metrics(r["y_test"], r["score"], Wr)
            rows.append({"variant": v, "seed_rep": r["seed_rep"], "site": r["site"], "fold_id": r["fold_id"],
                         "n_test": len(r["test"]), **{m: r["metrics"][m] for m in METRICS}})
            for ko, kr in r.get("knockout", {}).items():
                kb = weighted_metrics(r["y_test"], kr["score"], Wr)
                ko_boot[(v, ko, r["seed_rep"], r["site"])] = {m: kb[m] - boot[key][m] for m in METRICS}
                ko_rows.append({"variant": v, "knockout": ko, "seed_rep": r["seed_rep"], "site": r["site"],
                                **{f"d_{m}": kr["metrics"][m] - r["metrics"][m] for m in METRICS}})
            for name, a in r.get("priors", {}).items():
                if name not in ACTIVE.get(v, []):          # switched-off term stays 0 -> skip
                    continue
                a = np.asarray(a, dtype=float)
                for L in range(a.shape[0]):
                    for H in range(a.shape[1]):
                        pri_rows.append({"variant": v, "seed_rep": r["seed_rep"], "site": r["site"],
                                         "param": name, "layer": L, "head": H, "value": a[L, H]})
    per_site = pd.DataFrame(rows).sort_values(["variant", "site", "seed_rep"])
    per_site.to_csv(out / "per_site.csv", index=False)
    site_means = per_site.groupby(["variant", "site"], as_index=False).agg(
        n_test=("n_test", "first"), n_seeds=("seed_rep", "nunique"), **{m: (m, "mean") for m in METRICS})
    site_means.to_csv(out / "site_means.csv", index=False)

    def site_boot(v, m, table=boot, extra=()):
        """(sites, B) bootstrap matrix: per site, mean over seed repeats."""
        sites = sorted({k[-1] for k in table if k[:len(extra) + 1] == (v,) + tuple(extra)})
        mats = []
        for s in sites:
            arr = [table[k][m] for k in table if k[:len(extra) + 1] == (v,) + tuple(extra) and k[-1] == s]
            mats.append(np.nanmean(np.stack(arr), axis=0))
        return sites, np.stack(mats)

    # ---- per-variant summary
    srows = []
    for v in [x for x in ORDER if x in recs]:
        sm = site_means[site_means.variant == v]
        row = {"variant": v, "n_sites": len(sm), "n_seeds": int(sm.n_seeds.max())}
        for m in METRICS:
            _, mat = site_boot(v, m)
            lo, hi = ci(np.nanmean(mat, axis=0))
            row.update({f"{m}_mean": sm[m].mean(), f"{m}_sd_sites": sm[m].std(ddof=1),
                        f"{m}_ci_lo": lo, f"{m}_ci_hi": hi,
                        f"{m}_weighted": np.average(sm[m], weights=sm.n_test)})
        # pooled AUROC: all held-out people ranked together, per seed, then averaged over seeds
        pooled, pooled_b = [], []
        for s in sorted({r["seed_rep"] for r in recs[v]}):
            rs = [r for r in recs[v] if r["seed_rep"] == s]
            if len(rs) != row["n_sites"]:
                continue
            idx = np.concatenate([r["test"] for r in rs]); yy = np.concatenate([r["y_test"] for r in rs])
            sc = np.concatenate([r["score"] for r in rs])
            from sklearn.metrics import roc_auc_score
            pooled.append(roc_auc_score(yy, sc))
            pooled_b.append(weighted_metrics(yy, sc, W[:, idx])["auroc"])
        if pooled:
            lo, hi = ci(np.nanmean(np.stack(pooled_b), axis=0))
            row.update({"auroc_pooled": float(np.mean(pooled)), "auroc_pooled_ci_lo": lo, "auroc_pooled_ci_hi": hi})
        srows.append(row)
    summary = pd.DataFrame(srows)
    summary.to_csv(out / "summary.csv", index=False)

    # ---- paired vs bnt, per site (mean over seeds first)
    prows = []
    if "bnt" in recs:
        b_sm = site_means[site_means.variant == "bnt"].set_index("site")
        for v in [x for x in ORDER if x in recs and x != "bnt"]:
            v_sm = site_means[site_means.variant == v].set_index("site")
            common = sorted(set(v_sm.index) & set(b_sm.index))
            if len(common) < 2:
                continue
            row = {"variant": v, "vs": "bnt", "n_sites": len(common), "primary": v == "both"}
            for m in METRICS:
                d = v_sm.loc[common, m].values - b_sm.loc[common, m].values
                sv, mv = site_boot(v, m); sb, mb = site_boot("bnt", m)
                bd = np.nanmean(mv[[sv.index(s) for s in common]] - mb[[sb.index(s) for s in common]], axis=0)
                lo, hi = ci(bd)
                p = stats.wilcoxon(d).pvalue if np.any(d != 0) else np.nan
                row.update({f"d_{m}": d.mean(), f"d_{m}_ci_lo": lo, f"d_{m}_ci_hi": hi,
                            f"d_{m}_sites_won": int((d > 0).sum()), f"d_{m}_wilcoxon_p": p})
            prows.append(row)
    paired = pd.DataFrame(prows)
    paired.to_csv(out / "paired_vs_bnt.csv", index=False)

    # ---- knockout (test-time switch-off) for prior models
    krows = []
    if ko_rows:
        kdf = pd.DataFrame(ko_rows)
        for (v, ko), sub in kdf.groupby(["variant", "knockout"]):
            per_site_d = sub.groupby("site")[[f"d_{m}" for m in METRICS]].mean()
            row = {"variant": v, "knockout": ko, "n_sites": len(per_site_d)}
            for m in METRICS:
                _, mat = site_boot(v, m, table=ko_boot, extra=(ko,))
                lo, hi = ci(np.nanmean(mat, axis=0))
                row.update({f"d_{m}": per_site_d[f"d_{m}"].mean(), f"d_{m}_ci_lo": lo, f"d_{m}_ci_hi": hi})
            krows.append(row)
    knock = pd.DataFrame(krows)
    knock.to_csv(out / "knockout.csv", index=False)
    if pri_rows:
        pd.DataFrame(pri_rows).to_csv(out / "priors.csv", index=False)

    # ---- print
    pd.set_option("display.width", 200)
    print(f"\nLeave-site-out: {n_subj} people, bootstrap draws={args.boot}; runs per variant: "
          + ", ".join(f"{v}={len(rs)}" for v, rs in recs.items()))
    print("\n== Mean over sites (each site once) [95% bootstrap CI]   pooled AUROC")
    for _, r in summary.iterrows():
        pooled = f"  pooled {r['auroc_pooled']:.3f}" if "auroc_pooled" in r and pd.notna(r.get("auroc_pooled")) else ""
        print(f"{r.variant:12s} sites={int(r.n_sites)} seeds={int(r.n_seeds)}  AUROC {r.auroc_mean:.3f} "
              f"[{r.auroc_ci_lo:.3f}, {r.auroc_ci_hi:.3f}]  acc {r.acc_mean:.3f}{pooled}")
    if len(paired):
        print("\n== Paired vs BNT, per site: mean Δ [95% CI]  sites won  Wilcoxon p")
        for _, r in paired.iterrows():
            print(f"{r.variant:12s} " + "  ".join(
                f"Δ{m.upper()} {r[f'd_{m}']:+.3f} [{r[f'd_{m}_ci_lo']:+.3f}, {r[f'd_{m}_ci_hi']:+.3f}] "
                f"{int(r[f'd_{m}_sites_won'])}/{int(r.n_sites)} p={r[f'd_{m}_wilcoxon_p']:.3f}"
                for m in ["auroc", "acc"]) + ("  <- primary" if r.primary else ""))
    if len(knock):
        print("\n== Switch-off at test time (same trained model): Δ = switched off − full")
        for _, r in knock.iterrows():
            print(f"{r.variant:5s} {r.knockout:13s} ΔAUROC {r.d_auroc:+.3f} [{r.d_auroc_ci_lo:+.3f}, {r.d_auroc_ci_hi:+.3f}]"
                  f"  Δacc {r.d_acc:+.3f}")
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
