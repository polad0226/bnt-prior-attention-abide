"""Task 6: lambda / mu analysis, final tables and figures, RESULTS.md (CSC 8260, Group 2).

Input (whatever exists; missing parts are skipped with a note)
  Huseyin, task 1   abide/results/bnt_split/bnt/*.json, random_splits/bnt/*.json   (BNT split luck)
  Huseyin, task 3   share/abide/main_summary/{summary,paired_vs_bnt,priors}.csv     (main benchmark)
  ours, task 6      results/nested/both/s0/fold_XX.json  (both-model retrained on the 50 folds,
                    scored with lambda / mu switched off at test time)
  ours, task 4      results/lso/summary/*.csv            (task4_summarize_lso.py)
  ours, task 5      results/lc/summary/*.csv             (task5_summarize_lc.py)
Output
  tables/T1_main_benchmark.csv  T2_priors.csv  T3_switch_off.csv  T4_leave_site_out.csv
         T5_learning_curve.csv  T6_reproduction.csv
  figures/fig1_split_luck.png ... fig7_priors_vs_size.png   (PNG + PDF)
  RESULTS.md   every number in one place, written for the slides / report

Usage: python code/task6_analysis.py [--boot 2000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import (ABIDE, COLORS, GRID, HUSEYIN_MAIN, HUSEYIN_RESULTS, INK, INK2, KO_NAMES, NAMES, ORDER,
                    PARAM_COLORS, RESULTS, ci, load_records, setup_matplotlib, subject_weights, weighted_metrics)

PUBLISHED_BNT = 0.802          # BNT paper, ABIDE AUROC
SYM = {"lambda": "λ", "mu": "μ"}
notes = []                     # what was skipped, printed + written to RESULTS.md


def read_csv(p):
    p = Path(p)
    if p.exists():
        return pd.read_csv(p)
    notes.append(f"missing {p} (skipped the parts that need it)")
    return None


def md_table(df, cols, names=None, fmt="{:.3f}"):
    names = names or cols
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            x = r[c]
            cells.append(fmt.format(x) if isinstance(x, (float, np.floating)) and np.isfinite(x) else str(x))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ensure(df, cols):
    """Add missing columns as NaN (a merge input may not exist yet)."""
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df


TAB = FIG = OUT = None       # set in main(): <out>/tables, <out>/figures


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    print(f"  figure {name}.png")


def fmt_ci(m, lo, hi, signed=False):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


# ============================================================================= task 1: split luck
def split_luck(plt, md):
    def aurocs(d):
        return [json.load(open(p))["metrics"]["auroc"] for p in sorted(Path(d).glob("fold_*.json"))]
    try:
        own, rand = aurocs(HUSEYIN_RESULTS / "bnt_split/bnt"), aurocs(HUSEYIN_RESULTS / "random_splits/bnt")
    except OSError as e:
        notes.append(f"cannot read Huseyin's split results ({e})"); return
    if not own or not rand:
        notes.append("Huseyin's bnt_split / random_splits results not found"); return
    own_m = float(np.mean(own))
    rank = 1 + sum(a > own_m for a in rand)
    t = pd.DataFrame({"split": ["BNT split (random_state=42), mean of 5 seeds"] + [f"random_state={i}" for i in range(len(rand))],
                      "auroc": [own_m] + rand})
    t.to_csv(TAB / "T6_reproduction.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    yj = np.random.default_rng(0).uniform(-0.12, 0.12, len(rand))
    ax.scatter(rand, yj, s=34, color="#9c9b96", edgecolor="white", linewidth=1, zorder=3, label="20 other splits (same recipe)")
    ax.scatter([own_m], [0], s=70, color=COLORS["bnt"], edgecolor="white", linewidth=1.5, zorder=4, label="BNT's own split")
    ax.axvline(PUBLISHED_BNT, color=INK2, ls="--", lw=1)
    ax.text(PUBLISHED_BNT, 0.36, " published 0.802", color=INK2, fontsize=8.5, va="center")
    ax.annotate(f"BNT's split: {own_m:.3f}\n(rank {rank} of {len(rand) + 1})", (own_m, 0), xytext=(own_m - 0.004, -0.33),
                fontsize=8.5, color=INK, ha="right", va="center")
    ax.set_ylim(-0.45, 0.45); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test AUROC (BNT, 706 train / 303 test)")
    ax.set_title("Task 1: BNT's published split is a lucky draw")
    ax.legend(loc="upper left")
    save(fig, "fig1_split_luck"); plt.close(fig)
    md += ["## Task 1: reproducing BNT", "",
           "- **Input:** BNT's ABIDE file (1,009 people, CC200), BNT's own split recipe (706 train / 303 test, stratified by site).",
           "- **Parameters:** BNT defaults (200 epochs, mixup, Adam 1e-4); 5 seeds on BNT's split, 1 seed on each of 20 other splits.",
           f"- **Key result:** BNT's split gives AUROC **{own_m:.3f}** (paper: {PUBLISHED_BNT}). The 20 other equally valid splits give "
           f"{min(rand):.3f} to {max(rand):.3f} (mean {np.mean(rand):.3f}); BNT's split ranks {rank} of {len(rand) + 1}.",
           "  So the published number is reproduced, but it is a favourable draw. The 5×10 nested CV below is the fair estimate.", ""]


# ============================================================================= task 3: main benchmark
def main_benchmark(plt, md):
    s, p = read_csv(HUSEYIN_MAIN / "summary.csv"), read_csv(HUSEYIN_MAIN / "paired_vs_bnt.csv")
    if s is None:
        return
    s = s.set_index("variant").reindex([v for v in ORDER if v in set(s.variant)]).reset_index()
    if p is not None:
        s = s.merge(p[["variant", "d_auroc", "d_auroc_ci_lo", "d_auroc_ci_hi", "d_auroc_wins", "d_auroc_p_corr",
                       "d_acc", "d_acc_ci_lo", "d_acc_ci_hi"]], on="variant", how="left")
    s = ensure(s, ["d_auroc", "d_auroc_ci_lo", "d_auroc_ci_hi", "d_auroc_p_corr"])
    s.insert(1, "model", s.variant.map(NAMES))
    s.to_csv(TAB / "T1_main_benchmark.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]}, sharey=True)
    y = np.arange(len(s))[::-1]
    for yi, (_, r) in zip(y, s.iterrows()):
        axes[0].plot([r.auroc_ci_lo, r.auroc_ci_hi], [yi, yi], color=COLORS[r.variant], lw=2, solid_capstyle="round")
        axes[0].scatter(r.auroc_mean, yi, s=46, color=COLORS[r.variant], edgecolor="white", linewidth=1.5, zorder=3)
        axes[0].text(r.auroc_mean, yi + 0.2, f"{r.auroc_mean:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
        if r.variant != "bnt" and "d_auroc" in r and pd.notna(r.d_auroc):
            axes[1].plot([r.d_auroc_ci_lo, r.d_auroc_ci_hi], [yi, yi], color=COLORS[r.variant], lw=2, solid_capstyle="round")
            axes[1].scatter(r.d_auroc, yi, s=46, color=COLORS[r.variant], edgecolor="white", linewidth=1.5, zorder=3)
    axes[0].axvline(PUBLISHED_BNT, color=INK2, ls="--", lw=1)
    axes[0].text(PUBLISHED_BNT - 0.002, -0.5, "BNT paper", fontsize=8, color=INK2, ha="right", va="bottom")
    axes[0].set_yticks(y); axes[0].set_yticklabels(s.model)
    axes[0].set_xlabel("AUROC, 5×10 nested CV (95% CI)"); axes[0].set_title("Task 3: main benchmark")
    axes[1].axvline(0, color=INK2, lw=1)
    axes[1].set_xlabel("Δ AUROC vs BNT, same folds (95% CI)"); axes[1].set_title("Paired difference")
    axes[0].set_ylim(-0.6, len(s) - 0.2)
    save(fig, "fig2_main_benchmark"); plt.close(fig)

    md += ["## Task 3: main benchmark (Huseyin)", "",
           "- **Input:** 1,009 people; 50 outer folds (5-fold CV × 10 repeats, stratified by site × label), identical for every model.",
           "- **Parameters:** deep models: BNT defaults, train on 85% of the outer-training set, final epoch; logistic regression: C chosen by inner 3-fold CV.",
           "- **Output:** test AUROC / accuracy per fold; 95% CI = subject bootstrap; p = corrected repeated-CV t-test.", "",
           md_table(s.assign(auroc=[fmt_ci(a, b, c) for a, b, c in zip(s.auroc_mean, s.auroc_ci_lo, s.auroc_ci_hi)],
                             acc=[fmt_ci(a, b, c) for a, b, c in zip(s.acc_mean, s.acc_ci_lo, s.acc_ci_hi)],
                             d=[("—" if v == "bnt" or pd.isna(d) else f"{fmt_ci(d, lo, hi, True)}, p={pp:.2f}")
                                for v, d, lo, hi, pp in zip(s.variant, s["d_auroc"], s["d_auroc_ci_lo"],
                                                            s["d_auroc_ci_hi"], s["d_auroc_p_corr"])]),
                    ["model", "auroc", "acc", "d"], ["Model", "AUROC [95% CI]", "Accuracy [95% CI]", "Δ AUROC vs BNT"]), ""]
    if "both" in set(s.variant) and pd.notna(s[s.variant == "both"].d_auroc.iloc[0]):
        r = s[s.variant == "both"].iloc[0]; b = s[s.variant == "bnt"].iloc[0]
        md += [f"- **Key result:** BNT {b.auroc_mean:.3f} vs BNT + λ + μ {r.auroc_mean:.3f} "
               f"(Δ {r.d_auroc:+.3f}, 95% CI [{r.d_auroc_ci_lo:+.3f}, {r.d_auroc_ci_hi:+.3f}]): no gain at full sample size.", ""]


# ============================================================================= task 6a: learned priors
def priors(plt, md):
    pri = read_csv(HUSEYIN_MAIN / "priors.csv")
    if pri is None:
        return
    pri["slot"] = "L" + pri.layer.astype(str) + "H" + pri["head"].astype(str)
    # per fold, average the 4 heads of a layer -> one number per (variant, fold, param, layer)
    lay = pri.groupby(["variant", "fold_id", "param", "layer"], as_index=False)["value"].mean()
    rows = []
    for (v, prm, L), g in lay.groupby(["variant", "param", "layer"]):
        x = g.value.values
        rows.append({"variant": v, "model": NAMES[v], "param": prm, "layer": L, "n_folds": len(x),
                     "mean": x.mean(), "sd": x.std(ddof=1), "frac_folds_pos": float((x > 0).mean()),
                     "sign_test_p": stats.binomtest(int((x > 0).sum()), len(x)).pvalue})
    t2_md = [dict(r, sign_test_p=("<0.001" if r["sign_test_p"] < 0.001 else f"{r['sign_test_p']:.3f}")) for r in rows]
    t2 = pd.DataFrame(rows)
    heads = pri.groupby(["variant", "param", "layer", "head"])["value"].agg(["mean", "std"]).reset_index()
    t2.to_csv(TAB / "T2_priors.csv", index=False)
    heads.to_csv(TAB / "T2_priors_per_head.csv", index=False)

    # figure: 'both' model, every fold, every layer x head
    sub = pri[pri.variant == "both"]
    if len(sub):
        slots = sorted(sub.slot.unique(), key=lambda s: (int(s[1]), int(s[3])))
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True)
        rng = np.random.default_rng(0)
        for ax, prm in zip(axes, ["lambda", "mu"]):
            for j, sl in enumerate(slots):
                x = sub[(sub.param == prm) & (sub.slot == sl)].value.values
                ax.scatter(j + rng.uniform(-0.18, 0.18, len(x)), x, s=10, color=PARAM_COLORS[prm], alpha=0.55, linewidth=0)
                ax.plot([j - 0.3, j + 0.3], [x.mean()] * 2, color=INK, lw=2, solid_capstyle="round")
            ax.axhline(0, color=INK2, lw=1)
            ax.axvline(3.5, color="#b9b8b2", lw=1)
            ax.set_xticks(range(len(slots))); ax.set_xticklabels([f"h{s[3]}" for s in slots], fontsize=8)
            for L in sorted({s[1] for s in slots}):
                xs = [j for j, s in enumerate(slots) if s[1] == L]
                ax.text(np.mean(xs), 1.0, f"layer {L}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=8.5, color=INK2)
            ax.set_xlabel("attention head")
            ax.set_title(f"{SYM[prm]} (learned, {sub.fold_id.nunique()} folds)", pad=16)
        axes[0].set_ylabel("learned value  (bar = mean)")
        fig.suptitle("Task 6: what BNT + λ + μ learns", x=0.01, ha="left", fontweight="bold", fontsize=10.5, y=1.14)
        save(fig, "fig3_priors_main"); plt.close(fig)

    md += ["## Task 6a: what λ and μ the model learns (50 nested-CV folds)", "",
           "- **Input:** learned λ, μ of every fold (2 layers × 4 heads), from the task-3 runs.",
           "- **Output:** per layer, mean over heads, then mean / SD over folds; share of folds where the value is > 0 "
           "(sign test p is descriptive: folds share people).", "",
           md_table(pd.DataFrame(t2_md), ["model", "param", "layer", "mean", "sd", "frac_folds_pos", "sign_test_p"],
                    ["Model", "Term", "Layer", "Mean", "SD", "Share of folds > 0", "Sign-test p"]), ""]
    b = t2[t2.variant == "both"].set_index(["param", "layer"])
    if len(b):
        md += [f"- **Key result:** in layer 0, λ is negative ({b.loc[('lambda', 0), 'mean']:+.2f}, > 0 in "
               f"{b.loc[('lambda', 0), 'frac_folds_pos']:.0%} of folds) and μ is positive ({b.loc[('mu', 0), 'mean']:+.2f}, > 0 in "
               f"{b.loc[('mu', 0), 'frac_folds_pos']:.0%} of folds). The model uses the hints consistently: it attends *less* "
               "between strongly connected regions and *more* within the same network. Layer 1 values are smaller.", ""]


# ============================================================================= task 6b: switch-off
def switch_off(plt, md, boot):
    recs = load_records(RESULTS / "nested", ["both"]).get("both", [])
    rows, figrows = [], []
    if recs:
        recs = [r for r in recs if r["seed_rep"] == 0]
        n_subj = 1 + max(max(r["test"]) for r in recs)
        W = subject_weights(n_subj, boot, 0)
        J = len(recs); n_test = np.mean([len(r["test"]) for r in recs]); n_train = np.mean([r["n_train"] for r in recs])
        full_b = [weighted_metrics(r["y_test"], r["score"], W[:, np.asarray(r["test"])]) for r in recs]
        for ko in KO_NAMES:
            if ko not in recs[0].get("knockout", {}):
                continue
            row = {"setting": f"nested CV ({J} folds)", "knockout": ko, "what": KO_NAMES[ko], "n": J}
            for m in ["auroc", "acc"]:
                d = np.array([r["knockout"][ko]["metrics"][m] - r["metrics"][m] for r in recs])
                bd = np.nanmean(np.stack([weighted_metrics(r["y_test"], r["knockout"][ko]["score"], W[:, np.asarray(r["test"])])[m]
                                          - fb[m] for r, fb in zip(recs, full_b)]), axis=0)
                lo, hi = ci(bd)
                var = d.var(ddof=1)
                tt = d.mean() / np.sqrt((1 / J + n_test / n_train) * var) if var > 0 else np.nan
                row.update({f"d_{m}": d.mean(), f"d_{m}_ci_lo": lo, f"d_{m}_ci_hi": hi,
                            f"d_{m}_p_corr": 2 * stats.t.sf(abs(tt), J - 1) if np.isfinite(tt) else np.nan})
            rows.append(row)
        # reproduction check: our retrained 'both' vs Huseyin's 'both' on the same folds and seeds
        try:
            hus = {i: json.load(open(HUSEYIN_RESULTS / f"main/both/fold_{i:02d}.json"))["metrics"]["auroc"] for i in range(50)}
            diff = np.array([r["metrics"]["auroc"] - hus[r["fold_id"]] for r in recs if r["fold_id"] in hus])
            md_repro = (f"- **Check:** our retrained BNT + λ + μ vs Huseyin's (same folds and seeds): mean AUROC "
                        f"{np.mean([r['metrics']['auroc'] for r in recs]):.3f} vs {np.mean(list(hus.values())):.3f}; "
                        f"per-fold |difference| mean {np.abs(diff).mean():.4f}, max {np.abs(diff).max():.4f} "
                        "(small differences = GPU / library versions).")
        except OSError:
            md_repro = ""
    else:
        notes.append("no results/nested/both runs yet -> switch-off on nested CV skipped")
        md_repro = ""
    lso = read_csv(RESULTS / "lso/summary/knockout.csv")
    if lso is not None:
        for _, r in lso[lso.variant == "both"].iterrows():
            rows.append({"setting": f"leave-site-out ({int(r.n_sites)} sites)", "knockout": r.knockout, "what": KO_NAMES[r.knockout],
                         "n": r.n_sites, **{c: r[c] for c in ["d_auroc", "d_auroc_ci_lo", "d_auroc_ci_hi", "d_acc", "d_acc_ci_lo", "d_acc_ci_hi"]}})
    lc = read_csv(RESULTS / "lc/summary/knockout.csv")
    if lc is not None:
        for _, r in lc[lc.variant == "both"].iterrows():
            rows.append({"setting": f"learning curve, n={int(r['size'])}", "knockout": r.knockout, "what": KO_NAMES[r.knockout],
                         "n": r.n_runs, **{c: r[c] for c in ["d_auroc", "d_auroc_ci_lo", "d_auroc_ci_hi", "d_acc", "d_acc_ci_lo", "d_acc_ci_hi"]}})
    if not rows:
        return
    t3 = pd.DataFrame(rows)
    t3.to_csv(TAB / "T3_switch_off.csv", index=False)

    settings = list(dict.fromkeys(t3.setting))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.8 + 0.8 * len(settings)), sharey=True)
    fig.subplots_adjust(wspace=0.12)
    kos = [k for k in KO_NAMES if k in set(t3.knockout)]
    kcol = {"no_lambda": PARAM_COLORS["lambda"], "no_mu": PARAM_COLORS["mu"], "no_lambda_mu": INK2}
    ylabels, ypos = [], []
    for si, st in enumerate(settings):
        for kj, ko in enumerate(kos):
            yy = -(si * (len(kos) + 1) + kj)
            r = t3[(t3.setting == st) & (t3.knockout == ko)]
            if r.empty:
                continue
            r = r.iloc[0]
            for ax, m in zip(axes, ["auroc", "acc"]):
                ax.plot([r[f"d_{m}_ci_lo"], r[f"d_{m}_ci_hi"]], [yy, yy], color=kcol[ko], lw=2, solid_capstyle="round")
                ax.scatter(r[f"d_{m}"], yy, s=40, color=kcol[ko], edgecolor="white", linewidth=1.5, zorder=3)
            ypos.append(yy); ylabels.append(f"{st}: {KO_NAMES[ko]}")
    for ax, m in zip(axes, ["AUROC", "accuracy"]):
        ax.axvline(0, color=INK2, lw=1)
        ax.set_xlabel(f"Δ {m}: switched off − full (95% CI)")
    axes[0].set_yticks(ypos); axes[0].set_yticklabels(ylabels, fontsize=7.5)
    axes[0].set_title("Task 6: how much does the trained model rely on each hint?")
    save(fig, "fig4_switch_off"); plt.close(fig)

    md += ["## Task 6b: switching each hint off in the trained model", "",
           "- **Input:** BNT + λ + μ trained normally; at test time only, λ (or μ, or both) is set to 0. Same weights, same test people.",
           "- **Output:** Δ = (switched off) − (full model). A large drop means the model depends on that hint.", "",
           md_table(t3.assign(dA=[fmt_ci(a, b, c, True) for a, b, c in zip(t3.d_auroc, t3.d_auroc_ci_lo, t3.d_auroc_ci_hi)],
                              dC=[fmt_ci(a, b, c, True) for a, b, c in zip(t3.d_acc, t3.d_acc_ci_lo, t3.d_acc_ci_hi)]),
                    ["setting", "what", "dA", "dC"], ["Setting", "Switched off", "Δ AUROC [95% CI]", "Δ accuracy [95% CI]"]), ""]
    if md_repro:
        md += [md_repro, ""]


# ============================================================================= task 4: leave-site-out
def leave_site_out(plt, md):
    s, p, sm = (read_csv(RESULTS / f"lso/summary/{f}.csv") for f in ("summary", "paired_vs_bnt", "site_means"))
    if s is None:
        return
    main = read_csv(HUSEYIN_MAIN / "summary.csv")
    t4 = s.copy()
    if main is not None:
        t4 = t4.merge(main[["variant", "auroc_mean"]].rename(columns={"auroc_mean": "auroc_nested_cv"}), on="variant", how="left")
        t4["auroc_drop_unseen_site"] = t4.auroc_mean - t4.auroc_nested_cv
    if p is not None and len(p):
        t4 = t4.merge(p[["variant", "d_auroc", "d_auroc_ci_lo", "d_auroc_ci_hi", "d_auroc_sites_won", "d_auroc_wilcoxon_p",
                         "d_acc", "d_acc_ci_lo", "d_acc_ci_hi"]], on="variant", how="left")
    t4 = ensure(t4, ["d_auroc", "d_auroc_ci_lo", "d_auroc_ci_hi", "d_auroc_sites_won", "d_auroc_wilcoxon_p"])
    t4.insert(1, "model", t4.variant.map(NAMES))
    t4.to_csv(TAB / "T4_leave_site_out.csv", index=False)

    if sm is not None and {"bnt", "both"} <= set(sm.variant):
        a = sm[sm.variant == "bnt"].set_index("site"); b = sm[sm.variant == "both"].set_index("site")
        sites = a.n_test.sort_values(ascending=False).index.tolist()
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
        y = np.arange(len(sites))[::-1]
        for yi, st in zip(y, sites):
            axes[0].plot([a.auroc[st], b.auroc[st]], [yi, yi], color=GRID, lw=2, zorder=1)
            d = b.auroc[st] - a.auroc[st]
            axes[1].barh(yi, d, height=0.62, color=COLORS["both"] if d > 0 else COLORS["bnt"])
        axes[0].scatter(a.auroc[sites], y, s=40, color=COLORS["bnt"], edgecolor="white", linewidth=1.5, zorder=3, label=NAMES["bnt"])
        axes[0].scatter(b.auroc[sites], y, s=40, color=COLORS["both"], edgecolor="white", linewidth=1.5, zorder=3, label=NAMES["both"])
        axes[0].axvline(0.5, color=INK2, lw=1, ls=":")
        axes[0].set_yticks(y); axes[0].set_yticklabels([f"{st} (n={int(a.n_test[st])})" for st in sites], fontsize=8)
        axes[0].set_xlabel("AUROC on the unseen site"); axes[0].set_title("Task 4: leave one site out", pad=24)
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2, fontsize=8)
        axes[1].axvline(0, color=INK2, lw=1)
        axes[1].set_xlabel("Δ AUROC (BNT + λ + μ − BNT)"); axes[1].set_title("Gain per site", pad=24)
        axes[1].grid(axis="y", visible=False)
        save(fig, "fig5_leave_site_out"); plt.close(fig)

    md += ["## Task 4: leave-site-out", "",
           "- **Input:** 16 physical sites (UM_1+UM_2, LEUVEN_1+2 merged). Each fold trains on 15 sites and tests on the left-out one (27–175 people).",
           "- **Parameters:** same training rules as task 3; each site repeated with several training seeds (averaged).",
           "- **Output:** AUROC per unseen site; summary = mean over the 16 sites (each site counts once); "
           "pooled = all 1,009 held-out scores ranked together; 'drop' = LSO − nested-CV AUROC.", "",
           md_table(t4.assign(auroc=[fmt_ci(a, b, c) for a, b, c in zip(t4.auroc_mean, t4.auroc_ci_lo, t4.auroc_ci_hi)],
                              d=[("—" if v == "bnt" or pd.isna(x) else f"{fmt_ci(x, lo, hi, True)} ({int(w)}/{int(n)} sites, p={pp:.2f})")
                                 for v, x, lo, hi, w, n, pp in zip(t4.variant, t4["d_auroc"], t4["d_auroc_ci_lo"],
                                                                   t4["d_auroc_ci_hi"], t4["d_auroc_sites_won"],
                                                                   t4.n_sites, t4["d_auroc_wilcoxon_p"])]),
                    ["model", "auroc"] + (["auroc_pooled"] if "auroc_pooled" in t4 else [])
                    + (["auroc_drop_unseen_site"] if "auroc_drop_unseen_site" in t4 else []) + ["d"],
                    ["Model", "AUROC, mean of sites [95% CI]"] + (["Pooled AUROC"] if "auroc_pooled" in t4 else [])
                    + (["LSO − nested-CV AUROC"] if "auroc_drop_unseen_site" in t4 else []) + ["Δ vs BNT (sites won, Wilcoxon p)"]), ""]
    if p is not None and "both" in set(p.variant):
        r = p[p.variant == "both"].iloc[0]
        verdict = "helps" if r.d_auroc_ci_lo > 0 else ("hurts" if r.d_auroc_ci_hi < 0 else "makes no clear difference")
        md += [f"- **Key result:** on unseen sites the prior {verdict}: Δ AUROC {fmt_ci(r.d_auroc, r.d_auroc_ci_lo, r.d_auroc_ci_hi, True)}, "
               f"better on {int(r.d_auroc_sites_won)} of {int(r.n_sites)} sites (Wilcoxon p = {r.d_auroc_wilcoxon_p:.2f}).", ""]


# ============================================================================= task 5: learning curve
def learning_curve(plt, md):
    c, p, g = (read_csv(RESULTS / f"lc/summary/{f}.csv") for f in ("curve", "paired_vs_bnt", "gain_small_vs_large"))
    if c is None:
        return
    t5 = c.copy()
    if p is not None and len(p):
        t5 = t5.merge(p[["variant", "size", "d_auroc", "d_auroc_ci_lo", "d_auroc_ci_hi", "d_auroc_runs_won", "d_auroc_runs"]],
                      on=["variant", "size"], how="left")
    t5.insert(1, "model", t5.variant.map(NAMES))
    t5.to_csv(TAB / "T5_learning_curve.csv", index=False)
    sizes = sorted(c["size"].unique())
    variants = [v for v in ORDER if v in set(c.variant)]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    fig.subplots_adjust(wspace=0.32)
    for v in variants:
        sub = c[c.variant == v].sort_values("size")
        lw = 2.6 if v in ("bnt", "both") else 1.6
        if v in ("bnt", "both"):     # CI bands only for the two models being compared (others: lines only)
            axes[0].fill_between(sub["size"], sub.auroc_ci_lo, sub.auroc_ci_hi, color=COLORS[v], alpha=0.10, linewidth=0)
        axes[0].plot(sub["size"], sub.auroc_mean, color=COLORS[v], lw=lw, marker="o", ms=5, mec="white", mew=1, label=NAMES[v])
    axes[0].set_xscale("log"); axes[0].set_xticks(sizes); axes[0].set_xticklabels(sizes); axes[0].minorticks_off()
    axes[0].set_xlabel("training people (log scale)"); axes[0].set_ylabel("AUROC on fixed 202-person test set")
    axes[0].set_title("Task 5: learning curve")
    axes[0].legend(loc="lower right", fontsize=7.5)
    if p is not None and len(p):
        pv = [v for v in ["lam", "mu", "both"] if v in set(p.variant)]
        off = {v: k for v, k in zip(pv, np.linspace(-0.05, 0.05, len(pv)))}
        for v in pv:
            sub = p[p.variant == v].sort_values("size")
            xs = sub["size"] * np.exp(off[v])
            axes[1].vlines(xs, sub.d_auroc_ci_lo, sub.d_auroc_ci_hi, color=COLORS[v], lw=2)
            axes[1].plot(xs, sub.d_auroc, color=COLORS[v], marker="o", ms=5, mec="white", mew=1,
                         lw=2.6 if v == "both" else 1.4, label=NAMES[v])
        axes[1].axhline(0, color=INK2, lw=1)
        axes[1].set_xscale("log"); axes[1].set_xticks(sizes); axes[1].set_xticklabels(sizes); axes[1].minorticks_off()
        axes[1].set_xlabel("training people (log scale)"); axes[1].set_ylabel("Δ AUROC vs BNT (95% CI)")
        axes[1].set_title("Does the prior help more with little data?")
        axes[1].legend(loc="lower right", fontsize=7.5)
    save(fig, "fig6_learning_curve"); plt.close(fig)

    piv = c.pivot(index="variant", columns="size", values="auroc_mean").reindex(variants)
    piv.insert(0, "model", [NAMES[v] for v in piv.index])
    md += ["## Task 5: learning curve", "",
           f"- **Input:** fixed test set of 202 people; training subsets of {', '.join(map(str, sizes))} people "
           "(5 random draws each, stratified by label), drawn from the other 807.",
           "- **Parameters:** same training rules as task 3 (200 epochs at every size); several training seeds per draw.",
           "- **Output:** test AUROC per size (mean over draws and seeds); CI resamples both the test people and the draws.", "",
           md_table(piv.reset_index(drop=True), ["model"] + sizes, ["Model"] + [f"n={s}" for s in sizes]), ""]
    if p is not None and "both" in set(p.variant):
        sub = p[p.variant == "both"].sort_values("size")
        md += ["Δ AUROC of BNT + λ + μ vs BNT: " + "; ".join(
            f"n={int(r['size'])}: {fmt_ci(r.d_auroc, r.d_auroc_ci_lo, r.d_auroc_ci_hi, True)}" for _, r in sub.iterrows()), ""]
    if g is not None and "both" in set(g.variant):
        r = g[g.variant == "both"].iloc[0]
        verdict = ("**helps more with little data**" if r.diff_auroc_ci_lo > 0 else
                   "**does not help more with little data**" if r.diff_auroc_ci_hi < 0 else
                   "shows **no clear size dependence**")
        md += [f"- **Key result:** gain at n={int(r.size_small)} minus gain at n={int(r.size_full)}: "
               f"{fmt_ci(r.diff_auroc, r.diff_auroc_ci_lo, r.diff_auroc_ci_hi, True)} → the prior {verdict}.", ""]


def priors_vs_size(plt, md):
    ps = read_csv(RESULTS / "lc/summary/priors_by_size.csv")
    if ps is None:
        return
    sub = ps[ps.variant == "both"]
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.9), sharey=True)
    for ax, L in zip(axes, [0, 1]):
        for prm in ["lambda", "mu"]:
            s = sub[(sub.param == prm) & (sub.layer == L)].sort_values("size")
            ax.fill_between(s["size"], s["mean"] - s["sd"], s["mean"] + s["sd"], color=PARAM_COLORS[prm], alpha=0.12, linewidth=0)
            ax.plot(s["size"], s["mean"], color=PARAM_COLORS[prm], marker="o", ms=5, mec="white", mew=1, label=SYM[prm])
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xscale("log"); sz = sorted(sub["size"].unique()); ax.set_xticks(sz); ax.set_xticklabels(sz); ax.minorticks_off()
        ax.set_xlabel("training people (log scale)"); ax.set_title(f"layer {L}")
    axes[0].set_ylabel("learned value, mean of 4 heads (± SD)")
    axes[0].legend(loc="best")
    fig.suptitle("Task 6: learned λ and μ vs training size (BNT + λ + μ)", x=0.01, ha="left", fontweight="bold", fontsize=10.5, y=1.04)
    save(fig, "fig7_priors_vs_size"); plt.close(fig)
    md += ["### λ and μ vs training size", "",
           md_table(sub.assign(term=sub.param.map(SYM)), ["term", "layer", "size", "mean", "sd", "frac_pos"],
                    ["Term", "Layer", "Training people", "Mean", "SD", "Share of runs > 0"]), ""]


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=ABIDE, help="tables/, figures/, RESULTS.md go here")
    args = ap.parse_args()
    global TAB, FIG, OUT
    OUT = args.out if args.out.is_absolute() else ABIDE / args.out
    TAB, FIG = OUT / "tables", OUT / "figures"
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    plt = setup_matplotlib()

    md = ["# ABIDE: does prior-biased attention help BNT?", "",
          "Generated by `code/task6_analysis.py`. Model: BNT attention score + λ·FC(i,j) + μ·[i, j in the same network]; "
          "λ, μ start at 0 and are learned (one value per layer and head).", ""]
    split_luck(plt, md)
    main_benchmark(plt, md)
    leave_site_out(plt, md)
    learning_curve(plt, md)
    priors(plt, md)
    priors_vs_size(plt, md)
    switch_off(plt, md, args.boot)
    if notes:
        md += ["## Not yet available", ""] + [f"- {n}" for n in notes] + [""]
        print("\n".join("NOTE: " + n for n in notes))
    (OUT / "RESULTS.md").write_text("\n".join(md))
    print(f"wrote {TAB}/, {FIG}/, {OUT / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
