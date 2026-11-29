# -*- coding: utf-8 -*-
"""Formula images (matplotlib mathtext) and schematic pictures for the ABIDE deck.
No data is read: the matrices are illustrations, labelled 'schematic' on the slide.
Run:  /data/users4/pyunisov1/.venv/bin/python Report/build/make_visuals.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)
NAVY, INK, MUTED, ORANGE, AQUA, YELLOW, BLUE = "#16213E", "#1F2430", "#5B6170", "#EB6834", "#1BAF7A", "#EDA100", "#2A78D6"
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "DejaVu Sans"})

FORMULAS = {
    # standard BNT attention (one head h, one layer l)
    "eq_attention": r"$A_h=\mathrm{softmax}\!\left(\dfrac{Q_h K_h^{\top}}{\sqrt{d}}\right)$",
    # ours
    "eq_prior": r"$A_h=\mathrm{softmax}\!\left(\dfrac{Q_h K_h^{\top}}{\sqrt{d}}"
                r"\;+\;\lambda_{\ell h}\,\mathrm{FC}\;+\;\mu_{\ell h}\,M\right)$",
    "eq_mask": r"$M_{ij}=\mathbf{1}\,[\,\mathrm{net}(i)=\mathrm{net}(j)\,]$",
    "eq_init": r"$\lambda_{\ell h}=\mu_{\ell h}=0\ \ \mathrm{at\ start}\ \Rightarrow\ \mathrm{plain\ BNT}$",
    # what a learned value does to attention (softmax ratio)
    "eq_ratio": r"$\dfrac{A_{ij}}{A_{ik}}\;=\;e^{\,s_{ij}-s_{ik}}\;"
                r"\cdot\;e^{\,\lambda\,(\mathrm{FC}_{ij}-\mathrm{FC}_{ik})}\;\cdot\;e^{\,\mu\,(M_{ij}-M_{ik})}$",
    # metrics
    "eq_auroc": r"$\mathrm{AUROC}=P\,(\,s_{\mathrm{pos}}>s_{\mathrm{neg}}\,)$",
    "eq_delta": r"$\bar{\Delta}=\dfrac{1}{J}\sum_{j=1}^{J}\left(\mathrm{AUC}_j^{\,\mathrm{prior}}-\mathrm{AUC}_j^{\,\mathrm{BNT}}\right)$",
    "eq_nb": r"$t=\dfrac{\bar{\Delta}}{\sqrt{\left(\frac{1}{J}+\frac{n_{\mathrm{test}}}{n_{\mathrm{train}}}\right)\hat{\sigma}^2_{\Delta}}}$",
    "eq_switch": r"$\Delta_{\mathrm{off}}=\mathrm{AUC}(\lambda{=}0\ \mathrm{or}\ \mu{=}0)\;-\;\mathrm{AUC}(\mathrm{full\ model})$",
}


def formula(name, tex, size=30, color=NAVY):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=size, color=color)
    fig.savefig(OUT / f"{name}.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def schematic_score():
    """learned score  +  lambda * FC  +  mu * same-network  (illustration, not data)."""
    rng = np.random.default_rng(3)
    sizes = [5, 4, 6, 3, 4, 5, 3]                       # 7 'networks', 30 regions
    net = np.repeat(np.arange(len(sizes)), sizes); n = len(net)
    M = (net[:, None] == net[None, :]).astype(float)
    base = rng.normal(0, 1, (n, n)); base = (base + base.T) / 2
    fc = 0.55 * M + rng.normal(0, 0.25, (n, n)); fc = (fc + fc.T) / 2; np.fill_diagonal(fc, 1)
    S = rng.normal(0, 1, (n, n))
    div = LinearSegmentedColormap.from_list("div", [BLUE, "#F4F4F2", ORANGE])
    seq = LinearSegmentedColormap.from_list("seq", ["#F4F4F2", AQUA])
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    panels = [(S, div, "learned score\n" + r"$Q K^{\top}/\sqrt{d}$"),
              (fc, div, "this person's connectivity\n" + r"$\mathrm{FC}$  (weight $\lambda$)"),
              (M, seq, "same brain network\n" + r"$M$  (weight $\mu$)")]
    for ax, (A, cm, title) in zip(axes, panels):
        lim = np.abs(A).max()
        ax.imshow(A, cmap=cm, vmin=-lim if cm is div else 0, vmax=lim)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#B9B8B2")
        ax.set_title(title, fontsize=13, color=INK, pad=8)
    for x, sym in [(0.355, "+"), (0.668, "+")]:
        fig.text(x, 0.43, sym, fontsize=34, color=NAVY, ha="center", va="center", fontweight="bold")
    fig.text(0.5, 0.01, "schematic: 30 regions in 7 networks (the real model has 200 regions)", ha="center",
             fontsize=10, color=MUTED, style="italic")
    fig.subplots_adjust(wspace=0.35, left=0.02, right=0.98, top=0.8, bottom=0.08)
    fig.savefig(OUT / "schematic_score.png", dpi=250, transparent=False, facecolor="white")
    plt.close(fig)


def schematic_designs():
    """Three test designs as bars of people (illustration)."""
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 3.9))
    tr, te, mon, off = AQUA, ORANGE, "#9FD9C2", "#E4E3DF"
    # nested CV: 5 folds
    ax = axes[0]
    for k in range(5):
        for j in range(5):
            ax.barh(k, 1, left=j, color=te if j == k else tr, edgecolor="white", height=0.8)
    ax.set_title("5-fold CV × 10 repeats = 50 test folds", fontsize=11, loc="left", color=INK)
    # leave-site-out
    ax = axes[1]
    sites = [175, 140, 98, 71, 63, 56, 56, 52, 48, 47, 39, 37, 36, 34, 30, 27]
    left = 0
    for i, s in enumerate(sites):
        ax.barh(0, s, left=left, color=te if i == 3 else tr, edgecolor="white", height=0.8)
        left += s
    ax.set_xlim(0, left)
    ax.set_title("leave one site out: train on 15 sites, test on the 16th (×16)", fontsize=11, loc="left", color=INK)
    # learning curve
    ax = axes[2]
    for k, n in enumerate([72, 150, 300, 600, 807]):
        ax.barh(k, n, color=tr, edgecolor="white", height=0.8)
        ax.barh(k, 807 - n, left=n, color=off, edgecolor="white", height=0.8)
        ax.barh(k, 202, left=830, color=te, edgecolor="white", height=0.8)
        ax.text(n + 8 if n < 807 else 790, k, str(n), va="center", fontsize=8.5, color=INK, ha="left" if n < 807 else "right")
    ax.set_title("learning curve: 72 → 807 training people, the same 202 test people", fontsize=11, loc="left", color=INK)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.invert_yaxis() if ax is axes[2] else None
        for s in ax.spines.values():
            s.set_visible(False)
    axes[2].set_ylim(6.4, -0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (tr, te, off)]
    fig.legend(handles, ["training people", "test people", "not used"], loc="lower center", ncol=3, frameon=False,
               fontsize=9.5)
    fig.subplots_adjust(hspace=0.75, left=0.01, right=0.99, top=0.92, bottom=0.1)
    fig.savefig(OUT / "schematic_designs.png", dpi=250, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    for k, v in FORMULAS.items():
        formula(k, v)
    schematic_score()
    schematic_designs()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
