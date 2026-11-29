# -*- coding: utf-8 -*-
"""Build the ABIDE presentation (.pptx, 16:9) from the result tables and figures, then check text fit.

Every number on the slides is read from the tables written by code/task6_analysis.py (and the
task 4 / 5 summaries). Anything that does not exist yet becomes a grey "pending" panel, so the
same script makes the draft now and the final deck after run.sh has finished.

  final:  PYTHONPATH=Report/build/pylib /data/users4/pyunisov1/.venv/bin/python Report/build/build_deck.py
  draft:  ... build_deck.py --src results_test --draft     (tasks 1-3 are real; 4-6 shown as pending)
"""
import argparse
import json
import math
import sys
from pathlib import Path

ABIDE = Path("/data/users4/pyunisov1/abide")
sys.path.insert(0, str(ABIDE / "Report/build/pylib"))

import pandas as pd                                         # noqa: E402
from PIL import Image, ImageFont                            # noqa: E402
from pptx import Presentation                               # noqa: E402
from pptx.dml.color import RGBColor                         # noqa: E402
from pptx.enum.shapes import MSO_SHAPE                      # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN             # noqa: E402
from pptx.util import Inches, Pt                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, default=ABIDE, help="folder with tables/, figures/ (and results/)")
ap.add_argument("--draft", action="store_true", help="show tasks 4, 5, 6b as pending")
ap.add_argument("--out", type=Path, default=None)
args = ap.parse_args()
SRC = args.src if args.src.is_absolute() else ABIDE / args.src
TAB, FIG = SRC / "tables", SRC / "figures"
RES = SRC if (SRC / "lso").exists() or (SRC / "lc").exists() else SRC / "results"   # results root
VIS = ABIDE / "Report/figures"
OUT = args.out or ABIDE / "Report" / ("ABIDE_presentation_DRAFT.pptx" if args.draft else "ABIDE_presentation.pptx")
HUSEYIN_RESULTS = Path("/home/users/hdemirhan1/Projects/abide/results")

# ----------------------------------------------------------------------------- style (same as the COBRE deck)
NAVY, INK, MUTED = "16213E", "1F2430", "5B6170"
CARD, LINE, TEAL = "F1F3F7", "D5DAE3", "0E7C86"
BLUE, ORANGE, AQUA, YELLOW, WHITE = "2A78D6", "EB6834", "1BAF7A", "EDA100", "FFFFFF"
GOOD, BAD, NEUTRAL = "1B8A4B", "C23B33", "7A7F8C"
PEND_FILL, PEND_INK = "ECEDEF", "6B7080"
HEAD, BODY = "Cambria", "Calibri"
W, H, M = 13.333, 7.5, 0.6

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
TEXTBOXES = []


def rgb(h):
    return RGBColor.from_string(h)


# ----------------------------------------------------------------------------- data
def csv(name, base=None):
    p = (base or TAB) / name
    return pd.read_csv(p) if p.exists() else None


T1, T2, T6 = csv("T1_main_benchmark.csv"), csv("T2_priors.csv"), csv("T6_reproduction.csv")
T3 = None if args.draft else csv("T3_switch_off.csv")
T4 = None if args.draft else csv("T4_leave_site_out.csv")
T5 = None if args.draft else csv("T5_learning_curve.csv")
LC_GAIN = None if args.draft else csv("gain_small_vs_large.csv", RES / "lc/summary")
LC_PAIR = None if args.draft else csv("paired_vs_bnt.csv", RES / "lc/summary")
LC_PRI = None if args.draft else csv("priors_by_size.csv", RES / "lc/summary")
LSO_SITES = None if args.draft else csv("site_means.csv", RES / "lso/summary")


def row(df, **kw):
    if df is None:
        return None
    m = df
    for k, v in kw.items():
        m = m[m[k] == v]
    return None if m.empty else m.iloc[0]


def f3(x, signed=False):
    """Values: 3 decimals. Differences (signed): 4 decimals, and 0.0000 when it would print as +/-0.0000."""
    if signed:
        return "0.0000" if abs(x) < 0.00005 else "{:+.4f}".format(x)
    return "{:.3f}".format(x)


def ci_txt(m, lo, hi, signed=True):
    return f"{f3(m, signed)} [{f3(lo, signed)}, {f3(hi, signed)}]"


def verdict(lo, hi, good="better", bad="worse", none="no clear difference"):
    return good if lo > 0 else (bad if hi < 0 else none)


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"


# ----------------------------------------------------------------------------- drawing helpers

FONTS = {}


def font(size, bold):
    k = (size, bold)
    if k not in FONTS:   # DejaVu is wider than Calibri -> conservative
        f = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        FONTS[k] = ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{f}", int(round(size * 4)))
    return FONTS[k]


def needed_height(tb):
    """Inches of text in a text box, wrapped at its width (DejaVu metrics x 0.92 ~ Calibri)."""
    tf = tb.text_frame
    width = tb.width / 914400 - 0.1
    total = 0.06
    for par in tf.paragraphs:
        runs = par.runs
        if not runs:
            continue
        size = max(r.font.size.pt for r in runs)
        words = "".join(r.text for r in runs)
        bold = any(r.font.bold for r in runs)
        lines = 0
        for chunk in words.split("\n"):
            cur, n = "", 1
            for wd in chunk.split(" "):
                trial = (cur + " " + wd).strip()
                if font(size, bold).getlength(trial) / (4 * 72) * 0.92 > width and cur:
                    n += 1; cur = wd
                else:
                    cur = trial
            lines += n
        total += lines * size * 1.2 / 72 + (par.space_after.pt if par.space_after else 0) / 72
    return total

def text(slide, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=6, italic=False, name=None):
    """paras: str or list of str / list of (text, opts) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = align
        par.space_after = Pt(space_after)
        items = p if isinstance(p, list) else [(p, {})]
        for t, o in items:
            r = par.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
    TEXTBOXES.append((tb, len(prs.slides)))
    return tb


def rect(slide, x, y, w, h, fill=CARD, line=None, rounded=True, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def circle(slide, x, y, d, label, fill=TEAL, size=18):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid(); c.fill.fore_color.rgb = rgb(fill); c.line.fill.background(); c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.size, r.font.bold, r.font.name = Pt(size), True, BODY
    r.font.color.rgb = rgb(WHITE)
    return c


def arrow(slide, x, y, w=0.45, h=0.38, fill=TEAL):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid(); a.fill.fore_color.rgb = rgb(fill); a.line.fill.background(); a.shadow.inherit = False
    return a


def image(slide, path, x, y, w, h, alt, align="center"):
    """Fit inside the box, keep aspect ratio."""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    px = x + (w - pw) / 2 if align == "center" else x
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def fig_or_pending(slide, name, x, y, w, h, alt, what):
    p = FIG / f"{name}.png"
    if p.exists() and not (args.draft and name in PENDING_FIGS):
        return image(slide, p, x, y, w, h, alt)
    pending(slide, x, y, w, h, what)


def pending(slide, x, y, w, h, what):
    rect(slide, x, y, w, h, fill=PEND_FILL, line=LINE, name="Pending")
    text(slide, x + 0.3, y + h / 2 - 0.75, w - 0.6, 1.5,
         [[("Result pending", {"bold": True, "size": 18})],
          f"{what} fills in automatically after run.sh finishes."],
         size=14, color=PEND_INK, align=PP_ALIGN.CENTER)


def stat(slide, x, y, w, big, label, color=NAVY, big_size=34, h=1.25):
    """Big number with a small label below."""
    bh = big_size * 1.25 / 72 + 0.12
    text(slide, x, y, w, bh, big, size=big_size, color=color, font=HEAD, bold=True)
    text(slide, x, y + bh - 0.04, w, max(h - bh + 0.04, 0.45), label, size=12.5, color=MUTED)


def meaning(slide, x, y, w, h, body, title="What it means"):
    """Box shrinks to its text (never grows past h)."""
    r = rect(slide, x, y, w, h, fill="E6F2F3", name="Meaning")
    tb = text(slide, x + 0.2, y + 0.12, w - 0.4, h - 0.2,
              [[(title + ":  ", {"bold": True, "color": TEAL}), (body, {})]], size=15)
    need = needed_height(tb)
    if need + 0.3 < h:
        r.height = Inches(need + 0.3); tb.height = Inches(need + 0.1)


WEAK = {1: "Judged on one lucky split", 2: "Attention ignores brain knowledge", 3: "Data-hungry",
        4: "Never tested on new scanners", 5: "Black-box attention"}


def new_slide(title=None, dark=False, notes="", weak=None):
    s = prs.slides.add_slide(BLANK)
    if dark:
        bg = s.background.fill
        bg.solid(); bg.fore_color.rgb = rgb(NAVY)
    if weak:   # small label above the title: which BNT weakness this slide is about
        ws = weak if isinstance(weak, (list, tuple)) else [weak]
        text(s, M, 0.1, W - 2 * M, 0.32, "  ·  ".join(f"BNT WEAKNESS {w}: {WEAK[w].upper()}" for w in ws),
             size=11.5, bold=True, color=ORANGE, name="Weakness tag")
    if title:
        text(s, M, 0.35, W - 2 * M, 0.85, title, size=28, font=HEAD, bold=True, color=WHITE if dark else NAVY,
             anchor=MSO_ANCHOR.MIDDLE, name="Title")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def footer(slide, txt):
    text(slide, M, H - 0.45, W - 2 * M, 0.3, txt, size=10, color=MUTED, name="Source")


PENDING_FIGS = {"fig4_switch_off", "fig5_leave_site_out", "fig6_learning_curve", "fig7_priors_vs_size"}

# ----------------------------------------------------------------------------- derived numbers
b1 = row(T1, variant="bnt"); bb = row(T1, variant="both"); lr = row(T1, variant="logreg"); cnn = row(T1, variant="brainnetcnn")
lam0 = row(T2, variant="both", param="lambda", layer=0); mu0 = row(T2, variant="both", param="mu", layer=0)
lam1 = row(T2, variant="both", param="lambda", layer=1); mu1 = row(T2, variant="both", param="mu", layer=1)
if T6 is not None:
    own = float(T6.auroc.iloc[0]); rnd = T6.auroc.iloc[1:].astype(float)
    rank = 1 + int((rnd > own).sum()); n_splits = len(rnd) + 1
ko_nested = None
if T3 is not None:
    ko_nested = {r.knockout: r for _, r in T3[T3.setting.str.startswith("nested")].iterrows()}
lso_b = row(T4, variant="bnt"); lso_p = row(T4, variant="both"); lso_lr = row(T4, variant="logreg")
gain = row(LC_GAIN, variant="both")
lc_sizes = sorted(T5["size"].unique()) if T5 is not None else []


def lc(variant, size, col="auroc_mean"):
    r = row(T5, variant=variant, size=size)
    return None if r is None else float(r[col])


# ============================================================================= 1. title
s = new_slide(dark=True, notes=(
    "Our project tests one small change to the Brain Network Transformer (BNT): we give its attention two "
    "pieces of prior knowledge about the brain and ask whether it becomes more accurate, better with little "
    "data, and more robust on scanners it has never seen. Huseyin did tasks 1-3, I did tasks 4-6."))
text(s, M, 1.7, W - 2 * M, 1.2, "Teaching BNT where to look", size=48, font=HEAD, bold=True, color=WHITE)
text(s, M, 2.85, W - 2 * M, 1.0,
     "Adding brain-network prior knowledge to the attention of the Brain Network Transformer "
     "for autism classification (ABIDE)", size=22, color="CADCFC")
text(s, M, 4.6, W - 2 * M, 0.5, "CSC 8260  ·  Group 2  ·  Polad & Huseyin", size=18, color=WHITE)
text(s, M, 5.1, W - 2 * M, 0.5, "Target paper: Kan et al., Brain Network Transformer, NeurIPS 2022", size=14,
     color="CADCFC", italic=True)

# ============================================================================= 2. the question
s = new_slide("The question: does prior brain knowledge help BNT?", notes=(
    "Goal: test whether a small change to BNT, prior-biased attention, makes it better at telling people with "
    "autism from controls. We ask three questions and add a fourth to understand the model. The work was split: "
    "Huseyin built data, folds, the reproduction, the model change and the main benchmark; I ran leave-site-out, "
    "the learning curve, and the lambda/mu analysis and figures."))
qs = [("1", "More accurate?", "Same people, same 50 test folds: does the AUROC go up?"),
      ("2", "Better with little data?", "Train on 72 … 807 people: is the gain largest when data is scarce?"),
      ("3", "Robust on new scanners?", "Leave one whole site out: does it transfer better?"),
      ("4", "Does BNT use the hints?", "Which λ, μ are learned, and what happens if we switch them off?")]
cw = (W - 2 * M - 3 * 0.3) / 4
for i, (n, t, d) in enumerate(qs):
    x = M + i * (cw + 0.3)
    rect(s, x, 1.5, cw, 2.85)
    circle(s, x + 0.25, 1.75, 0.6, n, fill=TEAL if i < 3 else ORANGE)
    text(s, x + 0.25, 2.45, cw - 0.4, 0.75, t, size=18, bold=True, color=NAVY)
    text(s, x + 0.25, 3.2, cw - 0.4, 1.12, d, size=14, color=MUTED)
text(s, M, 4.6, W - 2 * M, 0.45, "Who did what (the six tasks were split between us)", size=17, bold=True, color=NAVY)
team = [("Huseyin: tasks 1–3", "1  Data, fold files, reproduce BNT (paper: 80.2 AUROC)\n"
                               "2  Prior-biased attention: the code change\n3  Main benchmark (nested CV, 6 models)"),
        ("Polad: tasks 4–6", "4  Leave-site-out (unseen scanners)\n5  Learning curve (72 → 807 people)\n"
                             "6  λ / μ analysis, switch-off test, final tables and figures")]
tw = (W - 2 * M - 0.3) / 2
for i, (t, d) in enumerate(team):
    x = M + i * (tw + 0.3)
    rect(s, x, 5.1, tw, 1.85, fill=WHITE, line=LINE)
    text(s, x + 0.25, 5.2, tw - 0.5, 0.4, t, size=16, bold=True, color=TEAL if i else BLUE)
    text(s, x + 0.25, 5.62, tw - 0.5, 1.3, d.split("\n"), size=14, space_after=2)

# ============================================================================= 3. background
s = new_slide("Background: what the Brain Network Transformer does", notes=(
    "Each person's resting-state fMRI is reduced to 200 brain regions (CC200 atlas). The connectivity matrix FC "
    "holds the correlation between every pair of regions. BNT treats every region as a token whose features are "
    "its row of FC. Two transformer layers with four attention heads decide which regions look at each other; a "
    "clustering readout and a small classifier output the diagnosis."))
steps = [("fMRI scan", "resting state,\none person"),
         ("200 regions", "CC200 atlas:\nmean signal per region"),
         ("FC matrix", "200 × 200 correlations\nbetween all region pairs"),
         ("Transformer", "region = token;\nattention: who looks at whom\n(2 layers × 4 heads)"),
         ("Diagnosis", "cluster readout +\nclassifier →\nautism vs control")]
bw, gap = 2.0, 0.45
for i, (t, d) in enumerate(steps):
    x = M + i * (bw + gap)
    rect(s, x, 1.65, bw, 2.35, fill=CARD if i != 3 else "FDEBE3")
    circle(s, x + bw / 2 - 0.3, 1.85, 0.6, str(i + 1), fill=TEAL if i != 3 else ORANGE)
    text(s, x + 0.1, 2.55, bw - 0.2, 0.45, t, size=17, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 3.0, bw - 0.2, 0.95, d.split("\n"), size=12.5, color=MUTED, align=PP_ALIGN.CENTER, space_after=0)
    if i < len(steps) - 1:
        arrow(s, x + bw + 0.04, 2.65, w=0.37)
text(s, M + 3 * (bw + gap) - 0.4, 4.05, bw + 0.8, 0.4, "↑ we change only this", size=13, color=ORANGE, bold=True,
     align=PP_ALIGN.CENTER)
io = [("Input", "one person's FC matrix (200 × 200); each region's row of FC is its feature vector"),
      ("Output", "probability of the diagnosis label"),
      ("Size", "3,980,890 learned weights; each attention map scores 200 × 200 = 40,000 region pairs")]
for i, (k, v) in enumerate(io):
    text(s, M, 4.75 + i * 0.6, W - 2 * M, 0.55, [[(k + ":  ", {"bold": True, "color": TEAL}), (v, {})]], size=16)
text(s, M, 6.6, W - 2 * M, 0.5, "Data: ABIDE, BNT's own benchmark — 1,009 people (autism and controls) from 16 sites, "
     "preprocessed and public.", size=14, color=MUTED)

# ============================================================================= 3b. the data
FOLDS = ABIDE / "folds"
sites_df = pd.read_csv(FOLDS / "summary_by_site.csv").rename(columns={"row_0": "site"})
sites_df = sites_df.sort_values("total", ascending=False)
n_all, n1, n0 = int(sites_df.total.sum()), int(sites_df.label_1.sum()), int(sites_df.label_0.sum())
s = new_slide("The data: ABIDE at a glance", notes=(
    f"Before any result, the data. BNT's own ABIDE file: {n_all} people from {len(sites_df)} physical sites "
    f"(UM_1/UM_2 and LEUVEN_1/2 are the same sites, so we merge them). {n1} have label 1 and {n0} label 0; the BNT "
    "paper reports 516 autism patients, so label 1 is autism. Each person is a 200 by 200 connectivity matrix from "
    "the CC200 atlas, which gives 19,900 unique region pairs. Sites differ a lot in size, from 27 to 175 people, "
    "and in their autism/control balance; that is why every split is stratified by site and label."))
x0 = M
stat(s, x0, 1.35, 3.9, f"{n_all:,}", "people, one resting-state scan each", big_size=38)
stat(s, x0, 2.55, 3.9, f"{n1} / {n0}", f"autism / control ({n1 / n_all:.0%} autism)", color=ORANGE, big_size=38)
stat(s, x0, 3.75, 3.9, f"{len(sites_df)}", f"scanning sites, {int(sites_df.total.min())}–{int(sites_df.total.max())} "
     "people each", color=TEAL, big_size=38)
stat(s, x0, 4.95, 3.9, "200 → 19,900", "brain regions (CC200 atlas) → unique connections per person", color=BLUE,
     big_size=30)
from pptx.chart.data import CategoryChartData                       # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION  # noqa: E402
cd = CategoryChartData()
cd.categories = [f"{r.site} ({int(r.total)})" for r in sites_df.itertuples()]
cd.add_series("autism (label 1)", [int(v) for v in sites_df.label_1])
cd.add_series("control (label 0)", [int(v) for v in sites_df.label_0])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED, Inches(4.75), Inches(1.3), Inches(W - M - 4.75), Inches(5.35), cd)
gf.name = "Site chart"
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "People per site (total in brackets)"
tp = ch.chart_title.text_frame.paragraphs[0]
tp.runs[0].font.size = Pt(14); tp.runs[0].font.bold = True; tp.runs[0].font.color.rgb = rgb(NAVY); tp.runs[0].font.name = BODY
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
ch.legend.font.size = Pt(12); ch.legend.font.name = BODY; ch.legend.font.color.rgb = rgb(INK)
ca, va = ch.category_axis, ch.value_axis
ca.reverse_order = True                       # largest site on top
ca.tick_labels.font.size = Pt(11); ca.tick_labels.font.name = BODY; ca.tick_labels.font.color.rgb = rgb(MUTED)
ca.format.line.color.rgb = rgb(LINE)
va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = rgb("E4E3DF")
va.tick_labels.font.size = Pt(10); va.tick_labels.font.color.rgb = rgb(MUTED); va.format.line.fill.background()
plot = ch.plots[0]; plot.gap_width = 45; plot.overlap = 100
for ser, col in zip(plot.series, [ORANGE, BLUE]):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(col)
    ser.format.line.color.rgb = rgb(WHITE); ser.format.line.width = Pt(1.5)
    ser.data_labels.show_value = True; ser.data_labels.position = XL_LABEL_POSITION.CENTER
    ser.data_labels.font.size = Pt(9); ser.data_labels.font.color.rgb = rgb(WHITE); ser.data_labels.font.bold = True
footer(s, "BNT's preprocessed ABIDE file (CC200); UM_1+2 and LEUVEN_1+2 merged. Label 1 = autism, as in the BNT paper "
          "(516 of 1,009).")

# ============================================================================= 3c. sample sizes per design
def _sizes(name):
    obj = json.load(open(FOLDS / name))
    return obj


nest = _sizes("nested_cv.json")["folds"]
lso_f = _sizes("leave_site_out.json")["folds"]
lc_o = _sizes("learning_curve.json")
bnt_f = _sizes("bnt_split.json")["folds"][0]


def rng_(vals):
    a, b = min(vals), max(vals)
    return f"{a:,}" if a == b else f"{a:,}–{b:,}"


lc_sizes_f = sorted({r["size"] for r in lc_o["runs"]})
lc_fit = {sz: [len(r["train_fit"]) for r in lc_o["runs"] if r["size"] == sz] for sz in lc_sizes_f}
design_rows = [
    ("Design (task)", "Repeats", "Training people", "fit + monitor (deep models)", "Test people", "Stratified by"),
    ("BNT's own split (1)", "1 split × 5 seeds; + 20 other splits", f"{len(bnt_f['train']):,}", "706 (no monitor)",
     f"{len(bnt_f['test']):,}", "site"),
    ("Nested CV (3, 6)", f"5 folds × 10 repeats = {len(nest)}", rng_([len(f["train"]) for f in nest]),
     f"{rng_([len(f['train_fit']) for f in nest])} + {rng_([len(f['monitor']) for f in nest])}",
     rng_([len(f["test"]) for f in nest]), "site × label"),
    ("Leave-site-out (4)", f"{len(lso_f)} sites × 3 seeds", rng_([len(f["train"]) for f in lso_f]),
     f"{rng_([len(f['train_fit']) for f in lso_f])} + {rng_([len(f['monitor']) for f in lso_f])}",
     rng_([len(f["test"]) for f in lso_f]), "one whole site held out"),
    ("Learning curve (5)", f"{len(lc_sizes_f)} sizes × 5 draws × 3 seeds",
     " / ".join(str(v) for v in lc_sizes_f),
     " / ".join(str(lc_fit[v][0]) for v in lc_sizes_f) + " fit", f"{len(lc_o['test'])} (always the same)", "label"),
]
s = new_slide("How the 1,009 people are used in each test", notes=(
    "Exact sample sizes, read from the fold files every model uses. In every design the test people are never "
    "used for training. Deep models train on 85 percent of their training people ('fit') and only watch the other "
    "15 percent ('monitor'); nothing is chosen with it. Logistic regression uses all training people and picks its "
    "regularisation by an inner 3-fold CV. The learning-curve test set is the same 202 people at every size, so "
    "sizes can be compared directly."))
tbl = s.shapes.add_table(len(design_rows), 6, Inches(M), Inches(1.45), Inches(W - 2 * M), Inches(3.3)).table
for c_i, wv in enumerate([2.2, 2.55, 1.95, 2.3, 1.55, 1.58]):
    tbl.columns[c_i].width = Inches(wv)
for r_i, vals in enumerate(design_rows):
    for c_i, v in enumerate(vals):
        cell = tbl.cell(r_i, c_i)
        cell.text = v
        para = cell.text_frame.paragraphs[0]
        para.runs[0].font.size = Pt(13); para.runs[0].font.name = BODY
        para.runs[0].font.bold = r_i == 0 or c_i == 0
        para.runs[0].font.color.rgb = rgb(WHITE if r_i == 0 else INK)
        cell.fill.solid(); cell.fill.fore_color.rgb = rgb(NAVY if r_i == 0 else (CARD if r_i % 2 else WHITE))
        cell.margin_top = cell.margin_bottom = Inches(0.05)
notes_ = [("Fit / monitor", "deep models fit on 85 % of the training people; the 15 % monitor set is only watched "
           "(never used to choose anything)."),
          ("Logistic regression", "uses all training people; C picked by an inner 3-fold CV inside them."),
          ("Same files for all", "every model reads the same fold files, so all comparisons are paired.")]
for i, (k, v) in enumerate(notes_):
    xx = M + i * ((W - 2 * M - 0.6) / 3 + 0.3)
    ww = (W - 2 * M - 0.6) / 3
    rect(s, xx, 5.1, ww, 1.65)
    text(s, xx + 0.2, 5.2, ww - 0.4, 0.4, k, size=15, bold=True, color=TEAL)
    text(s, xx + 0.2, 5.6, ww - 0.4, 1.1, v, size=13)
footer(s, "Counts read from folds/*.json (Huseyin's fold files, identical for every model).")

# ============================================================================= 4. the problem
s = new_slide("The problem: attention learned from zero knowledge", weak=[2, 3], notes=(
    "BNT learns all 200 by 200 attention weights from scratch. It ignores two things we already know: which "
    "regions are strongly linked in this person's scan, and the brain's functional networks. Without guidance a "
    "transformer needs a lot of labelled data, and clinical datasets are small: in ABIDE about 700 people train "
    "each model."))
rect(s, M, 1.5, 6.3, 4.1)
text(s, M + 0.3, 1.65, 5.8, 0.5, "What BNT ignores", size=20, bold=True, color=NAVY)
items = [("Each person's measured connectivity", "which regions are actually strongly linked in this scan"),
         ("The known functional networks", "visual, motor, default mode, … — regions in one network work together"),
         ("Result", "every one of the 40,000 pair scores per head must be learned from the labels alone")]
for i, (t, d) in enumerate(items):
    circle(s, M + 0.3, 2.35 + i * 1.05, 0.5, str(i + 1), fill=TEAL if i < 2 else ORANGE, size=16)
    text(s, M + 1.0, 2.28 + i * 1.05, 5.1, 0.4, t, size=16, bold=True)
    text(s, M + 1.0, 2.66 + i * 1.05, 5.1, 0.6, d, size=14, color=MUTED)
x0 = M + 6.8
stat(s, x0, 1.55, 5.3, "40,000", "region-pair attention scores per head, learned from scratch", big_size=40)
stat(s, x0, 2.95, 5.3, "≈ 700", "training people per model (BNT split 706; our CV 686)", big_size=40)
stat(s, x0, 4.35, 5.3, "3.98 M", "weights to fit — a data-hungry model for a small clinical dataset", big_size=40)
meaning(s, M, 5.95, W - 2 * M, 0.95,
        "a transformer without guidance needs many labelled scans. Hypothesis: adding what we already know about "
        "the brain should help most when data is scarce and when the scanner is new.", title="Why it matters")

# ============================================================================= 4b. weaknesses -> tasks
s = new_slide("BNT's five weaknesses, and the task that tackles each", notes=(
    "This is the plan of the whole project. Every one of the six tasks was chosen to attack a weakness of BNT. "
    "Weakness 1: the paper's 80.2 AUROC comes from one train/test split with no error bars and no simple baseline; "
    "tasks 1 and 3 fix how BNT is evaluated. Weakness 2: the attention is learned from zero brain knowledge; task 2 "
    "adds two hints and task 3 tests them. Weakness 3: 3.98 million weights for about 700 training people; task 5 "
    "asks whether the hints help most when data is scarce. Weakness 4: ABIDE mixes 16 scanners in every split; task "
    "4 tests on a scanner never seen in training. Weakness 5: the attention maps are hard to read; task 6 reads the "
    "learned hint strengths and switches them off to measure how much the model relies on them."))
wk_rows = [(1, "the 80.2 AUROC comes from a single train/test split; no error bars, no simple baseline",
            "Tasks 1 + 3 (Huseyin)", "re-run BNT on 21 equally valid splits; then 50-fold nested CV with CIs, "
            "paired tests and two baselines"),
           (2, "all 40,000 pair scores per head are learned from the labels alone",
            "Tasks 2 + 3 (Huseyin)", "add λ·FC + μ·[same network] to every attention score (16 numbers); "
            "compare with BNT on the same 50 folds"),
           (3, "3.98 M weights, but only ≈ 700 training people",
            "Task 5 (Polad)", "learning curve, 72 → 807 training people: is the gain largest when data is scarce?"),
           (4, "16 scanners are mixed in every split; real use means a scanner never seen before",
            "Task 4 (Polad)", "leave-site-out: train on 15 sites, test on the 16th, for all 16 sites"),
           (5, "8 attention maps of 40,000 scores: hard to say what the model relies on",
            "Task 6 (Polad)", "read the learned λ, μ; switch them off in the trained model to measure reliance")]
text(s, M + 0.75, 1.22, 5.0, 0.35, "BNT's weakness", size=13, bold=True, color=MUTED)
text(s, 7.15, 1.22, 5.0, 0.35, "Task that tackles it: what we did", size=13, bold=True, color=MUTED)
for i, (k, why, task, did) in enumerate(wk_rows):
    y = 1.6 + i * 1.03
    rect(s, M, y, 5.85, 0.93, fill=CARD)
    circle(s, M + 0.12, y + 0.17, 0.58, f"W{k}", fill=ORANGE, size=15)
    text(s, M + 0.82, y + 0.03, 4.95, 0.42, WEAK[k], size=15.5, bold=True, color=NAVY)
    text(s, M + 0.82, y + 0.42, 4.95, 0.5, why, size=12, color=MUTED, space_after=0)
    arrow(s, 6.55, y + 0.28, w=0.5, h=0.36)
    rect(s, 7.15, y, W - M - 7.15, 0.93, fill="E6F2F3")
    text(s, 7.3, y + 0.03, W - M - 7.45, 0.4, task, size=14, bold=True, color=TEAL)
    text(s, 7.3, y + 0.39, W - M - 7.45, 0.52, did, size=12, space_after=0)
footer(s, "The orange label above each later slide's title says which weakness it is about.")

# ============================================================================= 5. the fix
s = new_slide("Our fix: add two hints to every attention score", weak=2, notes=(
    "We add two terms to the attention score before the softmax. Lambda times FC says: pay more attention between "
    "regions that are strongly connected in this person's scan. Mu times M says: pay more attention between "
    "regions in the same known network; M is 1 when two regions belong to the same network and 0 otherwise. "
    "There is one lambda and one mu per layer and head, 16 numbers in total. They start at zero, so the model "
    "starts exactly as BNT and learns how much to use each hint."))
text(s, M, 1.4, 6.6, 0.4, "BNT (original), head h:", size=15, bold=True, color=MUTED)
image(s, VIS / "eq_attention.png", M, 1.8, 4.2, 0.85, "softmax of Q K transpose over square root d", align="left")
text(s, M, 2.85, 6.6, 0.4, "Ours (prior-biased attention), layer ℓ, head h:", size=15, bold=True, color=ORANGE)
image(s, VIS / "eq_prior.png", M, 3.25, 6.5, 0.95, "softmax of Q K transpose over root d plus lambda FC plus mu M",
      align="left")
image(s, VIS / "eq_mask.png", M, 4.4, 4.0, 0.5, "M_ij = 1 if regions i and j are in the same network", align="left")
text(s, M + 4.1, 4.42, 2.6, 0.5, "net(i) = network of region i", size=13, color=MUTED)
image(s, VIS / "eq_init.png", M, 5.05, 5.6, 0.45, "lambda = mu = 0 at start gives plain BNT", align="left")
image(s, VIS / "schematic_score.png", 7.25, 1.45, 5.5, 2.4, "schematic: learned score plus lambda FC plus mu M")
rect(s, 7.25, 4.05, 5.5, 1.5)
text(s, 7.45, 4.15, 5.1, 1.35,
     [[("λ term: ", {"bold": True, "color": AQUA}), ("“look more (or less) at regions strongly connected in this scan”", {})],
      [("μ term: ", {"bold": True, "color": YELLOW}), ("“look more at regions of the same brain network”", {})]],
     size=14.5)
meaning(s, M, 5.8, W - 2 * M, 1.15,
        "only 16 new numbers (λ, μ for 2 layers × 4 heads) on top of 3,980,890 weights, a few lines of code. Nothing "
        "else changes, so any difference comes from the hints. If a hint does not help, the model can keep it near 0.",
        title="Why this is a clean test")

# ============================================================================= 6. signs + models
s = new_slide("How to read λ and μ, and the models we compare", notes=(
    "Inside the softmax an added term multiplies the attention weight by an exponential. Comparing two partner "
    "regions j and k for the same region i, the ratio of attention weights picks up e to the lambda times the "
    "difference in FC, and e to the mu if only j is in the same network. So lambda greater than zero shifts "
    "attention toward strongly connected regions, lambda below zero away from them, and mu greater than zero "
    "toward the same network. We train four BNT variants with on/off switches and two baselines."))
image(s, VIS / "eq_ratio.png", M, 1.35, 8.0, 0.95, "attention ratio formula", align="left")
cards = [("λ > 0", "more attention between strongly connected regions", AQUA),
         ("λ < 0", "attention moves away from the strongest links", AQUA),
         ("μ > 0", "more attention inside the same network", YELLOW)]
for i, (k, d, c) in enumerate(cards):
    x = M + i * 2.75
    rect(s, x, 2.55, 2.55, 1.45)
    text(s, x + 0.2, 2.62, 2.2, 0.5, k, size=22, bold=True, color=c, font=HEAD)
    text(s, x + 0.2, 3.15, 2.2, 0.8, d, size=13.5)
text(s, M, 4.22, 8.0, 0.47, "Six models, all on the same people and folds", size=17, bold=True, color=NAVY)
tbl = s.shapes.add_table(7, 3, Inches(M), Inches(4.7), Inches(8.0), Inches(2.3)).table
rows_ = [("Model", "What it is", "Added"),
         ("BNT", "original model (λ = μ = 0, fixed)", "0"),
         ("BNT + λ", "connectivity hint only", "8"),
         ("BNT + μ", "same-network hint only", "8"),
         ("BNT + λ + μ", "both hints (our main model)", "16"),
         ("BrainNetCNN", "older deep model (baseline)", "—"),
         ("Logistic regression", "simple linear model on the 19,900 FC edges", "—")]
for r_i, vals in enumerate(rows_):
    for c_i, v in enumerate(vals):
        cell = tbl.cell(r_i, c_i)
        cell.text = v
        para = cell.text_frame.paragraphs[0]
        para.runs[0].font.size = Pt(13); para.runs[0].font.name = BODY
        para.runs[0].font.bold = r_i == 0 or (r_i == 4 and c_i == 0)
        para.runs[0].font.color.rgb = rgb(WHITE if r_i == 0 else INK)
        cell.fill.solid(); cell.fill.fore_color.rgb = rgb(NAVY if r_i == 0 else (CARD if r_i % 2 else WHITE))
        cell.margin_top = cell.margin_bottom = Inches(0.03)
tbl.columns[0].width = Inches(2.1); tbl.columns[1].width = Inches(4.6); tbl.columns[2].width = Inches(1.3)
rect(s, 9.0, 2.55, W - M - 9.0, 4.45)
text(s, 9.2, 2.65, W - M - 9.4, 4.3,
     [[("Training details", {"bold": True, "color": NAVY, "size": 16})],
      "BNT's own settings: 200 epochs, Adam, lr 1e-4 (cosine), batch 16, mixup.",
      "λ, μ: learning rate × 100, no weight decay (16 numbers would otherwise barely move).",
      "Check: with λ = μ = 0 the output equals BNT's exactly (unit test).",
      "Deep models fit on 85 % of the training people; 15 % monitor set is only watched.",
      "Same seed per fold for every variant → paired comparison."],
     size=13.5, space_after=8)

# ============================================================================= 7. fair testing
s = new_slide("Fair testing: same people, same splits, every model", weak=1, notes=(
    "All models see identical fold files. The main benchmark uses 5-fold cross-validation repeated 10 times, 50 "
    "test folds, stratified by site and label. Leave-site-out trains on 15 sites and tests on the 16th. The "
    "learning curve trains on growing subsets and always tests on the same 202 people. Deep models keep 15 percent "
    "of their training people as a monitor set that is only watched; the test set is used once, after training."))
image(s, VIS / "schematic_designs.png", M, 1.35, 7.4, 4.1, "three test designs: nested CV, leave-site-out, learning curve",
      align="left")
rect(s, 8.3, 1.4, W - M - 8.3, 4.0)
text(s, 8.5, 1.5, W - M - 8.7, 3.85,
     [[("Data", {"bold": True, "color": NAVY, "size": 16})],
      "ABIDE, 1,009 people, 16 sites (27–175 per site), CC200 atlas, BNT's preprocessed file.",
      [("Rules fixed before testing", {"bold": True, "color": NAVY, "size": 16})],
      "BNT default settings, model of the last epoch (no early stopping).",
      "15 % monitor set only watched; test set touched once.",
      "Same seed per fold → BNT and BNT + λ + μ start from identical weights (paired)."],
     size=13.5, space_after=6)
meaning(s, M, 5.75, W - 2 * M, 1.15,
        "any difference between models comes from the model, not from different people or luck of the split. "
        "Three designs answer the three questions: accuracy (nested CV), new scanners (leave-site-out), "
        "little data (learning curve).", title="Why")

# ============================================================================= 8. scoring
s = new_slide("How we score the models", notes=(
    "AUROC is the probability that a random positive person gets a higher score than a random negative one; 0.5 is "
    "chance. We also report accuracy. For each fold we take the difference between the prior model and BNT on the "
    "same test people, and average. The 50 folds share people, so a normal t-test is too optimistic; the "
    "Nadeau-Bengio correction inflates the variance by the test-to-train ratio. Confidence intervals come from "
    "resampling the people. For the switch-off test we set lambda or mu to zero in the trained model at test time."))
blocks = [("eq_auroc.png", "AUROC: chance = 0.5, perfect = 1. Also reported: accuracy.", 0.55),
          ("eq_delta.png", "Paired gain over the same J test folds (prior model − BNT).", 0.95),
          ("eq_nb.png", "Corrected t-test: folds share people, so the variance is inflated (Nadeau & Bengio).", 1.1),
          ("eq_switch.png", "Switch-off test: same trained weights, one hint set to 0 at test time.", 0.5)]
y = 1.45
for i, (img, d, hh) in enumerate(blocks):
    image(s, VIS / img, M, y, 6.2, hh, d, align="left")
    text(s, 7.2, y + hh / 2 - 0.3, W - M - 7.2, 0.7, d, size=15, anchor=MSO_ANCHOR.MIDDLE)
    y += hh + 0.32
text(s, M, 6.55, W - 2 * M, 0.45, "95 % confidence intervals: resample the people (and, for the learning curve, the "
     "training draws) 2,000 times.", size=14, color=MUTED)

# ============================================================================= 9. results divider
s = new_slide(dark=True, notes="Results in the order of the questions.")
text(s, M, 1.2, W - 2 * M, 1.0, "Results", size=44, font=HEAD, bold=True, color=WHITE)
res_list = ["W1   Task 1   Reproducing BNT: how lucky is the published split?",
            "W2   Task 3   Main benchmark: does the prior make BNT more accurate?",
            "W5   Task 6   What λ and μ the model learns, and what happens when we switch them off",
            "W4   Task 4   Leave-site-out: unseen scanners",
            "W3   Task 5   Learning curve: little data",
            "         Summary   What we improved and what it means"]
text(s, M, 2.5, W - 2 * M, 4.2, res_list, size=20, color="CADCFC", space_after=14)

# ============================================================================= 10. task 1
s = new_slide("Task 1: BNT's published 80.2 comes from a lucky split", weak=1, notes=(
    "Huseyin rebuilt BNT's own split (random_state 42) and reproduced the paper closely. Then he made 20 more "
    "splits with exactly the same recipe. They range widely, and BNT's split is almost the best of them. So the "
    "paper's number is real but optimistic, which is why every comparison uses nested CV."))
fig_or_pending(s, "fig1_split_luck", M, 1.35, 7.9, 3.3, "AUROC of 21 splits", "Split-luck figure")
if T6 is not None:
    x0 = 8.85
    stat(s, x0, 1.35, 3.9, f"{own:.3f}", "our reproduction on BNT's split (5 seeds)")
    stat(s, x0, 2.55, 3.9, "0.802", "published in the BNT paper", color=MUTED)
    stat(s, x0, 3.75, 3.9, f"{rnd.min():.2f}–{rnd.max():.2f}", f"20 other valid splits (mean {rnd.mean():.3f})",
         color=ORANGE)
    meaning(s, M, 5.0, W - 2 * M, 1.85,
            f"the paper's number is reproduced, but BNT's split ranks {rank} of {n_splits}: a favourable draw. "
            f"Depending only on which people land in the test set, the same model scores anywhere from "
            f"{rnd.min():.2f} to {rnd.max():.2f}. One split cannot tell models apart, so we compare everything on "
            "50 folds (5-fold CV × 10 repeats).")
footer(s, "Task 1 (Huseyin). BNT, 706 training / 303 test people, BNT's split recipe with 21 different random seeds.")

# ============================================================================= 11. task 3
s = new_slide("Task 3: at full data size the hints change nothing", weak=[2, 1], notes=(
    "Main benchmark on 50 folds. BNT and the three prior variants are all at about 0.754. The paired difference "
    "for our main model is minus 0.001 with a confidence interval touching zero. Logistic regression is slightly "
    "above BNT, BrainNetCNN clearly below."))
fig_or_pending(s, "fig2_main_benchmark", M, 1.3, 8.4, 3.6, "main benchmark AUROC and paired difference", "Benchmark figure")
if b1 is not None and bb is not None:
    x0 = 9.2
    stat(s, x0, 1.3, 3.5, f"{b1.auroc_mean:.3f} → {bb.auroc_mean:.3f}", "AUROC: BNT → BNT + λ + μ", big_size=30)
    stat(s, x0, 2.5, 3.5, f3(bb.d_auroc, True), f"paired gain, 95 % CI [{f3(bb.d_auroc_ci_lo, True)}, "
         f"{f3(bb.d_auroc_ci_hi, True)}], {pfmt(bb.d_auroc_p_corr)}", color=ORANGE, big_size=30)
    if lr is not None:
        stat(s, x0, 3.7, 3.5, f"{lr.auroc_mean:.3f}", "logistic regression — the simple model is as good as BNT",
             color="008300", big_size=30)
    meaning(s, M, 5.15, W - 2 * M, 1.75,
            f"at full sample size (~700 training people) the hints neither help nor hurt: Δ AUROC "
            f"{f3(bb.d_auroc, True)}, accuracy {b1.acc_mean:.3f} → {bb.acc_mean:.3f}. BNT itself does not beat a "
            f"linear model on the same edges ({lr.auroc_mean:.3f}), and BrainNetCNN is lower ({cnn.auroc_mean:.3f}). "
            "So the key tests of the 'data-hungry' idea are the learning curve and new sites.")
footer(s, "Task 3 (Huseyin). 1,009 people, 50 test folds, identical for all models; 95 % CI from a subject bootstrap; "
          "p from the corrected repeated-CV t-test.")

# ============================================================================= 12. task 6a
s = new_slide("Task 6: BNT does learn to use the hints, consistently", weak=5, notes=(
    "Even though accuracy does not change, the hints are not ignored. In every fold lambda in layer 0 becomes "
    "negative and mu becomes positive, in every head. Using the ratio formula: per unit of FC, attention to a "
    "strongly connected partner is multiplied by e to the lambda, and to a same-network partner by e to the mu."))
fig_or_pending(s, "fig3_priors_main", M, 1.3, 8.1, 3.4, "learned lambda and mu per layer and head", "Priors figure")
if lam0 is not None and mu0 is not None:
    x0 = 8.95
    stat(s, x0, 1.3, 3.8, f"λ = {lam0['mean']:+.2f}",
         f"layer 0, negative in {1 - lam0.frac_folds_pos:.0%} of 50 folds → ×{math.exp(lam0['mean']):.2f} attention "
         "per unit FC", color=AQUA, big_size=30, h=1.4)
    stat(s, x0, 2.8, 3.8, f"μ = {mu0['mean']:+.2f}",
         f"layer 0, positive in {mu0.frac_folds_pos:.0%} of folds → ×{math.exp(mu0['mean']):.2f} attention inside "
         "a network", color=YELLOW, big_size=30, h=1.4)
    text(s, x0, 4.25, 3.8, 0.5, f"layer 1 smaller: λ {lam1['mean']:+.2f}, μ {mu1['mean']:+.2f}", size=13, color=MUTED)
    meaning(s, M, 5.0, W - 2 * M, 1.9,
            "the model chooses to look away from the strongest links in this person's scan (λ < 0) and toward "
            "regions of the same network (μ > 0). The strongest links are already visible in the input (each "
            "region's features are its FC row), so attention adds new information by looking elsewhere. The "
            "pattern is stable across folds, yet AUROC does not change: the network can reach the same solution "
            "without the hints.")
footer(s, "Learned values from the 50 nested-CV folds of task 3 (2 layers × 4 heads each). Ratio = e^λ per unit "
          "of FC difference; e^μ for a same-network partner.")

# ============================================================================= 13. task 6b switch-off
s = new_slide("Task 6: switching the hints off in the trained model", weak=5, notes=(
    "We retrain BNT plus lambda plus mu on the same 50 folds with Huseyin's seeds, then, at test time only, set "
    "lambda, mu or both to zero. The weights stay the same. A large drop would mean the network has come to "
    "depend on the hints."))
fig_or_pending(s, "fig4_switch_off", M, 1.3, 8.4, 4.0, "change in AUROC and accuracy when lambda or mu is switched off",
               "Switch-off figure")
if ko_nested:
    x0 = 9.25
    for i, k in enumerate(["no_lambda", "no_mu", "no_lambda_mu"]):
        r = ko_nested.get(k)
        if r is None:
            continue
        lab = {"no_lambda": "λ switched off", "no_mu": "μ switched off", "no_lambda_mu": "both switched off"}[k]
        stat(s, x0, 1.3 + i * 1.25, 3.4, f3(r.d_auroc, True),
             f"{lab}: Δ AUROC [{f3(r.d_auroc_ci_lo, True)}, {f3(r.d_auroc_ci_hi, True)}], Δ acc {f3(r.d_acc, True)}",
             color=[AQUA, YELLOW, NEUTRAL][i], big_size=30)
    both_off = ko_nested.get("no_lambda_mu")
    dep = verdict(-both_off.d_auroc_ci_hi, -both_off.d_auroc_ci_lo, good="does depend", bad="does not need",
                  none="does not clearly depend") if both_off is not None else "—"
    meaning(s, M, 5.55, W - 2 * M, 1.35,
            f"the trained model {dep} on the hints: removing both changes AUROC by {f3(both_off.d_auroc, True)}. "
            + ("The network has built the hints into its solution, yet a model trained without them reaches the "
               "same accuracy (task 3)." if dep == "does depend" else
               "Together with the unchanged benchmark, this shows the hints reshape attention without carrying "
               "information the classifier needs."))
else:
    pending(s, 9.25, 1.3, W - M - 9.25, 4.0, "Numbers")
footer(s, "Task 6 (Polad). BNT + λ + μ retrained on the 50 nested-CV folds with the task-3 seeds; switch-off = λ "
          "and/or μ set to 0 at test time, same weights, same test people.")

# ============================================================================= 14. task 4 LSO
s = new_slide("Task 4: on scanners never seen in training", weak=4, notes=(
    "Leave-site-out: train on 15 sites, test on the 16th, for all 16 sites, three training seeds each. "
    "We report the mean AUROC over sites, each site counted once, and the paired gain per site."))
fig_or_pending(s, "fig5_leave_site_out", M, 1.3, 8.2, 4.1, "AUROC per unseen site, BNT vs BNT plus lambda plus mu",
               "Leave-site-out figure")
if lso_b is not None and lso_p is not None:
    x0 = 9.1
    stat(s, x0, 1.3, 3.6, f"{lso_b.auroc_mean:.3f} → {lso_p.auroc_mean:.3f}",
         "mean AUROC over 16 unseen sites: BNT → BNT + λ + μ", big_size=30)
    stat(s, x0, 2.5, 3.6, f3(lso_p.d_auroc, True),
         f"gain per site [{f3(lso_p.d_auroc_ci_lo, True)}, {f3(lso_p.d_auroc_ci_hi, True)}]; better on "
         f"{int(lso_p.d_auroc_sites_won)} of {int(lso_p.n_sites)} sites (Wilcoxon {pfmt(lso_p.d_auroc_wilcoxon_p)})",
         color=ORANGE, big_size=30, h=1.45)
    stat(s, x0, 3.95, 3.6, f"{lso_b.auroc_drop_unseen_site:+.3f}",
         "BNT: unseen site vs nested CV (cost of a new scanner)", color=MUTED, big_size=30)
    v = verdict(lso_p.d_auroc_ci_lo, lso_p.d_auroc_ci_hi, good="helps", bad="hurts", none="makes no clear difference")
    lr_lso_pair = row(csv("paired_vs_bnt.csv", RES / "lso/summary"), variant="logreg")
    lr_txt = (f" A linear model transfers better: logistic regression loses only {abs(lso_lr.auroc_drop_unseen_site):.3f} "
              f"and beats BNT on {int(lr_lso_pair.d_auroc_sites_won)} of {int(lr_lso_pair.n_sites)} "
              f"unseen sites ({lso_lr.auroc_mean:.3f} vs {lso_b.auroc_mean:.3f})."
              if lso_lr is not None and lr_lso_pair is not None else "")
    meaning(s, M, 5.65, W - 2 * M, 1.25,
            f"on new scanners the prior {v} (Δ AUROC {ci_txt(lso_p.d_auroc, lso_p.d_auroc_ci_lo, lso_p.d_auroc_ci_hi)})."
            f" A new scanner costs BNT {abs(lso_b.auroc_drop_unseen_site):.3f} AUROC.{lr_txt}")
else:
    pending(s, 9.1, 1.3, W - M - 9.1, 4.1, "Numbers")
footer(s, "Task 4 (Polad). 16 physical sites (27–175 people each); 3 training seeds per site; 95 % CI from a subject "
          "bootstrap; Wilcoxon signed-rank test over the 16 sites.")

# ============================================================================= 15. task 5 learning curve
s = new_slide("Task 5: does the prior help most when data is scarce?", weak=3, notes=(
    "Learning curve: 72 to 807 training people, five random draws per size and three seeds per draw, always "
    "tested on the same 202 people. Right panel: gain over BNT at each size with confidence intervals that "
    "account for both the test people and the training draws."))
fig_or_pending(s, "fig6_learning_curve", M, 1.3, 8.6, 3.6, "learning curve and gain over BNT by training size",
               "Learning-curve figure")
if T5 is not None and gain is not None:
    s0, s1 = lc_sizes[0], lc_sizes[-1]
    pr0 = row(LC_PAIR, variant="both", size=s0); pr1 = row(LC_PAIR, variant="both", size=s1)
    x0 = 9.4
    stat(s, x0, 1.3, 3.35, f3(pr0.d_auroc, True),
         f"gain at {s0} people [{f3(pr0.d_auroc_ci_lo, True)}, {f3(pr0.d_auroc_ci_hi, True)}]", color=ORANGE, big_size=30)
    stat(s, x0, 2.5, 3.35, f3(pr1.d_auroc, True),
         f"gain at {s1} people [{f3(pr1.d_auroc_ci_lo, True)}, {f3(pr1.d_auroc_ci_hi, True)}]", color=MUTED, big_size=30)
    stat(s, x0, 3.7, 3.35, f"{lc('bnt', s0):.3f} / {lc('logreg', s0):.3f}" if lc("logreg", s0) else f"{lc('bnt', s0):.3f}",
         f"AUROC at {s0} people: BNT / logistic regression", color=BLUE, big_size=30)
    v = verdict(gain.diff_auroc_ci_lo, gain.diff_auroc_ci_hi, good="does help more with little data",
                bad="helps less with little data", none="does not help more with little data")
    meaning(s, M, 5.15, W - 2 * M, 1.75,
            f"the prior {v}: gain at {s0} minus gain at {s1} = "
            f"{ci_txt(gain.diff_auroc, gain.diff_auroc_ci_lo, gain.diff_auroc_ci_hi)}. "
            f"BNT goes from {lc('bnt', s0):.3f} ({s0} people) to {lc('bnt', s1):.3f} ({s1} people); logistic regression "
            f"from {lc('logreg', s0):.3f} to {lc('logreg', s1):.3f}, above BNT from {lc_sizes[1]} people on.")
else:
    pending(s, 9.4, 1.3, W - M - 9.4, 3.6, "Numbers")
footer(s, "Task 5 (Polad). 5 training sizes × 5 random draws × 3 seeds (deep models); fixed 202-person test set; CI "
          "resamples test people and draws.")

# ============================================================================= 16. priors vs size
s = new_slide("Task 6: λ and μ versus the amount of training data", weak=[5, 3], notes=(
    "Learned values of the BNT plus lambda plus mu model from the learning-curve runs, mean of the four heads, by "
    "layer. This shows whether the model leans on the hints more when it has little data."))
fig_or_pending(s, "fig7_priors_vs_size", M, 1.3, 8.4, 3.7, "learned lambda and mu versus training size",
               "Priors-vs-size figure")
pri_both = None if LC_PRI is None else LC_PRI[LC_PRI.variant == "both"]
if pri_both is not None and len(pri_both):
    sz = sorted(pri_both["size"].unique())
    g = lambda p, L, n: float(pri_both[(pri_both.param == p) & (pri_both.layer == L) & (pri_both["size"] == n)]["mean"].iloc[0])  # noqa: E731
    x0 = 9.25
    stat(s, x0, 1.3, 3.5, f"{g('lambda', 0, sz[0]):+.2f} → {g('lambda', 0, sz[-1]):+.2f}",
         f"λ, layer 0: {sz[0]} → {sz[-1]} people", color=AQUA, big_size=30)
    stat(s, x0, 2.5, 3.5, f"{g('mu', 0, sz[0]):+.2f} → {g('mu', 0, sz[-1]):+.2f}",
         f"μ, layer 0: {sz[0]} → {sz[-1]} people", color=YELLOW, big_size=30)
    grows = abs(g("lambda", 0, sz[-1])) > abs(g("lambda", 0, sz[0]))
    meaning(s, M, 5.3, W - 2 * M, 1.55,
            (f"the hints are learned more strongly with more data. With {sz[0]} people μ is only "
             f"{g('mu', 0, sz[0]):+.2f}: when data is scarce the model cannot yet learn how to use the network hint, "
             "which is exactly when it was supposed to help." if grows else
             "the hints are used as much or more with little data, as the hypothesis expected."))
else:
    pending(s, 9.25, 1.3, W - M - 9.25, 3.7, "Numbers")
footer(s, "Task 6 (Polad). BNT + λ + μ, learning-curve runs; mean over the 4 heads of a layer, ± SD over runs.")

# ============================================================================= 17. scorecard: weakness by weakness
s = new_slide("What we improved, weakness by weakness", notes=(
    "One row per BNT weakness: what we did about it and whether it improved. Two improvements are certain "
    "whatever the accuracy numbers say: BNT is now judged fairly (50 folds with confidence intervals instead of "
    "one lucky split), and its attention now has 16 readable numbers that say what it does. For accuracy, little "
    "data and new scanners we call it improved only when the 95 percent confidence interval of the gain is above zero."))


def chip(slide, x, y, label, color):
    c = rect(slide, x, y, 1.75, 0.5, fill=color)
    tf = c.text_frame; tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.size, r.font.bold, r.font.name = Pt(14), True, BODY
    r.font.color.rgb = rgb(WHITE)


def judge(lo, hi):
    v = verdict(lo, hi)
    return {"better": ("Improved", GOOD), "worse": ("Worse", BAD)}.get(v, ("No gain", NEUTRAL))


score = []
if T6 is not None and b1 is not None and lr is not None:
    score.append((1, "Fixed", GOOD,
                  f"BNT's own split ranks {rank} of {n_splits} (others {rnd.min():.2f}–{rnd.max():.2f}). Now 50 folds "
                  f"with CIs: BNT {b1.auroc_mean:.3f}, logistic regression {lr.auroc_mean:.3f} (tasks 1, 3)"))
if bb is not None:
    a, c = judge(bb.d_auroc_ci_lo, bb.d_auroc_ci_hi)
    score.append((2, a, c, f"hints added with 16 numbers (task 2); accuracy Δ AUROC "
                           f"{ci_txt(bb.d_auroc, bb.d_auroc_ci_lo, bb.d_auroc_ci_hi)} on 50 folds (task 3)"))
if gain is not None:
    pr0 = row(LC_PAIR, variant="both", size=lc_sizes[0])
    a, c = judge(pr0.d_auroc_ci_lo, pr0.d_auroc_ci_hi)
    score.append((3, a, c, f"gain at {lc_sizes[0]} people {ci_txt(pr0.d_auroc, pr0.d_auroc_ci_lo, pr0.d_auroc_ci_hi)}; "
                           f"gain at {lc_sizes[0]} − gain at {lc_sizes[-1]}: {f3(gain.diff_auroc, True)} (task 5)"))
else:
    score.append((3, "pending", PEND_INK, "learning curve (task 5)"))
if lso_p is not None:
    a, c = judge(lso_p.d_auroc_ci_lo, lso_p.d_auroc_ci_hi)
    score.append((4, a, c, f"Δ AUROC {ci_txt(lso_p.d_auroc, lso_p.d_auroc_ci_lo, lso_p.d_auroc_ci_hi)} over "
                           f"{int(lso_p.n_sites)} unseen sites; better on {int(lso_p.d_auroc_sites_won)} (task 4)"))
else:
    score.append((4, "pending", PEND_INK, "leave-site-out (task 4)"))
if lam0 is not None:
    score.append((5, "Improved", GOOD,
                  f"16 readable numbers: λ {lam0['mean']:+.2f} (look away from strongest links), μ {mu0['mean']:+.2f} "
                  f"(look within network), same sign in ≥ {min(1 - lam0.frac_folds_pos, mu0.frac_folds_pos):.0%} of folds"
                  + (f"; both off: Δ AUROC {f3(ko_nested['no_lambda_mu'].d_auroc, True)}"
                     if ko_nested and "no_lambda_mu" in ko_nested else "") + " (task 6)"))
for i, (k, a, c, e) in enumerate(score):
    y = 1.35 + i * 1.02
    rect(s, M, y, W - 2 * M, 0.92, fill=CARD if i % 2 == 0 else WHITE, line=LINE)
    circle(s, M + 0.15, y + 0.17, 0.58, f"W{k}", fill=ORANGE, size=15)
    text(s, M + 0.9, y + 0.2, 3.95, 0.5, WEAK[k], size=15, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    chip(s, M + 4.9, y + 0.21, a, c)
    text(s, M + 6.8, y + 0.05, W - 2 * M - 6.95, 0.82, e, size=13, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
text(s, M, 6.5, W - 2 * M, 0.55, "W1 and W5 improve how BNT is tested and read. W2–W4 are about accuracy: "
     "“Improved” only when the 95 % confidence interval of the gain is above zero.", size=12, color=MUTED)

# ============================================================================= 18. what it means
s = new_slide("What we improved, and what it means", notes=(
    "Summary, honest either way. Two things are clearly better than in the BNT paper: the evaluation and the "
    "readability of the attention. Whether the hints also raise accuracy is answered by the numbers, and a negative "
    "answer is still a finding about BNT."))
pts = [("W1 fixed: an honest benchmark for BNT",
        (f"The paper's 80.2 rests on one favourable split (rank {rank} of 21). On 50 folds with CIs BNT scores "
         f"{b1.auroc_mean:.3f}, no better than logistic regression ({lr.auroc_mean:.3f}); any gain can now be measured "
         "fairly.") if (b1 is not None and T6 is not None) else ""),
       ("W2 addressed: brain knowledge inside attention",
        "λ·FC + μ·[same network] inside the softmax: 16 numbers, a few lines of code, starts as plain BNT and "
        "learns how much to use each hint."),
       ("W5 improved: attention you can read",
        "The 16 numbers say what attention does: away from the strongest links (λ < 0), toward the same network "
        "(μ > 0), in nearly every fold."
        + (f" Switching both off changes AUROC by {f3(ko_nested['no_lambda_mu'].d_auroc, True)}: they reshape attention, "
           "but the decision does not depend on them." if ko_nested and "no_lambda_mu" in ko_nested else "")),
       ("W2–W4, the honest result on accuracy",
        "The hints do not raise accuracy at full data"
        + ("" if gain is None else (", do not help more with little data" if gain.diff_auroc_ci_lo <= 0 else ", but do help more with little data"))
        + ("" if lso_p is None else (", and do not improve transfer to new sites" if lso_p.d_auroc_ci_lo <= 0 else ", and improve transfer to new sites"))
        + ". On ABIDE, BNT's limit is not missing prior knowledge: that information is already in its input"
        + (f"; on new scanners a linear model even beats it ({lso_lr.auroc_mean:.3f} vs {lso_b.auroc_mean:.3f})."
           if lso_lr is not None and lso_b is not None else "."))]
for i, (t, d) in enumerate(pts):
    y = 1.4 + i * 1.32
    circle(s, M, y + 0.1, 0.62, str(i + 1), fill=ORANGE if i == 3 else TEAL)
    text(s, M + 0.9, y, W - 2 * M - 0.9, 0.45, t, size=18, bold=True, color=NAVY)
    text(s, M + 0.9, y + 0.43, W - 2 * M - 0.9, 0.85, d, size=14.5)
text(s, M, 6.75, W - 2 * M, 0.4, "Limitations: one atlas (CC200) and one network assignment; fixed 200 epochs at every "
     "size; one dataset.", size=12.5, color=MUTED)

# ============================================================================= 19. conclusion
s = new_slide(dark=True, notes="Closing message and next steps.")
text(s, M, 1.0, W - 2 * M, 0.9, "Take-home message", size=40, font=HEAD, bold=True, color=WHITE)
concl = []
if T6 is not None and b1 is not None:
    concl.append(f"Improved: BNT is now judged fairly. Its 80.2 rests on a lucky split; 50-fold CV gives "
                 f"{b1.auroc_mean:.3f}, on par with logistic regression.")
if lam0 is not None:
    concl.append(f"Improved: attention is readable. BNT learns λ {lam0['mean']:+.2f}, μ {mu0['mean']:+.2f} "
                 "(away from strongest links, toward the same network).")
if bb is not None:
    concl.append(f"Accuracy at full data: no gain (Δ AUROC {f3(bb.d_auroc, True)}).")
if gain is not None:
    concl.append("With little data the prior " + verdict(gain.diff_auroc_ci_lo, gain.diff_auroc_ci_hi,
                 good="helps more", bad="helps less", none="does not help more")
                 + f" (gain at {lc_sizes[0]} − gain at {lc_sizes[-1]}: {f3(gain.diff_auroc, True)}).")
if lso_p is not None:
    concl.append("On unseen scanners the prior " + verdict(lso_p.d_auroc_ci_lo, lso_p.d_auroc_ci_hi,
                 good="helps", bad="hurts", none="makes no clear difference")
                 + f" (Δ AUROC {f3(lso_p.d_auroc, True)} over {int(lso_p.n_sites)} sites)"
                 + (f"; logistic regression transfers better ({lso_lr.auroc_mean:.3f} vs {lso_b.auroc_mean:.3f})."
                    if lso_lr is not None else "."))
concl.append("Next: other atlases and network definitions, other datasets (ABCD).")
text(s, M, 1.95, W - 2 * M, 4.3, concl, size=18, color="CADCFC", space_after=11)
text(s, M, 6.4, W - 2 * M, 0.6, "Thank you — questions?", size=26, bold=True, color=WHITE)

# ============================================================================= appendix A: settings
s = new_slide("Appendix: every task at a glance", notes="Input, parameters, output and key result of each task.")
ap_rows = [("Task", "Input", "Parameters", "Output", "Key result"),
           ("1 Reproduce (H)", "BNT split + 20 other splits", "BNT defaults, 706 / 303", "test AUROC per split",
            f"{own:.3f} vs 0.802; rank {rank}/21" if T6 is not None else "—"),
           ("2 Prior code (H)", "BNT source", "λ, μ per layer × head, init 0", "PriorBNT + unit tests",
            "λ = μ = 0 equals BNT"),
           ("3 Benchmark (H)", "50 nested-CV folds", "6 models, 200 epochs", "AUROC, acc, paired Δ",
            f"Δ {f3(bb.d_auroc, True)}" if bb is not None else "—"),
           ("4 Leave-site-out (P)", "16 sites", "BNT, BNT+λ+μ ×3 seeds, LR", "AUROC per site, Δ",
            f"Δ {f3(lso_p.d_auroc, True)}" if lso_p is not None else "pending"),
           ("5 Learning curve (P)", "72 … 807 people, 202 test", "6 models, 5 draws × 3 seeds", "AUROC vs size, Δ",
            f"gain diff {f3(gain.diff_auroc, True)}" if gain is not None else "pending"),
           ("6 λ / μ analysis (P)", "all prior runs", "switch-off at test time", "tables, 7 figures",
            f"λ {lam0['mean']:+.2f}, μ {mu0['mean']:+.2f} (layer 0)" if lam0 is not None else "—")]
tbl = s.shapes.add_table(len(ap_rows), 5, Inches(M), Inches(1.45), Inches(W - 2 * M), Inches(3.6)).table
widths = [2.3, 2.6, 2.7, 2.2, 2.33]
for c_i, wv in enumerate(widths):
    tbl.columns[c_i].width = Inches(wv)
for r_i, vals in enumerate(ap_rows):
    for c_i, v in enumerate(vals):
        cell = tbl.cell(r_i, c_i)
        cell.text = v
        para = cell.text_frame.paragraphs[0]
        para.runs[0].font.size = Pt(12.5); para.runs[0].font.name = BODY
        para.runs[0].font.bold = r_i == 0 or c_i == 0
        para.runs[0].font.color.rgb = rgb(WHITE if r_i == 0 else INK)
        cell.fill.solid(); cell.fill.fore_color.rgb = rgb(NAVY if r_i == 0 else (CARD if r_i % 2 else WHITE))
text(s, M, 5.5, W - 2 * M, 0.5, "H = Huseyin, P = Polad. All code and fold files: /data/users4/pyunisov1/abide "
     "(tasks 4–6) and Huseyin's share (tasks 1–3).", size=12, color=MUTED)

# ============================================================================= appendix B: reproducibility
s = new_slide("Appendix: reproducibility checks", notes=(
    "Our environment uses PyTorch 2.1, Huseyin's an older version. Three compatibility problems in BNT's code had "
    "to be fixed; the parameter counts now match his exactly and the retrained model is compared fold by fold."))
repro = "pending"
nested_dir = RES / "nested/both/s0"
if not args.draft and nested_dir.exists():
    try:
        ours = {json.load(open(p))["fold_id"]: json.load(open(p))["metrics"]["auroc"] for p in nested_dir.glob("fold_*.json")}
        hus = {i: json.load(open(HUSEYIN_RESULTS / f"main/both/fold_{i:02d}.json"))["metrics"]["auroc"] for i in ours}
        d = [abs(ours[i] - hus[i]) for i in ours]
        repro = (f"{len(d)} folds: mean AUROC {sum(ours.values()) / len(d):.3f} (ours) vs "
                 f"{sum(hus.values()) / len(d):.3f} (Huseyin); per-fold |difference| mean {sum(d) / len(d):.4f}, "
                 f"max {max(d):.4f}")
    except OSError:
        pass
fixes = [[("1  ", {"bold": True, "color": TEAL}), ("PyTorch ≥ 2.1 added a ", {}), ("bias", {"italic": True}),
          (" argument before ", {}), ("device", {"italic": True}),
          (" — BNT's positional call silently built attention layers without biases. Fixed with keyword arguments; "
           "parameter counts now equal Huseyin's (3,980,890 BNT / 3,980,906 BNT + λ + μ) and are checked before "
           "every run.", {})],
         [("2  ", {"bold": True, "color": TEAL}), ("BNT's attention override now accepts PyTorch 2's ", {}),
          ("is_causal", {"italic": True}), (" argument (always False here).", {})],
         [("3  ", {"bold": True, "color": TEAL}), ("Test predictions use PyTorch's standard attention path (the fused "
          "inference kernel returned NaN with the 3-D prior mask).", {})],
         [("Check  ", {"bold": True, "color": ORANGE}), ("BNT + λ + μ retrained with Huseyin's seeds: " + repro, {})]]
rect(s, M, 1.45, W - 2 * M, 3.6)
text(s, M + 0.3, 1.6, W - 2 * M - 0.6, 3.4, fixes, size=15, space_after=14)

# ============================================================================= save + text-fit check
OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"wrote {OUT} ({len(prs.slides)} slides)")

problems = []
for tb, sn in TEXTBOXES:
    need = needed_height(tb)
    if need > tb.height / 914400 + 0.02:
        problems.append(f"slide {sn}: '{tb.text_frame.text[:50]}…' needs {need:.2f} in, box {tb.height / 914400:.2f} in")
print("\n".join(problems) if problems else "text fit: no overflow found")
