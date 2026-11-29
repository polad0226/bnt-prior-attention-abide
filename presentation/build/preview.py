# -*- coding: utf-8 -*-
"""Rough PNG preview of every slide (no LibreOffice on the cluster): shapes, pictures, tables and wrapped
text drawn with DejaVu (a bit wider than Calibri, so real text fits at least as well as shown).
  PYTHONPATH=Report/build/pylib .venv/bin/python Report/build/preview.py deck.pptx outdir [slide numbers]"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "pylib"))
from PIL import Image, ImageDraw, ImageFont          # noqa: E402
from pptx import Presentation                        # noqa: E402
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE  # noqa: E402

DPI = 110
EMU = 914400


def px(v):
    return int(round(v / EMU * DPI))


FONTS = {}


def fnt(size, bold):
    k = (round(size, 1), bold)
    if k not in FONTS:
        f = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        FONTS[k] = ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{f}", max(6, int(size * DPI / 72 * 0.92)))
    return FONTS[k]


def color_of(fill, default=None):
    try:
        if fill.type == 1:   # solid
            return "#" + str(fill.fore_color.rgb)
    except Exception:
        pass
    return default


def draw_text(d, tf, x, y, w, h):
    yy = y + px(0.03 * EMU)
    anchor = tf.vertical_anchor
    lines = []
    for par in tf.paragraphs:
        runs = [r for r in par.runs if r.text]
        if not runs:
            continue
        size = max((r.font.size.pt if r.font.size else 18) for r in runs)
        bold = any(r.font.bold for r in runs)
        col = "#" + str(runs[0].font.color.rgb) if runs[0].font.color and runs[0].font.color.type else "#000000"
        f = fnt(size, bold)
        txt = "".join(r.text for r in runs)
        for chunk in txt.split("\n"):
            cur = ""
            for wd in chunk.split(" "):
                trial = (cur + " " + wd).strip()
                if d.textlength(trial, font=f) > w - 10 and cur:
                    lines.append((cur, f, col, size, par.alignment)); cur = wd
                else:
                    cur = trial
            lines.append((cur, f, col, size, par.alignment))
        sa = par.space_after.pt if par.space_after else 0
        lines.append(("", None, None, sa / 1.2, None))
    total = sum(s * 1.2 / 72 * DPI for _, _, _, s, _ in lines)
    if anchor is not None and int(anchor) == 3:     # middle
        yy = y + (h - total) / 2
    for t, f, col, size, al in lines:
        if f is not None:
            tw = d.textlength(t, font=f)
            xx = x + 5 if al is None or int(al) == 1 else (x + (w - tw) / 2 if int(al) == 2 else x + w - tw - 5)
            d.text((xx, yy), t, font=f, fill=col)
        yy += size * 1.2 / 72 * DPI


def render(prs, slide, path):
    W, H = px(prs.slide_width), px(prs.slide_height)
    bg = color_of(slide.background.fill, "#FFFFFF") if slide.background.fill.type else "#FFFFFF"
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    for sh in slide.shapes:
        x, y, w, h = px(sh.left), px(sh.top), px(sh.width), px(sh.height)
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            im = Image.open(io.BytesIO(sh.image.blob)).convert("RGBA").resize((max(w, 1), max(h, 1)))
            img.paste(im, (x, y), im)
            continue
        if sh.has_table if hasattr(sh, "has_table") else False:
            tbl = sh.table
            cy = y
            for r in tbl.rows:
                cx = x; rh = px(r.height)
                for ci, c in enumerate(r.cells):
                    cw = px(tbl.columns[ci].width)
                    d.rectangle([cx, cy, cx + cw, cy + rh], fill=color_of(c.fill, "#FFFFFF"), outline="#D5DAE3")
                    draw_text(d, c.text_frame, cx, cy, cw, rh)
                    cx += cw
                cy += rh
            continue
        if sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
            fc = color_of(sh.fill)
            lc = None
            try:
                lc = "#" + str(sh.line.color.rgb) if sh.line.fill.type == 1 else None
            except Exception:
                pass
            if sh.auto_shape_type == MSO_SHAPE.OVAL:
                d.ellipse([x, y, x + w, y + h], fill=fc, outline=lc)
            elif sh.auto_shape_type == MSO_SHAPE.RIGHT_ARROW:
                d.polygon([(x, y + h * .3), (x + w * .55, y + h * .3), (x + w * .55, y), (x + w, y + h / 2),
                           (x + w * .55, y + h), (x + w * .55, y + h * .7), (x, y + h * .7)], fill=fc)
            else:
                d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=fc, outline=lc)
        if sh.has_text_frame and sh.text_frame.text.strip():
            draw_text(d, sh.text_frame, x, y, w, h)
    img.save(path)


if __name__ == "__main__":
    deck, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    want = {int(a) for a in sys.argv[3:]}
    prs = Presentation(deck)
    for i, s in enumerate(prs.slides, 1):
        if want and i not in want:
            continue
        render(prs, s, out / f"slide-{i:02d}.png")
    print("rendered", out)
