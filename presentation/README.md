# Presentation

**[ABIDE_presentation.pptx](ABIDE_presentation.pptx)** (24 slides): goal, data, method with formulas, then each task framed as a fix for one BNT weakness (W1–W5), the results, and a scorecard.

The deck is generated from the tables and figures in [`../final_results`](../final_results), so it always shows the real numbers.

| File | Does |
|---|---|
| `build_deck.sh` | runs the two scripts below |
| `build/make_visuals.py` | draws the formula and schematic images in `figures/` (matplotlib) |
| `build/build_deck.py` | builds the .pptx (python-pptx) |
| `build/preview.py` | rough PNG preview of each slide (no LibreOffice needed) |

To rebuild: `pip install python-pptx==1.0.2 pillow matplotlib`, then fix the paths at the top of `build_deck.py` / `build_deck.sh` (they point to our cluster folder), and run `bash build_deck.sh`.
