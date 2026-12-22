"""
Generate the A-Z letter templates used by the T3 LetterReader.

Run once (offline):   python tools/make_templates.py
Output:               ar_wordsearch/templates/letters.npz

Each letter is rendered (dark on white, like a printed puzzle cell) in several
fonts, then pushed through *exactly the same* `extract_glyph` normalisation the
reader applies to camera cells. Because templates and camera cells go through
the same pipeline, matching compares like with like.

PIL is used here only to *draw* text into an image (we need some way to render
a .ttf font). It does not recognise anything; at runtime the reader only uses
OpenCV + NumPy and the saved .npz file.
"""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ar_wordsearch.letters import ALPHABET, GLYPH, extract_glyph  # noqa: E402

# Sans-serif fonts (no "feet"): most word-search puzzles are printed in these.
SANS_FONTS = [
    "arial.ttf", "arialbd.ttf",
    "verdana.ttf", "verdanab.ttf",
    "tahoma.ttf", "tahomabd.ttf",
    "calibri.ttf", "calibrib.ttf",
]
# A serif font (Times New Roman) and a monospace font (Courier New), so the
# reader also knows letters with "feet" and typewriter-style letters.
EXTRA_FONTS = [
    "times.ttf", "timesbd.ttf",
    "cour.ttf", "courbd.ttf",
]
TEMPLATE_FONTS = SANS_FONTS + EXTRA_FONTS

FONT_DIRS = [
    r"C:\Windows\Fonts",
    "/usr/share/fonts/truetype/msttcorefonts",
    "/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
]

CELL = 96          # render size of one synthetic cell
LETTER_FRAC = 0.55  # letter cap-height as a fraction of the cell (like the examples)


def find_font(name):
    for d in FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"font {name} not found in {FONT_DIRS}")


def render_cell(letter, font_path, cell=CELL, letter_frac=LETTER_FRAC):
    """Render one letter centred in a white square cell; returns a uint8 gray image."""
    font = ImageFont.truetype(font_path, size=int(cell * letter_frac / 0.72))
    img = Image.new("L", (cell, cell), 255)
    draw = ImageDraw.Draw(img)
    draw.text((cell / 2, cell / 2), letter, fill=0, font=font, anchor="mm")
    return np.array(img)


def build(font_names, out=None):
    """Render A-Z in every font of `font_names` and save them to `out`
    (default: ar_wordsearch/templates/letters.npz, the file the reader uses)."""
    fonts = [find_font(f) for f in font_names]
    F, L = len(fonts), len(ALPHABET)
    glyphs = np.zeros((F, L, GLYPH, GLYPH), np.uint8)
    holes = np.zeros((F, L), np.int32)
    aspect = np.zeros((F, L), np.float32)

    for fi, fp in enumerate(fonts):
        for li, ch in enumerate(ALPHABET):
            g = extract_glyph(render_cell(ch, fp))
            if g.image is None:
                raise RuntimeError(f"empty template for {ch} in {fp}")
            glyphs[fi, li] = np.round(g.image * 255).astype(np.uint8)
            holes[fi, li] = g.holes
            aspect[fi, li] = g.aspect

    if out is None:
        out = os.path.join(ROOT, "ar_wordsearch", "templates", "letters.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, glyphs=glyphs, holes=holes, aspect=aspect,
                        fonts=np.array(font_names))
    print(f"saved {F} fonts x {L} letters -> {os.path.basename(out)}")


def main():
    build(TEMPLATE_FONTS)


if __name__ == "__main__":
    main()
