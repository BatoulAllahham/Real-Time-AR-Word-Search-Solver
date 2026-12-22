"""
T3 demo on a single image:  T2 grid detection -> T3 letter reading -> word search.

    python -m ar_wordsearch.solve_image Images/example_2.jpg --words Images/words.txt
    python -m ar_wordsearch.solve_image Images/example_2.jpg --words Images/words.txt --rotate 90 --show

Prints the letter matrix, the 5 least-confident cells with their top-3, and the
result of every word. --save writes the warped grid with a line over every
found word (dashed = "found with doubt"). --rotate turns the input image first,
to demonstrate that the orientation is recovered from the number of found words.
"""

import argparse
import time

import cv2
import numpy as np

from .grid import detect_grid
from .letters import LetterReader, extract_grid_glyphs
from .search import load_words, solve

COLORS = [(66, 135, 245), (52, 199, 89), (255, 149, 0), (175, 82, 222), (255, 59, 48),
          (0, 199, 190), (255, 204, 0), (162, 132, 94), (90, 200, 250), (255, 45, 85)]


def draw_on_warped(grid_res, result):
    """Quick check drawing in the warped (top-down) grid. The real AR drawing is T5."""
    img = grid_res.warped.copy()
    overlay = img.copy()
    for i, m in enumerate(result.matches):
        if not m.found:
            continue
        p0 = tuple(int(v) for v in grid_res.cell(*m.cells[0]).center_warp)
        p1 = tuple(int(v) for v in grid_res.cell(*m.cells[-1]).center_warp)
        color = COLORS[i % len(COLORS)][::-1]                # RGB -> BGR
        cv2.line(overlay, p0, p1, color, 30, cv2.LINE_AA)
        if m.status == "uncertain":                          # mark doubtful words
            cv2.circle(img, p0, 18, color, 3, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.45, img, 0.55, 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--words", required=True)
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="rotate the input image (CCW) before solving")
    ap.add_argument("--save", default=None, help="save the annotated warped grid here")
    ap.add_argument("--show", action="store_true", help="show the annotated grid in a window")
    ap.add_argument("--verbose", action="store_true",
                    help="print which search step (exact / tolerant) decided each word")
    args = ap.parse_args(argv)

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    if args.rotate:
        img = np.ascontiguousarray(np.rot90(img, args.rotate // 90))

    words = load_words(args.words)
    reader = LetterReader()

    t0 = time.perf_counter()
    g = detect_grid(img)
    t1 = time.perf_counter()
    if not g.found:
        raise SystemExit(f"no grid: {g.reason}")
    glyphs = extract_grid_glyphs(g.warped, g.n_rows, g.n_cols)
    res = solve(reader, glyphs, g.n_rows, g.n_cols, words, verbose=args.verbose)
    t2 = time.perf_counter()

    print(f"grid {g.n_rows}x{g.n_cols} | T2 {1000*(t1-t0):.0f} ms | T3 {1000*(t2-t1):.0f} ms")
    print(f"words found per rotation: {res.found_per_rotation} -> chosen rotation "
          f"{res.rotation * 90} deg\n")
    print(res.grid, "\n")
    print("least confident cells (reading frame): ")
    for r, c, cands in res.grid.lowest_confidence(5):
        print(f"  ({r},{c})  " + "  ".join(f"{l} {s:.2f}" for l, s in cands))
    print()
    for m in res.matches:
        print(" ", m)

    if args.save or args.show:
        out = draw_on_warped(g, res)
        if args.save:
            cv2.imwrite(args.save, out)
        if args.show:
            cv2.imshow("T3 result (warped grid)", out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
