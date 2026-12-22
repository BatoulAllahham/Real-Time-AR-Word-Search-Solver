"""
T3 experiment: evaluate the LetterReader.

    python expirements/t3_eval_reader.py

1. Synthetic test set - fonts NOT used to build the templates (fair test),
   every letter under several degradations:
       clean | gaussian blur | motion blur | noise | low-res (far away) | small tilt
2. Font experiment - the final reader with the 8 sans-serif templates only
   vs. with all 12 templates (+ Times New Roman, + Courier New).
   Ablation - the same test with:
       ncc                      plain template matching
       ncc+holes                + number-of-holes feature
       ncc+holes+aspect         + aspect-ratio feature
       ncc+rerank               only the discriminative re-ranking
       ncc+holes+aspect+rerank  everything (the final reader)
3. Real images with hand-made ground truth:
       Images/example_1, example_2, puzzle   (always)
       data/photos/NAME.jpg|png  +  data/ground_truth/NAME.txt   (your own photos)
   Ground truth = the letters of the grid, one row per line, upright.

Outputs (results/t3/):
    eval.json             accuracy per method / condition / font, top confusions
    confusion.csv         26x26 confusion matrix of the final reader (rows = truth)
    confusion.png         the same as a heatmap
    errors.png            gallery of misread cells with their top-3 candidates
"""

import json
import os
import sys
import tempfile
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from ar_wordsearch.grid import CELL_PX, detect_grid                       # noqa: E402
from ar_wordsearch.letters import ALPHABET, LetterReader, extract_glyph, extract_grid_glyphs  # noqa: E402
from ar_wordsearch.preprocess import add_gaussian_noise, create_motion_blur_kernel  # noqa: E402
from tools.make_templates import SANS_FONTS, build, find_font, render_cell  # noqa: E402

OUT = os.path.join("results", "t3")
# fonts used ONLY for testing - none of them is in the templates (fair test)
TEST_FONTS = ["ARIALNB.TTF", "trebucbd.ttf", "segoeui.ttf", "framd.ttf", "corbelb.ttf",   # sans-serif
              "Candarab.ttf",
              "consolab.ttf", "lucon.ttf",                                             # monospace
              "georgia.ttf", "georgiab.ttf", "cambriab.ttf"]                           # serif
# font experiment: templates from the 8 sans-serif fonts only, built into a
# temporary file when the experiment runs (nothing extra is kept in the project)
SANS_ONLY = os.path.join(tempfile.gettempdir(), "t3_letters_sans_only.npz")
PHOTO_DIR = os.path.join("data", "photos")
GT_DIR = os.path.join("data", "ground_truth")
RNG = np.random.default_rng(0)


def discover_real():
    """The example images + every photo in data/photos that has a ground truth."""
    items = [("example_1", "Images/example_1.png"), ("example_2", "Images/example_2.jpg"),
             ("puzzle", "Images/puzzle.png")]
    if os.path.isdir(PHOTO_DIR):
        for f in sorted(os.listdir(PHOTO_DIR)):
            name, ext = os.path.splitext(f)
            if ext.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            if os.path.exists(os.path.join(GT_DIR, name + ".txt")):
                items.append((name, os.path.join(PHOTO_DIR, f)))
            else:
                print(f"  (skipping {f}: no {GT_DIR}/{name}.txt)")
    return items


# ------------------------------------------------------------- degradations
def clean(c):
    return c


def gblur(c):
    return cv2.GaussianBlur(c, (0, 0), 1.8)


def mblur(c):
    k = create_motion_blur_kernel(7, float(RNG.uniform(0, 180)))
    return cv2.filter2D(c, -1, k)


def noise(c):
    return add_gaussian_noise(c, std=25, seed=int(RNG.integers(1 << 30)))


def lowres(c):           # cell only ~14 px in the camera image, upsampled by the warp
    small = cv2.resize(c, (14, 14), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (CELL_PX, CELL_PX), interpolation=cv2.INTER_LINEAR)


def tilt(c):             # residual rotation / shear the warp did not remove
    M = cv2.getRotationMatrix2D((CELL_PX / 2, CELL_PX / 2), float(RNG.uniform(-8, 8)), 1.0)
    M[0, 1] += RNG.uniform(-0.1, 0.1)
    return cv2.warpAffine(c, M, (CELL_PX, CELL_PX), borderValue=255)


CONDITIONS = {"clean": clean, "gauss_blur": gblur, "motion_blur": mblur,
              "noise": noise, "low_res": lowres, "tilt": tilt}
METHODS = {"final, sans-serif templates only": dict(path=SANS_ONLY),
           "ncc": dict(use_holes=False, use_aspect=False, use_rerank=False),
           "ncc+holes": dict(use_holes=True, use_aspect=False, use_rerank=False),
           "ncc+holes+aspect": dict(use_holes=True, use_aspect=True, use_rerank=False),
           "ncc+rerank": dict(use_holes=False, use_aspect=False, use_rerank=True),
           "ncc+holes+aspect+rerank": dict(use_holes=True, use_aspect=True, use_rerank=True)}


def make_test_set():
    """[(true_letter, font, condition, cell_image)]"""
    items = []
    for f in TEST_FONTS:
        fp = find_font(f)
        for ch in ALPHABET:
            base = cv2.resize(render_cell(ch, fp), (CELL_PX, CELL_PX), interpolation=cv2.INTER_AREA)
            for cname, fn in CONDITIONS.items():
                items.append((ch, f, cname, fn(base)))
    return items


def real_cells():
    """[(true_letter, image_name, cell_image)] from the real images.

    A photo may be warped by T2 in any of the 4 orientations; here we only
    evaluate LETTER reading, so the warped grid is turned upright using the
    ground truth (orientation is tested separately, in tests/ and solve())."""
    reader = LetterReader()
    items = []
    for name, path in discover_real():
        img = cv2.imread(path)
        if img is None:
            print(f"  {name}: cannot read {path} - skipped")
            continue
        g = detect_grid(img)
        if not g.found:
            print(f"  {name}: no grid found ({g.reason}) - skipped")
            continue
        gt = np.array([list(l) for l in open(os.path.join(GT_DIR, name + ".txt")).read().split()])
        R, C = gt.shape
        best = None
        for k in range(4):
            up = np.ascontiguousarray(np.rot90(g.warped, k))
            if (up.shape[0] // CELL_PX, up.shape[1] // CELL_PX) != (R, C):
                continue
            acc = (reader.read_grid(extract_grid_glyphs(up, R, C), R, C).letters == gt).mean()
            if best is None or acc > best[0]:
                best = (acc, up)
        if best is None:
            print(f"  {name}: T2 found {g.n_rows}x{g.n_cols}, ground truth is {R}x{C} - skipped")
            continue
        up = best[1]
        for r in range(R):
            for c in range(C):
                items.append((gt[r, c], name,
                              up[r * CELL_PX:(r + 1) * CELL_PX, c * CELL_PX:(c + 1) * CELL_PX]))
    return items


def predict(reader, glyphs):
    s = reader.score_all(glyphs)[0]                          # (N, 26), upright
    top = np.argsort(-s, axis=1)[:, :3]
    return top, np.take_along_axis(s, top, axis=1)


# ---------------------------------------------------------------- plotting
def plot_confusion(cm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rates = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    off = rates.copy()
    np.fill_diagonal(off, 0)
    fig, ax = plt.subplots(figsize=(9, 8), dpi=120)
    # single-hue sequential scale; the diagonal is shown in text, the colour
    # shows only the ERRORS so small confusions are visible
    im = ax.imshow(off * 100, cmap="Blues", vmin=0, vmax=max(off.max(), 0.05) * 100)
    ax.set_xticks(range(26), list(ALPHABET))
    ax.set_yticks(range(26), list(ALPHABET))
    ax.set_xlabel("predicted letter")
    ax.set_ylabel("true letter")
    ax.set_title("Letter reader confusion on held-out fonts (diagonal = % correct)")
    for i in range(26):
        ax.text(i, i, f"{rates[i, i]*100:.0f}", ha="center", va="center", fontsize=6, color="#555")
        for j in range(26):
            if i != j and off[i, j] >= 0.02:
                ax.text(j, i, f"{off[i, j]*100:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if off[i, j] > 0.6 * off.max() else "#222")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="error rate, % of the true letter (true -> predicted)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def error_gallery(errors, path, n=24):
    tiles = []
    for truth, tag, cell, top, sc in errors[:n]:
        t = cv2.cvtColor(cv2.resize(cell, (96, 96)), cv2.COLOR_GRAY2BGR) if cell.ndim == 2 \
            else cv2.resize(cell, (96, 96))
        t = cv2.copyMakeBorder(t, 0, 58, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, f"true {truth}", (4, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 120, 0), 1)
        for i, (l, s) in enumerate(zip(top, sc)):
            cv2.putText(t, f"{i+1}.{l} {s:.2f}", (4, 124 + 11 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.37, (0, 0, 200) if i == 0 else (60, 60, 60), 1)
        tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(180, 180, 180)))
    if not tiles:
        return
    while len(tiles) % 8:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    cv2.imwrite(path, np.vstack(rows))


# --------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    build(SANS_FONTS, SANS_ONLY)
    synth = make_test_set()
    real = real_cells()
    s_glyphs = [extract_glyph(c) for _, _, _, c in synth]
    r_glyphs = [extract_glyph(c) for _, _, c in real]
    s_true = np.array([ALPHABET.index(t) for t, _, _, _ in synth])
    r_true = np.array([ALPHABET.index(t) for t, _, _ in real])
    conds = np.array([c for _, _, c, _ in synth])
    fonts = np.array([f for _, f, _, _ in synth])
    rnames = np.array([n for _, n, _ in real])
    real_names = list(dict.fromkeys(rnames.tolist()))

    report = {"n_synthetic": len(synth), "n_real": len(real), "test_fonts": TEST_FONTS,
              "methods": {}}
    for mname, kw in METHODS.items():
        reader = LetterReader(**kw)
        top, _ = predict(reader, s_glyphs)
        ok = top[:, 0] == s_true
        rtop, _ = predict(reader, r_glyphs)
        rok = rtop[:, 0] == r_true
        report["methods"][mname] = {
            "synthetic_acc": round(float(ok.mean()), 4),
            "synthetic_top3_acc": round(float((top == s_true[:, None]).any(1).mean()), 4),
            "per_condition": {c: round(float(ok[conds == c].mean()), 4) for c in CONDITIONS},
            "real_acc": {n: round(float(rok[rnames == n].mean()), 4) for n in real_names},
        }
        print(f"{mname:<32} synth={ok.mean():.3f} top3={report['methods'][mname]['synthetic_top3_acc']:.3f} "
              + " ".join(f"{c}={ok[conds == c].mean():.2f}" for c in CONDITIONS)
              + " | real " + " ".join(f"{n}={rok[rnames == n].mean():.3f}" for n in real_names))

    # ---- final reader: confusion matrix + error analysis
    reader = LetterReader()
    top, sc = predict(reader, s_glyphs)
    pred = top[:, 0]
    cm = np.zeros((26, 26), int)
    np.add.at(cm, (s_true, pred), 1)
    np.savetxt(os.path.join(OUT, "confusion.csv"), cm, fmt="%d", delimiter=",",
               header=",".join(ALPHABET), comments="")
    plot_confusion(cm, os.path.join(OUT, "confusion.png"))

    pairs = Counter()
    for t, p in zip(s_true, pred):
        if t != p:
            pairs[f"{ALPHABET[t]}->{ALPHABET[p]}"] += 1
    report["top_confusions"] = pairs.most_common(15)
    report["per_font_acc"] = {f: round(float((pred == s_true)[fonts == f].mean()), 4)
                              for f in TEST_FONTS}
    print("top confusions:", pairs.most_common(10))
    print("per font:", report["per_font_acc"])

    # error gallery: real-image errors first, then synthetic
    errors = []
    rtop, rsc = predict(reader, r_glyphs)
    for i in np.nonzero(rtop[:, 0] != r_true)[0]:
        errors.append((real[i][0], real[i][1], real[i][2],
                       [ALPHABET[j] for j in rtop[i]], rsc[i]))
    for i in np.nonzero(pred != s_true)[0][::5]:
        errors.append((synth[i][0], f"{synth[i][1]}/{synth[i][2]}", synth[i][3],
                       [ALPHABET[j] for j in top[i]], sc[i]))
    error_gallery(errors, os.path.join(OUT, "errors.png"))
    report["real_errors"] = [{"image": e[1], "true": e[0], "top3": e[3],
                              "scores": [round(float(x), 3) for x in e[4]]}
                             for e in errors if e[1] in real_names]

    with open(os.path.join(OUT, "eval.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("saved results/t3/{eval.json, confusion.csv, confusion.png, errors.png}")


if __name__ == "__main__":
    main()
