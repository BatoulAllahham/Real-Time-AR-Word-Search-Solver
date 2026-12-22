"""
T3 - Letter Recognition (classical template matching, no ML).

Pipeline for one cell (input: a square cell cropped from the T2 warped grid):
    1. Gray -> crop an inner margin (drops grid lines / neighbour ink).
    2. Otsu threshold (inverse: ink = 255). If the "ink" covers too much of the
       cell (e.g. a coloured highlight band), re-run Otsu on the dark pixels only
       (two-level Otsu) so only the letter itself survives.
    3. Connected Components: keep the components that reach the cell centre,
       drop specks and thin border strips (grid lines).
    4. Normalise size + position: crop the ink bounding box, pad it to a square
       (keeps the aspect ratio, so "I" stays thin), resize to GLYPH x GLYPH,
       slight Gaussian blur so 1-2 px misalignments cost little.
    5. Template matching = Normalised Cross-Correlation (TM_CCOEFF_NORMED) with
       26 letters x 12 fonts. Score of a letter = best score over its fonts.
       The match is searched over +-1 px shifts (a tiny matchTemplate window).
    6. Second features for look-alike letters: number of holes (topology:
       B=2, A/D/O/P/Q/R=1, others 0) and aspect ratio of the ink box. A mismatch
       subtracts a penalty from the NCC score.
    7. Discriminative re-ranking: when the top-2 letters are close (O/Q, D/O,
       M/N ...), compare the glyph with both again ONLY on the pixels where those
       two templates differ (for O/Q: the tail). Masks come from the templates.
    8. Return the best letter, its confidence, and the top-3 candidates.

Measured effect of 6+7 (expirements/t3_eval_reader.py, held-out fonts):
plain NCC 94.8% -> NCC+holes+aspect+re-rank 96.2%; holes alone do not help
(blur opens/closes holes), they help only together with the re-ranking.

Template matching is done two ways that give the same numbers:
  - `ncc_cv2`  : cv2.matchTemplate(TM_CCOEFF_NORMED) + minMaxLoc, one call per
                 template (used by read_cell, one cell at a time);
  - `ncc_fast` : the same formula for all cells x all templates as one matrix
                 product (used for the whole grid: a 12x12 grid would need
                 ~180,000 matchTemplate calls). tests/test_letters.py checks
                 that both give the same scores.

Grid orientation (0/90/180/270): the templates are stored rotated 4 ways, so
every cell gets scores for all 4 orientations. See `LetterReader.read_grid`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GLYPH = 32                    # normalised glyph size (pixels)
TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "templates", "letters.npz")

# --- glyph extraction parameters ------------------------------------------
INNER_MARGIN = 0.10           # crop this fraction of the cell on each side
MIN_CONTRAST = 40             # gray range below this -> empty cell
MIN_INK_FRAC = 0.015          # component area >= this * cell area
MAX_INK_FRAC = 0.45           # more ink than this -> background got thresholded
KEEP_REL_AREA = 0.15          # extra components kept if >= this * main component
FRAME_FILL = 0.10             # a component as big as the cell but this empty is the grid frame
HOLE_MIN_FRAC = 0.02          # hole area >= this * ink-bbox area
GLYPH_PAD = 2                 # empty border around the glyph before blurring
BLUR_SIGMA = 1.0

# --- scoring parameters -----------------------------------------------------
SHIFT = 1                     # template matching search window: +-1 px
HOLE_PENALTY = 0.10           # subtracted when hole count differs from template
ASPECT_PENALTY = 0.30         # per unit of |log(aspect ratio)| beyond tolerance
ASPECT_TOL = 0.25             # ~28% aspect-ratio difference is free
RERANK_GAP = 0.10             # re-rank top-2 when their scores are this close
RERANK_WEIGHT = 0.20          # how much the discriminative comparison can move scores


# الحرف بعد التنضيف: صورة 32×32 (الحبر أبيض) + عدد الثقوب + نسبة العرض للطول
# إذا الخلية فاضية: image = None
@dataclass
class Glyph:
    image: np.ndarray | None   # GLYPH x GLYPH float32, ink = 1; None = empty cell
    holes: int = 0
    aspect: float = 1.0        # ink-bbox width / height

    @property
    def empty(self):
        return self.image is None


# نتيجة قراءة خلية وحدة: الحرف + الثقة + أحسن 3 احتمالات
@dataclass
class CellReading:
    letter: str                # best letter ("?" for an empty cell)
    confidence: float          # its score (NCC minus penalties), ~[-1, 1]
    candidates: list           # top-3 [(letter, score), ...]


# =========================================================================== #
#                               Glyph extraction                              #
# =========================================================================== #

def _to_gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


# اوتسو (الحرف بيصير أبيض)
# إذا طلع "حبر" أكتر من 45% (يعني في تظليل ملوّن)، بعمل اوتسو تاني بس عالبكسلات الغامقة
def _binarize(gray):
    """Otsu (inverse). Falls back to two-level Otsu when too much is 'ink'."""
    t, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    if (bw > 0).mean() > MAX_INK_FRAC:
        dark = gray[gray <= t]
        if dark.size > 10 and int(dark.max()) - int(dark.min()) >= MIN_CONTRAST // 2:
            t2, _ = cv2.threshold(dark.reshape(1, -1), 0, 255,
                                  cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            bw = ((gray <= t2) * 255).astype(np.uint8)

    return bw


# connected components: 
# بلاقي كل القطع البيضا وبرمي: النقاط الصغيرة، خطوط الشبكة،
# الإطار يلي على شكل L،
#  وحبر الجيران عالأطراف.
#  بختار أكبر قطعة (الحرف) + قطع مكسورة منه
def _letter_mask(bw):
    """Connected components -> mask of the letter (or None)."""
    gh, gw = bw.shape
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    cx0, cx1, cy0, cy1 = 0.25 * gw, 0.75 * gw, 0.25 * gh, 0.75 * gh
    cand = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_INK_FRAC * gh * gw:
            continue                                     # noise speck
        if (h >= gh - 1 and w < 0.2 * gw) or (w >= gw - 1 and h < 0.2 * gh):
            continue                                     # grid line strip
        if w >= 0.9 * gw and h >= 0.9 * gh and area < FRAME_FILL * w * h:
            continue                                     # thin L/frame around a corner cell
        if x > cx1 or x + w < cx0 or y > cy1 or y + h < cy0:
            continue                                     # neighbour's ink at the edge
        cand.append(i)
    if not cand:
        return None
    main = max(cand, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    # extra pieces (a letter broken by blur/threshold) must be big enough and
    # have their centroid in the central 60% - corners of highlight bands don't.
    keep = [main] + [i for i in cand if i != main
                     and stats[i, cv2.CC_STAT_AREA] >= KEEP_REL_AREA * stats[main, cv2.CC_STAT_AREA]
                     and 0.2 * gw <= cents[i][0] <= 0.8 * gw
                     and 0.2 * gh <= cents[i][1] <= 0.8 * gh]
    lut = np.zeros(n, np.uint8)
    lut[keep] = 255
    return lut[labels]                                    # label image -> letter mask


# بعدّ الثقوب بالحرف بـ RETR_TREE: الثقب هو contour جوا الحد الخارجي للحرف (B=2، O=1، L=0)
def count_holes(mask):
    """Number of holes in the letter (B=2, A/D/O/P/Q/R=1, others 0).

    RETR_TREE gives every contour plus the hierarchy
    hierarchy[0][i] = [next, previous, first_child, parent].
    An outer contour has parent == -1; a hole is a CHILD of an outer contour
    whose area is big enough (tiny children are noise, like scratches)."""
    h, w = mask.shape
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    min_hole_area = HOLE_MIN_FRAC * h * w
    holes = 0
    for i, contour in enumerate(contours):
        parent = hierarchy[0][i][3]
        if parent != -1 and hierarchy[0][parent][3] == -1 \
                and cv2.contourArea(contour) > min_hole_area:
            holes += 1
    return holes


# بقصّ الحرف على حدوده، بحطه بنص مربع (ليضل I نحيف)، بصغّره لـ 32×32 وبعمل بلر خفيف
# برجّع Glyph فيه الصورة + الثقوب + نسبة العرض للطول
def normalize_mask(mask):
    """Crop ink bbox, pad to square (aspect preserved), resize, blur -> Glyph."""
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ch, cw = crop.shape
    side = max(ch, cw)
    sq = np.zeros((side, side), np.uint8)
    oy, ox = (side - ch) // 2, (side - cw) // 2
    sq[oy:oy + ch, ox:ox + cw] = crop
    inner = GLYPH - 2 * GLYPH_PAD
    small = cv2.resize(sq, (inner, inner), interpolation=cv2.INTER_AREA)
    img = cv2.copyMakeBorder(small, GLYPH_PAD, GLYPH_PAD, GLYPH_PAD, GLYPH_PAD,
                             cv2.BORDER_CONSTANT, value=0).astype(np.float32) / 255.0
    img = cv2.GaussianBlur(img, (0, 0), BLUR_SIGMA)
    return Glyph(img, count_holes(crop), cw / ch)


# خلية وحدة -> حرف نضيف: رمادي، قصّ 10% من الأطراف، إذا فاضية بوقف،
# وإلا Otsu -> connected components -> توحيد الحجم
def extract_glyph(cell):
    """Cell image (BGR or gray, any size) -> normalised Glyph (or empty Glyph)."""
    gray = _to_gray(cell)
    h, w = gray.shape
    m = int(round(INNER_MARGIN * min(h, w)))
    g = cv2.GaussianBlur(gray[m:h - m, m:w - m], (3, 3), 0)
    if int(g.max()) - int(g.min()) < MIN_CONTRAST:
        return Glyph(None)
    mask = _letter_mask(_binarize(g))
    if mask is None:
        return Glyph(None)
    return normalize_mask(mask)


# بقسم صورة الشبكة  لخلايا، وبطلع الحرف من كل خلية (بالترتيب سطر سطر)
def extract_grid_glyphs(warped, n_rows, n_cols):
    """Split the T2 warped grid into n_rows x n_cols cells -> list of Glyphs (row-major)."""
    H, W = warped.shape[:2]
    ch, cw = H / n_rows, W / n_cols
    out = []
    for r in range(n_rows):
        for c in range(n_cols):
            cell = warped[int(round(r * ch)):int(round((r + 1) * ch)),
                          int(round(c * cw)):int(round((c + 1) * cw))]
            out.append(extract_glyph(cell))
    return out


# =========================================================================== #
#                                  The reader                                 #
# =========================================================================== #
# كل سطر بطرح المتوسط وبقسم عالطول، بعدها ضرب سطرين ببعض
# TM_CCOEFF_NORMED
def _unit_rows(m):
    """Zero-mean, unit-norm rows -> dot product of two rows == TM_CCOEFF_NORMED."""
    m = m - m.mean(axis=1, keepdims=True)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-6)


# جدول الحروف لشبكة كاملة بدوران معيّن: الحرف والثقة والتوب3 لكل خلية،
# و orig_index ليرجع كل خلية لمكانها بشبكة T2 
@dataclass
class LetterGrid:
    """Letter matrix of one grid, read in a given orientation.

    All arrays are in the *reading* orientation (the grid rotated by
    `rotation` x 90 deg counter-clockwise). `to_original` maps a reading-frame
    cell back to the (row, col) of the T2 GridResult, which T5 uses to draw.
    """
    letters: np.ndarray        # (R, C) str
    conf: np.ndarray           # (R, C) float
    cand_letters: np.ndarray   # (R, C, 3) str  top-3 letters
    cand_scores: np.ndarray    # (R, C, 3) float
    scores: np.ndarray         # (R, C, 26) float  score of every letter
    rotation: int              # k: np.rot90 applied k times (CCW)
    orig_index: np.ndarray     # (R, C) flat index into the T2 grid
    n_cols_orig: int

    @property
    def shape(self):
        return self.letters.shape

    # مطابقة احداثيات الخلية المدورة لاحداثيات الغريد المقروء
    def to_original(self, r, c):
        return divmod(int(self.orig_index[r, c]), self.n_cols_orig)

    # الجدول كأسطر نص 
    def rows(self):
        return ["".join(row) for row in self.letters]

    # أقل n خلايا ثقة مع الـ top-3 تبعهن (لنشوف وين القارئ متردد)
    def lowest_confidence(self, n=5):
        """The n least certain cells: [(r, c, [(letter, score) x3]), ...]."""
        order = np.argsort(self.conf, axis=None)[:n]
        out = []
        for i in order:
            r, c = divmod(int(i), self.letters.shape[1])
            out.append((r, c, list(zip(self.cand_letters[r, c].tolist(),
                                       np.round(self.cand_scores[r, c], 3).tolist()))))
        return out

    def __str__(self):
        return "\n".join(" ".join(row) for row in self.letters)


# القارئ: بيحمّل القوالب مرة وحدة، وبيقارن فيهن الحروف
class LetterReader:
    """Template-matching letter reader.

    The templates are stored once per orientation: reading a glyph rotated by
    k*90 deg against upright templates gives the same NCC as reading the upright
    glyph against templates rotated by -k*90 deg (rotation only permutes pixels).
    So all 4 orientations are scored with ONE matrix product.
    """

    # بحمّل القوالب (26 حرف × 12 خط) وبلفّهن 4 لفات (للدورانات الأربعة)،
    # وبحضّر للـ re-rank: الحرف المتوسط لكل حرف + خريطة وين بيختلف كل حرفين
    def __init__(self, path=TEMPLATE_PATH, use_holes=True, use_aspect=True,
                 use_rerank=True):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing - run: python tools/make_templates.py")
        data = np.load(path)
        glyphs = data["glyphs"].astype(np.float32) / 255.0      # (F, 26, G, G)
        self.fonts = [str(f) for f in data["fonts"]]
        self.n_fonts = F = glyphs.shape[0]
        # T rows: index = ((k * F) + font) * 26 + letter ; k = orientation
        self.T_img = np.stack([np.ascontiguousarray(np.rot90(glyphs, -k, axes=(2, 3)))
                               for k in range(4)])                   # (4, F, 26, G, G)
        self.T = _unit_rows(self.T_img.reshape(4 * F * 26, -1))      # (4*F*26, G*G)
        self.t_holes = data["holes"].reshape(-1)                 # (F*26,)
        self.t_log_aspect = np.log(data["aspect"].reshape(-1))   # (F*26,)
        self.use_holes = use_holes
        self.use_aspect = use_aspect
        self.use_rerank = use_rerank

        # Discriminative re-ranking data (computed from the templates, not learned):
        #   P[l]        mean glyph of letter l over the fonts (a "prototype")
        #   pair_w[a,b] per-pixel weight = how much letters a and b differ there.
        #               For O/Q it lights up only the tail, for D/O the left side.
        raw = glyphs.reshape(F, 26, -1)
        self.P = raw.mean(axis=0)                                            # (26, D)
        diff = np.abs(raw[:, :, None, :] - raw[:, None, :, :]).mean(axis=0)  # (26, 26, D)
        peak = np.maximum(diff.max(axis=2, keepdims=True), 1e-6)
        self.pair_w = np.clip((diff / peak - 0.3) / 0.7, 0.0, 1.0)          # strong differences only

    # ----------------------------------------------------------------- scores
    #  matchTemplate + minMaxLoc لحرف واحد مع كل القوالب
    def ncc_cv2(self, image):
        """Template matching exactly as in the lab, for ONE glyph:
        cv2.matchTemplate(TM_CCOEFF_NORMED) against every template, with the
        glyph padded by SHIFT px so the template can slide +-SHIFT px;
        the best match is the max (minMaxLoc).
        Returns (4, F*26): one row per orientation k."""
        img = cv2.copyMakeBorder(image, SHIFT, SHIFT, SHIFT, SHIFT, cv2.BORDER_CONSTANT, value=0)
        out = np.empty((4, self.n_fonts * 26), np.float32)
        for k in range(4):
            for j, templ in enumerate(self.T_img[k].reshape(-1, GLYPH, GLYPH)):
                result = cv2.matchTemplate(img, templ, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(result)
                out[k, j] = max_val
        return out

    # لكل حروف الشبكة مع كل القوالب بضربة مصفوفات وحدة
    def ncc_fast(self, images):
        """The same numbers as `ncc_cv2`, for MANY glyphs at once.
        TM_CCOEFF_NORMED of two equal-size images = dot product of the two
        images after subtracting their mean and dividing by their norm. So
        (all glyphs) x (all templates) is one matrix product; the +-SHIFT px
        slide is done with np.roll (the glyph border is zeros).
        images (n, G, G) -> (4, n, F*26)."""
        n = len(images)
        s = None
        for dy in range(-SHIFT, SHIFT + 1):
            for dx in range(-SHIFT, SHIFT + 1):
                moved = np.roll(images, (dy, dx), axis=(1, 2)).reshape(n, -1)
                ncc = _unit_rows(moved) @ self.T.T                # (n, 4*F*26)
                s = ncc if s is None else np.maximum(s, ncc)
        return s.reshape(n, 4, -1).transpose(1, 0, 2)

    # علامة كل حرف لكل خلية بالدورانات الأربعة:
    # NCC - عقوبة الثقوب - عقوبة العرض،
    #  بآخد أحسن خط، وبعدين 
    # re-rank للحرفين القراب
    def score_all(self, glyphs, use_cv2=False):
        """List of Glyphs -> (4, N, 26) letter scores; [k] = glyphs read rotated
        by k*90 deg CCW. Empty cells score -1 for every letter.
        score = NCC - hole penalty - aspect penalty (best font), then re-rank."""
        N = len(glyphs)
        out = np.full((4, N, 26), -1.0, np.float32)
        idx = [i for i, g in enumerate(glyphs) if not g.empty]
        if not idx:
            return out
        n, F = len(idx), self.n_fonts
        imgs = np.stack([glyphs[i].image for i in idx])
        holes = np.array([glyphs[i].holes for i in idx])
        log_a = np.log(np.array([glyphs[i].aspect for i in idx], np.float32))

        if use_cv2:
            s = np.stack([self.ncc_cv2(im) for im in imgs], axis=1)   # (4, n, F*26)
        else:
            s = self.ncc_fast(imgs)

        if self.use_holes:                                       # rotation-invariant
            s = s - HOLE_PENALTY * (holes[None, :, None] != self.t_holes[None, None, :])
        if self.use_aspect:                                      # 90 deg swaps w/h
            sign = np.array([1, -1, 1, -1], np.float32)[:, None, None]
            d = np.abs(log_a[None, :, None] - sign * self.t_log_aspect[None, None, :])
            s = s - ASPECT_PENALTY * np.maximum(0.0, d - ASPECT_TOL)
        s = s.reshape(4, n, F, 26).max(axis=2)                   # best font
        if self.use_rerank:
            for k in range(4):
                self._rerank(s[k], np.rot90(imgs, k, axes=(1, 2)).reshape(n, -1))
        out[:, idx] = s
        return out

    # إذا أول حرفين قراب (أقل من 0.10): بقارن الحرف معهن بس بالبكسلات يلي بيختلفوا فيها
    #  وبرفع علامة الحرف الأقرب وبنزّل التاني
    def _rerank(self, s, g):
        """In-place: for cells whose top-2 letters (a, b) are close, compare the
        glyph g with both prototypes ONLY where a and b differ (weighted SSD),
        and move the scores toward the closer one."""
        top2 = np.argsort(-s, axis=1)[:, :2]
        rows = np.arange(len(s))
        a, b = top2[:, 0], top2[:, 1]
        close = np.nonzero(s[rows, a] - s[rows, b] < RERANK_GAP)[0]
        if close.size == 0:
            return
        a, b, gc = a[close], b[close], g[close]
        w = self.pair_w[a, b]                                    # (m, D)
        wsum = np.maximum(w.sum(axis=1), 1e-6)
        da = (w * (gc - self.P[a]) ** 2).sum(axis=1) / wsum
        db = (w * (gc - self.P[b]) ** 2).sum(axis=1) / wsum
        z = (db - da) / (da + db + 1e-6)                         # > 0: a fits better
        s[close, a] += RERANK_WEIGHT * z / 2
        s[close, b] -= RERANK_WEIGHT * z / 2



    # ------------------------------------------------------------- one cell
    # خلية وحدة -> حرف + ثقة + top-3 (بـ matchTemplate حرفياً، متل العملي)
    def read_cell(self, cell_img, rotation=0):
        """One cell image -> CellReading(letter, confidence, top-3).
        Uses cv2.matchTemplate directly (see ncc_cv2)."""
        g = extract_glyph(cell_img)
        if g.empty:
            return CellReading("?", 0.0, [])
        s = self.score_all([g], use_cv2=True)[rotation % 4, 0]
        top = np.argsort(-s)[:3]
        return CellReading(ALPHABET[top[0]], float(s[top[0]]),
                           [(ALPHABET[i], float(s[i])) for i in top])

    # ------------------------------------------------------------ whole grid
    # k علامات كل الخلايا -> جدول حروف بدوران  
    # top-3 بلفّ الجدول، بختار الحرف الأول وال ،
    # وبحفظ orig_index (كل خلية من وين إجت بشبكة T2)
    @staticmethod
    def _to_grid(scores, n_rows, n_cols, k):
        """(N, 26) scores of T2-ordered cells -> LetterGrid in orientation k."""
        s = np.rot90(scores.reshape(n_rows, n_cols, 26), k, axes=(0, 1))
        orig = np.rot90(np.arange(n_rows * n_cols).reshape(n_rows, n_cols), k)
        top = np.argsort(-s, axis=2)[:, :, :3]
        alpha = np.array(list(ALPHABET))
        cand_scores = np.take_along_axis(s, top, axis=2)
        empty = cand_scores[:, :, 0] <= -1.0
        letters = np.where(empty, "?", alpha[top[:, :, 0]])
        return LetterGrid(letters=letters, conf=np.where(empty, 0.0, cand_scores[:, :, 0]),
                          cand_letters=alpha[top], cand_scores=cand_scores, scores=s,
                          rotation=k, orig_index=orig, n_cols_orig=n_cols)

    # بقرا الشبكة بدوران واحد بس
    def read_grid(self, glyphs, n_rows, n_cols, rotation=0):
        """Glyphs (row-major, T2 order) -> LetterGrid in one orientation."""
        k = rotation % 4
        return self._to_grid(self.score_all(glyphs)[k], n_rows, n_cols, k)

    # بقرا الشبكة بالأربع دورانات بمرة وحدة (هي يلي بتستعملها solve لتختار الدوران)
    def read_grid_all(self, glyphs, n_rows, n_cols):
        """The 4 LetterGrids (k = 0..3) from a single scoring pass."""
        s = self.score_all(glyphs)
        return [self._to_grid(s[k], n_rows, n_cols, k) for k in range(4)]
