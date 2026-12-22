"""
The main task here is to detect the grid in the image and identify the corners of the grid. 
The corners are then used to warp the image into a rectified grid for further processing.
Pipeline for this task:
    1. Downscale and grayscale the incoming frame.
    2. Extract convex quadrilateral contour candidates.
    3. Warp each candidate and score row/column ink regularity via projection profiles.
    4. Select the first candidate passing spacing and cell-count bounds.
    5. Refine corners at full resolution (sub-pixel) and warp into square cells.
    6. Return an unsuccessful GridResult if no valid grid is found.
"""

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

# Detection and calibration parameters (we should tune against target camera snapshots).
DETECT_WIDTH = 480      # Downscaled detection width (T1 frame-budget constraint)
CELL_PX = 48            # Output cell size (pixels) in the rectified grid
TEST_SIZE = 400         # Square warp resolution for candidate scoring
MARGIN = 0.03           # Fractional border crop to suppress outer frame ink
MIN_CELLS, MAX_CELLS = 8, 16
MAX_SPACING_VAR = 0.12  # Max allowed normalized spacing std across ink peaks  # TUNE
MIN_AREA_FRAC = 0.03    # Min candidate area as a fraction of scaled frame    # TUNE

# 8-connected neighborhood offsets: (row_delta, col_delta).
DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# Downstream contracts consumed by T3 (OCR), T4 (tracking), and T5 (AR overlay).
@dataclass
class Cell:
    row: int
    col: int
    center_warp: tuple      # (x, y) center in rectified grid space
    center_frame: tuple     # (x, y) center projected back to input frame space
    neighbors: list         # Valid (row, col) coordinates within grid bounds


@dataclass
class GridResult:
    found: bool
    reason: str = ""
    corners: Optional[np.ndarray] = None   # (4, 2) float32 ordered TL, TR, BR, BL
    H: Optional[np.ndarray] = None         # Homography: frame -> warped
    H_inv: Optional[np.ndarray] = None     # Inverse homography: warped -> frame
    warped: Optional[np.ndarray] = None    # Perspective-corrected grid image
    n_rows: int = 0
    n_cols: int = 0
    cells: list = field(default_factory=list)

    def cell(self, r, c):
        """Return the Cell metadata record at (row, col)."""
        return self.cells[r * self.n_cols + c]

    def cell_image(self, r, c):
        """Crop a single rectified cell for downstream character recognition (T3)."""
        return self.warped[r * CELL_PX:(r + 1) * CELL_PX, c * CELL_PX:(c + 1) * CELL_PX]


# Geometry & Candidate Extraction
def order_corners(pts):
    """
    Order 4 points consistently as TL, TR, BR, BL in image coordinates.

    Uses sum (x + y) for top-left/bottom-right extrema and difference (y - x)
    to separate top-right from bottom-left.
    """
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def find_quads(gray_small):
    """Return convex quadrilateral contours exceeding MIN_AREA_FRAC."""
    h, w = gray_small.shape
    blur = cv2.GaussianBlur(gray_small, (5, 5), 0)
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 21, 7)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    quads = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA_FRAC * w * h:
            continue                                   # Discard small noise regions
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)  # Simplify contour polygon
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quads.append(approx.reshape(4, 2).astype(np.float32))
    return quads


# Candidate Scoring (Projection Profiles)
def count_groups(profile):
    """
    Count recurring ink bands in a 1D projection profile and measure spacing regularity.

    Returns:
        tuple[int, float]: (group_count, normalized_spacing_std). Lower variance
        indicates more uniform grid spacing; 9.9 signals insufficient or empty data.
    """
    p = np.convolve(profile.astype(float), np.ones(5) / 5, mode="same")   # Smooth profile
    if p.max() == 0:
        return 0, 9.9
    ink = (p > 0.2 * p.max()).astype(int)             # Threshold foreground ink bands
    edges = np.diff(np.concatenate([[0], ink, [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    keep = (ends - starts) >= 2                       # Filter single-pixel speckles
    centers = ((starts + ends) / 2.0)[keep]
    n = len(centers)
    if n < 3:
        return n, 9.9
    gaps = np.diff(centers)
    return n, float(gaps.std() / gaps.mean())         # 0.0 corresponds to uniform pitch


def test_candidate(gray_full, quad):
    """
    Warp a candidate quad and validate cell counts and spacing regularity.

    Returns:
        tuple[bool, float, int, int]: (is_valid, combined_variance, n_rows, n_cols).
    """
    S = TEST_SIZE
    corners = order_corners(quad)
    H = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [S, 0], [S, S], [0, S]]))
    warp = cv2.warpPerspective(gray_full, H, (S, S))
    binary = cv2.adaptiveThreshold(cv2.GaussianBlur(warp, (3, 3), 0), 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 10)
    m = int(S * MARGIN)
    inner = binary[m:S - m, m:S - m]                  # Crop outer border artifacts

    n_cols, var_c = count_groups(inner.sum(axis=0))   # Column ink projection
    n_rows, var_r = count_groups(inner.sum(axis=1))   # Row ink projection

    ok = (MIN_CELLS <= n_cols <= MAX_CELLS and MIN_CELLS <= n_rows <= MAX_CELLS
          and var_c < MAX_SPACING_VAR and var_r < MAX_SPACING_VAR)
    return ok, var_c + var_r, n_rows, n_cols


# Rectification & Grid Construction
def build_result(frame, corners, n_rows, n_cols):
    """Compute homographies, rectify the grid, and build the Cell lookup table."""
    W, Hh = n_cols * CELL_PX, n_rows * CELL_PX        # Enforce square cell aspect ratio
    dst = np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]])
    H = cv2.getPerspectiveTransform(corners, dst)
    H_inv = np.linalg.inv(H)
    warped = cv2.warpPerspective(frame, H, (W, Hh))

    cells = []
    for r in range(n_rows):
        for c in range(n_cols):
            cw = ((c + 0.5) * CELL_PX, (r + 0.5) * CELL_PX)       # Cell center in warp space
            # Project cell center back into original frame coordinates for AR overlay
            cf = cv2.perspectiveTransform(np.float32([[cw]]), H_inv)[0, 0]
            nbrs = [(r + dr, c + dc) for dr, dc in DIRS8
                    if 0 <= r + dr < n_rows and 0 <= c + dc < n_cols]
            cells.append(Cell(r, c, cw, (float(cf[0]), float(cf[1])), nbrs))

    return GridResult(True, "", corners, H, H_inv, warped, n_rows, n_cols, cells)


def detect_grid(frame):
    """Detect and rectify a word-search grid within a BGR or grayscale frame."""
    if frame is None or frame.size == 0:
        return GridResult(False, "empty frame")

    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = DETECT_WIDTH / w
    small = cv2.resize(gray, (DETECT_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)

    quads = find_quads(small)                         # Detect candidates at lower resolution
    if not quads:
        return GridResult(False, "no quadrilateral found")

    # Evaluate largest candidates first; page borders typically fail spacing regularity
    # due to headers, margins, and irregular whitespace.
    best = None
    for q in sorted(quads, key=cv2.contourArea, reverse=True):
        q_full = q / scale                            # Rescale vertices to full resolution
        ok, _, n_rows, n_cols = test_candidate(gray, q_full)
        if ok:
            best = (q_full, n_rows, n_cols)
            break

    if best is None:
        return GridResult(False, "no candidate has a regular letter grid")

    quad, n_rows, n_cols = best
    corners = order_corners(quad)

    # Refine corners to sub-pixel accuracy; reject updates that drift excessively.
    pts = corners.reshape(-1, 1, 2).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = pts.copy()
    cv2.cornerSubPix(gray, refined, (7, 7), (-1, -1), crit)
    if np.linalg.norm(refined - pts, axis=2).max() < 6:
        corners = refined.reshape(4, 2)

    res = build_result(frame, corners, n_rows, n_cols)
    return fit_cells_to_letters(frame, res)          # ADDED


# ADDED
def ink_band_centers(profile):
    """Centers of the ink bands in a projection profile (same rules as count_groups)."""
    p = np.convolve(profile.astype(float), np.ones(5) / 5, mode="same")
    if p.max() == 0:
        return np.array([])
    ink = (p > 0.2 * p.max()).astype(int)
    edges = np.diff(np.concatenate([[0], ink, [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    keep = (ends - starts) >= 2
    return ((starts + ends) / 2.0)[keep]

# ADDED
def fit_cells_to_letters(frame, res):
    """
    The frame corners include the frame line and any white margin before the
    letters, so equal cells drift off the letters (first rows/cols too low,
    last ones too high). Move the grid edges to half a cell pitch around the
    first/last row and column of letters, then rebuild the result.
    Keeps the original result if the letter bands cannot be measured reliably.
    """
    gray = res.warped if res.warped.ndim == 2 else cv2.cvtColor(res.warped, cv2.COLOR_BGR2GRAY)
    Hh, W = gray.shape
    gray = cv2.medianBlur(gray, 5)                            # remove noise specks before counting bands
    binary = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)
    m = int(MARGIN * min(Hh, W))
    inner = np.zeros_like(binary)
    inner[m:Hh - m, m:W - m] = binary[m:Hh - m, m:W - m]     # ignore the frame line itself
    cx = ink_band_centers(inner.sum(axis=0))
    cy = ink_band_centers(inner.sum(axis=1))
    if len(cx) != res.n_cols or len(cy) != res.n_rows:
        return res
    px, py = np.diff(cx).mean(), np.diff(cy).mean()          # letter pitch (pixels)
    if not (0.75 * CELL_PX < px < 1.25 * CELL_PX and 0.75 * CELL_PX < py < 1.25 * CELL_PX):
        return res
    x0, x1 = cx[0] - px / 2, cx[-1] + px / 2
    y0, y1 = cy[0] - py / 2, cy[-1] + py / 2
    box = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)   # TL, TR, BR, BL
    corners = cv2.perspectiveTransform(box, res.H_inv).reshape(4, 2)
    return build_result(frame, corners, res.n_rows, res.n_cols)


def draw_warped_debug(res):
    """Overlay corner labels on the rectified grid to verify homography orientation."""
    out = res.warped.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    spots = [("0 TL", (0, 0)), ("1 TR", (w - 1, 0)), ("2 BR", (w - 1, h - 1)), ("3 BL", (0, h - 1))]
    for name, (x, y) in spots:
        cv2.circle(out, (x, y), 7, (0, 0, 255), -1)
        tx = x + 10 if x == 0 else x - 85
        ty = y + 25 if y == 0 else y - 10
        cv2.putText(out, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out


if __name__ == "__main__":
    import sys
    # if you want to give the image as parameter
    #img = cv2.imread(sys.argv[1])
    # or example image from project folder
    img = cv2.imread("Images/example_2.jpg")
    # for the upcoming tasks use this function like what is shown below
    res = detect_grid(img)
    print("found:", res.found, res.reason, f"{res.n_rows}x{res.n_cols}")

    if res.found:
        cv2.imshow("warped", draw_warped_debug(res))
    cv2.waitKey(0)