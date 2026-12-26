"""AR word search stroke projection and status bar overlay (Task 5).

Renders detected word strokes onto an RGBA layer in rectified warp space
(where grid cells are square and uniform), then projects only the active
bounding box (ROI) back into camera frame space using ``H_inv``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np

from .grid import CELL_PX

log = logging.getLogger(__name__)

CellId = Tuple[int, int]  # (row, col)


# BGR stroke colors assigned cyclically by word index.
LINE_COLORS = [
    (0, 0, 255),      # Red
    (0, 170, 0),      # Green
    (255, 80, 0),     # Blue
    (0, 200, 255),    # Yellow
    (255, 0, 255),    # Magenta
    (255, 255, 0),    # Cyan
    (0, 128, 255),    # Orange
    (200, 0, 120),    # Purple
    (120, 220, 0),    # Lime
    (128, 128, 0),    # Teal
]
NOT_FOUND_COLOR = (140, 140, 140)  # Gray color for missing words

ALPHA = 0.5                         # Stroke opacity in [0, 1]
ALPHA_256 = int(ALPHA * 256)        # Fixed-point opacity for uint16 blending
LINE_WIDTH = CELL_PX // 2           # Stroke width in warp space

SMOOTH_MIN = 0.25                   # Strongest EMA factor when paper is stationary
FOLLOW_FRAC = 0.01                  # Frame-width fraction where tracking snaps immediately
JUMP_FRAC = 0.05                    # Frame-width fraction treated as a new sheet/reset

HOLD_FRAMES = 20                    # Persistence frames for temporarily missing words
GHOST_FRAMES = 8                    # Persistence frames when grid detection briefly drops

SKIN_LOW = (0, 133, 77)             # YCrCb lower skin bound (TUNE)
SKIN_HIGH = (255, 173, 127)         # YCrCb upper skin bound (TUNE)
PAPER_DIFF = 10                     # Min Cr/Cb delta from paper baseline (TUNE)
COVER_FRACTION = 0.4                # Cell occlusion ratio threshold
MAX_COVERED_FRACTION = 0.6          # Safety cap: ignore occlusion if >60% of grid triggers
SKIN_CELL_PX = 8                    # Downsampled cell size for skin analysis

MIN_QUAD_AREA = 400.0               # Minimum valid quad area in px^2
BAR_HEIGHT = 44                     # Bottom status bar height in pixels
LOG_EVERY_S = 5.0                   # Rate-limit interval for repeated error logs
KEYS_HELP = "[d] debug  [r] reset"



def _clean_cells(raw: Any) -> Optional[List[CellId]]:
    """Convert raw cell coordinates to integer ``(row, col)`` pairs.

    Returns ``None`` if the input is malformed (e.g., non-pairs or non-integers).
    """
    if raw is None:
        return []
    try:
        cells: List[CellId] = []
        for r, c in raw:
            if float(r) != int(r) or float(c) != int(c):
                return None
            cells.append((int(r), int(c)))
        return cells
    except (TypeError, ValueError):
        return None


def normalize_results(results: Any) -> Dict[str, Dict[str, Any]]:
    """Return a validated copy: ``{WORD: {"found": bool, "cells": [(r, c), ...]}}``.

    Uppercases all word keys, treats ``found=True`` with empty cells as not
    found, and drops malformed entries with a warning instead of raising.
    """
    clean: Dict[str, Dict[str, Any]] = {}
    if not results:
        return clean
    if not isinstance(results, Mapping):
        log.warning("results must be a dict {word: {...}}, got %s -> ignored", type(results).__name__)
        return clean
    for word, info in results.items():
        key = str(word).strip().upper()
        if not key:
            continue
        if not isinstance(info, Mapping):
            log.warning("results[%r] is not a dict -> ignored", word)
            continue
        cells = _clean_cells(info.get("cells"))
        if cells is None:
            log.warning("results[%r] has malformed cells -> treated as not found", word)
            cells = []
        found = bool(info.get("found")) and len(cells) > 0
        clean[key] = {"found": found, "cells": cells if found else []}
    return clean


def _unique_upper(words: Iterable[Any]) -> List[str]:
    """Return unique uppercase word strings while preserving order."""
    seen: Dict[str, None] = {}
    for w in words or []:
        key = str(w).strip().upper()
        if key:
            seen.setdefault(key, None)
    return list(seen)


def cell_rect(r: int, c: int) -> Tuple[int, int, int, int]:
    """Return ``(x0, y0, x1, y1)`` bounding box of cell ``(r, c)`` in warp space."""
    return c * CELL_PX, r * CELL_PX, (c + 1) * CELL_PX, (r + 1) * CELL_PX

###bonus
def draw_stroke(img: np.ndarray, points: List[Tuple[float, float]], color: Tuple[int, ...]) -> None:
    """Draw a thick anti-aliased polyline with rounded end caps."""
    pts = [(int(round(x)), int(round(y))) for x, y in points]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, color, LINE_WIDTH, cv2.LINE_AA)
    for p in (pts[0], pts[-1]):
        cv2.circle(img, p, LINE_WIDTH // 2, color, -1, cv2.LINE_AA)
    ##bonus
    if len(pts) >= 2:
        cv2.arrowedLine(
        img,
        pts[-2],
        pts[-1],
        color,
        LINE_WIDTH,
        cv2.LINE_AA,
        tipLength=0.4
        )


def make_overlay(
    n_rows: int,
    n_cols: int,
    drawn: Dict[str, Tuple[CellId, ...]],
    colors: Dict[str, Tuple[int, int, int]],
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], List[str]]:
    """Render all active words onto an RGBA layer sized to the rectified grid.

    Returns ``(rgba, bbox, dropped)`` where ``bbox`` is the tight ROI
    ``(x0, y0, x1, y1)`` around drawn strokes (or ``None`` if empty) and
    ``dropped`` lists words skipped due to out-of-bounds cell indices.
    """
    h, w = n_rows * CELL_PX, n_cols * CELL_PX
    rgba = np.zeros((h, w, 4), np.uint8)
    dropped: List[str] = []

    for word, cells in drawn.items():
        if not cells:
            continue
        if any(not (0 <= r < n_rows and 0 <= c < n_cols) for r, c in cells):
            dropped.append(word)
            continue
        points = [((c + 0.5) * CELL_PX, (r + 0.5) * CELL_PX) for r, c in cells]
        b, g, r = colors.get(word, NOT_FOUND_COLOR)
        draw_stroke(rgba, points, (b, g, r, 255))

    x, y, bw, bh = cv2.boundingRect(np.ascontiguousarray(rgba[:, :, 3]))
    if bw == 0 or bh == 0:
        return rgba, None, dropped
    return rgba, (x, y, x + bw, y + bh), dropped


def _small_ycrcb(warped: Optional[np.ndarray], n_rows: int, n_cols: int) -> Optional[np.ndarray]:
    """Downsample ``warped`` to ``SKIN_CELL_PX`` per cell and convert to YCrCb."""
    if (warped is None or warped.dtype != np.uint8 or warped.ndim != 3
            or warped.shape[2] != 3 or n_rows <= 0 or n_cols <= 0):
        return None
    small = cv2.resize(
        warped,
        (n_cols * SKIN_CELL_PX, n_rows * SKIN_CELL_PX),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)


def estimate_paper(warped: Optional[np.ndarray], n_rows: int, n_cols: int) -> Optional[np.ndarray]:
    """Estimate the baseline paper chroma ``(Cr, Cb)`` using the median."""
    ycrcb = _small_ycrcb(warped, n_rows, n_cols)
    if ycrcb is None:
        return None
    return np.median(ycrcb[:, :, 1:3].reshape(-1, 2), axis=0).astype(np.float32)


def skin_fractions(
    warped: Optional[np.ndarray],
    n_rows: int,
    n_cols: int,
    paper: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute per-cell skin coverage ratio in ``[0, 1]``."""
    ycrcb = _small_ycrcb(warped, n_rows, n_cols)
    if ycrcb is None:
        return np.zeros((max(n_rows, 0), max(n_cols, 0)), np.float32)
    skin = cv2.inRange(ycrcb, SKIN_LOW, SKIN_HIGH)
    if paper is not None:
        # Reject warm/yellow paper pixels that fall inside the skin range.
        diff = np.abs(ycrcb[:, :, 1:3].astype(np.int16) - np.asarray(paper, np.float32).astype(np.int16))
        far = (diff.max(axis=2) > PAPER_DIFF).astype(np.uint8) * 255
        skin = cv2.bitwise_and(skin, far)
    # Integer-factor INTER_AREA resize computes the exact mean per cell block.
    return cv2.resize(skin, (n_cols, n_rows), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def covered_from_fractions(fractions: np.ndarray) -> Set[CellId]:
    """Return occluded cells exceeding ``COVER_FRACTION``, guarded by ``MAX_COVERED_FRACTION``."""
    if fractions.size == 0:
        return set()
    rows, cols = np.nonzero(fractions > COVER_FRACTION)
    if len(rows) > MAX_COVERED_FRACTION * fractions.size:
        return set()
    return {(int(r), int(c)) for r, c in zip(rows, cols)}


def find_covered_cells(res: Any, paper: Optional[np.ndarray] = None) -> Set[CellId]:
    """Return the set of ``(row, col)`` cells currently occluded by a hand."""
    return covered_from_fractions(skin_fractions(res.warped, res.n_rows, res.n_cols, paper))


def hide_cells(
    mask: np.ndarray,
    covered: Iterable[CellId],
    origin: Tuple[int, int] = (0, 0),
    inplace: bool = False,
) -> np.ndarray:
    """Zero out occluded cells in an alpha mask relative to ``origin``."""
    if not inplace:
        mask = mask.copy()
    ox, oy = origin
    for r, c in covered:
        x0, y0, x1, y1 = cell_rect(r, c)
        mask[max(y0 - oy, 0):max(y1 - oy, 0), max(x0 - ox, 0):max(x1 - ox, 0)] = 0
    return mask



def homography_from_size(n_rows: int, n_cols: int, corners: Any) -> np.ndarray:
    """Compute ``H_inv`` mapping rectified grid corners to frame coordinates."""
    w, h = n_cols * CELL_PX, n_rows * CELL_PX
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])  # TL, TR, BR, BL
    return cv2.getPerspectiveTransform(dst, np.float32(corners).reshape(4, 2))


def homography_to_frame(res: Any, corners: Any) -> np.ndarray:
    """Convenience wrapper around ``homography_from_size`` for a grid result."""
    return homography_from_size(res.n_rows, res.n_cols, corners)


def project(
    frame: np.ndarray,
    patch: np.ndarray,
    H_inv: np.ndarray,
    origin: Tuple[int, int] = (0, 0),
) -> bool:
    """Warp an RGBA patch via ``H_inv`` and alpha-blend it in-place inside its ROI.

    Uses a single RGBA ``warpPerspective`` call and uint16 fixed-point blending
    over only the projected bounding box to minimize per-frame latency.
    """
    fh, fw = frame.shape[:2]
    ph, pw = patch.shape[:2]
    S = np.array([[1, 0, origin[0]], [0, 1, origin[1]], [0, 0, 1]], np.float64)  # patch -> warp
    full = np.asarray(H_inv, np.float64) @ S                                      # patch -> frame

    box = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]).reshape(-1, 1, 2)
    pts = cv2.perspectiveTransform(box, full).reshape(-1, 2)
    if not np.isfinite(pts).all() or np.abs(pts).max() > 1e6:
        return False
    x0 = max(int(np.floor(pts[:, 0].min())), 0)
    y0 = max(int(np.floor(pts[:, 1].min())), 0)
    x1 = min(int(np.ceil(pts[:, 0].max())) + 1, fw)
    y1 = min(int(np.ceil(pts[:, 1].max())) + 1, fh)
    if x1 <= x0 or y1 <= y0:
        return False

    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)  # frame -> ROI
    warped = cv2.warpPerspective(patch, T @ full, (x1 - x0, y1 - y0))
    weight = ((warped[:, :, 3].astype(np.uint16) * ALPHA_256) >> 8)[:, :, None]
    roi = frame[y0:y1, x0:x1]
    roi[:] = ((roi.astype(np.uint16) * (256 - weight)
               + warped[:, :, :3].astype(np.uint16) * weight) >> 8).astype(np.uint8)
    return True


def reprojection_error(res: Any, H_inv: np.ndarray, corners_ref: Any) -> float:
    """Return mean pixel distance between projected grid corners and ``corners_ref``."""
    w, h = res.n_cols * CELL_PX, res.n_rows * CELL_PX
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(dst, H_inv).reshape(-1, 2)
    distances = np.linalg.norm(projected - np.float32(corners_ref).reshape(4, 2), axis=1)
    return float(distances.mean())


def quad_is_valid(corners: Any) -> bool:
    """Return ``True`` if corners form a finite, convex quad above ``MIN_QUAD_AREA``."""
    try:
        c = np.asarray(corners, np.float32).reshape(4, 2)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(c).all() or np.abs(c).max() > 1e5:
        return False
    return cv2.contourArea(c) >= MIN_QUAD_AREA and bool(cv2.isContourConvex(c))



def draw_text(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.6,
) -> None:
    """Render readable text with a 1px black outline offset in four directions."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(img, text, (x + dx, y + dy), font, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, 1, cv2.LINE_AA)


def draw_status_bar(
    frame: np.ndarray,
    words: List[str],
    found: Dict[str, bool],
    colors: Dict[str, Tuple[int, int, int]],
    state: str,
    fps: float,
) -> np.ndarray:
    """Draw the bottom translucent status bar showing word legend, state, and FPS."""
    h, w = frame.shape[:2]
    if h < BAR_HEIGHT * 3 or w < 240:
        return frame
    bar = frame[h - BAR_HEIGHT:, :]
    bar[:] = cv2.convertScaleAbs(bar, alpha=0.35)

    right_text = f"{state} | {fps:.0f} FPS"
    (right_w, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    draw_text(frame, right_text, w - right_w - 12, h - 15)

    x = 12
    for word in words:
        ok = found.get(word, False)
        color = colors.get(word, NOT_FOUND_COLOR) if ok else NOT_FOUND_COLOR
        (text_w, _), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        if x + text_w + 30 > w - right_w - 30:
            break
        cv2.rectangle(frame, (x, h - 30), (x + 14, h - 16), color, -1)
        draw_text(frame, word, x + 20, h - 15, color if ok else (200, 200, 200))
        x += text_w + 40
    return frame


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    """Return a BGR uint8 copy of a grayscale, BGRA, BGR, or float frame."""
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return frame.copy()
    raise ValueError(f"unsupported frame shape {frame.shape}")



class AROverlay:
    """Stateful AR renderer managing smoothing, hysteresis, caching, and HUD.

    Thread safety:
        ``set_results``, ``set_state``, and ``reset`` are safe to call from any
        thread (e.g., an OCR worker). ``__call__`` must run on the render thread.
    """

    def __init__(
        self,
        words: Iterable[Any],
        on_reset=None,
        hold_frames: int = HOLD_FRAMES,
        ghost_frames: int = GHOST_FRAMES,
        hide_hand: bool = True,
    ) -> None:
        self.words: List[str] = _unique_upper(words)
        self.colors: Dict[str, Tuple[int, int, int]] = {
            w: LINE_COLORS[i % len(LINE_COLORS)] for i, w in enumerate(self.words)
        }
        self.results: Dict[str, Dict[str, Any]] = {}
        self.state: Optional[str] = None
        self.debug = False
        #bonus
        self.selected_word = None
        self.path_index = 0
        self.path_count = 0
        ##
        self.on_reset = on_reset
        self.hold_frames = max(0, int(hold_frames))
        self.ghost_frames = max(0, int(ghost_frames))
        self.hide_hand = hide_hand

        self.smooth_corners: Optional[np.ndarray] = None
        self.errors: deque = deque(maxlen=300)
        self.last_ms = 0.0

        self._lock = threading.RLock()
        self._current: Dict[str, Tuple[CellId, ...]] = {}
        self._hold: Dict[str, list] = {}
        self._version = 0

        self._cache_key: Optional[tuple] = None
        self._rgba: Optional[np.ndarray] = None
        self._bbox: Optional[Tuple[int, int, int, int]] = None
        self._dropped: List[str] = []

        self._shape: Optional[Tuple[int, int]] = None
        self._last_good: Optional[Tuple[int, int, np.ndarray]] = None
        self._miss = 0
        self._paper: Optional[np.ndarray] = None
        self._skin_src: Optional[np.ndarray] = None
        self._skin_frac: Optional[np.ndarray] = None
        self._fps = 0.0
        self._last_time: Optional[float] = None
        self._last_log: Dict[str, float] = {}

    def set_results(self, results: Any) -> None:
        """Update solved word matches; passing an empty dict clears all strokes immediately."""
        clean = normalize_results(results)
        found_now = {w: tuple(i["cells"]) for w, i in clean.items() if i["found"]}
        with self._lock:
            if not clean:
                self._hold.clear()
            else:
                for w, cells in self._current.items():
                    if w not in found_now and self.hold_frames > 0 and w not in self._hold:
                        self._hold[w] = [cells, self.hold_frames]
                for w in found_now:
                    self._hold.pop(w, None)
            if found_now != self._current:
                self._version += 1
            self._current = found_now
            self.results = clean
            self._version += 1 if not clean else 0
    ##for the bonus
    def set_path_info(self, word=None, index=0, count=0):
        self.selected_word = word
        self.path_index = index
        self.path_count = count

    def set_state(self, state: Any) -> None:
        """Set pipeline state label (string or Enum) displayed in the status bar."""
        self.state = None if state is None else str(getattr(state, "name", state))

    def handle_key(self, key: int) -> None:
        """Handle overlay keyboard shortcuts: ``d`` toggles debug, ``r`` resets state."""
        if key == ord("d"):
            self.debug = not self.debug
            log.info("AR debug: %s", "ON" if self.debug else "OFF")
        elif key == ord("r"):
            self.reset()

    def reset(self) -> None:
        """Clear cached overlays, smoothing state, errors, and active matches."""
        with self._lock:
            self._forget()
            self.errors.clear()
            self._cache_key = None
            self._current = {}
            self._hold.clear()
            self.results = {}
            ##bonus
            self.set_path_info()
            ##
            self._version += 1
        if self.on_reset is not None:
            try:
                self.on_reset()
            except Exception:
                log.exception("on_reset callback failed")
        log.info("AR reset")

    def error_report(self) -> Dict[str, Any]:
        """Return summary statistics (count, mean, max in px) for reprojection error."""
        if not self.errors:
            return {"count": 0, "mean_px": None, "max_px": None}
        e = np.array(self.errors)
        return {"count": len(e), "mean_px": float(e.mean()), "max_px": float(e.max())}

    # Internal helpers
    def _log_limited(self, key: str, level: int, msg: str, *args: Any, exc_info: bool = False) -> None:
        """Emit a log message at most once per ``LOG_EVERY_S`` seconds per key."""
        now = time.monotonic()
        if now - self._last_log.get(key, -1e9) >= LOG_EVERY_S:
            self._last_log[key] = now
            log.log(level, msg, *args, exc_info=exc_info)

    def _forget(self) -> None:
        """Reset tracking, ghosting, and paper/occlusion caches."""
        self.smooth_corners = None
        self._last_good = None
        self._miss = 0
        self._shape = None
        self._paper = None
        self._skin_src = None
        self._skin_frac = None

    def _update_fps(self) -> None:
        now = time.perf_counter()
        if self._last_time is not None and now > self._last_time:
            inst = 1.0 / (now - self._last_time)
            self._fps = inst if self._fps == 0.0 else 0.9 * self._fps + 0.1 * inst
        self._last_time = now

    def _smooth(self, corners: Any, frame_w: int) -> np.ndarray:
        """Apply speed-adaptive corner smoothing (stable at rest, responsive when moving)."""
        corners = np.asarray(corners, np.float32).reshape(4, 2)
        if self.smooth_corners is None:
            self.smooth_corners = corners.copy()
            return self.smooth_corners
        dist = float(np.abs(self.smooth_corners - corners).max())
        if dist > JUMP_FRAC * frame_w:
            self.smooth_corners = corners.copy()
        else:
            follow = max(FOLLOW_FRAC * frame_w, 1.0)
            alpha = SMOOTH_MIN + (1.0 - SMOOTH_MIN) * min(1.0, dist / follow)
            self.smooth_corners = alpha * corners + (1.0 - alpha) * self.smooth_corners
        return self.smooth_corners

    def _effective_words(self) -> Tuple[Dict[str, Tuple[CellId, ...]], int]:
        """Return currently active plus held words, decrementing hold TTL counters."""
        with self._lock:
            if self._hold:
                expired = []
                for w, item in self._hold.items():
                    item[1] -= 1
                    if item[1] <= 0:
                        expired.append(w)
                for w in expired:
                    del self._hold[w]
                if expired:
                    self._version += 1
            drawn = {w: item[0] for w, item in self._hold.items()}
            drawn.update(self._current)
            return drawn, self._version

    def _get_patch(self, n_rows: int, n_cols: int, drawn: Dict[str, Tuple[CellId, ...]], version: int):
        """Return cached RGBA overlay and bounding box, rebuilding only on version/shape change."""
        key = (version, n_rows, n_cols)
        if key != self._cache_key:
            for w in drawn:
                if w not in self.colors:
                    self.colors[w] = LINE_COLORS[len(self.colors) % len(LINE_COLORS)]
            self._rgba, self._bbox, self._dropped = make_overlay(n_rows, n_cols, drawn, self.colors)
            self._cache_key = key
            if self._dropped:
                self._log_limited(
                    "dropped",
                    logging.WARNING,
                    "words %s have cells outside the %dx%d grid and are NOT drawn "
                    "(is the letter grid rotated/transposed relative to the warped grid?)",
                    self._dropped,
                    n_rows,
                    n_cols,
                )
        return self._rgba, self._bbox

    def _covered(self, res: Any) -> Set[CellId]:
        """Return occluded cells, caching skin fractions per ``warped`` array reference."""
        if not self.hide_hand or getattr(res, "warped", None) is None:
            return set()
        if res.warped is not self._skin_src:
            cur = estimate_paper(res.warped, res.n_rows, res.n_cols)
            if cur is not None:
                if self._paper is None:
                    self._paper = cur
                elif np.abs(cur - self._paper).max() <= PAPER_DIFF:
                    self._paper = 0.9 * self._paper + 0.1 * cur
            self._skin_frac = skin_fractions(res.warped, res.n_rows, res.n_cols, self._paper)
            self._skin_src = res.warped
        return covered_from_fractions(self._skin_frac)

    def _draw_debug(
        self,
        out: np.ndarray,
        n_rows: int,
        n_cols: int,
        H_inv: np.ndarray,
        corners: np.ndarray,
        covered: Set[CellId],
        error: float,
        n_drawn: int,
    ) -> None:
        """Render corner markers, projected cell centers, and diagnostic telemetry."""
        for i, (x, y) in enumerate(np.int32(corners)):
            cv2.circle(out, (int(x), int(y)), 7, (0, 0, 255), -1)
            draw_text(out, f"{i}", int(x) + 10, int(y) - 10, (0, 0, 255), 0.8)
        centers = np.float32([
            [(c + 0.5) * CELL_PX, (r + 0.5) * CELL_PX]
            for r in range(n_rows)
            for c in range(n_cols)
        ]).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(centers, H_inv).reshape(-1, 2)
        for idx, (x, y) in enumerate(proj):
            cell = divmod(idx, n_cols)
            color = (0, 0, 255) if cell in covered else (255, 0, 0)
            cv2.circle(out, (int(x), int(y)), 2, color, -1)
        txt = (
            f"Grid {n_rows}x{n_cols} | covered {len(covered)} | reproj {error:.2f}px | "
            f"drawn {n_drawn}/{len(self.words)} | AR {self.last_ms:.1f}ms"
        )
        if self._dropped:
            txt += f" | DROPPED {len(self._dropped)}"
        draw_text(out, txt, 15, 84, (0, 255, 0))

    def _draw_ar(self, out: np.ndarray, res: Any) -> Tuple[int, str]:
        """Project active overlays onto ``out`` in-place and return ``(n_drawn, default_state)``."""
        _, fw = out.shape[:2]
        drawn, version = self._effective_words()
        covered: Set[CellId] = set()
        corners: Optional[np.ndarray] = None
        error = 0.0

        res_ok = (res is not None and getattr(res, "found", False)
                  and getattr(res, "n_rows", 0) > 0 and getattr(res, "n_cols", 0) > 0
                  and quad_is_valid(getattr(res, "corners", None)))
        if res_ok:
            n_rows, n_cols = int(res.n_rows), int(res.n_cols)
            if self._shape != (n_rows, n_cols):
                self._forget()
                self._shape = (n_rows, n_cols)
            corners = self._smooth(res.corners, fw)
            H_inv = homography_from_size(n_rows, n_cols, corners)
            error = reprojection_error(res, H_inv, res.corners)
            self.errors.append(error)
            self._last_good = (n_rows, n_cols, H_inv)
            self._miss = 0
            covered = self._covered(res)
            default_state = "TRACK"
        elif self._last_good is not None and self._miss < self.ghost_frames:
            n_rows, n_cols, H_inv = self._last_good
            self._miss += 1
            default_state = "SEARCH"
        else:
            self._forget()
            return 0, "SEARCH"

        rgba, bbox = self._get_patch(n_rows, n_cols, drawn, version)
        n_drawn = len(drawn) - len(self._dropped)
        if bbox is not None and rgba is not None:
            x0, y0, x1, y1 = bbox
            patch = rgba[y0:y1, x0:x1]
            if covered:
                patch = patch.copy()
                alpha = np.ascontiguousarray(patch[:, :, 3])
                hide_cells(alpha, covered, origin=(x0, y0), inplace=True)
                patch[:, :, 3] = alpha
            else:
                patch = np.ascontiguousarray(patch)
            project(out, patch, H_inv, origin=(x0, y0))

        if self.debug and corners is not None:
            self._draw_debug(out, n_rows, n_cols, H_inv, corners, covered, error, n_drawn)
        return n_drawn, default_state

    # ---------------- Render entrypoint ---------------- #
    def __call__(self, frame: np.ndarray, res: Any = None, scale: float = 1.0) -> np.ndarray:
        """Render AR strokes and status bar onto a copy of ``frame`` without raising.

        ``scale`` is kept for backward compatibility with the T1 pipeline loop.
        """
        t0 = time.perf_counter()
        self._update_fps()
        if frame is None or getattr(frame, "size", 0) == 0:
            return frame
        try:
            out = _as_bgr(frame)
        except ValueError as exc:
            self._log_limited("frame", logging.ERROR, "AR skipped: %s", exc)
            return frame

        state = self.state or "SEARCH"
        try:
            _, default_state = self._draw_ar(out, res)
            state = self.state or default_state
        except Exception:
            self._log_limited(
                "draw",
                logging.ERROR,
                "AR drawing failed; showing the plain frame",
                exc_info=True,
            )
            self._forget()

        with self._lock:
            found = {w: True for w in list(self._current) + list(self._hold)}
        try:
            out = draw_status_bar(out, self.words, found, self.colors, state, self._fps)
        except Exception:
            self._log_limited("bar", logging.ERROR, "AR status bar failed", exc_info=True)
        ##bonus

        if self.selected_word and self.path_count > 0:
            text = (
            f"{self.selected_word} | "
            f"Path {self.path_index + 1}/{self.path_count} | "
            "[TAB] Word [N] Next [B] Back")
            draw_text(out, text, 15, 110, (0, 255, 255))

        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return out
