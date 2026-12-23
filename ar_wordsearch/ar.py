"""ar.py -- T5: AR grid stroke projection and status bar overlay.

Core idea:
    Render word strokes on the rectified (warp) grid where cells are square and
    uniform, then project the overlay back into frame space via H_inv so the
    annotations track the physical page.

Inputs:
    1) res      from grid.py  -> grid dimensions, corners, cells, warped image
    2) results  from T3       -> word-level cell matches:
           {"CAMERA": {"found": True,  "cells": [(0, 0), (0, 1), (0, 2)]},
            "BLUR":   {"found": False, "cells": []}}

Usage:
    overlay = AROverlay(words)
    overlay.set_results(results)
    frame = overlay(frame, res, scale)
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import cv2
import numpy as np

from .grid import CELL_PX

logger = logging.getLogger(__name__)

# Configuration
# BGR stroke palette assigned deterministically by word order.
LINE_COLORS: list[tuple[int, int, int]] = [
    (0, 0, 255),       # Red
    (0, 170, 0),       # Green
    (255, 80, 0),      # Blue
    (0, 200, 255),     # Yellow
    (255, 0, 255),     # Magenta
    (255, 255, 0),     # Cyan
    (0, 128, 255),     # Orange
    (200, 0, 120),     # Purple
    (120, 220, 0),     # Lime
    (128, 128, 0),     # Teal
]
NOT_FOUND_COLOR: tuple[int, int, int] = (140, 140, 140)

ALPHA: float = 0.5                          # Overlay blend weight (0 = hidden, 1 = opaque)
LINE_WIDTH: int = max(1, CELL_PX // 2)      # Stroke thickness in warp space
SMOOTH: float = 0.35                        # EMA weight for new corners (0, 1]
JUMP_PX: float = 60.0                       # Max corner shift before resetting EMA
SKIN_LOW: tuple[int, int, int] = (0, 133, 77)      # YCrCb lower bound (tune per camera)
SKIN_HIGH: tuple[int, int, int] = (255, 173, 127)  # YCrCb upper bound (tune per camera)
COVER_FRACTION: float = 0.4                 # Cell skin-pixel ratio treated as occluded
BAR_HEIGHT: int = 44                        # Bottom status bar height in pixels
ERROR_HISTORY_SIZE: int = 300
KEYS_HELP: str = "[d] debug  [r] reset"


# Geometry and rendering helpers
def cell_rect(row: int, col: int) -> tuple[int, int, int, int]:
    """Return warp-space bounding box (x0, y0, x1, y1) for cell (row, col)."""
    return (
        col * CELL_PX,
        row * CELL_PX,
        (col + 1) * CELL_PX,
        (row + 1) * CELL_PX,
    )


def draw_stroke(
    img: np.ndarray,
    points: Sequence[tuple[float, float]],
    color: tuple[int, int, int],
) -> None:
    """Draw a rounded polyline across warp-space points."""
    if not points:
        return

    pts = [(int(round(x)), int(round(y))) for x, y in points]
    radius = max(1, LINE_WIDTH // 2)

    for start, end in zip(pts[:-1], pts[1:]):
        cv2.line(img, start, end, color, LINE_WIDTH, cv2.LINE_AA)

    for endpoint in (pts[0], pts[-1]):
        cv2.circle(img, endpoint, radius, color, -1, cv2.LINE_AA)


def make_overlay(
    res: Any,
    results: Mapping[str, Mapping[str, Any]],
    colors: Mapping[str, tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Render colored strokes and a binary mask on the rectified grid canvas."""
    height = res.n_rows * CELL_PX
    width = res.n_cols * CELL_PX
    overlay = np.zeros((height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    for word, info in results.items():
        if not info or not info.get("found"):
            continue

        raw_cells = info.get("cells") or []
        cells = [
            (int(r), int(c))
            for r, c in raw_cells
            if 0 <= r < res.n_rows and 0 <= c < res.n_cols
        ]
        if not cells:
            continue

        color = colors.get(word, NOT_FOUND_COLOR)
        points = [res.cell(r, c).center_warp for r, c in cells]
        draw_stroke(overlay, points, color)
        draw_stroke(mask, points, 255)

    return overlay, mask


def find_covered_cells(res: Any) -> set[tuple[int, int]]:
    """Detect grid cells occluded by skin using YCrCb thresholding."""
    warped = getattr(res, "warped", None)
    if warped is None or warped.ndim != 3 or warped.size == 0:
        return set()

    ycrcb = cv2.cvtColor(warped, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, SKIN_LOW, SKIN_HIGH)

    covered: set[tuple[int, int]] = set()
    for row in range(res.n_rows):
        for col in range(res.n_cols):
            x0, y0, x1, y1 = cell_rect(row, col)
            patch = skin_mask[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            fraction = float(patch.mean()) / 255.0
            if fraction > COVER_FRACTION:
                covered.add((row, col))

    return covered


def hide_cells(mask: np.ndarray, covered: Iterable[tuple[int, int]]) -> np.ndarray:
    """Return a copy of mask with occluded cells zeroed out."""
    updated = mask.copy()
    height, width = updated.shape[:2]

    for row, col in covered:
        x0, y0, x1, y1 = cell_rect(row, col)
        x0_c, y0_c = max(0, x0), max(0, y0)
        x1_c, y1_c = min(width, x1), min(height, y1)
        if x0_c < x1_c and y0_c < y1_c:
            updated[y0_c:y1_c, x0_c:x1_c] = 0

    return updated


def homography_to_frame(res: Any, corners: np.ndarray) -> np.ndarray:
    """Compute H_inv mapping warp-space corners (TL, TR, BR, BL) to frame corners."""
    width = float(res.n_cols * CELL_PX)
    height = float(res.n_rows * CELL_PX)
    src = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float32,
    )
    dst = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    return cv2.getPerspectiveTransform(src, dst)


def project(
    frame: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray,
    h_inv: np.ndarray,
) -> np.ndarray:
    """Warp overlay and mask into frame space and alpha-blend onto frame."""
    height, width = frame.shape[:2]
    overlay_in_frame = cv2.warpPerspective(overlay, h_inv, (width, height))
    mask_in_frame = cv2.warpPerspective(mask, h_inv, (width, height))

    alpha_map = (mask_in_frame.astype(np.float32) / 255.0) * ALPHA
    alpha_map = alpha_map[:, :, None]

    blended = (
        frame.astype(np.float32) * (1.0 - alpha_map)
        + overlay_in_frame.astype(np.float32) * alpha_map
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def reprojection_error(
    res: Any,
    h_inv: np.ndarray,
    corners_ref: np.ndarray,
) -> float:
    """Compute mean corner reprojection error (in pixels) against reference corners."""
    width = float(res.n_cols * CELL_PX)
    height = float(res.n_rows * CELL_PX)
    src = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)

    projected = cv2.perspectiveTransform(src, h_inv).reshape(-1, 2)
    ref = np.asarray(corners_ref, dtype=np.float32).reshape(-1, 2)
    distances = np.linalg.norm(projected - ref, axis=1)
    return float(distances.mean())


def draw_text(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.6,
) -> None:
    """Draw text with a 1px dark outline for readability across backgrounds."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(img, text, (x + dx, y + dy), font, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, 1, cv2.LINE_AA)


def draw_status_bar(
    frame: np.ndarray,
    words: Sequence[str],
    found: Mapping[str, bool],
    colors: Mapping[str, tuple[int, int, int]],
    state: str,
    fps: float,
) -> np.ndarray:
    """Render the bottom status bar with word swatches on the left and state/FPS on the right."""
    height, width = frame.shape[:2]
    bar_top = max(0, height - BAR_HEIGHT)

    if bar_top < height:
        frame[bar_top:, :] = (frame[bar_top:, :].astype(np.float32) * 0.35).astype(np.uint8)

    right_text = f"{state} | {fps:.0f} FPS"
    (right_w, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    draw_text(frame, right_text, max(12, width - right_w - 12), height - 15)

    cursor_x = 12
    for word in words:
        is_found = bool(found.get(word, False))
        color = colors.get(word, NOT_FOUND_COLOR) if is_found else NOT_FOUND_COLOR
        (text_w, _), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)

        if cursor_x + text_w + 30 > width - right_w - 30:
            break

        cv2.rectangle(frame, (cursor_x, height - 30), (cursor_x + 14, height - 16), color, -1)
        label_color = color if is_found else (200, 200, 200)
        draw_text(frame, word, cursor_x + 20, height - 15, label_color)
        cursor_x += text_w + 40

    return frame


# Main overlay controller
class AROverlay:
    """Stateful AR renderer managing corner smoothing, overlay caching, and telemetry."""

    def __init__(
        self,
        words: Iterable[str],
        on_reset: Callable[[], None] | None = None,
    ) -> None:
        self.words: list[str] = list(words)
        self.colors: dict[str, tuple[int, int, int]] = {
            word: LINE_COLORS[idx % len(LINE_COLORS)]
            for idx, word in enumerate(self.words)
        }
        self.results: dict[str, dict[str, Any]] = {}
        self.state: str | None = None
        self.debug: bool = False
        self.on_reset = on_reset

        self._smooth_corners: np.ndarray | None = None
        self._errors: deque[float] = deque(maxlen=ERROR_HISTORY_SIZE)
        self._cache_key: tuple[Any, ...] | None = None
        self._overlay: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._fps: float = 0.0
        self._last_time: float | None = None

    # External integration API
    def set_results(self, results: Mapping[str, Any] | None) -> None:
        """Update active word-search results from T3."""
        self.results = dict(results) if results else {}

    def set_state(self, state: str | None) -> None:
        """Update pipeline state label from T4 (SEARCH/LOCK/READ/TRACK/LOST)."""
        self.state = state

    def handle_key(self, key: int) -> None:
        """Handle interactive hotkeys: 'd' toggles debug, 'r' resets state."""
        if key == ord("d"):
            self.debug = not self.debug
            logger.info("Debug mode: %s", "ON" if self.debug else "OFF")
        elif key == ord("r"):
            self.reset()

    def reset(self) -> None:
        """Clear smoothed geometry, error history, cache, and optional upstream state."""
        self._smooth_corners = None
        self._errors.clear()
        self._cache_key = None
        self.results = {}
        if self.on_reset is not None:
            self.on_reset()
        logger.info("AR overlay reset.")

    def error_report(self) -> dict[str, int | float | None]:
        """Return summary statistics for recorded reprojection errors (in pixels)."""
        if not self._errors:
            return {"count": 0, "mean_px": None, "max_px": None}
        values = np.asarray(self._errors, dtype=np.float64)
        return {
            "count": int(values.size),
            "mean_px": float(values.mean()),
            "max_px": float(values.max()),
        }

    # Internal helpers
    def _update_fps(self) -> None:
        now = time.perf_counter()
        if self._last_time is not None and now > self._last_time:
            instant_fps = 1.0 / (now - self._last_time)
            if self._fps == 0.0:
                self._fps = instant_fps
            else:
                self._fps = 0.9 * self._fps + 0.1 * instant_fps
        self._last_time = now

    def _smooth(self, corners: np.ndarray) -> np.ndarray:
        """Apply exponential moving average smoothing with jump detection."""
        current = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        if self._smooth_corners is None:
            self._smooth_corners = current.copy()
            return self._smooth_corners

        max_shift = float(np.abs(self._smooth_corners - current).max())
        if max_shift > JUMP_PX:
            self._smooth_corners = current.copy()
        else:
            self._smooth_corners = (
                SMOOTH * current + (1.0 - SMOOTH) * self._smooth_corners
            )
        return self._smooth_corners

    def _get_overlay(self, res: Any) -> tuple[np.ndarray, np.ndarray]:
        """Rebuild cached warp-space overlay and mask only when inputs change."""
        cache_key = (
            res.n_rows,
            res.n_cols,
            tuple(
                (
                    word,
                    bool(info.get("found")) if isinstance(info, Mapping) else False,
                    tuple(map(tuple, info.get("cells", []))) if isinstance(info, Mapping) else (),
                )
                for word, info in sorted(self.results.items())
            ),
        )

        if cache_key != self._cache_key or self._overlay is None or self._mask is None:
            for word in self.results:
                if word not in self.colors:
                    self.colors[word] = LINE_COLORS[len(self.colors) % len(LINE_COLORS)]
            self._overlay, self._mask = make_overlay(res, self.results, self.colors)
            self._cache_key = cache_key

        return self._overlay, self._mask

    def _draw_debug(
        self,
        out: np.ndarray,
        res: Any,
        corners: np.ndarray,
        covered: set[tuple[int, int]],
        error: float,
    ) -> np.ndarray:
        """Draw corner indices, cell occlusion markers, and telemetry text."""
        for idx, (x, y) in enumerate(np.rint(corners).astype(np.int32)):
            cv2.circle(out, (int(x), int(y)), 7, (0, 0, 255), -1)
            draw_text(out, f"{idx}", int(x) + 10, int(y) - 10, (0, 0, 255), 0.8)

        for cell in res.cells:
            color = (0, 0, 255) if (cell.row, cell.col) in covered else (255, 0, 0)
            cx, cy = cell.center_frame
            cv2.circle(out, (int(round(cx)), int(round(cy))), 2, color, -1)

        summary = (
            f"Grid {res.n_rows}x{res.n_cols} | covered cells: {len(covered)} "
            f"| reproj err: {error:.2f}px"
        )
        draw_text(out, summary, 15, 84, (0, 255, 0))
        return out

    # Frame entry point
    def __call__(
        self,
        frame: np.ndarray,
        res: Any,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Render the AR overlay and status bar onto a BGR frame."""
        del scale  # GridResult corners are already in full-resolution frame coordinates.
        self._update_fps()

        out = frame.copy()
        found_words = {
            word: bool((self.results.get(word) or {}).get("found"))
            for word in self.words
        }

        if res is not None and getattr(res, "found", False):
            corners = self._smooth(res.corners)
            h_inv = homography_to_frame(res, corners)
            error = reprojection_error(res, h_inv, res.corners)
            self._errors.append(error)

            overlay, mask = self._get_overlay(res)
            covered = find_covered_cells(res)
            visible_mask = hide_cells(mask, covered)
            out = project(out, overlay, visible_mask, h_inv)

            if self.debug:
                out = self._draw_debug(out, res, corners, covered, error)
            state = self.state or "TRACK"
        else:
            self._smooth_corners = None
            state = self.state or "SEARCH"

        return draw_status_bar(out, self.words, found_words, self.colors, state, self._fps)