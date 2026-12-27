from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .ar import AROverlay
from .grid import GridResult, build_result, detect_grid
from .letters import LetterReader, extract_grid_glyphs
from .preprocess import resize_to_width
from .search import SolveResult, load_words, solve
from .tracking import (
    GridStabilizer,
    OpticalFlowTracker,
    TemporalVoter,
    TrackingState,
    TrackingStateMachine,
    draw_state,
)
from .video import VideoSource

logger = logging.getLogger(__name__)


def parse_source(raw: str) -> int | str:
    return int(raw) if raw.isdigit() else raw

#edited for the bonus task
def solve_result_to_overlay_dict(solve_result: SolveResult | None,path_indices=None) -> dict[str, dict[str, Any]]:##bonus
    if solve_result is None:
        return {}
    ###
    path_indices = path_indices or {}
    results = {}
    for match in solve_result.matches:
        paths = [match.cells] + match.others
        idx = path_indices.get(match.word, 0) % len(paths)
        results[match.word] = {
            "found": bool(match.found),
            "status": match.status,
            "cells": list(paths[idx]),
        }
    return results
####
    # return {
    #     match.word: {
    #         "found": bool(match.found),
    #         "status": match.status,
    #         "cells": list(match.cells),
    #     }
    #     for match in solve_result.matches
    # }


def update_tracked_corners_only(
    frame: np.ndarray,
    grid: GridResult,
    corners: np.ndarray,
    need_warped: bool = False,
) -> GridResult:
    """Update corners and H_inv fast during TRACK; rebuild warped only when voting."""
    ordered = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    grid.corners = ordered
    if grid.n_rows > 0 and grid.n_cols > 0:
        from .grid import CELL_PX

        w_px = float(grid.n_cols * CELL_PX)
        h_px = float(grid.n_rows * CELL_PX)
        dst = np.float32([[0.0, 0.0], [w_px, 0.0], [w_px, h_px], [0.0, h_px]])
        H = cv2.getPerspectiveTransform(ordered, dst)
        grid.H = H
        grid.H_inv = np.linalg.inv(H)
        if need_warped:
            grid.warped = cv2.warpPerspective(frame, H, (int(w_px), int(h_px)))
    return grid


T4_MAX_BLUR_DURATION = 2.0
T4_PAGE_CHANGE_INTERVAL = 25
T4_PAGE_CHANGE_THRESHOLD = 0.35

class ARWordSearchApp:
    def __init__(
        self,
        source: int | str,
        words_path: str | Path,
        detect_width: int = 640,
        mirror: bool = False,
        voting_window: int = 5,
        voting_interval: int = 10,
        cover_interval: int = 4,
        snapshot_dir: str | Path = "snapshots",
        template_path: str | Path | None = None,
        free_path: bool = False,
    ) -> None:
        
        self.source = source
        self.words_path = Path(words_path)
        self.words = load_words(self.words_path)
        self.detect_width = detect_width
        self.mirror = mirror
        self.voting_window = voting_window
        self.voting_interval = max(1, voting_interval)
        self.cover_interval = max(1, cover_interval)
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self.machine = TrackingStateMachine()
        self.stabilizer = GridStabilizer(window_size=5, movement_threshold=5.0)
        self.tracker = OpticalFlowTracker()
        self.reader = (
            LetterReader(path=str(template_path))
            if template_path is not None
            else LetterReader()
        )
        self.voter: TemporalVoter | None = None
        self.overlay = AROverlay(self.words, on_reset=self.reset_pipeline)

        self.grid: GridResult | None = None
        self.solve_result: SolveResult | None = None
        ####bonus 
        self.free_path = free_path
        self.path_indices = {}
        self.selected_word = None
        ###
        self.track_frame_count = 0
        self.blur_started_at: float | None = None
        self.max_blur_duration = 2.0

        self.total_frames = 0
        self.full_detection_calls = 0
        self.state_frames = {s: 0 for s in TrackingState}
        self.stage_ms = {
            "read": 0.0,
            "detect": 0.0,
            "ocr_solve": 0.0,
            "track": 0.0,
            "ar": 0.0,
        }

    def reset_pipeline(self) -> None:
        self.grid = None
        self.solve_result = None
        #for the bonus
        self.path_indices.clear()
        self.selected_word = None
        ######
        self.stabilizer.reset()
        self.tracker.reset()
        if self.voter is not None:
            self.voter.reset()
        self.voter = None
        self.track_frame_count = 0
        self.blur_started_at = None
        self.machine.state = TrackingState.SEARCH
        self.t4_blur_started_at = None
        self.t4_track_frames = 0
        self.t4_ref_letters = None
        self.t4_ref_conf = None
        self.t4_ref_rotation = 0
        self.t4_page_candidates = 0
        self.overlay.set_results({})
        self.overlay.set_state(self.machine.get_state())
        self.overlay.set_path_info()##bonus

    #added the new methods for the bonus

    def update_paths(self):
        if self.solve_result is None:
            return
        words = []

        for match in self.solve_result.matches:
            if match.found and match.others:
                words.append(match.word)
                count = 1 + len(match.others)
                self.path_indices[match.word] = (
                self.path_indices.get(match.word, 0) % count)

        if self.selected_word not in words:
            self.selected_word = words[0] if words else None
        self.refresh_overlay()


    def refresh_overlay(self):
        self.overlay.set_results(
            solve_result_to_overlay_dict(
            self.solve_result,self.path_indices))
        self.overlay.set_path_info()

        if self.free_path and self.solve_result:
            for match in self.solve_result.matches:
                if match.word == self.selected_word and match.found:
                    self.overlay.set_path_info(
                        word=match.word,
                        index=self.path_indices.get(match.word, 0),
                        count=1 + len(match.others))
                    break


    def select_next_word(self):
        if self.solve_result is None:
            return

        words = [
        match.word
        for match in self.solve_result.matches
        if match.found and match.others]

        if not words:
            return

        if self.selected_word not in words:
            self.selected_word = words[0]
        else:
            idx = words.index(self.selected_word)
            self.selected_word = words[(idx + 1) % len(words)]

        print(f"Selected word: {self.selected_word}")
        self.refresh_overlay()


    def cycle_path(self, step=1):
        if self.solve_result is None or self.selected_word is None:
            return

        for match in self.solve_result.matches:
            if match.word == self.selected_word and match.found:
                count = 1 + len(match.others)
                idx = (self.path_indices.get(match.word, 0) + step) % count
                self.path_indices[match.word] = idx
                self.refresh_overlay()
                print(f"{match.word}: Path {idx + 1}/{count}")
                break

        
#########

    def _update_stage(self, name: str, elapsed_ms: float) -> None:
        prev = self.stage_ms[name]
        self.stage_ms[name] = elapsed_ms if prev == 0.0 else (0.9 * prev + 0.1 * elapsed_ms)

    def _print_summary(self) -> None:
        if self.total_frames == 0:
            return
        ratio = (self.full_detection_calls / self.total_frames) * 100.0
        print("\n=== SESSION SUMMARY ===")
        print(f"Total frames: {self.total_frames}")
        print(f"Full detection calls: {self.full_detection_calls} ({ratio:.2f}%)")
        for st, cnt in self.state_frames.items():
            print(f"  {st.name:<7}: {cnt}")
        print("Reprojection errors:", self.overlay.error_report())
        print("=======================\n")

    def run(self) -> None:
        video = VideoSource(self.source)
        paused = False
        last_frame: np.ndarray | None = None
        frame_idx = 0
        is_live = isinstance(self.source, int) or str(self.source).lower().startswith(("http", "rtsp"))
        failed_reads = 0
        MAX_FAILED_READS = 30            # ~1 s of missing frames -> the camera really stopped

        try:
            while True:
                if not paused or last_frame is None:
                    t0 = time.perf_counter()
                    ok, frame = video.read()
                    self._update_stage("read", (time.perf_counter() - t0) * 1000.0)
                    if not ok or frame is None:
                        if is_live and failed_reads < MAX_FAILED_READS:
                            failed_reads += 1     # skip the dropped frame, try the next one
                            time.sleep(0.01)
                            continue
                        break
                    failed_reads = 0

                    if self.mirror:
                        frame = cv2.flip(frame, 1)

                    last_frame = frame
                    frame_idx += 1
                    self.total_frames += 1

                    state = self.machine.state
                    self.state_frames[state] += 1

                    if state == TrackingState.SEARCH:
                        if getattr(self.machine, "second_page_logged", False) and getattr(self, "solve_result", None) is not None:
                            print("[SEARCH] Resetting for second page re-read from start.", flush=True)
                            self.solve_result = None
                            self.grid = None
                            self.voter = None
                            self.track_frame_count = 0
                            self.tracker.reset()
                        t0 = time.perf_counter()
                        self.full_detection_calls += 1
                        small, scale = resize_to_width(frame, target_width=self.detect_width)
                        res_small = detect_grid(small)
                        if res_small.found and res_small.corners is not None:
                            corners_full = res_small.corners / scale
                            self.grid = build_result(
                                frame, corners_full, res_small.n_rows, res_small.n_cols
                            )
                            self.stabilizer.reset()
                            self.machine.transition("grid_detected")
                        if getattr(self, "verbose_log", False):
                            print("Grid detected. Entering LOCK.", flush=True)
                        self._update_stage("detect", (time.perf_counter() - t0) * 1000.0)

                    elif state == TrackingState.LOCK:
                        t0 = time.perf_counter()
                        self.full_detection_calls += 1
                        small, scale = resize_to_width(frame, target_width=self.detect_width)
                        res_small = detect_grid(small)
                        if not res_small.found or res_small.corners is None:
                            self.grid = None
                            self.stabilizer.reset()
                            self.machine.transition("grid_lost")
                        else:
                            corners_full = res_small.corners / scale
                            self.grid = build_result(
                                frame, corners_full, res_small.n_rows, res_small.n_cols
                            )
                            stable, _ = self.stabilizer.update(corners_full)
                            if stable:
                                self.machine.transition("paper_stable")
                        self._update_stage("detect", (time.perf_counter() - t0) * 1000.0)

                    elif state == TrackingState.READ:
                        if self.grid is not None and self.grid.warped is not None and getattr(self, "verbose_log", False):
                            print(f"READ DEBUG: rows={self.grid.n_rows}, cols={self.grid.n_cols}, warped_shape={self.grid.warped.shape}, corners={self.grid.corners.tolist()}", flush=True)
                        if self.grid is None or self.grid.warped is None:
                            self.grid = None
                            self.machine.transition("grid_lost")
                        else:
                            t0 = time.perf_counter()
                            glyphs = extract_grid_glyphs(
                                self.grid.warped, self.grid.n_rows, self.grid.n_cols
                            )
                            self._last_glyphs = glyphs
                            self.solve_result = solve(
                                self.reader,
                                glyphs,
                                self.grid.n_rows,
                                self.grid.n_cols,
                                self.words,
                                free_path=self.free_path,#added for the bonus
                            )
                            self.solve_result = _t4_auto_switch_words(self, self.solve_result)
                            if getattr(self, 'verbose_log', False) and self.solve_result is not None:
                                _t4_print_results('T3 READING RESULTS', self.solve_result, (time.perf_counter() - t0) * 1000.0)
                                if getattr(self.solve_result, 'grid', None) is not None:
                                    self.t4_ref_letters = getattr(self.solve_result.grid, 'letters', None)
                                    self.t4_ref_conf = getattr(self.solve_result.grid, 'conf', None)
                                    self.t4_ref_rotation = getattr(self.solve_result.grid, 'rotation', 0)
                                    self.t4_page_candidates = 0
                            self._update_stage("ocr_solve", (time.perf_counter() - t0) * 1000.0)

                            # self.overlay.set_results(solve_result_to_overlay_dict(self.solve_result))
                            self.update_paths()#for the bonus
                            self.tracker.initialize(frame, self.grid.corners)
                            self.voter = TemporalVoter(
                                self.reader,
                                self.grid.n_rows,
                                self.grid.n_cols,
                                window_size=self.voting_window,
                            )
                            self.track_frame_count = 0
                            self.machine.transition("read_complete")

                    elif state == TrackingState.TRACK:
                        if self.grid is None:
                            self.machine.transition("tracking_failed")
                        else:
                            t0 = time.perf_counter()
                            success, updated_corners, metrics = self.tracker.update(frame)
                            self._update_stage("track", (time.perf_counter() - t0) * 1000.0)
                            if getattr(self, "verbose_log", False) and success and isinstance(metrics, dict):
                                pts = metrics.get("points", metrics.get("tracked_points", 0))
                                inl = metrics.get("inliers", pts)
                                err = metrics.get("reproj_error", metrics.get("reprojection_error", 0.0))
                                print(f"TRACK: points={pts}, inliers={inl}, reprojection error={float(err):.2f}px", flush=True)

                            if not success or updated_corners is None:
                                self.machine.transition("tracking_failed")
                                self.tracker.reset()
                            else:
                                if metrics.get("blurred", False):
                                    self.blur_started_at = self.blur_started_at or time.monotonic()
                                    if time.monotonic() - self.blur_started_at >= self.max_blur_duration:
                                        self.machine.transition("tracking_failed")
                                        self.tracker.reset()
                                        self.blur_started_at = None
                                else:
                                    self.blur_started_at = None
                                    self.track_frame_count += 1
                                    need_vote = (
                                        self.voter is not None
                                        and self.track_frame_count % self.voting_interval == 0
                                    )
                                    need_cover = (
                                        self.track_frame_count % self.cover_interval == 0
                                    )
                                    self.grid = update_tracked_corners_only(
                                        frame,
                                        self.grid,
                                        updated_corners,
                                        need_warped=(need_vote or need_cover),
                                    )

                                    if need_vote and self.voter is not None and self.grid.warped is not None:
                                        t0 = time.perf_counter()
                                        glyphs = extract_grid_glyphs(
                                            self.grid.warped,
                                            self.grid.n_rows,
                                            self.grid.n_cols,
                                        )
                                        voted_grids = self.voter.add_frame(glyphs)
                                        if voted_grids is not None:###bonus the free path
                                            self.solve_result = self.voter.solve_voted(
                                                voted_grids, self.words,free_path=self.free_path
                                            )
                                            if getattr(self, "verbose_log", False):
                                                sample_idx = getattr(self.voter, "count", None)
                                                win_size = getattr(self.voter, "window_size", self.voting_window)
                                                if sample_idx is not None:
                                                    print(f"TEMPORAL VOTING: sample {sample_idx}/{win_size}", flush=True)
                                                if self.grid is not None:
                                                    _sz = _t4_measure_cell_size(self.grid.corners, self.grid.n_rows, self.grid.n_cols)
                                                    if _sz is not None:
                                                        print(f"CELL SIZE: width={_sz[0]:.2f}px, height={_sz[1]:.2f}px, smallest edge={_sz[2]:.2f}px", flush=True)
                                                _t4_print_results("TEMPORAL VOTING RESULTS", self.solve_result)
                                            # self.overlay.set_results(
                                            #     solve_result_to_overlay_dict(self.solve_result)
                                            # )
                                            self.update_paths()#bonus
                                        self._update_stage(
                                            "ocr_solve", (time.perf_counter() - t0) * 1000.0)

                    elif state == TrackingState.LOST:
                        self.grid = None
                        #for the bonus
                        self.solve_result = None
                        self.path_indices.clear()
                        self.selected_word = None
                        self.overlay.set_results({})
                        #####
                        self.stabilizer.reset()
                        if self.voter is not None:
                            self.voter.reset()
                        self.voter = None
                        self.track_frame_count = 0
                        self.machine.transition("retry_search")
                        self.overlay.set_path_info()###bonus

                assert last_frame is not None
                t0 = time.perf_counter()
                self.overlay.set_state(self.machine.get_state())
                display = self.overlay(last_frame, self.grid)
                draw_state(display, self.machine)

                if self.overlay.debug:
                    timing_txt = (
                        f"ms r:{self.stage_ms['read']:.1f} d:{self.stage_ms['detect']:.1f} "
                        f"o:{self.stage_ms['ocr_solve']:.1f} t:{self.stage_ms['track']:.1f} "
                        f"a:{self.stage_ms['ar']:.1f}"
                    )
                    cv2.putText(
                        display,
                        timing_txt,
                        (15, 112),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                self._update_stage("ar", (time.perf_counter() - t0) * 1000.0)

                cv2.imshow("AR Word Search", display)
                key = cv2.waitKey(1 if not video.is_image else 30) & 0xFF

                if key in (ord("q"), 27):
                    break
                if key in (ord("p"), ord(" ")):
                    paused = not paused
                elif key == ord("s"):
                    snap_path = self.snapshot_dir / f"snap_{frame_idx:04d}.png"
                    cv2.imwrite(str(snap_path), last_frame)
                    logger.info("Saved snapshot: %s", snap_path)
                elif key in (ord("d"), ord("r")):
                    self.overlay.handle_key(key)

                #for bonus
                elif key == 9 and self.free_path: #	اختيار الكلمة التالية التي تمتلك عدة مسارات
                    self.select_next_word()

                elif key == ord("n") and self.free_path: #المسار التالي
                    self.cycle_path(1)

                elif key == ord("b") and self.free_path:#	المسار السابق
                    self.cycle_path(-1)

        finally:
            video.release()
            cv2.destroyAllWindows()
            self._print_summary()



def _t4_measure_cell_size(corners, n_rows, n_cols):
    if corners is None or n_rows <= 0 or n_cols <= 0:
        return None
    import numpy as np
    c = np.asarray(corners, dtype=np.float32)
    if c.shape != (4, 2):
        return None
    width = min(float(np.linalg.norm(c[1] - c[0])) / n_cols, float(np.linalg.norm(c[2] - c[3])) / n_cols)
    height = min(float(np.linalg.norm(c[3] - c[0])) / n_rows, float(np.linalg.norm(c[2] - c[1])) / n_rows)
    return width, height, min(width, height)

def _t4_print_results(title, solve_result, elapsed_ms=None):
    print(f"\n--- {title} ---", flush=True)
    for m in getattr(solve_result, "matches", []) or []:
        word = getattr(m, "word", "")
        status = getattr(m, "status", "found" if getattr(m, "found", False) else "missing")
        if status == "found":
            print(f"{word:12s} {status:8s} start={getattr(m, 'start', None)} dir={getattr(m, 'direction', None)}", flush=True)
        else:
            print(f"{word:12s} {status}", flush=True)
    if elapsed_ms is not None:
        print(f"Reading and solving time: {elapsed_ms:.2f} ms", flush=True)
    print("--------------------------\n", flush=True)


def _t4_auto_switch_words(app, solve_result):
    try:
        base_dir = app.words_path.parent if getattr(app, "words_path", None) else Path("Images")
        candidates = [
            base_dir / "words.txt",
            base_dir / "words2.txt",
            Path("Images/words.txt"),
            Path("Images/words2.txt"),
        ]
        word_files = []
        seen = set()
        for c in candidates:
            if c.exists():
                rp = str(c.resolve())
                if rp not in seen:
                    seen.add(rp)
                    word_files.append(c)
        if len(word_files) < 2 or solve_result is None:
            return solve_result

        matches = getattr(solve_result, "matches", None) or []
        found_now = sum(
            1 for m in matches
            if getattr(m, "status", "found" if getattr(m, "found", False) else "missing") == "found"
        )
        if found_now > 0:
            return solve_result

        glyphs = getattr(app, "_last_glyphs", None)
        grid = getattr(app, "grid", None) or getattr(solve_result, "grid", None)
        if not glyphs or grid is None:
            return solve_result

        best_path = None
        best_words = None
        best_result = solve_result
        best_count = found_now

        for wf in word_files:
            if getattr(app, "words_path", None) and wf.resolve() == app.words_path.resolve():
                continue
            alt_words = load_words(wf)
            if not alt_words:
                continue
            alt_result = solve(
                app.reader,
                glyphs,
                grid.n_rows,
                grid.n_cols,
                alt_words,
                free_path=app.free_path,
            )
            alt_matches = getattr(alt_result, "matches", None) or []
            alt_count = sum(
                1 for m in alt_matches
                if getattr(m, "status", "found" if getattr(m, "found", False) else "missing") == "found"
            )
            if alt_count > best_count:
                best_count = alt_count
                best_path = wf
                best_words = alt_words
                best_result = alt_result

        if best_path is not None and best_words is not None:
            app.words_path = best_path
            app.words = best_words
            overlay = getattr(app, "overlay", None)
            if overlay is not None:
                if hasattr(overlay, "set_words"):
                    overlay.set_words(list(best_words))
                elif hasattr(overlay, "words"):
                    overlay.words = list(best_words)
            print(f"[PAGE] Switched word list to {best_path} (matched {best_count}/{len(best_words)}).", flush=True)
            return best_result
        return solve_result
    except Exception as exc:
        print(f"[PAGE] Auto-switch skipped due to error: {exc}", flush=True)
        return solve_result

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ##for bonus
    
    parser = argparse.ArgumentParser(description="Real-Time AR Word Search Solver")
    parser.add_argument("--source", default="0", help="Camera index, URL, video path, or folder")
    parser.add_argument("--words", required=True, help="Path to words.txt (one word per line)")
    parser.add_argument("--detect-width", type=int, default=640, help="Downscale width for SEARCH/LOCK")
    parser.add_argument("--mirror", action="store_true", help="Mirror webcam frame horizontally")
    parser.add_argument("--voting-window", type=int, default=5, help="TemporalVoter window size")
    parser.add_argument("--voting-interval", type=int, default=10, help="Vote every N TRACK frames")
    parser.add_argument("--cover-interval", type=int, default=4, help="Refresh warped for occlusion check")
    parser.add_argument("--snapshot-dir", default="snapshots", help="Directory for saved snapshots")
    parser.add_argument("--templates", default=None, help="Optional path to letters.npz")
    parser.add_argument("--free-path",action="store_true",help="Enable bonus free-path word search")
    parser.add_argument("--verbose-log",action="store_true",help="Print detailed LOCK/READ/VOTING logs")

    args = parser.parse_args()

    app = ARWordSearchApp(
        source=parse_source(args.source),
        words_path=args.words,
        detect_width=args.detect_width,
        mirror=args.mirror,
        voting_window=args.voting_window,
        voting_interval=args.voting_interval,
        cover_interval=args.cover_interval,
        snapshot_dir=args.snapshot_dir,
        template_path=args.templates,
        free_path=args.free_path,#####
    )
    app.verbose_log = args.verbose_log
    app.run()


if __name__ == "__main__":
    main()