import cv2
import numpy as np
import argparse
import time

from .grid import detect_grid
from .letters import LetterReader, extract_grid_glyphs
from .search import load_words, solve
from .tracking import TrackingStateMachine, GridStabilizer, TrackingState, draw_state
from .t4_tracking_new import OpticalFlowTracker
from .t4_voting_new import TemporalVoter


class T4Runner:
    def __init__(self, source, page=1):
        self.source = source
        self.page = page
        self.machine = TrackingStateMachine()
        self.stabilizer = GridStabilizer(window_size=5, movement_threshold=5.0)
        self.tracker = OpticalFlowTracker()
        self.grid = None
        self.reader = LetterReader()
        self.words = load_words('Images/words.txt' if page == 1 else 'Images/words2.txt')
        self.solve_result = None
        self.total_frames = 0
        self.full_detection_calls = 0
        self.state_frames = {state: 0 for state in TrackingState}
        self.blur_started_at = None
        self.max_blur_duration = 2.0
        self.temporal_voter = None
        self.track_frame_count = 0
        self.voting_interval = 5
        self.min_cell_width_px = float("inf")
        self.min_cell_height_px = float("inf")
        self.min_cell_edge_px = float("inf")
        self.voted_grids = None

    def print_statistics(self):
        if self.total_frames == 0:
            print("No frames processed.")
            return
        percentage = self.full_detection_calls / self.total_frames * 100
        print("\n--- T4 PERFORMANCE STATISTICS ---")
        print(f"Total frames: {self.total_frames}")
        print(f"Full detection calls: {self.full_detection_calls}")
        print(f"Full detection ratio: {percentage:.2f}%")
        for state, count in self.state_frames.items():
            print(f"{state.name} frames: {count}")
        if self.min_cell_edge_px < float("inf"):
            print(f"Minimum cell width: {self.min_cell_width_px:.2f}px")
            print(f"Minimum cell height: {self.min_cell_height_px:.2f}px")
            print(f"Minimum cell edge: {self.min_cell_edge_px:.2f}px")
        print("---------------------------------\n")

    def measure_cell_size(self, corners):
        if self.grid is None or self.grid.n_rows <= 0 or self.grid.n_cols <= 0:
            return None
        c = np.asarray(corners, dtype=np.float32)
        top = float(np.linalg.norm(c[1] - c[0])) / self.grid.n_cols
        bottom = float(np.linalg.norm(c[2] - c[3])) / self.grid.n_cols
        right = float(np.linalg.norm(c[2] - c[1])) / self.grid.n_rows
        left = float(np.linalg.norm(c[3] - c[0])) / self.grid.n_rows
        width = min(top, bottom)
        height = min(left, right)
        edge = min(width, height)
        self.min_cell_width_px = min(self.min_cell_width_px, width)
        self.min_cell_height_px = min(self.min_cell_height_px, height)
        self.min_cell_edge_px = min(self.min_cell_edge_px, edge)
        return width, height, edge

    def build_current_warp(self, frame, corners):
        if self.grid is None or self.grid.warped is None:
            return None
        height, width = self.grid.warped.shape[:2]
        src = np.asarray(corners, dtype=np.float32)
        dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        homography = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(frame, homography, (width, height))

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open video source: {self.source}')

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print('Could not read frame. Stopping.')
                    break

                display = frame.copy()
                state = self.machine.state
                self.total_frames += 1
                self.state_frames[state] += 1

                if state == TrackingState.SEARCH:
                    self.full_detection_calls += 1
                    result = detect_grid(frame)
                    if result.found and result.corners is not None:
                        self.grid = result
                        self.stabilizer.reset()
                        self.machine.transition('grid_detected')
                        print('Grid detected. Entering LOCK.')

                elif state == TrackingState.LOCK:
                    self.full_detection_calls += 1
                    result = detect_grid(frame)
                    if not result.found or result.corners is None:
                        self.stabilizer.reset()
                        self.machine.transition('grid_lost')
                        self.grid = None
                        print('Grid lost. Returning to SEARCH.')
                    else:
                        self.grid = result
                        stable, movement = self.stabilizer.update(result.corners)
                        if stable:
                            self.machine.transition('paper_stable')
                            print(f'Grid locked. Mean movement: {movement:.2f} px')

                elif state == TrackingState.READ:
                    if self.grid is None or self.grid.warped is None:
                        self.machine.transition('grid_lost')
                        self.grid = None
                        print('READ failed: no valid grid. Returning to SEARCH.')
                    else:
                        print(f'READ DEBUG: rows={self.grid.n_rows}, cols={self.grid.n_cols}, warped_shape={self.grid.warped.shape}, corners={self.grid.corners.tolist()}')
                        cv2.imwrite('t4_read_debug.png', self.grid.warped)
                        start_time = time.perf_counter()
                        glyphs = extract_grid_glyphs(
                            self.grid.warped, self.grid.n_rows, self.grid.n_cols
                        )
                        page1_words = load_words("Images/words.txt")
                        page2_words = load_words("Images/words2.txt")
                        result1 = solve(self.reader, glyphs, self.grid.n_rows, self.grid.n_cols, page1_words)
                        result2 = solve(self.reader, glyphs, self.grid.n_rows, self.grid.n_cols, page2_words)
                        found1 = sum(m.status == "found" for m in result1.matches)
                        found2 = sum(m.status == "found" for m in result2.matches)
                        if found1 >= 4 and found1 >= found2 + 2:
                            detected_page, detected_words, detected_result = 1, page1_words, result1
                        elif found2 >= 4 and found2 >= found1 + 2:
                            detected_page, detected_words, detected_result = 2, page2_words, result2
                        else:
                            detected_page = self.page
                            detected_words = self.words
                            detected_result = result1 if self.page == 1 else result2
                        if detected_page != self.page:
                            print(f"AUTOMATIC PAGE CHANGE: {self.page} -> {detected_page} (page 1: {found1}/9, page 2: {found2}/9)")
                            self.page = detected_page
                            self.words = detected_words
                        else:
                            print(f"PAGE DETECTION: page {self.page} (page 1: {found1}/9, page 2: {found2}/9)")
                        self.solve_result = detected_result
                        elapsed = (time.perf_counter() - start_time) * 1000
                        print('\\n--- T3 READING RESULTS ---')
                        for match in self.solve_result.matches:
                            print(match)
                        print(f'Reading and solving time: {elapsed:.2f} ms')
                        print('--------------------------\\n')
                        initialized = self.tracker.initialize(frame, self.grid.corners)
                        self.temporal_voter = TemporalVoter(
                            self.reader, self.grid.n_rows, self.grid.n_cols, 5
                        )
                        self.track_frame_count = 0
                        self.voted_grids = None
                        self.machine.transition('read_complete')
                        if initialized:
                            print('Optical Flow initialized. Entering TRACK.')
                        else:
                            print('Could not initialize enough tracking points.')

                elif state == TrackingState.TRACK:
                    success, updated_corners, metrics = self.tracker.update(frame)
                    if success:
                        self.grid.corners = updated_corners
                        if metrics.get('blurred', False):
                            if self.blur_started_at is None:
                                self.blur_started_at = time.monotonic()
                            blur_duration = time.monotonic() - self.blur_started_at
                            if blur_duration >= self.max_blur_duration:
                                print('Blur persisted for 2 seconds. Entering LOST.')
                                self.machine.transition('tracking_failed')
                                self.tracker.reset()
                                self.blur_started_at = None
                            else:
                                print(
                                    f"TRACK: BLUR detected, score={metrics['blur_score']:.2f}, "
                                    f"duration={blur_duration:.2f}s. Keeping last reliable position."
                                )
                        else:
                            self.blur_started_at = None
                            print(
                                f"TRACK: points={metrics['points']}, "
                                f"inliers={metrics['inliers']}, "
                                f"reprojection error={metrics['reprojection_error']:.2f}px"
                            )
                            self.track_frame_count += 1
                            cell_metrics = self.measure_cell_size(updated_corners)
                            if cell_metrics is not None and self.track_frame_count % self.voting_interval == 0:
                                width_px, height_px, edge_px = cell_metrics
                                print(f"CELL SIZE: width={width_px:.2f}px, height={height_px:.2f}px, smallest edge={edge_px:.2f}px")
                            if self.temporal_voter is not None and self.track_frame_count % self.voting_interval == 0:
                                warped = self.build_current_warp(frame, updated_corners)
                                if warped is not None:
                                    glyphs = extract_grid_glyphs(
                                        warped, self.grid.n_rows, self.grid.n_cols
                                    )
                                    voted_grids = self.temporal_voter.add_frame(glyphs)
                                    if voted_grids is None:
                                        print(
                                            f'TEMPORAL VOTING: sample '
                                            f'{self.temporal_voter.samples_count}/5'
                                        )
                                    else:
                                        self.voted_grids = voted_grids
                                        self.solve_result = self.temporal_voter.solve_voted(
                                            voted_grids, self.words
                                        )
                                        print('\\n--- TEMPORAL VOTING RESULTS ---')
                                        for match in self.solve_result.matches:
                                            print(match)
                                        print('--------------------------------\\n')
                    else:
                        print(f'Tracking failed: {metrics}. Entering LOST.')
                        self.machine.transition('tracking_failed')
                        self.tracker.reset()

                elif state == TrackingState.LOST:
                    self.machine.transition('retry_search')
                    self.grid = None
                    self.stabilizer.reset()
                    if self.temporal_voter is not None:
                        self.temporal_voter.reset()
                    self.temporal_voter = None
                    self.track_frame_count = 0
                    self.voted_grids = None
                    print('Returning to SEARCH for full grid detection.')

                if self.grid is not None and self.grid.corners is not None:
                    corners = self.grid.corners.astype(int)
                    cv2.polylines(display, [corners], True, (0, 255, 0), 2)

                draw_state(display, self.machine)
                cv2.imshow('T4 - Tracking and Robustness', display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.print_statistics()


def main():
    parser = argparse.ArgumentParser(description='T4 tracking runner')
    parser.add_argument('--source', default='http://192.168.1.106:8080/video', help='Camera URL, webcam index, or video path')
    parser.add_argument('--page', type=int, choices=[1, 2], default=1, help='Word list page: 1 or 2')
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    T4Runner(source, page=args.page).run()


if __name__ == '__main__':
    main()
