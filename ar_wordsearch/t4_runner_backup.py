import cv2
import argparse
import time

from .grid import detect_grid
from .letters import LetterReader, extract_grid_glyphs
from .search import load_words, solve
from .tracking import TrackingStateMachine, GridStabilizer, TrackingState, draw_state
from .t4_tracking_new import OpticalFlowTracker


class T4Runner:
    def __init__(self, source):
        self.source = source
        self.machine = TrackingStateMachine()
        self.stabilizer = GridStabilizer(window_size=5, movement_threshold=5.0)
        self.tracker = OpticalFlowTracker()
        self.grid = None
        self.reader = LetterReader()
        self.words = load_words('Images/words.txt')
        self.solve_result = None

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

                if state == TrackingState.SEARCH:
                    result = detect_grid(frame)
                    if result.found and result.corners is not None:
                        self.grid = result
                        self.stabilizer.reset()
                        self.machine.transition('grid_detected')
                        print('Grid detected. Entering LOCK.')

                elif state == TrackingState.LOCK:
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
                        start_time = time.perf_counter()
                        glyphs = extract_grid_glyphs(
                            self.grid.warped, self.grid.n_rows, self.grid.n_cols
                        )
                        self.solve_result = solve(
                            self.reader, glyphs, self.grid.n_rows,
                            self.grid.n_cols, self.words
                        )
                        elapsed = (time.perf_counter() - start_time) * 1000
                        print('\\n--- T3 READING RESULTS ---')
                        for match in self.solve_result.matches:
                            print(match)
                        print(f'Reading and solving time: {elapsed:.2f} ms')
                        print('--------------------------\\n')
                        initialized = self.tracker.initialize(frame, self.grid.corners)
                        self.machine.transition('read_complete')
                        if initialized:
                            print('Optical Flow initialized. Entering TRACK.')
                        else:
                            print('Could not initialize enough tracking points.')

                elif state == TrackingState.TRACK:
                    success, updated_corners, metrics = self.tracker.update(frame)
                    if success:
                        self.grid.corners = updated_corners
                        print(
                            f"TRACK: points={metrics['points']}, "
                            f"inliers={metrics['inliers']}, "
                            f"reprojection error={metrics['reprojection_error']:.2f}px"
                        )
                    else:
                        print(f'Tracking failed: {metrics}. Entering LOST.')
                        self.machine.transition('tracking_failed')
                        self.tracker.reset()

                elif state == TrackingState.LOST:
                    self.machine.transition('retry_search')
                    self.grid = None
                    self.stabilizer.reset()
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


def main():
    parser = argparse.ArgumentParser(description='T4 tracking runner')
    parser.add_argument('--source', default='http://192.168.1.106:8080/video', help='Camera URL, webcam index, or video path')
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    T4Runner(source).run()


if __name__ == '__main__':
    main()
