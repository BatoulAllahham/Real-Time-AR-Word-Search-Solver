from collections import deque
import numpy as np

from .search import exact_search, search_words, SolveResult


class TemporalVoter:
    def __init__(self, reader, n_rows, n_cols, window_size=5):
        if window_size < 2:
            raise ValueError('window_size must be at least 2')
        self.reader = reader
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.window_size = window_size
        self.history = deque(maxlen=window_size)

    def reset(self):
        self.history.clear()

    def add_frame(self, glyphs):
        grids = self.reader.read_grid_all(
            glyphs, self.n_rows, self.n_cols
        )
        scores = np.stack([g.scores for g in grids], axis=0)
        self.history.append(scores)

        if len(self.history) < self.window_size:
            return None

        averaged = np.mean(np.stack(self.history, axis=0), axis=0)
        return [
            self.reader._to_grid(
                averaged[k], self.n_rows, self.n_cols, k
            )
            for k in range(4)
        ]

    def solve_voted(self, grids, words):
        if grids is None or len(grids) != 4:
            raise ValueError('Expected four voted orientation grids')

        best = None
        best_key = None
        counts = {}

        for k, grid in enumerate(grids):
            found = sum(
                1 for word in words
                if exact_search(grid.letters, word)
            )
            counts[k] = found
            key = (found, float(grid.conf.mean()))

            if best_key is None or key > best_key:
                best = grid
                best_key = key

        return SolveResult(
            best,
            search_words(best, words),
            best.rotation,
            counts
        )

    @property
    def samples_count(self):
        return len(self.history)
