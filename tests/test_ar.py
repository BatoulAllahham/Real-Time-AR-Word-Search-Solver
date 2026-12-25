import numpy as np
from ar_wordsearch.ar import (
    AROverlay,
    covered_from_fractions,
    hide_cells,
    normalize_results,
    quad_is_valid,
)


def test_normalize_results_valid_and_uppercase():
    raw = {
        "camera": {"found": True, "cells": [(0, 0), (0, 1)]},
        "missing": {"found": False, "cells": []},
    }
    clean = normalize_results(raw)
    assert clean["CAMERA"] == {"found": True, "cells": [(0, 0), (0, 1)]}
    assert clean["MISSING"] == {"found": False, "cells": []}


def test_normalize_results_rejects_malformed_entries():
    raw = {
        "bad_cells": {"found": True, "cells": [(0.5, 1)]},
        "not_dict": "invalid",
        "empty_found": {"found": True, "cells": []},
    }
    clean = normalize_results(raw)
    assert clean["BAD_CELLS"] == {"found": False, "cells": []}
    assert "NOT_DICT" not in clean
    assert clean["EMPTY_FOUND"] == {"found": False, "cells": []}


def test_quad_is_valid():
    valid_square = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    tiny_square = np.array([[0, 0], [5, 0], [5, 5], [0, 5]], dtype=np.float32)
    nan_quad = np.array([[0, 0], [np.nan, 0], [100, 100], [0, 100]], dtype=np.float32)

    assert quad_is_valid(valid_square) is True
    assert quad_is_valid(tiny_square) is False
    assert quad_is_valid(nan_quad) is False


def test_covered_from_fractions_safety_cap():
    # More than 60% covered -> treated as false alarm, returns empty set
    all_skin = np.ones((4, 4), dtype=np.float32)
    assert covered_from_fractions(all_skin) == set()

    # Single cell covered -> returned properly
    one_cell = np.zeros((4, 4), dtype=np.float32)
    one_cell[1, 2] = 0.8
    assert covered_from_fractions(one_cell) == {(1, 2)}


def test_hide_cells_zeros_expected_region():
    mask = np.full((100, 100), 255, dtype=np.uint8)
    updated = hide_cells(mask, covered={(0, 0)}, origin=(0, 0))
    assert updated[0, 0] == 0
    assert updated[99, 99] == 255


def test_ar_overlay_handles_none_grid_without_crashing():
    overlay = AROverlay(["CAMERA", "BLUR"])
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = overlay(frame, res=None)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8