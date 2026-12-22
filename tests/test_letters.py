"""Unit tests for the T3 letter reader."""

import os

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import detect_grid
from ar_wordsearch.letters import (GLYPH, LetterReader, _unit_rows, count_holes,
                                   extract_glyph, extract_grid_glyphs)
from ar_wordsearch.search import load_words, solve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def reader():
    return LetterReader()


@pytest.fixture(autouse=True)
def run_from_project_root(monkeypatch):
    monkeypatch.chdir(ROOT)          # so "Images/..." paths work from anywhere


def test_vectorised_ncc_equals_cv2_matchtemplate():
    rng = np.random.default_rng(0)
    a = rng.random((GLYPH, GLYPH), dtype=np.float32)
    b = rng.random((GLYPH, GLYPH), dtype=np.float32)
    ours = float((_unit_rows(a.reshape(1, -1)) @ _unit_rows(b.reshape(1, -1)).T)[0, 0])
    cv = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
    assert abs(ours - cv) < 1e-4


def test_read_cell_cv2_equals_fast_grid_path(reader):
    """read_cell uses cv2.matchTemplate; the grid uses the matrix version."""
    g = detect_grid(cv2.imread("Images/example_2.jpg"))
    glyphs = extract_grid_glyphs(g.warped, g.n_rows, g.n_cols)[:12]
    fast = reader.score_all(glyphs)
    slow = reader.score_all(glyphs, use_cv2=True)
    assert np.abs(fast - slow).max() < 0.01
    assert (fast.argmax(axis=2) == slow.argmax(axis=2)).all()


def test_holes():
    img = np.zeros((60, 100), np.uint8)
    cv2.circle(img, (30, 30), 20, 255, 5)
    assert count_holes(img) == 1                     # like O
    cv2.circle(img, (68, 30), 20, 255, 5)
    assert count_holes(img) == 2                     # like B
    assert count_holes(np.pad(np.full((20, 5), 255, np.uint8), 5)) == 0   # like I


def test_empty_cell():
    blank = np.full((48, 48), 200, np.uint8)
    assert extract_glyph(blank).empty
    noisy = np.clip(blank + np.random.default_rng(0).normal(0, 3, blank.shape), 0, 255).astype(np.uint8)
    assert extract_glyph(noisy).empty


def test_grid_line_at_cell_edge_ignored(reader):
    cell = np.full((48, 48), 255, np.uint8)
    cv2.putText(cell, "L", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)
    cell[:, 0:3] = 0                                  # thick grid line on the left
    r = reader.read_cell(cell)
    assert r.letter == "L" and len(r.candidates) == 3


def test_frame_corner_in_cell_ignored(reader):
    # a corner cell can contain an L-shaped piece of the thick outer grid frame
    cell = np.full((48, 48), 255, np.uint8)
    # (seen on example_1 rotated 90 deg: without the FRAME_FILL rule this Z reads as Y)
    cv2.putText(cell, "Z", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 3)
    cell[5, 5:] = 0                                   # frame: top ...
    cell[5:, 5] = 0                                   # ... and left, joined
    assert reader.read_cell(cell).letter == "Z"


@pytest.mark.parametrize("name,path", [("example_1", "Images/example_1.png"),
                                       ("example_2", "Images/example_2.jpg")])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_reads_examples_in_any_rotation(reader, name, path, k):
    g = detect_grid(cv2.imread(path))
    assert g.found
    warped = np.ascontiguousarray(np.rot90(g.warped, k))
    R, C = (g.n_rows, g.n_cols) if k % 2 == 0 else (g.n_cols, g.n_rows)
    words = load_words("Images/words.txt")
    res = solve(reader, extract_grid_glyphs(warped, R, C), R, C, words)
    gt = np.array([list(l) for l in open(f"data/ground_truth/{name}.txt").read().split()])
    assert (res.grid.letters == gt).all()            # orientation undone + 100% letters
    assert res.rotation == (4 - k) % 4
    assert {m.word for m in res.matches if m.found} >= {"CAMERA", "PIXEL", "FILTER", "CORNER"}
    assert not next(m for m in res.matches if m.word == "ROBOT").found


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
