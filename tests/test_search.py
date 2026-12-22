"""Unit tests for the T3 search engine (no images needed)."""

import numpy as np
import pytest

from ar_wordsearch.letters import ALPHABET, LetterReader
from ar_wordsearch.search import exact_search, load_words, search_words, tolerant_search

GRID = [
    "CATXLEVEL",
    "XOXXXXXXX",
    "XXGXXXXXX",
    "DOGXXXXXX",
    "XXXXXXXXX",
]


def make_grid(rows, conf=0.95, cands=None, rotation=0):
    """Build a LetterGrid from strings. cands: {(r,c): [(letter, score), ...]}"""
    R, C = len(rows), len(rows[0])
    s = np.full((R * C, 26), 0.1, np.float32)
    for r in range(R):
        for c in range(C):
            s[r * C + c, ALPHABET.index(rows[r][c])] = conf
    for (r, c), lst in (cands or {}).items():
        s[r * C + c] = 0.1
        for l, v in lst:
            s[r * C + c, ALPHABET.index(l)] = v
    return LetterReader._to_grid(s, R, C, rotation)


def test_all_eight_directions():
    g = np.array([list("ABC"), list("DEF"), list("GHI")])
    expect = {"ABC": "R", "CBA": "L", "ADG": "B", "GDA": "T",
              "AEI": "BR", "IEA": "TL", "GEC": "TR", "CEG": "BL"}
    for w, d in expect.items():
        occ = exact_search(g, w)
        assert len(occ) == 1 and occ[0][1] == d, w


def test_palindrome_counted_once():
    g = make_grid(GRID)
    m = search_words(g, ["LEVEL"])[0]
    assert m.status == "found" and m.others == []
    assert m.cells == [(0, 4), (0, 5), (0, 6), (0, 7), (0, 8)] or \
        m.cells == [(0, 8), (0, 7), (0, 6), (0, 5), (0, 4)]


def test_word_appearing_twice_and_crossing_words():
    g = make_grid(GRID)
    cat, cog, dog = search_words(g, ["CAT", "COG", "DOG"])
    assert cat.cells == [(0, 0), (0, 1), (0, 2)]
    assert cog.direction == "BR" and cog.cells[-1] == (2, 2)
    assert dog.found and dog.cells == [(3, 0), (3, 1), (3, 2)]
    # "CO": once SE?  no - C(0,0) O(1,1) is SE, and that's the only one
    xx = search_words(g, ["XO"])[0]
    assert xx.found and len(xx.others) >= 1             # several occurrences reported
    assert set(cog.cells) & set(cat.cells) == {(0, 0)}  # crossing words share a cell


def test_missing_word_not_reported():
    g = make_grid(GRID)
    m = search_words(g, ["ROBOT"])[0]
    assert m.status == "missing" and not m.found and m.cells == []


def test_tolerant_accepts_uncertain_cell():
    # (3,1) was read as Q but O was a close second -> DOG found "with doubt"
    rows = [r for r in GRID]
    rows[3] = "DQGXXXXXX"
    g = make_grid(rows, cands={(3, 1): [("Q", 0.81), ("O", 0.79), ("D", 0.70)]})
    m = search_words(g, ["DOG"])[0]
    assert m.status == "uncertain"
    assert m.substitutions == [((3, 1), "Q", "O")]


def test_tolerant_rejects_confident_cell():
    rows = [r for r in GRID]
    rows[3] = "DQGXXXXXX"
    g = make_grid(rows)                                 # Q read with 0.95 confidence
    assert search_words(g, ["DOG"])[0].status == "missing"


def test_tolerant_rejects_letter_not_in_top3():
    rows = [r for r in GRID]
    rows[3] = "DQGXXXXXX"
    g = make_grid(rows, cands={(3, 1): [("Q", 0.80), ("B", 0.78), ("D", 0.76), ("O", 0.75)]})
    assert tolerant_search(g, "DOG") is None


def test_rotation_maps_back_to_original_cells():
    # original (T2) grid has "CAT" written bottom-to-top in column 0
    orig = ["TX", "AX", "CX"]
    g = make_grid(orig)
    assert search_words(g, ["CAT"])[0].cells == [(2, 0), (1, 0), (0, 0)]
    # the same grid read rotated 90 deg CCW: cells must still be T2 coordinates
    g1 = make_grid(orig, rotation=1)
    m = search_words(g1, ["CAT"])[0]
    assert m.found and m.cells == [(2, 0), (1, 0), (0, 0)]


def test_load_words(tmp_path):
    p = tmp_path / "w.txt"
    p.write_text("camera\n\n  Pixel \nCAMERA\nedge-2\nx\n", encoding="utf-8")
    assert load_words(p) == ["CAMERA", "PIXEL", "EDGE"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
