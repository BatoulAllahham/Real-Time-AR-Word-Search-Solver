# AI_LOG

## T3 - Letter Recognition and Word Search

**Assistant used:** Claude (Claude Code, in VS Code).

**What it was used for**
- Designing and writing `ar_wordsearch/letters.py`, `ar_wordsearch/search.py`,
  `ar_wordsearch/solve_image.py`, `tools/make_templates.py`,
  `expirements/t3_eval_reader.py` and the tests in `tests/`.
- Debugging: K read as X after a 90-degree rotation (fixed with a +-1 px
  template-matching search window); highlight-band corners glued to letters (fixed
  with a centroid rule for extra components).
- Running the experiment (confusion matrix, ablation) and calibrating the
  tolerant-search thresholds from the measured confidence distributions.

**Accepted**
- Template matching as a single matrix product (verified equal to
  `cv2.matchTemplate(TM_CCOEFF_NORMED)` by a unit test).
- Orientation: templates pre-rotated 4 ways, orientation chosen by the number
  of words found (mean confidence only breaks ties).
- Discriminative re-ranking of close top-2 candidates (O/Q, D/O ...), kept
  because the experiment showed it helps (92.6% -> 93.8% on held-out fonts).

**Rejected / changed**
- First tolerant-search threshold (`LOW_CONF = 0.80`) was a guess: replaced by
  0.88 after measuring it on the held-out cells (46% of misreads marked doubtful,
  35% correctable) with 0 false detections on 900 random absent words
  (near-miss words: 21 of 3,547 reported `uncertain`, all on puzzle.png).
- Loosening the tolerant search so EDGE is found in `puzzle.png`: rejected -
  the correct letter (G) is not in the cell's top-3, and allowing it would
  also let absent words be "found".
- Holes as a strong penalty on their own: the experiment showed they hurt
  under motion blur, so the penalty stays small and is combined with re-ranking.
- Templates in sans-serif fonts only: changed at our request. Added Times New Roman
  (serif) and Courier New (monospace), then measured both template sets on the
  same unseen fonts: 96.0% -> 96.2% (top-3 98.6% -> 99.5%), but puzzle.png
  95.8% -> 92.4%. We kept all 12 fonts and report the trade-off.
- Removing the +-1 px template-matching slide (suggested after the synthetic test
  showed no gain): rejected after testing on real images - without it puzzle.png
  finds only 3-5 of 8 words when rotated (7 of 8 with it).
- Corner-cell bug (found while testing example_1 rotated 90 deg): a thin L-shaped
  piece of the outer grid frame was kept as part of the letter (read K 0.43).
  Fixed with one rule (a component as large as the cell but <10% ink is the
  frame); checked first that no real letter spans more than 66% of a cell.
  Experiment numbers unchanged; new unit test added.
- Added verbose=True to solve()/search_words() and --verbose to solve_image, at our
  request, to print whether each word was decided by the exact or the tolerant search.
- T2 addition (with Judy's agreement, additions only): `fit_cells_to_letters` and
  `ink_band_centers` in grid.py, called at the end of detect_grid. Cells were cut
  from the black frame, so a white margin inside the frame made them drift off the
  letters (L read as I, B as R, Q as O at the grid edges). The grid edges are now
  placed half a pitch around the first/last letter rows and columns (from the
  projection profile); the old result is kept if the bands can't be measured.
  Generated sheets with a margin: 94-97% -> 100%; examples unchanged (100%).
- Direction names changed from compass (E, W, S, N, SE, ...) to R, L, B, T, BR, TL, TR, BL at our request.
- Renamed find_occurrences to exact_search at our request.
- Added a 5x5 median blur before counting letter bands in fit_cells_to_letters
  (grid.py), so noise no longer makes it fall back (sheetC_noise: BLUR found again).
