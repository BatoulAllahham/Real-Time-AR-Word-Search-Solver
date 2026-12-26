# AI_LOG

## T1 Video Pipeline and Preprocessing

**Assistant used:** Qwen.

**What it was used for**

- Designing the VideoSource class (handling unified I/O for camera, video, static image, and image folder).
- Designing the run_live_loop with FPS tracking (exponential smoothing), stage timing, pause/resume, and snapshot functionality.
- Implementing the dual-resolution strategy (resize_to_width with INTER_AREA, and map_points_to_full for coordinate mapping).
- Writing the quantitative filter evaluation script: adding artificial Gaussian noise + Motion Blur, and calculating PSNR and execution time for Gaussian, Median, and Bilateral filters.
- Writing the thresholding evaluation script: adding an artificial gradient shadow to compare Global (Otsu) vs. Local (Adaptive) thresholding.
- Debugging: cv2.imshow freezing the Jupyter Notebook kernel (fixed by using matplotlib and IPython.display.clear_output for notebook testing, while keeping cv2.imshow for the final .py script).
- Debugging: ValueError: operands could not be broadcast together in add_artificial_shadow (fixed by adding np.expand_dims(gradient, axis=-1) to match the 3-channel image shape).
- Debugging: Camera connection error in Jupyter.

**Accepted**

- VideoSource class with a unified .read() interface that returns True, frame.copy() for static images to prevent memory mutation in the main loop.
- Dual-resolution pipeline: processing the small_frame (640px width) for heavy operations to maintain >15 FPS, while keeping last_frame at full resolution for future OCR.
- Bilateral Filter (d=7, sigma_color=75, sigma_space=75) as the default preprocess_small_fn because it achieved the highest PSNR (16.90 dB) and preserves edges better than Gaussian/Median under combined noise and motion blur.
- Adaptive Thresholding (cv2.ADAPTIVE_THRESH_GAUSSIAN_C, block_size=25, C=10) for binary conversion, as it successfully handles uneven lighting and shadows where Otsu fails.
- Exponential smoothing for FPS calculation (0.9 _ fps + 0.1 _ inst_fps) to prevent jittery UI updates.

**Rejected / changed**

- Applying the heavy bilateral_filter to the full-resolution frame: rejected because it dropped the FPS significantly. Changed to apply it only to the small_frame via a separate preprocess_small_fn argument.
- Using cv2.imshow and cv2.waitKey directly in Jupyter Notebook: rejected because it freezes the browser kernel. Changed to use matplotlib.pyplot with clear_output(wait=True) for notebook development, while keeping cv2.imshow for the final standalone script.
- Otsu's Global Thresholding for the live pipeline: rejected after the shadow experiment showed it completely erases text in dark/shadowed regions.
- Initial add_artificial_shadow implementation: rejected because it threw a ValueError due to shape mismatch between the 2D gradient and 3D image. Fixed by expanding the gradient dimensions.
- Using a simple while True loop without stage timing in the initial draft: changed at our request to include time.perf_counter() for every pipeline stage (read, prep, downscale, grid, ui) to easily identify bottlenecks later.
- Saving snapshots as processed (binary) images: rejected. Changed to save last_frame (original full-res BGR) to preserve maximum quality for T3 (Letter Recognition).

## T2 - Grid Detection (grid.py)

**Assistant used:** Claude.

**What it was used for**
- Drafting the initial version of `grid.py` and iterating toward a simpler grid-detection flow.
- Reviewing corner-labeling gaps after noticing the detected corners were not marked on the image.

**Accepted**
- Selecting the most regular grid candidate during detection.

**Rejected / changed**
- FFT-based periodicity estimation: replaced with a projection profile approach for simpler interpretation and easier debugging.
- Unlabeled corner output: added corner numbering/markers on the rendered image to verify corner ordering visually.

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
  because the experiment showed it helps (94.8% -> 96.2% on held-out fonts).

**Rejected / changed**

- Tolerant-search threshold 0.80 (a guess): changed to 0.88 after measuring it
  (0 of 900 absent words falsely found).
- Loosening the tolerant search to find EDGE in puzzle.png: rejected (G not in the
  top-3; it would also let absent words be found).
- Holes as a strong penalty alone: rejected (hurts under motion blur); kept small,
  together with re-ranking.
- Sans-serif templates only: changed at our request to 12 fonts (+ Times, Courier);
  96.0% -> 96.2% on unseen fonts.
- Removing the +-1 px slide: rejected (puzzle.png drops from 7 to 3-5 of 8 words).
- Bugs fixed: L-shaped frame piece in corner cells (FRAME_FILL rule).
- T2 addition: `fit_cells_to_letters` centres the cells on the
  letters (sheets with a margin 94-97% -> 100%), with a median blur against noise.
- T4/T5 fixes : voting rotated the scores twice (wrong cells
  on a rotated sheet); the app quit on the first dropped camera frame.

## T5 - AR Overlay (ar.py)

**Assistant used:** Claude.

**What it was used for**
- Assisting with the initial `ar.py` and unit tests, and adding walkthrough explanations.
- Hardening and speeding up rendering: ROI-scoped RGBA projection with `uint16` blending, T3 result validation, Hold/Ghost persistence, paper-relative skin occlusion masking, adaptive corner smoothing, rate-limited logging, and exception-safe `__call__` behavior.

**Accepted**
- Single-pass RGBA overlay projection restricted to the active bounding-box ROI verified on real images.
- Hold/Ghost hysteresis and input/quad safety guards to prevent crashes and flicker.

**Rejected / changed**
- Initial unguarded overlay rendering and full-frame blending: replaced with validated caching, ROI projection, and fallback rendering so malformed inputs or dropped detections do not break the stream.
## B2 - Free-Path Word Search and Multiple Path Navigation

**Algorithm** Got inspired by some online resources like Word Search II on youtube: https://youtu.be/asbcE9mZz_U?si=Whs0FaLHt6lzzyCH and AlgoMonster website https://algo.monster/liteproblems/212.

**Assistant used:** ChatGPT (web interface).

**What it was used for**

- Reviewing the existing Trie-based DFS and Backtracking implementation and preparing it for integration with the main project.
- Identifying the required modifications in `bonus.py`, `search.py`, `tracking.py`, `__main__.py`, and `ar.py`.
- Integrating free-path search with the existing letter recognition, grid orientation selection, temporal voting, and AR overlay pipeline.
- Implementing interactive navigation between multiple occurrences of the same word.

**Accepted**

- Trie-based DFS with Backtracking and prefix pruning, supporting all eight neighboring directions without reusing cells within the same path.
- Supporting both Python lists and NumPy arrays as input to `WordSearchSolver` for compatibility with `LetterGrid.letters`.
- Extending orientation selection and `TemporalVoter.solve_voted()` to support free-path search.
- Adding the optional `--free-path` command-line flag to preserve the original straight-line search behavior by default.
- Keeping straight-line tolerant search as a fallback when no exact free path is found.
- Managing path selection in `ARWordSearchApp` without rerunning the search whenever the user switches between paths.
- Reusing the existing polyline rendering implementation in `ar.py`, with directional arrows and an indicator showing the selected word and current path index.

**Rejected / changed**

- Maintaining independent path-selection states in both the bonus solver and the main application: changed to use the main application as the source of truth for interactive navigation.
- Counting reversed paths of palindromic words as separate occurrences: changed to count them as a single occurrence.
- Retaining path-selection information after tracking loss or pipeline reset: changed to clear the selected word, path indices, and overlay information to prevent stale results.
- Integration error during the `READ` state: `solve_result_to_overlay_dict()` received two positional arguments while its original definition accepted only one. The proposed fix extended the function signature to accept path indices while maintaining backward compatibility.
- Free-path tolerant search was not implemented; the existing straight-line tolerant search was retained as a fallback to avoid introducing additional complexity and potentially incorrect matches.
