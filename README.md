````markdown
# Real-Time AR Word Search Solver

A modular computer vision pipeline that detects a word search grid in real time, reads and solves target words, tracks the page across frames, and projects highlighted strokes back onto the video feed.

## Architecture

- **T1 — Video Input (`video.py`, `preprocess.py`):** Streams frames from camera indices, video files, image folders, or network streams.
- **T2 — Grid Detection & Rectification (`grid.py`):** Locates grid corners, estimates homography, and warps cells to a uniform space.
- **T3 — Template Matching & Word Search (`letters.py`, `search.py`):** Extracts glyphs and matches target word coordinates.
- **T4 — Tracking & Temporal Voting (`tracking.py`):** to reduce full detections and stabilize predictions.
- **T5 — AR Overlay (`ar.py`):** Renders RGBA strokes inside a bounding-box ROI, applies adaptive corner smoothing, holds/ghosts transient dropouts, masks hand occlusions against a paper baseline, and draws the status bar.

- **B2 — Free-Path Word Search (`bonus.py`):** Uses Trie-based DFS
  and Backtracking to find words along non-linear paths across
  eight neighboring directions without reusing cells.
  Supports multiple occurrences and interactive path navigation.

## Setup

Use Python 3.11 with OpenCV and NumPy installed in your environment:

```bash
python -m pip install -r requirements.txt
```
````

## Running the Demo

Run the package as a module from the repository root:

```bash
python -m ar_wordsearch --source 0 --words words.txt

```

### Common Options

```bash
# Mirrored webcam feed with custom detection width
python -m ar_wordsearch --source 0 --words words.txt --mirror --detect-width 640

# Video file, image, or folder input
python -m ar_wordsearch --source Images/example_2.jpg --words words.txt
python -m ar_wordsearch --source data/photos/sheetC_video.mp4 --words data/photos/sheetC_words.txt
### IP Camera / Network Stream

# MJPEG / HTTP stream from a phone IP camera app
python -m ar_wordsearch --source "http://<PHONE_IP>:8080/video" --words words.txt


#To try the free path
python -m ar_wordsearch --source "http://<PHONE_IP>:8080/video" --words words.txt --free-path


Without the `--free-path` flag, the application uses the
standard straight-line word search.


```

### Bonus B2 — Free-Path Word Search

Enable free-path mode using the `--free-path` flag.

Unlike the standard word search, free-path mode allows words
to change direction between adjacent cells.

#### Features

- Search across all eight neighboring directions.
- Support straight and non-linear word paths.
- Prevent cell reuse within the same path.
- Find all valid exact paths for each target word.
- Navigate between multiple paths interactively.
- Display the current path index and total number of paths.
- Render directional arrows on the AR overlay.
- Support grid orientation selection and temporal voting.
- Fall back to straight-line tolerant search when no exact
  free path is found.

## Controls

- `q` / `ESC`: Quit and print the session summary
- `p` / `Space`: Pause or resume playback
- `s`: Save a snapshot to the snapshot directory
- `d`: Toggle debug telemetry and corner/cell markers
- `r`: Reset tracking, voting, and overlay state
- `Tab`: Select the next word with multiple paths (free-path mode)
- `n`: Display the next path of the selected word (free-path mode)
- `b`: Display the previous path of the selected word (free-path mode)

```

```
