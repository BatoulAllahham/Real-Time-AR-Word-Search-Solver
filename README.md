```markdown
# Real-Time AR Word Search Solver

A modular computer vision pipeline that detects a word search grid in real time, reads and solves target words, tracks the page across frames, and projects highlighted strokes back onto the video feed.

## Architecture

- **T1 — Video Input (`video.py`, `preprocess.py`):** Streams frames from camera indices, video files, image folders, or network streams.
- **T2 — Grid Detection & Rectification (`grid.py`):** Locates grid corners, estimates homography, and warps cells to a uniform space.
- **T3 — OCR & Word Search (`letters.py`, `search.py`):** Extracts glyphs and matches target word coordinates.
- **T4 — Tracking & Temporal Voting (`tracking.py`):** to reduce full detections and stabilize predictions.
- **T5 — AR Overlay (`ar.py`):** Renders RGBA strokes inside a bounding-box ROI, applies adaptive corner smoothing, holds/ghosts transient dropouts, masks hand occlusions against a paper baseline, and draws the status bar.


## Setup

Use Python 3.11 with OpenCV and NumPy installed in your environment:

```bash
python -m pip install -r requirements.txt

```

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
### IP Camera / Network Stream

# MJPEG / HTTP stream from a phone IP camera app
python -m ar_wordsearch --source "http://<PHONE_IP>:8080/video" --words words.txt

```

## Controls

* `q` / `ESC`: Quit and print the session summary
* `p` / `Space`: Pause or resume playback
* `s`: Save a snapshot to the snapshot directory
* `d`: Toggle debug telemetry and corner/cell markers
* `r`: Reset tracking, voting, and overlay state

```

```