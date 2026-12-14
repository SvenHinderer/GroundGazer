# GroundGazer

GroundGazer estimates a mobile robot’s position and heading from a downward-facing
fisheye camera. A laser fixed to the robot projects a green crosshair onto a chessboard
floor. The grid gives the crosshair’s position within a square. QR codes identify the
square and the grid’s orientation. The tracker writes one CSV row per
processed frame.

Across 130 hand-labeled frames, the mean absolute errors were **0.65 mm in x,
0.53 mm in y and 0.21° in heading**. You can [reproduce these results](#getting-started)
with the files in this repository.

[Paper (IEEE)](https://doi.org/10.1109/IPIN72673.2026.11772537) ·
[Free PDF (arXiv)](https://arxiv.org/pdf/2509.17346)

<img src="docs/frame-143.png" width="640" alt="Top-down view of frame 143. The green laser crosses in a dark square directly above a white square marked with a QR code.">

*Frame 143, viewed from above. The robot faces nearly along the grid’s negative y-axis.
The QR code marks square `9,6`, so the crosshair one square above it is in `9,5`.*

## Getting started

| Goal | What you need |
| --- | --- |
| [Reproduce the table and plots](#evaluate-the-results) | Python 3.11 and the included CSV and labels |
| [Run the tracker on the reference images](#run-the-tracker) | OpenCV, ZBar and the 1.1 GB recording |
| [Track your own robot](#use-your-own-recording) | OpenCV, ZBar, your recording and a graphical desktop for calibration |

All three workflows use Python 3.11. Run these commands in Bash from the repository
root and keep the virtual environment active.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Evaluate the results

Compare the [reference estimates](results/gg.csv) with the [hand labels](data/labels/).
This step needs no camera or recording download.

```bash
python evaluate.py
```

The evaluator prints the table below and saves three PDFs in `results/gg/` showing the
trajectory, errors over time and cumulative error distributions. Bias is the mean signed
error (estimate minus label). The remaining columns summarize absolute errors.

| Quantity | Bias | Mean absolute error | 95th percentile | 99th percentile | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| x (mm) | −0.03 | 0.65 | 1.89 | 2.72 | 3.96 |
| y (mm) | −0.06 | 0.53 | 1.51 | 2.82 | 3.95 |
| Heading (°) | −0.05 | 0.21 | 0.59 | 0.68 | 0.70 |

The benchmark uses frames 1–130 of 155, as in the paper. The recording’s index 0 is
empty. The labels come from manual clicks in the same top-down images the tracker uses.
Three corners of the square and the crosshair center give the position. The first two
corners define the grid’s positive x-axis for heading. The evaluator ignores the
separately recorded laser direction (`heading_angle_deg`).

These results differ from Table I in the paper. The implementation was revised with
Claude and Codex after the paper was published.

## Run the tracker

### Install tracker dependencies

After [setting up Python](#getting-started), install ZBar and OpenCV. On Debian or Ubuntu,
run the following commands.

```bash
sudo apt install libzbar0
python -m pip install --no-deps opencv-contrib-python==4.12.0.88
```

For byte-for-byte reproduction, keep NumPy 1.26.4 from `requirements.txt`. This OpenCV
release declares a NumPy 2 dependency, so `pip check` reports a conflict. The separate
`--no-deps` install preserves the version used for the reference run.

### Process the reference recording

For [your own recording](#use-your-own-recording), skip this section.

Download [`gg.pkl`](https://github.com/SvenHinderer/GroundGazer/releases/download/v1.0/gg.pkl) (1.1 GB) from this repository’s **Releases** page and
save it as `data/gg.pkl`, for example with `curl`.

```bash
curl -fL -o data/gg.pkl https://github.com/SvenHinderer/GroundGazer/releases/download/v1.0/gg.pkl
```

Only load trusted pickle files. The commands below verify the SHA-256 checksum, process
all 155 images and compare the output with the reference CSV.

```bash
echo '61ac96ddd8e50a26e7d44667f3db0eafa25454e7650a627baba387474c9f37cb  data/gg.pkl' | sha256sum -c - &&
python run.py data/gg.pkl --out results/recomputed.csv &&
cmp results/gg.csv results/recomputed.csv
```

Processing takes a few minutes on a CPU. If `cmp` prints nothing and exits successfully,
the files are byte-for-byte identical. See [Interpret the CSV](#interpret-the-csv) for
units and coordinate conventions.

<details>
<summary>Check a second starting heading</summary>

Starting at frame 92 (about 0°) instead of frame 1 (about 87°) gives nearly identical
positions from frame 93 onward and identical headings from frame 98 onward.

```bash
python run.py data/gg.pkl --start 92 --out results/start92.csv
python evaluate.py results/start92.csv
```

</details>

## Use your own recording

Complete the [Python setup](#getting-started) and [install ZBar and OpenCV](#install-tracker-dependencies).
Keep your calibration files and labels in separate directories to preserve the supplied ones.

### Prepare the robot and floor

- Rigidly mount the camera and laser. In the calibrated view, forward must point up.
  The laser gives only the position: for detection, its lines must be within 2° of
  vertical and 10° of horizontal there.
- Use squares of side length `s = 50/3` cm. A QR code reading `i,j` marks the square from
  `(i − 1) × s` to `i × s` along x and from `(j − 1) × s` to `j × s` along y.
- Looking down at the floor with +x to your right and +y ahead of you, place each QR
  code so its three large corner squares are at the top left, top right and bottom left.
  The tracker reads codes only in the upper 826 rows of the calibrated view.

### Save your recording

Store frames in chronological order under the key `images`. Each frame must be a
1920 × 1200 BGR image (a NumPy `uint8` array of shape `(1200, 1920, 3)`). Use `None`
for missing or blank frames to preserve the original frame numbers.

In this example, `frame_0`, `frame_1` and `frame_3` are images you’ve already captured.
The tracker skips frame 2.

```python
import pickle

recording = {"images": [frame_0, frame_1, None, frame_3]}

with open("recording.pkl", "wb") as file:
    pickle.dump(recording, file)
```

### Calibrate and localize

Calibration and labeling open interactive windows and require a graphical desktop.

1. **Camera.** Take one sharp photo of a flat board with 10 × 10 squares using the
   recording camera at the same resolution and focus. Spread the 9 × 9 inner corners
   across the field of view you will use. Save the photo as
   `my-board.png` in the repository root or substitute its path below. Check the
   detected corners and press a key.

   ```bash
   python calibrate.py camera my-board.png --calibration my-calibration
   ```

   To try the supplied [reference photo](calibration/chessboard.png), run the command
   below. It writes the reference camera’s calibration to `check/` so you can compare
   it with the supplied arrays in `calibration/`. Small numerical differences are expected.

   ```bash
   python calibrate.py camera calibration/chessboard.png --calibration check
   ```

   Any calibration with OpenCV’s standard distortion model works. For a more reliable
   fit from several tilted views, save your own `camera_matrix.npy` and
   `distortion_coefficients.npy` in the calibration directory.

2. **Top-down view.** Replace `N` with a frame index where the robot is aligned with
   the grid. Click the four corners of the square containing the crosshair clockwise
   from the top left, with the robot’s forward direction as up. The square’s edges define
   the image axes and the heading reference. A 3 px click error can rotate an edge by
   about 0.6°. Middle-click to undo, then press a key to see the warped image.

   ```bash
   python calibrate.py topdown recording.pkl --frame N --calibration my-calibration
   ```

   In the warped image, the grid lines should be straight, parallel to the image axes
   and about 300 px apart up to the edge of the view. If they bend, improve the camera
   calibration and repeat this step.

   The tracker first looks for the crossing within 150 px of **(940, 530) px**. Check
   that the crossing lies inside this circle. On the reference recording it is at about
   (944, 434) px. If it is outside, choose another calibration frame that places the
   crossing closer to this point, or change the **(940, 530) px** position.

3. **Run the tracker.** The command below writes [position and heading](#interpret-the-csv)
   to `results/recording.csv`.

   ```bash
   python run.py recording.pkl --calibration my-calibration
   ```

4. **Optional hand labels.** Run `python label.py --help` for the click order and keys.
   If the crosshair is in square `i,j`, enter `(i − 1, j − 1)` in the label editor. Count
   from the nearest QR code if the square has none. For example, the crosshair in
   frame 143 is in square `9,5`, so enter `(8, 4)`. Check the indices before saving
   each frame. They reset to `(0, 0)` on every new image.

   ```bash
   python label.py recording.pkl --calibration my-calibration --labels my-labels
   python evaluate.py results/recording.csv --labels my-labels
   ```

The evaluator considers the first 130 labeled frames and skips those without tracking results. The plots use the same axis limits as the paper, so larger errors may be hidden but still count toward the statistics.

## Interpret the CSV

`run.py` skips missing frames and writes one row per processed frame. Use `--out PATH`
to change the default destination, `results/<recording name>.csv`. For example, use
`--out results/recomputed.csv` when processing `data/gg.pkl` to preserve the reference CSV.

| Column | Meaning |
| --- | --- |
| `frame` | Original index in the recording |
| `x_cm`, `y_cm` | Crosshair position in centimeters by default |
| `heading_deg` | Robot forward direction, counterclockwise from the grid’s positive x-axis |
| `rotation_deg` | Grid’s positive x-axis, clockwise from image right |
| `cell_x`, `cell_y` | Square indices relative to the first processed square |
| `in_square` | `True` for a detected or inferred square, `False` for an extrapolated offset |

The grid alone gives orientation modulo 90°. By default, `heading_deg = (rotation_deg + 90) % 360`.

- **With a QR code**, the first accepted code sets the global position and heading
  quadrant for every row, including earlier frames. Cell indices stay relative to the
  first processed square.
- **Without a QR code**, the origin is the center of the first processed square.
  The heading quadrant is relative to the initial view.

### Optional settings

- `--sensor-offset 40.5` reports smoothed x, y and heading for a sensor mounted
  40.5 cm behind the crosshair. Omit this option when evaluating against hand labels.
- `--update-recording` **overwrites the trajectory in the input file** with position,
  heading and velocity. Velocity assumes 0.12 seconds per frame.

If the recording already contains a trajectory, the tracker compares it with the new
one. Use the same sensor offset for both runs.

## Troubleshooting

- **No square at startup.** Use `--start FRAME` to begin with a clear view of the square
  containing the crosshair. Skip stale images from a previous location.
- **No laser crossing.** The tracker reuses the previous image pixel or the initial guess.
  A startup warning means the guess is still in use, even if `in_square` is true.
  Inspect the `crosshair` images for reflections or multiple crossings.
- **Position jumps or wrong heading.** Keep motion below half a square per grid axis
  between processed frames and avoid abrupt turns. Several missed square detections can
  also cause a counting error. If the heading is off by 90°, 180° or 270°, use
  `--start FRAME` to restart the tracker from a frame with a clearly visible QR code.

Add `--debug DIR` to `run.py` to inspect intermediate images (about 7 MB per frame).
The folders are `topdown`, `qr`, `crosshair_mask`, `crosshair`, `edges`, `grid` and `squares`.

## Future work

A laser-free version could replace the laser crosshair with a calibrated image point on a
stable mount, track a visible reference on the robot, or estimate camera pose from grid
corners with a Perspective-n-Point solver such as OpenCV’s `solvePnP`.

## Citation and license

S. Hinderer, J. Hüsken, B. Sun and B. Yang,
[“GroundGazer: An optical reference system for planar localization with millimeter accuracy at low cost”](https://doi.org/10.1109/IPIN72673.2026.11772537),
IPIN 2026.

[MIT License](LICENSE)
