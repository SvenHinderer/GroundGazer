"""Localize the robot in a recording: python run.py recording.pkl"""
import argparse
import csv
import os
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np

from groundgazer import debug
from groundgazer.smoothing import sensor_trajectory
from groundgazer.tracker import SQUARE_SIZE, Tracker
from groundgazer.view import TopDownView

FRAME_INTERVAL = 0.12  # s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="pickle with the camera frames in 'images'")
    parser.add_argument("--out", type=Path, metavar="PATH", help="result CSV (default: results/<recording name>.csv)")
    parser.add_argument("--calibration", default="calibration", metavar="DIR", help="folder with the calibration files")
    parser.add_argument("--start", type=int, default=0, metavar="FRAME", help="skip the frames before FRAME")
    parser.add_argument("--sensor-offset", type=float, metavar="CM",
                        help="output the smoothed position and heading of a sensor mounted CM behind the crosshair")
    parser.add_argument("--update-recording", action="store_true",
                        help="also write x, y [cm], theta [rad], vx and vy [cm/s] into the recording, replacing any "
                             "stored trajectory; unprocessed frames get None")
    parser.add_argument("--debug", type=Path, metavar="DIR", help="save intermediate images to DIR")
    args = parser.parse_args()

    with open(args.recording, "rb") as file:
        recording = pickle.load(file)
    out = args.out or Path("results") / f"{args.recording.stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)  # before the check: `out` may lead through a missing folder
    if out.exists() and out.samefile(args.recording):
        parser.error("--out is the recording itself")
    frames = [i for i, image in enumerate(recording["images"]) if image is not None and i >= args.start]
    if not frames:
        parser.error("no frames to process")

    view = TopDownView(args.calibration)
    tracker = Tracker(view.border)
    debug.directory = args.debug
    for frame in frames:
        debug.frame = frame
        tracker.update(view(recording["images"][frame]))
        print(f"\rframe {frame}/{frames[-1]}", end="", flush=True)
    print()

    x, y = (np.array(values) for values in zip(*tracker.positions))
    jumps = [frame for frame, step in zip(frames[1:], np.hypot(np.diff(x), np.diff(y))) if step > SQUARE_SIZE]
    if jumps:
        print(f"warning: jump of more than one square at frame(s) {jumps}")
    theta = np.unwrap(np.deg2rad(np.array(tracker.rotations)) + np.pi / 2)  # heading [rad]
    if args.sensor_offset is not None:
        x, y, theta = sensor_trajectory(x, y, theta, args.sensor_offset)

    with open(out, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["frame", "x_cm", "y_cm", "heading_deg", "rotation_deg", "cell_x", "cell_y", "in_square"])
        writer.writerows(zip(frames, x, y, np.rad2deg(theta) % 360, tracker.rotations, *zip(*tracker.cells),
                             tracker.in_square))
    print(f"wrote {out}")

    stored = [recording.get(key) for key in "xy"]  # trajectory of an earlier run
    if all(values is not None and len(values) == len(recording["images"]) for values in stored):
        stored = np.array([[values[frame] for frame in frames] for values in stored], dtype=float)
        deviation = np.hypot(x - stored[0], y - stored[1])
        print(f"deviation from the trajectory stored in the recording: median {np.nanmedian(deviation):.2f} cm, "
              f"max {np.nanmax(deviation):.2f} cm, {np.sum(deviation > 1)} frame(s) above 1 cm")

    if args.update_recording:
        elapsed = FRAME_INTERVAL * np.diff(frames)
        vx = np.r_[0., np.diff(x) / elapsed]
        vy = np.r_[0., np.diff(y) / elapsed]
        for key, values in dict(x=x, y=y, theta=theta, vx=vx, vy=vy).items():
            recording[key] = [None] * len(recording["images"])
            for frame, value in zip(frames, values.tolist()):
                recording[key][frame] = value
        # an interrupted write must not destroy the recording: write a new file next to it, then swap
        target = args.recording.resolve()
        handle, temporary = tempfile.mkstemp(dir=target.parent, prefix="recording.", suffix=".tmp")
        try:
            with open(handle, "wb") as file:
                pickle.dump(recording, file)
            shutil.copymode(target, temporary)
            os.replace(temporary, target)
        except BaseException:
            os.unlink(temporary)
            raise
        print(f"updated {args.recording}")


if __name__ == "__main__":
    main()
