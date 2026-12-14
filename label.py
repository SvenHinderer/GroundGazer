"""Label position and heading by hand: python label.py recording.pkl --labels my-labels

Click five points in each top-down image:
  P1, P2, P3  corners of the square containing the crosshair, P1 the one with the smallest grid (not image)
              x and y; P1->P2 is the x direction of the grid, P2->P3 its y direction
  P4          center of the crosshair
  P5          point on the laser line behind the crosshair (stored, but not used by evaluate.py)
Keys: n save and go to the next image, b back, r reset, d or backspace undo, q quit, x/s and y/a
raise/lower the x and y index of the square, which is (i-1, j-1) for the square whose QR code reads i,j.
"""
import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

from groundgazer.tracker import SQUARE_SIZE
from groundgazer.view import TopDownView

WINDOW = "Label"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def world_coordinates(points, square):
    """Position of P4 [cm] and direction of the laser line P5->P4 [deg] in the grid given by P1, P2, P3."""
    p1, p2, p3, p4, p5 = (np.array(p, dtype=float) for p in points)
    edges = np.column_stack([p2 - p1, p3 - p2])  # x and y edge of the square [px]
    if abs(np.linalg.det(edges)) < 1e-8:
        raise ValueError("P1, P2 and P3 lie on a line")
    x, y = (np.linalg.solve(edges, p4 - p1) + square) * SQUARE_SIZE
    heading = None
    if (p5 != p4).any():
        h_x, h_y = np.linalg.solve(edges, p5 - p4)
        heading = float(np.degrees(np.arctan2(h_y, h_x)) + 180) % 360
    return {"point4_world": [float(x), float(y)], "heading_angle_deg": heading}


def degenerate(points):
    """True if the last click repeats P1 as P2, puts P3 on the line through P1 and P2 or repeats P4 as P5."""
    if len(points) == 3:
        (x1, y1), (x2, y2), (x3, y3) = points
        return (x2 - x1) * (y3 - y2) == (y2 - y1) * (x3 - x2)
    return len(points) in (2, 5) and points[-1] == points[-2]


def show(image, name, points, square):
    image = image.copy()
    for i, (x, y) in enumerate(points):
        cv2.circle(image, (x, y), 4, (0, 0, 255), -1)
        cv2.putText(image, f"P{i + 1}", (x + 5, y - 5), FONT, 0.5, (0, 255, 0), 1)
    lines = [f"{name}  square {square[0]}, {square[1]}"]
    if len(points) == 5:
        world = world_coordinates(points, square)
        lines.append("x {:.2f} cm, y {:.2f} cm".format(*world["point4_world"]))
        if world["heading_angle_deg"] is not None:
            lines.append(f"laser direction {world['heading_angle_deg']:.1f} deg")
    for i, line in enumerate(lines):
        cv2.putText(image, line, (10, 30 + 40 * i), FONT, 1, (0, 0, 255), 2)
    cv2.imshow(WINDOW, image)


def label(image, path):
    """Label one image; returns the step to the next image (1, -1) or 0 to quit."""
    points, square = [], [0, 0]

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 5 and not degenerate(points + [(x, y)]):
            points.append((x, y))
            show(image, path.stem, points, square)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        show(image, path.stem, points, square)
        key = chr(cv2.waitKey(0) & 0xFF)
        if key == "n" and len(points) == 5:
            data = {"points": points, "square_shift": square, "world_coords": world_coordinates(points, square)}
            path.write_text(json.dumps(data, indent=4))
            return 1
        if key == "b":
            return -1
        if key == "q":
            return 0
        if key == "r":
            points.clear()
            square[:] = 0, 0
        elif key in "d\b" and points:
            points.pop()
        elif key in "xs":
            square[0] += 1 if key == "x" else -1
        elif key in "ya":
            square[1] += 1 if key == "y" else -1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path, help="pickle with the camera frames in 'images'")
    parser.add_argument("--labels", type=Path, default="data/labels", metavar="DIR",
                        help="folder for the label files; existing files are overwritten")
    parser.add_argument("--calibration", default="calibration", metavar="DIR", help="folder with the calibration files")
    parser.add_argument("--start", type=int, default=0, metavar="FRAME", help="first frame to label")
    args = parser.parse_args()

    with open(args.recording, "rb") as file:
        images = pickle.load(file)["images"]
    frames = [i for i, image in enumerate(images) if image is not None and i >= args.start]
    view = TopDownView(args.calibration)
    args.labels.mkdir(parents=True, exist_ok=True)
    index, step = 0, 1
    while step and 0 <= index < len(frames):
        step = label(view(images[frames[index]]), args.labels / f"{frames[index]}.json")
        index = max(index + step, 0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
