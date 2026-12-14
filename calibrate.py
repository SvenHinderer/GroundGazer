"""Calibrate the camera.

  python calibrate.py camera chessboard.png            intrinsics from a photo of a chessboard with 10x10 squares
  python calibrate.py topdown recording.pkl --frame N  top-down homography from the square containing the
                                                       crosshair, in a frame with the robot aligned with the
                                                       chessboard lines

Both steps write to calibration/ (the files of the paper) unless --calibration DIR is given.
"""
import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

from groundgazer.view import SIZE

PATTERN = (9, 9)  # inner corners of the calibration chessboard
SQUARE = np.array([[800, 290], [1100, 290], [1100, 590], [800, 590]], dtype=np.float32)  # in the top-down image [px]
WINDOW = "Calibration"


def show(image):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.imshow(WINDOW, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def calibrate_camera(image):
    """Camera matrix and distortion coefficients from one photo of the calibration chessboard."""
    board = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    board[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2)
    found, corners = cv2.findChessboardCorners(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), PATTERN, None)
    if not found:
        sys.exit("no chessboard with 9x9 inner corners found")
    _, camera_matrix, distortion, _, _ = cv2.calibrateCamera([board], [corners], image.shape[1::-1], None, None)
    show(cv2.drawChessboardCorners(image.copy(), PATTERN, corners, True))
    return camera_matrix, distortion


def click_square(image):
    """Let the user click the four corners of the square that contains the crosshair."""
    print("Left-click the four corners of the square containing the crosshair in this order: top left, top right,\n"
          "bottom right, bottom left. Middle-click to undo the last point. Press any key to finish.")
    points = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_MBUTTONDOWN and points:
            points.pop()
        else:
            return
        marked = image.copy()
        for point in points:
            cv2.circle(marked, point, 2, (0, 255, 0), -1)
        cv2.imshow(WINDOW, marked)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    show(image)
    if len(points) != 4:
        sys.exit("exactly 4 points are needed")
    return points


def topdown_homography(points):
    """Homography that maps the clicked square to `SQUARE`."""
    return cv2.findHomography(np.array(points), SQUARE)[0].astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["camera", "topdown"])
    parser.add_argument("source", help="chessboard photo (camera) or recording (topdown)")
    parser.add_argument("--frame", type=int, help="frame of the recording to use (topdown)")
    parser.add_argument("--calibration", type=Path, default="calibration", metavar="DIR",
                        help="folder for the calibration files")
    args = parser.parse_args()
    if args.step == "topdown" and args.frame is None:
        parser.error("topdown needs --frame")
    args.calibration.mkdir(parents=True, exist_ok=True)

    if args.step == "camera":
        image = cv2.imread(args.source)
        if image is None:
            parser.error(f"cannot read {args.source}")
        camera_matrix, distortion = calibrate_camera(image)
        np.save(args.calibration / "camera_matrix.npy", camera_matrix)
        np.save(args.calibration / "distortion_coefficients.npy", distortion)
        print(f"wrote camera_matrix.npy and distortion_coefficients.npy to {args.calibration}/")
    else:
        with open(args.source, "rb") as file:
            frame = dict(enumerate(pickle.load(file)["images"])).get(args.frame)  # keeps only this frame in memory
        if frame is None:
            parser.error(f"{args.source} has no frame {args.frame}")
        undistorted = cv2.undistort(frame, np.load(args.calibration / "camera_matrix.npy"),
                                    np.load(args.calibration / "distortion_coefficients.npy"))
        homography = topdown_homography(click_square(undistorted))
        np.save(args.calibration / "topdown_homography.npy", homography)
        print(f"wrote topdown_homography.npy to {args.calibration}/")
        show(cv2.warpPerspective(undistorted, homography, SIZE))


if __name__ == "__main__":
    main()
