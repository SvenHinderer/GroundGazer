"""Top-down view of the floor."""
from pathlib import Path

import cv2
import numpy as np

SIZE = (1920, 1200)  # px


def shift_lightness(image, delta):
    """Add `delta` to the lightness (CIELAB L channel) of a BGR image, saturating."""
    lightness, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge([cv2.add(lightness, delta), a, b]), cv2.COLOR_LAB2BGR)


class TopDownView:
    """Turns raw fisheye frames into the brightened top-down images all processing works on."""

    def __init__(self, calibration="calibration"):
        folder = Path(calibration)
        self.camera_matrix = np.load(folder / "camera_matrix.npy")
        self.distortion = np.load(folder / "distortion_coefficients.npy")
        self.homography = np.load(folder / "topdown_homography.npy")
        inside = self.warp(np.full(SIZE[::-1], 255, np.uint8))
        self.border = cv2.morphologyEx(inside, cv2.MORPH_GRADIENT, np.ones((21, 21), np.uint8)) > 0  # edge of the view

    def __call__(self, frame):
        return shift_lightness(self.warp(frame), 30)

    def warp(self, frame):
        undistorted = cv2.undistort(frame, self.camera_matrix, self.distortion)
        return cv2.warpPerspective(undistorted, self.homography, SIZE)
