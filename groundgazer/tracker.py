"""Frame-by-frame localization of the laser crosshair on the chessboard floor."""
import warnings

import cv2
import numpy as np

from . import debug, grid, qr
from .crosshair import find_crosshair
from .geometry import rotate

SQUARE_SIZE = 50 / 3  # cm
SQUARE_JUMP = 150  # px, half a square: a larger change of the crosshair offset means it entered the next square


class Tracker:
    """Position of the crosshair and rotation of the grid for a sequence of top-down images.

    Positions and the quadrant of the rotation are relative to the first frame until a QR code
    is seen; from then on they (and those of the frames before) are global.
    """

    def __init__(self, border):
        self.border = border  # mask of the pixels where the top-down view ends
        self.positions = []  # (x, y) [cm] per frame
        self.rotations = []  # direction of the grid's x axis in the image [deg, image y down] per frame
        self.cells = []  # square index relative to the first frame, per frame
        self.in_square = []  # whether the crosshair was found inside a square, per frame

        self.crosshair = (940, 530)  # last crosshair [px]; initial guess
        self.crosshairs = []  # accepted crosshairs; the mean so far in place of an implausible one
        self.aligned = (0, 0)  # last grid-aligned crosshair offset from the center of its square [px, y down]
        self.motion = (0, 0)  # last grid-aligned change of that offset without a square jump [px]
        self.cell = (0, 0)
        self.homography = None  # grid-aligned square [px] -> [cm]
        self.origin = (0, 0)  # center of the first frame's square [cm]
        self.origin_cell = None  # its global grid index, known once a QR code has been seen

    def update(self, image):
        """Process the next top-down image."""
        debug.topdown(image)
        predicted = self.rotations[-1] if self.rotations else 0
        if len(self.rotations) >= 2:  # constant angular velocity
            predicted += self.rotations[-1] - self.rotations[-2]

        masked = qr.mask(image)
        gray = np.float32(cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY))
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=50, qualityLevel=0.005, minDistance=30)
        corners = np.empty((0, 2), np.float32) if corners is None else corners.reshape(-1, 2)  # None: no corner

        found, laser_segments, laser_lines = find_crosshair(image, self.crosshair)
        if found is None and not self.crosshairs:
            warnings.warn(f"frame {debug.frame}: no laser crossing near the start guess {self.crosshair} px")
        if found is not None:
            if self.crosshairs:
                mean = tuple(sum(c) / len(c) for c in zip(*self.crosshairs))
                if any(abs(m - f) > 100 for m, f in zip(mean, found)):
                    found = mean  # implausible jump: the laser is fixed to the camera
            self.crosshairs.append(found)
            self.crosshair = found
        crosshair = self.crosshair

        lines, cell_mask = grid.find_lines(masked, self.border, laser_segments)
        rotation = grid.rotation(lines, predicted) if lines else predicted % 360
        squares, offset, square = grid.find_squares(cell_mask, grid.off_lines(corners, laser_lines), gray, crosshair)
        codes = qr.find(image, squares) if square is not None else []
        if codes and self.origin_cell is None:  # the upper edge of a QR code points in the x direction of the grid
            quadrant = 90 * (round((codes[0].angle - rotation) / 90) % 4)
            rotation = (rotation + quadrant) % 360
            self.turn(quadrant)

        if offset is None:  # constant velocity
            offset = rotate(self.aligned[0] + self.motion[0], self.aligned[1] + self.motion[1], rotation)
        aligned = rotate(*offset, -rotation)
        dx, dy = (aligned[0] - self.aligned[0], aligned[1] - self.aligned[1]) if self.positions else (0, 0)
        if abs(dx) > SQUARE_JUMP or abs(dy) > SQUARE_JUMP:
            x, y = self.cell
            if dx < -SQUARE_JUMP:
                x += 1
            elif dx > SQUARE_JUMP:
                x -= 1
            if dy > SQUARE_JUMP:
                y += 1
            elif dy < -SQUARE_JUMP:
                y -= 1
            self.cell = (x, y)
        else:
            self.motion = (dx, dy)
        if square is not None:
            self.homography = grid.square_to_cm([rotate(x, y, -rotation) for x, y in square], SQUARE_SIZE)

        if codes:
            center = crosshair[0] - offset[0], crosshair[1] - offset[1]
            side = sum(np.hypot(*np.subtract(square[i], square[i - 1])) for i in range(4)) / 4
            indices = [qr.cell(code, center, side, rotation) for code in codes]
            if len(set(indices)) > 1:
                warnings.warn(f"frame {debug.frame}: QR codes disagree about the square of the crosshair "
                              "(wrong heading quadrant?)")
            cell = indices[0]
            if self.origin_cell is None:
                self.set_origin(cell)
            else:
                self.cell = (cell[0] - self.origin_cell[0], cell[1] - self.origin_cell[1])

        if self.homography is None:
            raise ValueError("no chessboard square containing the crosshair found in the first frame")
        x, y = cv2.perspectiveTransform(np.float32([[aligned]]), self.homography)[0][0]
        self.positions.append((self.cell[0] * SQUARE_SIZE + x + self.origin[0],
                               self.cell[1] * SQUARE_SIZE + y + self.origin[1]))
        self.rotations.append(rotation)
        self.cells.append(self.cell)
        self.in_square.append(square is not None)
        self.aligned = aligned

    def turn(self, angle):
        """Rotate the estimates so far by `angle`, a multiple of 90 deg."""
        def turned(cell):
            return tuple(round(c) for c in rotate(*cell, angle))

        self.rotations = [(rotation + angle) % 360 for rotation in self.rotations]
        self.positions = [rotate(x, y, angle) for x, y in self.positions]
        self.cells = [turned(cell) for cell in self.cells]
        self.cell = turned(self.cell)
        self.aligned = rotate(*self.aligned, -angle)  # y down
        self.motion = rotate(*self.motion, -angle)

    def set_origin(self, cell):
        """Make the positions global, given the global grid index of the current square.

        Square i spans (i - 1) * SQUARE_SIZE to i * SQUARE_SIZE.
        """
        self.origin_cell = (cell[0] - self.cell[0], cell[1] - self.cell[1])
        self.origin = ((self.origin_cell[0] - 0.5) * SQUARE_SIZE, (self.origin_cell[1] - 0.5) * SQUARE_SIZE)
        self.positions = [(x + self.origin[0], y + self.origin[1]) for x, y in self.positions]
