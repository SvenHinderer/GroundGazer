"""Detection of the green laser crosshair."""
import itertools
import math

import cv2
import numpy as np

from . import debug
from .geometry import cluster
from .view import shift_lightness

SEARCH_RADIUS = 150  # px around the expected position


def find_crosshair(image, expected):
    """Find the laser crosshair in the top-down `image` near the pixel `expected`.

    Returns (crosshair, segments, lines): the crossing nearest to `expected`, the raw Hough
    segments of the laser and its clustered lines. Without a crossing, crosshair and lines are
    None; without any segment, all three are.
    """
    darker = shift_lightness(image, -30)  # the mask was tuned on images that were not brightened
    hue, saturation, value = cv2.split(cv2.cvtColor(darker, cv2.COLOR_BGR2HSV))
    mask = (darker[..., 1] > 70) & (hue > 35) & (saturation > 50) & (hue.astype(int) + value > 180)
    mask = mask.astype(np.uint8)
    debug.save("crosshair_mask", mask * 255)

    laser = cv2.medianBlur(cv2.bitwise_and(image, image, mask=mask), 3)
    laser = cv2.cvtColor(laser, cv2.COLOR_BGR2GRAY)
    region = np.zeros(laser.shape, np.uint8)
    cv2.circle(region, (int(expected[0]), int(expected[1])), SEARCH_RADIUS, 255, -1)
    laser = cv2.bitwise_and(laser, laser, mask=region)

    segments = cv2.HoughLinesP(laser, 1, np.pi / 180, threshold=40, minLineLength=100, maxLineGap=200)
    if segments is None:
        debug.crosshair(darker, [], expected)
        return None, None, None
    segments = [s[0] for s in segments]
    lines = (merge_similar([s for s in segments if slope_angle(s) > 88], axis=0)
             + merge_similar([s for s in segments if slope_angle(s) < 10], axis=1))
    crossings = [intersection(a, b) for a, b in itertools.combinations(lines, 2) if crossing(a, b)]
    if not crossings:
        debug.crosshair(darker, lines, expected)
        return None, segments, None
    crosshair = min(crossings, key=lambda c: math.dist(c, expected))  # the others come from floor that passes the mask
    debug.crosshair(darker, lines, crosshair)
    return crosshair, segments, lines


def slope_angle(line):
    """Angle between a line and the x axis [deg] in [0, 90]."""
    x1, y1, x2, y2 = line
    return math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1)))


def similar(a, b, axis):
    """Slopes within 3 deg and all end points within 40 px along `axis` (0: x, 1: y)."""
    position = (a[axis], a[axis + 2], b[axis], b[axis + 2])
    return abs(slope_angle(a) - slope_angle(b)) < 3 and max(position) - min(position) < 40


def merge_similar(segments, axis):
    """Cluster segments lying side by side along `axis`; one line [x1, y1, x2, y2] per cluster."""
    segments = [s if s[1 - axis] <= s[3 - axis] else s[[2, 3, 0, 1]] for s in segments]  # all in the same direction

    def mean(values):
        return sum(values) / len(values)

    lines = []
    for x1, y1, x2, y2 in (zip(*group) for group in cluster(segments, lambda a, b: similar(a, b, axis))):
        if axis == 0:  # vertical lines: mean x, full y range
            lines.append([mean(x1), min(y1), mean(x2), max(y2)])
        else:  # horizontal lines: full x range, mean y
            lines.append([min(x1), mean(y1), max(x2), mean(y2)])
    return lines


def crossing(a, b, min_angle=80):
    """True if two segments cross at `min_angle` deg or more."""
    def side(p, q, r):  # side of r relative to the line through p and q
        return np.sign((q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1]))

    a1, a2, b1, b2 = a[:2], a[2:], b[:2], b[2:]
    if side(a1, a2, b1) == side(a1, a2, b2) or side(b1, b2, a1) == side(b1, b2, a2):
        return False
    ax, ay, bx, by = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    cosine = (ax * bx + ay * by) / (math.sqrt(ax ** 2 + ay ** 2) * math.sqrt(bx ** 2 + by ** 2))
    return math.degrees(math.acos(min(1, abs(cosine)))) >= min_angle


def intersection(a, b):
    """Intersection of the lines through two segments."""
    x1, y1, x2, y2 = a
    x3, y3, x4, y4 = b
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    x = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denominator
    y = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denominator
    return x, y
