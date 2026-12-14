"""Geometric helpers."""
import cv2
import numpy as np


def rotate(x, y, degrees):
    """Rotate the point (x, y) by `degrees`: counterclockwise for y up, clockwise in the image (y down)."""
    theta = np.deg2rad(degrees)
    return np.cos(theta) * x - np.sin(theta) * y, np.sin(theta) * x + np.cos(theta) * y


def cluster(items, similar):
    """Group `items` greedily: each joins the first group that holds an item `similar` to it."""
    groups = []
    for item in items:
        group = next((g for g in groups if any(similar(item, other) for other in g)), None)
        if group is None:
            groups.append([item])
        else:
            group.append(item)
    return groups


def inside(point, polygon):
    """True if `point` lies in or on `polygon` (both truncated to integer pixels)."""
    contour = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, tuple(map(int, point)), False) >= 0
