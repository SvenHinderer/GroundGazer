"""QR codes on the floor: masking and global grid position."""
import re
from collections import namedtuple

import cv2
import numpy as np
from pyzbar import pyzbar

from . import debug
from .geometry import inside, rotate

FLOOR_ROWS = 826  # image rows that pyzbar searches for QR codes
GRID_INDEX = re.compile(rb"-?\d+,-?\d+")  # text of a floor code
Code = namedtuple("Code", "square text angle")  # see find()


def mask(image, margin=18):
    """Copy of `image` with each QR code (plus `margin` px) filled with the median color around it."""
    image = image.copy()
    floor = image[:FLOOR_ROWS]
    enlarged = cv2.resize(floor, (2 * floor.shape[1], 2 * floor.shape[0]))
    for code in pyzbar.decode(cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)):
        polygon = np.array(code.polygon, dtype=np.int32) // 2
        inner = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(inner, polygon, 255)
        outward = polygon - np.mean(polygon, axis=0, keepdims=True)
        outward = outward / (np.linalg.norm(outward, axis=1, keepdims=True) + 1e-6)
        covered = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(covered, (polygon + outward * margin).astype(np.int32), 255)
        ring = cv2.bitwise_xor(inner, covered) == 255
        image[covered == 255] = np.median(image[ring], axis=0).astype(int)
    debug.save("qr", image)
    return image


def find(image, squares):
    """Decoded QR codes as Code(square, text, angle): the square a code lies in, its global grid index "i,j"
    and the direction of its upper edge in the image [deg, y down].
    """
    cv2.setRNGSeed(0)  # the detector draws random numbers
    found, _, polygons, _ = cv2.QRCodeDetector().detectAndDecodeMulti(image)
    if not found:
        return []
    decoded = pyzbar.decode(cv2.cvtColor(image[:FLOOR_ROWS], cv2.COLOR_BGR2GRAY))  # OpenCV's texts are not used
    decoded = [code for code in decoded if GRID_INDEX.fullmatch(code.data)]
    centers = [np.mean(code.polygon, axis=0) for code in decoded]
    codes = []
    for polygon in polygons:
        center = np.mean(polygon, axis=0)
        edge = polygon[1] - polygon[0]
        for square in squares:
            if inside(center, square):
                for code, code_center in zip(decoded, centers):
                    if np.linalg.norm(code_center - center) <= 30:
                        codes.append(Code(square, code.data.decode("utf-8"), np.degrees(np.arctan2(edge[1], edge[0]))))
    return codes


def cell(code, center, side, rotation):
    """Global grid index of the square with the given center and side length [px], counted from a QR code.

    `code` is an element of find(), `rotation` the direction of the grid's x axis in the image [deg].
    """
    x, y = rotate(*center, -rotation)
    code_x, code_y = rotate(*np.mean(code.square, axis=0), -rotation)
    cell_x, cell_y = code.text.split(",")
    # image y points down, grid y up
    return int(cell_x) - round((code_x - x) / side), int(cell_y) - round(-(code_y - y) / side)
