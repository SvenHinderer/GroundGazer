"""Optional dump of intermediate images, one folder per processing stage."""
from pathlib import Path

import cv2
import numpy as np

directory = None  # set to a folder to enable
frame = 0  # current frame: file name of the images, number in warnings
_topdown = None


def save(stage, image):
    if directory is None:
        return
    folder = Path(directory) / stage
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{frame:04d}.png"), image)


def topdown(image):
    global _topdown
    _topdown = image
    save("topdown", image)


def crosshair(image, lines, position):
    """Laser lines and crosshair position on `image`."""
    if directory is None:
        return
    image = image.copy()
    for x1, y1, x2, y2 in lines:
        cv2.line(image, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2, cv2.LINE_AA)
    x, y = int(position[0]), int(position[1])
    cv2.circle(image, (x, y), 3, (0, 255, 255), -1)
    cv2.line(image, (x - 5, y), (x + 5, y), (0, 0, 255), 2)
    cv2.line(image, (x, y - 5), (x, y + 5), (0, 0, 255), 2)
    save("crosshair", image)


def squares(found):
    """The `found` squares on the top-down image."""
    if directory is None:
        return
    image = _topdown.copy()
    for square in found:
        cv2.drawContours(image, [square.astype(np.int32)], -1, (0, 0, 255), 5)
    save("squares", image)
