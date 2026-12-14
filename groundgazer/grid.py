"""Detection of the chessboard: lines, rotation, squares and the crosshair position in its square."""
import cv2
import numpy as np

from . import debug
from .geometry import cluster, inside


def find_lines(image, border, laser_segments):
    """Chessboard lines [x1, y1, x2, y2] and a mask of the squares between them.

    Lines along the `border` of the view bound the cells, too, but are not returned.
    """
    gray = cv2.cvtColor(cv2.GaussianBlur(image, (7, 7), 0), cv2.COLOR_BGR2GRAY)
    gradient = cv2.magnitude(cv2.Scharr(gray, cv2.CV_64F, 1, 0), cv2.Scharr(gray, cv2.CV_64F, 0, 1))
    threshold, _ = cv2.threshold(cv2.convertScaleAbs(gradient), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(gray, threshold / 4, threshold / 2)
    # erased twice: the second pass removes more of the antialiased rim
    for x1, y1, x2, y2 in 2 * [lengthen(s, 200) for s in laser_segments or []]:
        cv2.line(edges, (x1, y1), (x2, y2), 0, 7, cv2.LINE_AA)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 8 / 180, threshold=150, minLineLength=400, maxLineGap=400)
    lines = [] if segments is None else [[int(v) for v in s[0]] for s in segments]
    debug.save("edges", edges)

    for x1, y1, x2, y2 in lines:  # close the gaps between the edges
        cv2.line(edges, (x1, y1), (x2, y2), 255, 5, cv2.LINE_AA)
    opened = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cell_mask = 255 - cv2.threshold(opened, 1, 255, cv2.THRESH_BINARY)[1]
    debug.save("grid", cell_mask)
    return [line for line in lines if not border[(line[1] + line[3]) // 2, (line[0] + line[2]) // 2]], cell_mask


def lengthen(segment, length):
    """Extend a segment by `length` px at both ends, truncated to integer pixels."""
    x1, y1, x2, y2 = segment
    direction = np.array([x2 - x1, y2 - y1])
    ux, uy = direction / np.linalg.norm(direction)
    return int(x1 - ux * length), int(y1 - uy * length), int(x2 + ux * length), int(y2 + uy * length)


def rotation(lines, predicted):
    """Direction of the grid in the image [deg, y down]: the line direction (or its opposite) closest to `predicted`.

    Candidates are the mean directions of the three largest clusters of lines. If the lines of
    the tracked direction are missing, the perpendicular ones are used.
    """
    angles = []
    for x1, y1, x2, y2 in lines:
        if (x1, y1) > (x2, y2):
            x1, y1, x2, y2 = x2, y2, x1, y1
        angles.append(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 360)
    clusters = cluster(angles, lambda a, b: abs(a - b) <= 2)
    means = [sum(c) / len(c) for c in sorted(clusters, key=len, reverse=True)[:3]]
    target = predicted % 360

    def difference(candidate):
        d = (target - candidate) % 360
        return min(d, 360 - d)

    candidates = means + [(m + 180) % 360 for m in means]
    best = min(candidates, key=difference)
    if difference(best) > 45:  # the lines of the tracked direction are missing
        best = min(((c + 90) % 360 for c in candidates), key=difference)
    return best


def off_lines(corners, lines, distance=3):
    """The corners that are at least `distance` px away from all `lines`."""
    if not lines:
        return corners
    return np.array([c for c in corners if not any(segment_distance(c, line) < distance for line in lines)],
                    dtype=np.float32)


def segment_distance(point, segment):
    px, py = point
    x1, y1, x2, y2 = segment
    direction = np.array([x2 - x1, y2 - y1])
    to_point = np.array([px - x1, py - y1])
    t = max(0, min(1, np.dot(to_point, direction) / np.linalg.norm(direction) ** 2))
    return np.linalg.norm(np.array([x1, y1]) + t * direction - np.array([px, py]))


def find_squares(cell_mask, corners, gray, crosshair):
    """Chessboard squares and the position of the crosshair in its square.

    Returns (squares, offset, square): all squares with integer corners, the crosshair offset
    from the center of its square [px] and the corners of that square relative to its center.
    The last two are None if the crosshair lies in no square.
    """
    detected = detect_squares(cell_mask)
    squares = refine(detected, corners, gray)
    if len(squares) < 3:
        squares = refine(with_neighbors(squares, detected), corners, gray)
    offset, square = locate(crosshair, squares)
    if offset is None:
        squares = refine(with_neighbors(squares, detected), corners, gray)
        offset, square = locate(crosshair, squares)
    debug.squares(squares)
    return [s.astype(int) for s in squares], offset, square


def detect_squares(cell_mask):
    """Contours of the cell mask that look like chessboard squares (300 px wide), enlarged by 10 px."""
    squares = []
    contours, _ = cv2.findContours(cell_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        polygon = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)[:, 0]
        if len(polygon) != 4 or not 80000 <= cv2.contourArea(contour) <= 100000:
            continue
        _, _, width, height = cv2.boundingRect(polygon)
        if not 0.95 <= width / height <= 1.05:
            continue
        center = np.mean(polygon, axis=0)
        enlarged = []
        for point in polygon:
            direction = point - center
            enlarged.append(point + direction / np.linalg.norm(direction) * 10)
        squares.append(np.array(enlarged, dtype=np.int32))
    return squares


def refine(squares, corners, gray):
    """Move each square corner that has a corner feature within 10 px to its refined sub-pixel position."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    refined = []
    for square in squares:
        points = []
        for point in square:
            near = [c for c in corners if abs(point[0] - c[0]) < 10 and abs(point[1] - c[1]) < 10]
            if near:  # at most one: the features are 30 px apart
                points.append(tuple(cv2.cornerSubPix(gray, np.array([near]), (15, 15), (-1, -1), criteria)[0][0]))
            else:
                points.append(tuple(point))
        refined.append(np.array(points, dtype=np.float32))
    return refined


def with_neighbors(squares, detected):
    """`squares` plus the neighbors of the `detected` squares that are not among them."""
    neighbors = []
    for candidate in neighbor_squares(detected):
        if not any(close(candidate, other, 30) for other in neighbors):
            neighbors.append(candidate)
    return squares + [n for n in neighbors if not any(close(n, s, 20) for s in squares)]


def neighbor_squares(squares):
    """Each square shifted by one cell along its four edges and its four diagonals."""
    shifted = [square + (square[(i + 1) % 4] - square[i]) for square in squares for i in range(4)]
    for square in squares:
        for i in range(4):
            shift = square[(i + 2) % 4] - square[i]
            shifted.append(np.roll(square, -i, axis=0) + shift)
    return shifted


def close(a, b, distance):
    """True if the centers of two squares are less than `distance` px apart."""
    ax, ay = sum(x for x, _ in a) / 4, sum(y for _, y in a) / 4
    bx, by = sum(x for x, _ in b) / 4, sum(y for _, y in b) / 4
    return np.sqrt((bx - ax) ** 2 + (by - ay) ** 2) < distance


def locate(crosshair, squares):
    """Offset of the crosshair from the center of its square and that square's corners relative to the center."""
    best, smallest = None, float("inf")
    for square in squares:
        if inside(crosshair, square):
            distance = np.linalg.norm(crosshair - np.mean(square, axis=0))
            if distance < smallest:
                best, smallest = square, distance
    if best is None:
        return None, None
    center = np.mean(best, axis=0)
    return (crosshair[0] - center[0], crosshair[1] - center[1]), [(x - center[0], y - center[1]) for x, y in best]


def square_to_cm(square, size):
    """Homography from a grid-aligned square (corners relative to its center [px, y down]) to cm (y up)."""
    points = np.array(square)
    top_left = min(points, key=lambda p: p[0] + p[1])
    bottom_right = max(points, key=lambda p: p[0] + p[1])
    others = [p for p in points if not (np.array_equal(p, top_left) or np.array_equal(p, bottom_right))]
    top_right = max(others, key=lambda p: p[0] - p[1])
    bottom_left = min(others, key=lambda p: p[0] - p[1])
    half = size / 2
    target = np.array([[-half, half], [half, half], [half, -half], [-half, -half]], dtype=np.float32)
    return cv2.findHomography(np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32), target)[0]
