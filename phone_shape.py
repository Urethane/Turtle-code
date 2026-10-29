"""A simple silhouette check for dark, rounded phone-like objects."""

import cv2
import numpy as np


def is_rounded_phone(contour):
    """Return True when a contour has a loose phone shape and curved corners."""
    area = cv2.contourArea(contour)
    if area < 700:
        return False

    rotated_box = cv2.minAreaRect(contour)
    width, height = rotated_box[1]
    if min(width, height) == 0:
        return False

    short_side = min(width, height)
    shape_ratio = max(width, height) / short_side
    box_fill = area / (width * height)
    # Loose limits allow smaller, tilted, and less perfectly filled outlines.
    if not (1.2 < shape_ratio < 3.2 and 0.80 < box_fill < 1.01):
        return False

    perimeter = cv2.arcLength(contour, True)
    outline = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    if not (4 <= len(outline) <= 10 and cv2.isContourConvex(outline)):
        return False

    # Keep enough points to see the small bend at each corner.
    detailed = cv2.approxPolyDP(contour, 0.0015 * perimeter, True)
    points = detailed[:, 0, :].astype(np.float32)

    # Express points as positions from 0 to 1 inside the rotated box.
    box = cv2.boxPoints(rotated_box)
    horizontal = box[1] - box[0]
    vertical = box[3] - box[0]
    relative = points - box[0]
    x_positions = relative @ horizontal / (horizontal @ horizontal)
    y_positions = relative @ vertical / (vertical @ vertical)

    for corner_x, corner_y in ((0, 0), (1, 0), (1, 1), (0, 1)):
        near_corner = (
            (np.abs(x_positions - corner_x) < 0.35)
            & (np.abs(y_positions - corner_y) < 0.35)
        )
        corner_points = points[near_corner]
        if len(corner_points) < 3:
            return False

        # Points on a sharp/chamfered corner lie nearly on one line.
        # A rounded corner has a measurable bend away from that line.
        centered = corner_points - corner_points.mean(axis=0)
        _, _, directions = np.linalg.svd(centered, full_matrices=False)
        bend = np.max(np.abs(centered @ directions[-1]))
        if bend < 0.005 * short_side:
            return False

    return True
