import unittest

import cv2
import numpy as np

from phone_shape import is_rounded_phone


def contour_for(shape, angle=0, width=100, height=200, radius=18):
    image = np.zeros((300, 300), dtype=np.uint8)
    x, y = 100, 50

    if shape == "rounded":
        image = rounded_mask(width, height, radius)
    elif shape == "sharp":
        cv2.rectangle(image, (x, y), (x + width, y + height), 255, -1)
    elif shape == "ellipse":
        cv2.ellipse(image, (150, 150), (50, 100), 0, 0, 360, 255, -1)
    elif shape == "chamfered":
        corners = np.array([
            [x + radius, y], [x + width - radius, y],
            [x + width, y + radius], [x + width, y + height - radius],
            [x + width - radius, y + height], [x + radius, y + height],
            [x, y + height - radius], [x, y + radius],
        ])
        cv2.fillPoly(image, [corners], 255)
    elif shape == "one_sharp_corner":
        image = rounded_mask(width, height, radius)
        cv2.rectangle(image, (x, y), (x + radius, y + radius), 255, -1)

    rotation = cv2.getRotationMatrix2D(
        (x + width / 2, y + height / 2), angle, 1
    )
    image = cv2.warpAffine(image, rotation, (300, 300))
    gray = np.where(image > 0, 20, 220).astype(np.uint8)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, dark = cv2.threshold(blurred, 75, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea)


def rounded_mask(width, height, radius):
    image = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(image, (100 + radius, 50),
                  (100 + width - radius, 50 + height), 255, -1)
    cv2.rectangle(image, (100, 50 + radius),
                  (100 + width, 50 + height - radius), 255, -1)
    for center_x in (100 + radius, 100 + width - radius):
        for center_y in (50 + radius, 50 + height - radius):
            cv2.circle(image, (center_x, center_y), radius, 255, -1)
    return image


class RoundedPhoneTests(unittest.TestCase):
    def test_accepts_four_rounded_corners_even_when_rotated(self):
        for angle in (0, 20, 45):
            with self.subTest(angle=angle):
                self.assertTrue(is_rounded_phone(contour_for("rounded", angle)))

    def test_accepts_smaller_visible_corners(self):
        self.assertTrue(is_rounded_phone(
            contour_for("rounded", width=70, height=140, radius=7)
        ))

    def test_accepts_a_phone_farther_from_camera(self):
        self.assertTrue(is_rounded_phone(
            contour_for("rounded", width=28, height=50, radius=5)
        ))

    def test_accepts_wider_phone_shape(self):
        self.assertTrue(is_rounded_phone(
            contour_for("rounded", width=100, height=130, radius=12)
        ))

    def test_rejects_sharp_rectangle(self):
        for angle in (0, 20, 45):
            with self.subTest(angle=angle):
                self.assertFalse(is_rounded_phone(contour_for("sharp", angle)))

    def test_rejects_ellipse(self):
        self.assertFalse(is_rounded_phone(contour_for("ellipse")))

    def test_rejects_cut_off_corners(self):
        for angle in (0, 20, 45):
            with self.subTest(angle=angle):
                self.assertFalse(is_rounded_phone(contour_for("chamfered", angle)))

    def test_requires_all_four_corners_to_curve(self):
        self.assertFalse(is_rounded_phone(contour_for("one_sharp_corner")))


if __name__ == "__main__":
    unittest.main()
