"""Local face detection returns boxes in camera pixel coordinates."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


class FaceTrackerTests(unittest.TestCase):
    def test_converts_yunet_width_and_height_to_box_corners(self):
        from face_tracker import FaceTracker

        detector = MagicMock()
        detector.detect.return_value = (1, np.array([
            [10, 20, 40, 60, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.95],
        ]))
        with patch("face_tracker.cv2.FaceDetectorYN.create", return_value=detector):
            tracker = FaceTracker()
            boxes = tracker.detect(np.zeros((480, 640, 3), dtype=np.uint8))

        self.assertEqual(boxes, [(10, 20, 50, 80, 0.95)])
        detector.setInputSize.assert_called_once_with((640, 480))

    def test_clips_partially_visible_faces_to_the_camera_frame(self):
        from face_tracker import FaceTracker

        detector = MagicMock()
        detector.detect.return_value = (1, np.array([
            [-10, -4, 30, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.9],
        ]))
        with patch("face_tracker.cv2.FaceDetectorYN.create", return_value=detector):
            tracker = FaceTracker()
            boxes = tracker.detect(np.zeros((480, 640, 3), dtype=np.uint8))

        self.assertEqual(boxes, [(0, 0, 20, 36, 0.9)])

    def test_real_model_runs_offline_and_handles_different_frame_sizes(self):
        from face_tracker import FaceTracker

        with patch("socket.getaddrinfo", side_effect=AssertionError("Public DNS is unavailable")):
            tracker = FaceTracker()
            for width, height in ((320, 320), (640, 480)):
                with self.subTest(width=width, height=height):
                    boxes = tracker.detect(np.zeros((height, width, 3), dtype=np.uint8))
                    self.assertEqual(boxes, [])

    def test_missing_model_fails_without_attempting_a_download(self):
        from face_tracker import FaceTracker

        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "Face model not found"):
                FaceTracker(Path(directory) / "missing.onnx")


if __name__ == "__main__":
    unittest.main()
