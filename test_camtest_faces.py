"""Face coordinates share the camera with independent phone tracking."""

from contextlib import redirect_stdout
import io
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import camtest
from test_camtest_wireless import ImmediateExecutor, phone_box


class CameraFaceTests(unittest.TestCase):
    def run_camera(self, face_results, phone_positions):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.side_effect = [(True, frame.copy()) for _ in phone_positions] + [(False, None)]
        model = MagicMock()
        model.names = {67: "cell phone"}
        model.track.side_effect = [
            [SimpleNamespace(boxes=[] if x is None else [phone_box(x)])]
            for x in phone_positions
        ]
        faces = MagicMock()
        faces.detect.side_effect = face_results
        output = io.StringIO()

        with (
            patch.object(camtest, "YOLO", return_value=model),
            patch.object(camtest, "FaceTracker", return_value=faces, create=True),
            patch.object(camtest, "ThreadPoolExecutor", ImmediateExecutor),
            patch.object(camtest.cv2, "VideoCapture", return_value=camera),
            patch.object(camtest.cv2, "imshow"),
            patch.object(camtest.cv2, "waitKey", return_value=-1),
            patch.object(camtest.cv2, "destroyAllWindows"),
            patch.object(camtest.time, "monotonic", side_effect=range(len(phone_positions))),
            patch.object(camtest.subprocess, "Popen", return_value=MagicMock()) as alarm,
            patch.object(camtest, "send_signal", create=True) as led,
            patch.object(camtest, "move_servos") as coordinates,
            redirect_stdout(output),
        ):
            camtest.main()

        camera.release.assert_called_once()
        led.assert_not_called()
        return output.getvalue(), alarm, coordinates

    def test_prints_face_center_instead_of_phone_center_and_keeps_phone_alarm(self):
        output, alarm, coordinates = self.run_camera(
            [[(200, 100, 300, 200, 0.95)], [], []],
            [0, 100, 100],
        )

        self.assertEqual(output, "250, 150\n")
        alarm.assert_called_once()
        self.assertEqual(
            [entry.args for entry in coordinates.call_args_list],
            [(320, 240), (250, 150), (250, 150), (250, 150)],
        )
        self.assertEqual(
            [entry.kwargs["alarm"] for entry in coordinates.call_args_list],
            [0, 0, 1, 0],
        )

    def test_faces_do_not_require_a_phone_and_lost_faces_stop_printing(self):
        output, alarm, coordinates = self.run_camera(
            [[(10, 20, 50, 80, 0.9), (100, 40, 160, 100, 0.85)], [], []],
            [None, None, None],
        )

        self.assertEqual(output, "30, 50\n130, 70\n")
        alarm.assert_not_called()
        self.assertEqual(
            [entry.args for entry in coordinates.call_args_list],
            [(320, 240), (130, 70), (130, 70)],
        )

    def test_camera_keeps_displaying_while_face_detection_is_busy(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.return_value = (True, frame)
        model = MagicMock()
        model.names = {67: "cell phone"}
        model.track.return_value = [SimpleNamespace(boxes=[])]
        started = Event()
        finish = Event()
        faces = MagicMock()

        def slow_detect(_frame):
            started.set()
            if not finish.wait(timeout=2):
                raise TimeoutError("face detection was not released")
            return []

        faces.detect.side_effect = slow_detect
        display_count = 0

        def next_key(_delay):
            nonlocal display_count
            display_count += 1
            if display_count == 1:
                self.assertTrue(started.wait(timeout=1))
            if display_count == 3:
                finish.set()
                return ord("q")
            return -1

        try:
            with (
                patch.object(camtest, "YOLO", return_value=model),
                patch.object(camtest, "FaceTracker", return_value=faces, create=True),
                patch.object(camtest.cv2, "VideoCapture", return_value=camera),
                patch.object(camtest.cv2, "imshow") as imshow,
                patch.object(camtest.cv2, "waitKey", side_effect=next_key),
                patch.object(camtest.cv2, "destroyAllWindows"),
                patch.object(camtest, "send_signal", create=True),
                patch.object(camtest, "move_servos"),
            ):
                camtest.main()
        finally:
            finish.set()

        self.assertEqual(imshow.call_count, 3)
        faces.detect.assert_called_once()


if __name__ == "__main__":
    unittest.main()
