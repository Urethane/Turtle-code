"""Check that camera alarm transitions also control the ESP LED."""

import unittest
from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import camtest


class ImmediateExecutor:
    """Complete submitted work before returning its Future."""

    def __init__(self, max_workers):
        pass

    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        return future

    def shutdown(self, wait=True):
        pass


def phone_box(x):
    return SimpleNamespace(
        xyxy=[np.array([x, 0, x + 20, 20])],
        conf=[0.9],
        id=SimpleNamespace(item=lambda: 7),
    )


class CameraWirelessTests(unittest.TestCase):
    def run_camera(self, positions, times):
        frame = np.zeros((50, 100, 3), dtype=np.uint8)
        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.side_effect = [(True, frame.copy()) for _ in positions] + [(False, None)]

        model = MagicMock()
        model.names = {67: "cell phone"}
        model.track.side_effect = [
            [SimpleNamespace(boxes=[phone_box(x)])] for x in positions
        ]

        signals = []
        with (
            patch.object(camtest, "YOLO", return_value=model),
            patch.object(camtest.cv2, "VideoCapture", return_value=camera),
            patch.object(camtest.cv2, "imshow"),
            patch.object(camtest.cv2, "waitKey", return_value=-1),
            patch.object(camtest.cv2, "destroyAllWindows"),
            patch.object(camtest.time, "monotonic", side_effect=times),
            patch.object(camtest.subprocess, "Popen", return_value=MagicMock()),
            patch.object(camtest, "ThreadPoolExecutor", ImmediateExecutor),
            patch.object(camtest, "send_signal", create=True,
                         side_effect=signals.append),
        ):
            camtest.main()
        return signals

    def test_led_turns_off_when_alarm_window_expires(self):
        self.assertEqual(self.run_camera([0, 40, 40, 40], [0, 1, 2, 7]), ["on", "off"])

    def test_led_turns_off_when_camera_closes_during_alarm(self):
        self.assertEqual(self.run_camera([0, 40, 40], [0, 1, 2]), ["on", "off"])

    def test_camera_keeps_displaying_while_tracking_is_busy(self):
        frame = np.zeros((50, 100, 3), dtype=np.uint8)
        started = Event()
        finish = Event()
        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.return_value = (True, frame)

        model = MagicMock()
        model.names = {67: "cell phone"}

        def slow_track(*args, **kwargs):
            started.set()
            if not finish.wait(timeout=2):
                raise TimeoutError("tracking was not released")
            return [SimpleNamespace(boxes=[])]

        model.track.side_effect = slow_track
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
                patch.object(camtest.cv2, "VideoCapture", return_value=camera),
                patch.object(camtest.cv2, "imshow") as imshow,
                patch.object(camtest.cv2, "waitKey", side_effect=next_key),
                patch.object(camtest.cv2, "destroyAllWindows"),
                patch.object(camtest, "send_signal", create=True),
            ):
                camtest.main()
        finally:
            finish.set()

        self.assertEqual(display_count, 3)
        self.assertEqual(imshow.call_count, 3)
        self.assertEqual(model.track.call_count, 1)


if __name__ == "__main__":
    unittest.main()
