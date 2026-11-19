"""Coordinate streaming stays independent of phone alarms and detection."""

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
    def run_camera(self, positions, times, face_results=None, frame_size=(100, 50), alarm_states=None):
        width, height = frame_size
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.side_effect = [(True, frame.copy()) for _ in positions] + [(False, None)]

        model = MagicMock()
        model.names = {67: "cell phone"}
        model.track.side_effect = [
            [SimpleNamespace(boxes=[phone_box(x)])] for x in positions
        ]
        faces = MagicMock()
        faces.detect.side_effect = face_results or [[] for _ in positions]

        signals = []
        centers = []
        if alarm_states is None:
            alarm_states = []

        def record_update(x, y, alarm=0):
            centers.append((x, y))
            alarm_states.append(alarm)
            return True

        alarm_process = MagicMock()
        alarm_process.poll.return_value = None
        with (
            patch.object(camtest, "YOLO", return_value=model),
            patch.object(camtest, "FaceTracker", return_value=faces),
            patch.object(camtest.cv2, "VideoCapture", return_value=camera),
            patch.object(camtest.cv2, "imshow"),
            patch.object(camtest.cv2, "waitKey", return_value=-1),
            patch.object(camtest.cv2, "destroyAllWindows"),
            patch.object(camtest.time, "monotonic", side_effect=times),
            patch.object(camtest.subprocess, "Popen", return_value=alarm_process) as alarm,
            patch.object(camtest, "ThreadPoolExecutor", ImmediateExecutor),
            patch.object(camtest, "send_signal", create=True,
                         side_effect=signals.append),
            patch.object(camtest, "move_servos", side_effect=record_update),
        ):
            camtest.main()
        self.assertEqual(signals, [])
        return centers, alarm, alarm_process

    def test_coordinates_continue_after_phone_alarm_expires(self):
        bits = []
        centers, alarm, process = self.run_camera([0, 40, 40, 40], [0, 1, 2, 7], alarm_states=bits)
        self.assertEqual(centers, [(320, 240)] * 4)
        self.assertEqual(bits, [0, 0, 1, 0])
        alarm.assert_called_once()
        process.terminate.assert_called_once()

    def test_closing_camera_stops_phone_alarm_without_led_commands(self):
        bits = []
        centers, alarm, process = self.run_camera([0, 40, 40], [0, 1, 2], alarm_states=bits)
        self.assertEqual(centers, [(320, 240)] * 4)
        self.assertEqual(bits, [0, 0, 1, 0])
        alarm.assert_called_once()
        process.terminate.assert_called_once()

    def test_alarm_bit_stays_one_until_the_five_second_window_expires(self):
        bits = []
        self.run_camera(
            [0, 40, 40, 40, 40, 40, 40],
            [0, 1, 2, 3, 4, 6.9, 7],
            alarm_states=bits,
        )
        self.assertEqual(bits, [0, 0, 1, 1, 1, 1, 0])

    def test_streams_last_face_center_even_when_face_is_lost(self):
        centers, _, _ = self.run_camera(
            [0, 0, 0, 0], [0, 1, 2, 3],
            [[(10, 10, 30, 30, 0.9)], [], [], []],
        )
        self.assertEqual(centers, [(320, 240), (128, 192), (128, 192), (128, 192)])

    def test_high_resolution_face_centers_are_scaled_for_the_board(self):
        centers, _, _ = self.run_camera(
            [0, 0, 0], [0, 1, 2],
            [[(1201, 515, 1221, 535, 0.9)], [], []],
            frame_size=(1920, 1080),
        )
        self.assertEqual(centers, [(320, 240), (403, 233), (403, 233)])

    def test_aim_coordinates_match_board_limits(self):
        cases = [
            ((1211, 525), (1080, 1920, 3), (403, 233)),
            ((0, 0), (1080, 1920, 3), (0, 0)),
            ((1919, 1079), (1080, 1920, 3), (639, 479)),
            ((-10, -10), (1080, 1920, 3), (0, 0)),
            ((3000, 2000), (1080, 1920, 3), (639, 479)),
            ((320, 240), (480, 640, 3), (320, 240)),
            ((639, 479), (480, 640, 3), (639, 479)),
        ]
        for center, shape, expected in cases:
            with self.subTest(center=center, shape=shape):
                self.assertEqual(camtest.to_aim_coordinates(center, shape), expected)

    def test_coordinate_stream_is_limited_to_ten_updates_per_second(self):
        centers, _, _ = self.run_camera([0] * 5, [0, 0.02, 0.05, 0.1, 0.15])
        self.assertEqual(centers, [(320, 240), (320, 240)])

    def test_camera_keeps_displaying_while_coordinate_request_is_busy(self):
        frame = np.zeros((50, 100, 3), dtype=np.uint8)
        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.return_value = (True, frame)
        model = MagicMock()
        model.names = {67: "cell phone"}
        model.track.return_value = [SimpleNamespace(boxes=[])]
        faces = MagicMock()
        faces.detect.return_value = []
        started = Event()
        finish = Event()

        def slow_send(x, y, alarm=0):
            started.set()
            if not finish.wait(timeout=2):
                raise TimeoutError("coordinate send was not released")
            return True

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
                patch.object(camtest, "FaceTracker", return_value=faces),
                patch.object(camtest.cv2, "VideoCapture", return_value=camera),
                patch.object(camtest.cv2, "imshow") as imshow,
                patch.object(camtest.cv2, "waitKey", side_effect=next_key),
                patch.object(camtest.cv2, "destroyAllWindows"),
                patch.object(camtest, "send_signal", create=True),
                patch.object(camtest, "move_servos", side_effect=slow_send) as send,
            ):
                camtest.main()
        finally:
            finish.set()

        self.assertEqual(imshow.call_count, 3)
        send.assert_called_once_with(320, 240, alarm=0)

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
                patch.object(camtest, "move_servos"),
            ):
                camtest.main()
        finally:
            finish.set()

        self.assertEqual(display_count, 3)
        self.assertEqual(imshow.call_count, 3)
        self.assertEqual(model.track.call_count, 1)


if __name__ == "__main__":
    unittest.main()
