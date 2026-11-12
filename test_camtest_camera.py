"""Camera selection for the webcam tracker."""

import unittest
from unittest.mock import MagicMock, patch

import camtest


class CameraSelectionTests(unittest.TestCase):
    def test_external_camera_is_default_and_index_can_be_selected(self):
        for requested_index, expected_index in ((None, 0), (2, 2)):
            with self.subTest(requested_index=requested_index):
                camera = MagicMock()
                camera.isOpened.return_value = True
                camera.read.return_value = (False, None)
                model = MagicMock()
                model.names = {67: "cell phone"}

                with (
                    patch.object(camtest, "YOLO", return_value=model),
                    patch.object(camtest.cv2, "VideoCapture", return_value=camera) as capture,
                    patch.object(camtest.cv2, "destroyAllWindows"),
                ):
                    if requested_index is None:
                        camtest.main()
                    else:
                        camtest.main(camera_index=requested_index)

                capture.assert_called_once_with(expected_index, camtest.cv2.CAP_AVFOUNDATION)


if __name__ == "__main__":
    unittest.main()
