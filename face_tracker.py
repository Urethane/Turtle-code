"""Detect faces locally with OpenCV's YuNet model."""

from pathlib import Path

import cv2


MODEL_FILE = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2026may.onnx"
MIN_CONFIDENCE = 0.8


class FaceTracker:
    def __init__(self, model_file=MODEL_FILE):
        model_file = Path(model_file)
        if not model_file.is_file():
            raise FileNotFoundError(f"Face model not found: {model_file}")
        self.detector = cv2.FaceDetectorYN.create(
            str(model_file), "", (320, 320), score_threshold=MIN_CONFIDENCE,
        )

    def detect(self, frame):
        """Return (x1, y1, x2, y2, confidence) boxes in camera pixels."""
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return []

        boxes = []
        for face in faces:
            x, y, face_width, face_height = face[:4]
            x1 = max(0, min(width - 1, int(x)))
            y1 = max(0, min(height - 1, int(y)))
            x2 = max(0, min(width - 1, int(x + face_width)))
            y2 = max(0, min(height - 1, int(y + face_height)))
            boxes.append((x1, y1, x2, y2, float(face[-1])))
        return boxes
