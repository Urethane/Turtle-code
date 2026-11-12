"""Detect and track cell phone movement in the webcam feed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import subprocess
import time

import cv2
from ultralytics import YOLO
from wirelesstest import send_signal


CAMERA_INDEX = 0
MODEL_FILE = "yolo26n.pt"
MIN_CONFIDENCE = 0.10
MOVEMENT_THRESHOLD = 25  # Pixels moved between camera frames
MOVEMENT_SIGN_DURATION = 5  # Seconds the sign stays visible
ALARM_FILE = Path(__file__).resolve().parent / "SFX" / "alarm.mp3"


def stop_alarm(process):
    if process is None:
        return
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main(camera_index=CAMERA_INDEX):
    if not ALARM_FILE.is_file():
        raise FileNotFoundError(f"Alarm sound not found: {ALARM_FILE}")

    model = YOLO(MODEL_FILE)
    phone_class = next(
        (class_id for class_id, name in model.names.items() if name == "cell phone"),
        None,
    )
    if phone_class is None:
        raise RuntimeError("The YOLO model has no 'cell phone' class")

    camera = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    track_history = {}
    movement_sign_until = 0.0
    movement_was_detected = False
    alarm_process = None
    led_on = False
    led_executor = ThreadPoolExecutor(max_workers=1)
    tracking_executor = ThreadPoolExecutor(max_workers=1)
    pending_tracking = None
    latest_boxes = []

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break

            now = time.monotonic()
            if pending_tracking is not None and pending_tracking.done():
                result = pending_tracking.result()[0]
                pending_tracking = None
                latest_boxes = []
                visible_ids = set()
                movement_detected = False
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    confidence = float(box.conf[0])
                    latest_boxes.append((x1, y1, x2, y2, confidence))

                    track_id = int(box.id.item()) if box.id is not None else None
                    if track_id is not None:
                        visible_ids.add(track_id)
                        center = ((x1 + x2) // 2, (y1 + y2) // 2)
                        previous = track_history.get(track_id)
                        if previous is not None:
                            distance = math.dist(center, previous)
                            if distance > MOVEMENT_THRESHOLD:
                                movement_detected = True
                        track_history[track_id] = center

                track_history = {i: center for i, center in track_history.items()
                                 if i in visible_ids}

                if movement_detected and not movement_was_detected and now >= movement_sign_until:
                    stop_alarm(alarm_process)
                    alarm_process = subprocess.Popen(["afplay", str(ALARM_FILE)])
                    movement_sign_until = now + MOVEMENT_SIGN_DURATION
                    led_executor.submit(send_signal, "on")
                    led_on = True
                    send_signal("on");
                movement_was_detected = movement_detected

            if pending_tracking is None:
                pending_tracking = tracking_executor.submit(
                    model.track,
                    frame.copy(),
                    persist=True,
                    classes=[phone_class],
                    conf=MIN_CONFIDENCE,
                    verbose=False,
                )

            for x1, y1, x2, y2, confidence in latest_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"cell phone {confidence:.0%}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            if now < movement_sign_until:
                cv2.putText(frame, "PHONE MOVED", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            elif alarm_process is not None:
                stop_alarm(alarm_process)
                alarm_process = None
                led_executor.submit(send_signal, "off")
                led_on = False

            cv2.imshow("Turtle camera", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        stop_alarm(alarm_process)
        if led_on:
            led_executor.submit(send_signal, "off")
        tracking_executor.shutdown(wait=True)
        led_executor.shutdown(wait=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera-index",
        type=int,
        default=CAMERA_INDEX,
        help=f"OpenCV camera index (default: {CAMERA_INDEX})",
    )
    args = parser.parse_args()
    main(camera_index=args.camera_index)
