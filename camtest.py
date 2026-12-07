"""Track phone movement and stream face centers to the microcontroller."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import subprocess
import time

# The controller's Wi-Fi may have no internet; skip YOLO's startup DNS checks.
os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
from ultralytics import YOLO
from face_tracker import FaceTracker
from wirelesstest import move_servos


CAMERA_INDEX = 0
MODEL_FILE = "yolo26n.pt"
MIN_CONFIDENCE = 0.10
MOVEMENT_THRESHOLD = 25  # Pixels the smoothed phone center travels from where it rested
MOVEMENT_SIGN_DURATION = 5  # Seconds the sign stays visible
STATIONARY_STOP_DELAY = 2  # Seconds without movement that end the alarm early
TRACKING_GRACE_PERIOD = 0.5  # Seconds to tolerate a detection or movement stutter
BOX_SMOOTHING = 0.5  # Weight of each new phone box; lower is steadier but lags more
COORDINATE_SEND_INTERVAL = 0.1  # Send the latest center up to 10 times per second
AIM_WIDTH = 1000
AIM_HEIGHT = 1000
ALARM_FILE = Path(__file__).resolve().parent / "SFX" / "alarm.mp3"


def to_aim_coordinates(center, frame_shape):
    """Scale native camera pixels into the board's 640x480 coordinate space."""
    height, width = frame_shape[:2]
    x = center[0] * AIM_WIDTH // width
    y = center[1] * AIM_HEIGHT // height
    return max(0, min(AIM_WIDTH - 1, x)), max(0, min(AIM_HEIGHT - 1, y))


def box_center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


@dataclass
class PhoneTrack:
    box: tuple  # Smoothed (x1, y1, x2, y2)
    confidence: float
    rest_center: tuple
    missing_since: float | None = None


def update_phone_tracks(tracks, detections, now):
    """Fold (track_id, box, confidence) detections into tracks; return True on movement."""
    for track_id, track in list(tracks.items()):
        if track.missing_since is not None and now - track.missing_since > TRACKING_GRACE_PERIOD:
            del tracks[track_id]

    detected_ids = {track_id for track_id, _box, _confidence in detections}
    moved = False
    for track_id, box, confidence in detections:
        track = tracks.get(track_id)
        if track is None:
            # The tracker often hands a phone a new ID after a dropout; keep its history.
            orphans = [i for i in tracks if i not in detected_ids]
            if orphans:
                nearest = min(orphans, key=lambda i: math.dist(box_center(tracks[i].box), box_center(box)))
                track = tracks.pop(nearest)
            else:
                track = PhoneTrack(box, confidence, box_center(box))
            tracks[track_id] = track

        track.box = tuple(old + BOX_SMOOTHING * (new - old) for old, new in zip(track.box, box))
        track.confidence = confidence
        track.missing_since = None
        center = box_center(track.box)
        if math.dist(center, track.rest_center) > MOVEMENT_THRESHOLD:
            track.rest_center = center
            moved = True

    for track_id, track in tracks.items():
        if track_id not in detected_ids and track.missing_since is None:
            track.missing_since = now
    return moved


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

    face_tracker = FaceTracker()
    camera = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    phone_tracks = {}
    movement_sign_until = 0.0
    movement_was_detected = False
    last_movement_at = None
    alarm_process = None
    coordinate_executor = ThreadPoolExecutor(max_workers=1)
    tracking_executor = ThreadPoolExecutor(max_workers=1)
    face_executor = ThreadPoolExecutor(max_workers=1)
    pending_tracking = None
    pending_faces = None
    pending_coordinates = None
    last_sent_center = None
    last_alarm_sent = 0
    latest_center = None
    next_coordinate_send = 0.0
    latest_boxes = []
    latest_faces = []

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break

            if latest_center is None:
                height, width = frame.shape[:2]
                latest_center = (width // 2, height // 2)

            now = time.monotonic()
            if pending_tracking is not None and pending_tracking.done():
                result = pending_tracking.result()[0]
                pending_tracking = None
                untracked_boxes = []
                detections = []
                for box in result.boxes:
                    coordinates = tuple(float(value) for value in box.xyxy[0].tolist())
                    confidence = float(box.conf[0])
                    if box.id is None:
                        untracked_boxes.append((*coordinates, confidence))
                    else:
                        detections.append((int(box.id.item()), coordinates, confidence))
                movement_detected = update_phone_tracks(phone_tracks, detections, now)
                latest_boxes = untracked_boxes + [
                    (*track.box, track.confidence) for track in phone_tracks.values()
                ]

                if movement_detected and not movement_was_detected and now >= movement_sign_until:
                    stop_alarm(alarm_process)
                    alarm_process = subprocess.Popen(["afplay", str(ALARM_FILE)])
                    movement_sign_until = now + MOVEMENT_SIGN_DURATION
                if movement_detected:
                    last_movement_at = now
                    movement_was_detected = True
                elif last_movement_at is None or now - last_movement_at > TRACKING_GRACE_PERIOD:
                    movement_was_detected = False

            if now < movement_sign_until and now - last_movement_at > STATIONARY_STOP_DELAY:
                movement_sign_until = now

            if pending_faces is not None and pending_faces.done():
                latest_faces = pending_faces.result()
                pending_faces = None
                for x1, y1, x2, y2, _confidence in latest_faces:
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    aim_center = to_aim_coordinates(center, frame.shape)
                    print(f"{aim_center[0]}, {aim_center[1]}", flush=True)
                    latest_center = center

            if pending_coordinates is not None and pending_coordinates.done():
                pending_coordinates.result()
                pending_coordinates = None

            if pending_coordinates is None and now >= next_coordinate_send:
                aim_center = to_aim_coordinates(latest_center, frame.shape)
                alarm_active = int(now < movement_sign_until)
                pending_coordinates = coordinate_executor.submit(
                    move_servos, *aim_center, alarm=alarm_active,
                )
                last_sent_center = aim_center
                last_alarm_sent = alarm_active
                next_coordinate_send = now + COORDINATE_SEND_INTERVAL

            if pending_tracking is None:
                pending_tracking = tracking_executor.submit(
                    model.track,
                    frame.copy(),
                    persist=True,
                    classes=[phone_class],
                    conf=MIN_CONFIDENCE,
                    verbose=False,
                )

            if pending_faces is None:
                pending_faces = face_executor.submit(face_tracker.detect, frame.copy())

            for *coordinates, confidence in latest_boxes:
                x1, y1, x2, y2 = map(round, coordinates)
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

            for x1, y1, x2, y2, confidence in latest_faces:
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 128, 0), 2)
                cv2.circle(frame, center, 4, (255, 128, 0), -1)
                cv2.putText(
                    frame,
                    f"face {confidence:.0%}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 128, 0),
                    2,
                )

            if now < movement_sign_until:
                cv2.putText(frame, "PHONE MOVED", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            elif alarm_process is not None:
                stop_alarm(alarm_process)
                alarm_process = None

            cv2.imshow("Turtle camera", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        stop_alarm(alarm_process)
        if last_alarm_sent:
            coordinate_executor.submit(move_servos, *last_sent_center, alarm=0)
        tracking_executor.shutdown(wait=True)
        face_executor.shutdown(wait=True)
        coordinate_executor.shutdown(wait=True)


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
