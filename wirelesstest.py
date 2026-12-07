"""Send face-center coordinates and the phone alarm bit over Wi-Fi."""

import argparse

import requests

# The default IP address of the HiLetgo board in Access Point mode
ESP_IP = "192.168.4.1"
REQUEST_TIMEOUT = 2
BOARD_HEIGHT = 480
INVERT_Y = True  # The tilt servo is mounted upside down relative to the camera


def move_servos(x, y, alarm=0):
    """Send board coordinates and alarm=0/1; return False on failure."""
    url = f"http://{ESP_IP}/aim"
    if INVERT_Y:
        y = BOARD_HEIGHT - 1 - y
    try:
        response = requests.get(
            url,
            params={"x": x, "y": y, "alarm": int(bool(alarm))},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        print(response.text, flush=True)
        return True
    except requests.RequestException as e:
        print("Connection error:", e, flush=True)
        if e.response is not None and e.response.text:
            print("Board response:", e.response.text, flush=True)
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("x", type=int, help="Horizontal board coordinate (0-639)")
    parser.add_argument("y", type=int, help="Vertical board coordinate (0-479)")
    parser.add_argument("--alarm", type=int, choices=(0, 1), default=0, help="Phone moved alarm bit")
    args = parser.parse_args()
    if not move_servos(args.x, args.y, alarm=args.alarm):
        raise SystemExit(1)
    print(f"Sent coordinates: {args.x}, {args.y}")
