"""Verify the coordinate HTTP request without contacting real hardware."""

from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import requests
from requests.adapters import BaseAdapter

import wirelesstest


class LocalAdapter(BaseAdapter):
    def __init__(self, status=200, error=None, body=b"OK"):
        self.status = status
        self.error = error
        self.body = body
        self.received = []
        self.timeouts = []

    def send(self, request, **kwargs):
        self.received.append(request)
        self.timeouts.append(kwargs.get("timeout"))
        if self.error is not None:
            raise self.error
        response = requests.Response()
        response.status_code = self.status
        response.url = request.url
        response._content = self.body
        return response

    def close(self):
        pass


class WirelessCoordinateTests(unittest.TestCase):
    def send(self, adapter, alarm=0):
        with requests.Session() as session:
            session.trust_env = False
            session.mount("http://", adapter)
            with patch.object(wirelesstest.requests, "get", session.get):
                return wirelesstest.move_servos(320, 240, alarm=alarm)

    def test_sends_x_and_y_to_aim_endpoint(self):
        adapter = LocalAdapter()
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertTrue(self.send(adapter))
        self.assertEqual(len(adapter.received), 1)
        self.assertEqual(adapter.received[0].method, "GET")
        self.assertEqual(
            adapter.received[0].url,
            "http://192.168.4.1/aim?x=320&y=239&alarm=0",
        )
        self.assertEqual(adapter.timeouts, [2])
        self.assertEqual(output.getvalue(), "OK\n")

    def test_active_alarm_is_sent_as_binary_one(self):
        adapter = LocalAdapter()
        with redirect_stdout(io.StringIO()):
            self.assertTrue(self.send(adapter, alarm=True))
        self.assertEqual(
            adapter.received[0].url,
            "http://192.168.4.1/aim?x=320&y=239&alarm=1",
        )

    def test_top_of_the_image_is_sent_as_the_bottom_of_the_servo_range(self):
        adapter = LocalAdapter()
        with requests.Session() as session, redirect_stdout(io.StringIO()):
            session.trust_env = False
            session.mount("http://", adapter)
            with patch.object(wirelesstest.requests, "get", session.get):
                wirelesstest.move_servos(10, 0)
                wirelesstest.move_servos(10, 479)
        self.assertEqual(
            [request.url for request in adapter.received],
            [
                "http://192.168.4.1/aim?x=10&y=479&alarm=0",
                "http://192.168.4.1/aim?x=10&y=0&alarm=0",
            ],
        )

    def test_http_error_is_not_reported_as_success(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertFalse(self.send(LocalAdapter(status=404)))
        self.assertIn("404", output.getvalue())

    def test_bad_request_includes_the_boards_rejection_reason(self):
        output = io.StringIO()
        reason = b"x must be 0..639; y must be 0..479"
        with redirect_stdout(output):
            self.assertFalse(self.send(LocalAdapter(status=400, body=reason)))
        self.assertIn(reason.decode(), output.getvalue())

    def test_connection_failure_does_not_crash_tracking(self):
        with redirect_stdout(io.StringIO()):
            self.assertFalse(self.send(LocalAdapter(error=requests.ConnectionError("Offline"))))


if __name__ == "__main__":
    unittest.main()
