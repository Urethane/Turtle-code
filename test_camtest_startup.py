"""Vision startup must work on the controller's network without public DNS."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


class OfflineStartupTests(unittest.TestCase):
    def test_local_tracking_starts_without_public_dns(self):
        environment = os.environ.copy()
        environment.pop("YOLO_OFFLINE", None)
        program = textwrap.dedent("""\
            from unittest.mock import patch

            with patch("socket.getaddrinfo", side_effect=AssertionError("Public DNS is unavailable")):
                import camtest
                import numpy as np

                model = camtest.YOLO(camtest.MODEL_FILE)
                for _ in range(2):
                    results = model.track(
                        np.zeros((64, 64, 3), dtype=np.uint8),
                        persist=True,
                        classes=[67],
                        imgsz=64,
                        device="cpu",
                        verbose=False,
                    )
                    assert results[0].orig_shape == (64, 64)
            print("Offline tracking ready")
            """)

        result = subprocess.run(
            [sys.executable, "-B", "-u", "-c", program],
            cwd=Path(__file__).resolve().parent,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Offline tracking ready", result.stdout)


if __name__ == "__main__":
    unittest.main()
