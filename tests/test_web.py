import json
import threading
import unittest
from http.client import HTTPConnection
from unittest.mock import Mock, patch

from web.server import Bridge


class TestWeb(unittest.TestCase):
    def setUp(self):
        device_patch = patch("firmware.device.Device", autospec=True)
        self.device_class = device_patch.start()
        self.addCleanup(device_patch.stop)
        self.device = self.device_class.return_value
        self.device.serial = Mock()
        self.board = {
            "target": "esp32s3",
            "protocol": 1,
            "story_count": 1,
            "word_guard": 1,
            "model_bytes": 7273448,
        }
        self.device.info.return_value = self.board, {}
        self.options = {"index": 0, "temperature": 62, "min_p": 0, "top_p": 100}
        self.request = {
            "prompt": "A red kite",
            "tokens": 128,
            "seed": 0,
            "guard": True,
            "sampling": self.options,
        }
        self.server = Bridge("test-port", 0)
        self.addCleanup(self.server.server_close)
        self.host, self.port = self.server.server_address
        self.assertEqual(self.host, "127.0.0.1")
        self.origin = f"http://{self.host}:{self.port}"
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)

    def exchange(self, path, data=None, **headers):
        connection = HTTPConnection(self.host, self.port, timeout=3)
        try:
            if data is None:
                connection.request("GET", path, headers=headers)
            else:
                headers = {"Origin": self.origin, "Content-Type": "application/json", **headers}
                connection.request("POST", path, body=json.dumps(data), headers=headers)
            response = connection.getresponse()
            body = response.read()
            if response.getheader("Content-Type").startswith("application/json"):
                body = json.loads(body)
            return response.status, body
        finally:
            connection.close()

    def test_saved_example_needs_no_device_and_does_not_expose_other_files(self):
        self.server.port = None
        for path in ("/", "/app.css", "/app.js", "/geist.woff2", "/atomic-deep.svg"):
            self.assertEqual(self.exchange(path)[0], 200)
        status, example = self.exchange("/status", **{"X-Booltree": "1"})
        self.assertEqual(status, 200)
        self.assertTrue(example["saved"])
        self.assertEqual(self.exchange("/generate", self.request)[0], 503)
        self.assertNotIn(0, example["run"]["ids"][:-1])
        self.assertEqual(len(example["run"]["ids"]), len(example["run"]["latency_us"]))
        for path in ("/recorded", "/server.py", "/../firmware/device.py", "/models/booltree30.q8"):
            self.assertEqual(self.exchange(path)[0], 404)
        self.device_class.assert_not_called()

    def test_live_generation_uses_requested_sampling_and_releases_usb(self):
        self.device.sampling.return_value = {**self.options, "guard": 1}
        self.device.generate.return_value = {"ids": [15, 0], "text": " flew<|endoftext|>"}
        status, result = self.exchange("/generate", self.request)
        self.assertEqual(status, 200)
        self.assertEqual(result["run"], self.device.generate.return_value)
        self.device.configure.assert_called_once_with()
        self.device.sampling.assert_called_once_with(**self.options, guard=True)
        self.device.generate.assert_called_once_with("A red kite", 0, 128, stop_eos=True)
        self.device.serial.close.assert_called_once()

    def test_wrong_firmware_and_serial_failure_do_not_return_a_story(self):
        self.board["story_count"] = 0
        self.assertEqual(self.exchange("/generate", self.request)[0], 503)
        self.device.configure.assert_not_called()
        self.board["story_count"] = 1
        self.device.generate.side_effect = TimeoutError()
        status, result = self.exchange("/generate", self.request)
        self.assertEqual(status, 503)
        self.assertNotIn("run", result)
        self.assertEqual(self.device.serial.close.call_count, 2)

    def test_status_only_accepts_the_browser_client(self):
        self.assertEqual(self.exchange("/status")[0], 403)
        self.device_class.assert_not_called()
        status, result = self.exchange("/status", **{"X-Booltree": "1"})
        self.assertEqual(status, 200)
        self.assertEqual(result["board"], self.board)
        self.device.generate.assert_not_called()

    def test_nonlocal_and_invalid_requests_never_open_usb(self):
        for headers in ({"Host": "other.invalid"}, {"Origin": "https://other.invalid"}, {"Origin": ""}):
            self.assertEqual(self.exchange("/generate", self.request, **headers)[0], 403)
        self.assertEqual(
            self.exchange("/generate", self.request, **{"Content-Type": "text/plain"})[0], 415
        )
        for change in (
            {"prompt": "one\ntwo"},
            {"prompt": " "},
            {"prompt": "X" * 1024},
            {"prompt": "é"},
            {"seed": True},
            {"seed": 2**32},
            {"tokens": 0},
            {"tokens": 257},
            {"guard": 1},
            {"sampling": None},
            {"sampling": {}},
            {"sampling": {**self.options, "index": 1}},
            {"sampling": {**self.options, "top_p": 9}},
            {"sampling": {**self.options, "guard": True}},
        ):
            with self.subTest(change=change):
                self.assertEqual(self.exchange("/generate", {**self.request, **change})[0], 400)
        self.device_class.assert_not_called()
