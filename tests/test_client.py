import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import appnz_client as client


class ClientTests(unittest.TestCase):
    def test_endpoint_path(self):
        self.assertEqual(client.endpoint_path("chat"), "/v1/chat/completions")
        self.assertEqual(client.endpoint_path("video_edit"), "/v1/videos/edits")
        self.assertEqual(client.endpoint_path("custom", "v1/foo"), "/v1/foo")

    def test_parse_json_object(self):
        self.assertEqual(client.parse_json_object('{"duration":"5"}'), {"duration": "5"})
        with self.assertRaises(client.AppNZError):
            client.parse_json_object("[1, 2]")

    def test_media_url_candidates(self):
        data = {
            "video": {"url": "https://cdn.example/out.mp4?x=1"},
            "ignored": "https://example.com/page",
            "images": [{"url": "https://cdn.example/img.png"}],
        }
        self.assertEqual(client.media_url_candidates(data, "video"), ["https://cdn.example/out.mp4?x=1"])
        self.assertIn("https://cdn.example/img.png", client.media_url_candidates(data, "image"))

    def test_data_uri_to_bytes(self):
        payload = base64.b64encode(b"hello").decode("ascii")
        data, mime = client.data_uri_to_bytes("data:text/plain;base64," + payload)
        self.assertEqual(data, b"hello")
        self.assertEqual(mime, "text/plain")

    def test_save_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            path = client.save_bytes(b"abc", td, "app nz test", ".bin")
            self.assertTrue(os.path.exists(path))
            self.assertEqual(Path(path).read_bytes(), b"abc")

    def test_first_chat_text(self):
        data = {"choices": [{"message": {"content": "ok"}}]}
        self.assertEqual(client.first_chat_text(data), "ok")
        reasoning = {"choices": [{"message": {"content": "", "reasoning_content": "thinking"}}]}
        self.assertEqual(client.first_chat_text(reasoning), "thinking")

    def test_json_dumps_is_readable(self):
        self.assertIn('"a": 1', client.json_dumps(json.loads('{"a":1}')))


if __name__ == "__main__":
    unittest.main()
