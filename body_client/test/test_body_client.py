"""Offline unit tests for ebo_brain.body_client against a local mock HTTP server."""

from __future__ import annotations

import base64
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BRAIN_ROOT = Path(__file__).resolve().parents[2]
if str(BRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(BRAIN_ROOT))

from body_client import BodyClient, BodyClientConfig, BodyClientError


def _make_sample_jpeg() -> bytes:
    img = np.full((120, 212, 3), 120, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (180, 95), (20, 200, 40), 3)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class _MockBridgeState:
    def __init__(self, expected_user: str, expected_pass: str) -> None:
        self.expected_auth = "Basic " + base64.b64encode(f"{expected_user}:{expected_pass}".encode("utf-8")).decode("ascii")
        self.awake = False
        self.paused = False
        self.frames = 10
        self.jpeg = _make_sample_jpeg()
        self.requests: list[tuple[str, str, Any]] = []
        self.stall_next_move = False


def _start_mock_server(state: _MockBridgeState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _check_auth(self) -> bool:
            if self.headers.get("Authorization") != state.expected_auth:
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"unauthorized"}')
                return False
            return True

        def _write_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            state.requests.append(("GET", self.path, None))
            if self.path == "/info":
                self._write_json(
                    200,
                    {
                        "backend": "windows-native",
                        "connected": not state.paused,
                        "paused": state.paused,
                        "awake": state.awake,
                        "battery": 75,
                        "charge": 0,
                        "frames_received": state.frames,
                    },
                )
            elif self.path.startswith("/snapshot.jpg"):
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(state.jpeg)))
                self.end_headers()
                self.wfile.write(state.jpeg)
            else:
                self._write_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            body = json.loads(raw.decode("utf-8")) if raw else None
            state.requests.append(("POST", self.path, body))
            if self.path == "/action/wake":
                state.awake = True
                state.frames += 5
                self._write_json(200, {"ok": True, "action": "wake"})
            elif self.path == "/move":
                stalled = state.stall_next_move
                state.stall_next_move = False
                self._write_json(
                    200,
                    {
                        "ok": True,
                        "possible_stall": stalled,
                        "visual_change_mad": 0.4 if stalled else 12.5,
                    },
                )
            elif self.path == "/stop":
                self._write_json(200, {"ok": True, "stopped": True})
            elif self.path == "/record/start":
                self._write_json(200, {"ok": True, "recording": True, "episode_dir": body.get("episode_dir", "")})
            elif self.path == "/record/stop":
                self._write_json(200, {"ok": True, "recording": False})
            elif self.path == "/connection/stop":
                state.paused = True
                self._write_json(200, {"ok": True, "paused": True})
            else:
                self._write_json(200, {"ok": True})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{port}"


class TestBodyClient(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.access_file = self.tmp / "bridge_access.json"
        self.access_file.write_text(
            json.dumps({"web_user": "mock_user", "web_pass": "mock_secret_pw"}),
            encoding="utf-8",
        )
        self.state = _MockBridgeState("mock_user", "mock_secret_pw")
        self.server, self.url = _start_mock_server(self.state)
        self.cfg = BodyClientConfig(
            body_repo_root=self.tmp,
            base_url=self.url,
            access_json_path=self.access_file,
            default_settle_sec=0.0,
        )
        self.client = BodyClient(self.cfg, auto_start=False)

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._td.cleanup()

    def test_status_and_sleep_guard_snapshot(self) -> None:
        st = self.client.status()
        self.assertTrue(st["running"])
        self.assertFalse(st["awake"])
        self.assertEqual(st["battery"], 75)

        # Must refuse snapshot when asleep and wake=False
        with self.assertRaises(BodyClientError):
            self.client.snapshot(wake=False)

        # Explicitly waking succeeds and decodes valid BGR + saves file
        snap_out = self.tmp / "snap.jpg"
        bgr, meta = self.client.snapshot(output_path=snap_out, wake=True)
        self.assertEqual(bgr.shape, (120, 212, 3))
        self.assertTrue(snap_out.exists())
        self.assertFalse(meta["low_light"])
        self.assertNotIn("mock_secret_pw", json.dumps(meta))

    def test_motion_safety_caps_and_stall_report(self) -> None:
        with self.assertRaises(BodyClientError):
            self.client.move(ly=0.95, rx=0.0, duration=0.4)
        with self.assertRaises(BodyClientError):
            self.client.move(ly=0.3, rx=0.0, duration=3.5)

        self.state.stall_next_move = True
        res = self.client.move(ly=0.3, rx=0.0, duration=0.4, detect_stall=True)
        self.assertTrue(res["possible_stall"])
        stop_res = self.client.stop()
        self.assertTrue(stop_res["stopped"])

    def test_record_start_uses_verified_server_field_names(self) -> None:
        ep_dir = self.tmp / "ep-test"
        res = self.client.record_start(episode_dir=ep_dir, tag="explore", max_duration_sec=90)
        self.assertTrue(res["recording"])
        post_reqs = [r for r in self.state.requests if r[1] == "/record/start"]
        self.assertEqual(len(post_reqs), 1)
        payload = post_reqs[0][2]
        self.assertEqual(payload["episode_dir"], str(ep_dir.resolve()))
        self.assertEqual(payload["max_duration_sec"], 90)
        self.assertEqual(payload["tag"], "explore")

    def test_status_returns_not_running_when_bridge_down(self) -> None:
        dead_cfg = BodyClientConfig(
            body_repo_root=self.tmp,
            base_url="http://127.0.0.1:1",
            access_json_path=self.access_file,
        )
        dead_client = BodyClient(dead_cfg, auto_start=False)
        st = dead_client.status()
        self.assertFalse(st["running"])
        self.assertNotIn("mock_secret_pw", json.dumps(st))


if __name__ == "__main__":
    unittest.main()
