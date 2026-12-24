"""Offline unit tests for panel.map_state and panel.server (mock ebo_body + fake encoder)."""

from __future__ import annotations

import base64
import http.client
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from body_client import BodyClient, BodyClientConfig
from memory import TopologicalMemory
from panel.map_state import BrainMapState
from panel.server import BrainPanelServer


def _make_jpeg_bytes(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(30, 225, size=(120, 200, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (160, 95), (255, 255, 255), 3)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class _FakeEncoder:
    def __init__(self, g: np.ndarray, p: np.ndarray) -> None:
        self._g = g
        self._p = p

    def encode_bgr_batch(self, images_bgr: list[np.ndarray], batch_size: int = 1, return_patches: bool = True):
        n = len(images_bgr)
        g = np.stack([self._g] * n, axis=0)
        p = np.stack([self._p] * n, axis=0) if return_patches else None
        return g, p


class _MockBodyServer:
    def __init__(self) -> None:
        self.awake = True
        self.paused = False
        self.connected = True
        self.charge = 0
        self.drive_calls: list[dict[str, Any]] = []
        self.stop_calls = 0
        self.whep_sdp = ""
        self.snap_bytes = _make_jpeg_bytes(42)

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, code: int, data: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path.startswith("/info"):
                    payload = {
                        "backend": "windows-native",
                        "connected": outer.connected,
                        "awake": outer.awake,
                        "paused": outer.paused,
                        "battery": 88,
                        "charge": outer.charge,
                        "frames_received": 120,
                        "codec": "hevc",
                        "quality": {"known": True, "preset": "1080p", "width": 1920, "height": 1080},
                        "recording": {"active": False, "discarded": False},
                    }
                    self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
                    return
                if self.path.startswith("/snapshot.jpg"):
                    self._send(200, outer.snap_bytes, "image/jpeg")
                    return
                self._send(404, b"{}", "application/json")

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n) if n > 0 else b""
                if self.path == "/drive":
                    outer.drive_calls.append(json.loads(raw.decode("utf-8")))
                    self._send(200, b'{"ok":true}', "application/json")
                    return
                if self.path == "/stop":
                    outer.stop_calls += 1
                    self._send(200, b'{"ok":true}', "application/json")
                    return
                if self.path == "/whep":
                    outer.whep_sdp = raw.decode("utf-8")
                    self._send(201, b"v=0\r\ns=answer\r\n", "application/sdp")
                    return
                self._send(200, b'{"ok":true}', "application/json")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _seed_memory_store(store_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    mem = TopologicalMemory()
    g0 = rng.standard_normal(64).astype(np.float32)
    g0 /= np.linalg.norm(g0)
    p0 = rng.standard_normal((8, 14, 16)).astype(np.float32)
    p0 /= np.linalg.norm(p0, axis=-1, keepdims=True)
    p0 = p0.astype(np.float16)

    g1 = rng.standard_normal(64).astype(np.float32)
    g1 /= np.linalg.norm(g1)
    p1 = rng.standard_normal((8, 14, 16)).astype(np.float32)
    p1 /= np.linalg.norm(p1, axis=-1, keepdims=True)
    p1 = p1.astype(np.float16)

    g2 = rng.standard_normal(64).astype(np.float32)
    g2 /= np.linalg.norm(g2)
    p2 = rng.standard_normal((8, 14, 16)).astype(np.float32)
    p2 /= np.linalg.norm(p2, axis=-1, keepdims=True)
    p2 = p2.astype(np.float16)

    n0 = mem.add_node(g0, p0, "s0", "test", label="客厅-电视充电座", zone="living_room")
    n1 = mem.add_node(g1, p1, "s1", "test", label="走廊-中段", zone="corridor")
    n2 = mem.add_node(g2, p2, "s2", "test", label="卧室-床头", zone="bedroom")
    mem.add_edge(n0.node_id, n1.node_id, duration_sec=2.0, action_summary="forward(0.5)")
    mem.add_edge(n1.node_id, n2.node_id, duration_sec=2.0, action_summary="forward(0.5)")
    mem.current_node_id = n1.node_id
    mem.save(store_dir)
    return g1, p1


class PanelServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store_dir = self.tmp / "store"
        self.g1, self.p1 = _seed_memory_store(self.store_dir)

        self.access_file = self.tmp / "bridge_access.json"
        self.access_file.write_text(
            json.dumps({"web_user": "tester", "web_pass": "secret123"}),
            encoding="utf-8",
        )
        self.mock_body = _MockBodyServer()
        body_cfg = BodyClientConfig(
            body_repo_root=self.tmp,
            base_url=f"http://127.0.0.1:{self.mock_body.port}",
            access_json_path=self.access_file,
        )
        body_client = BodyClient(config=body_cfg, auto_start=False)
        self.map_state = BrainMapState(store_dir=self.store_dir)
        self.panel = BrainPanelServer(
            ("127.0.0.1", 0),
            body_client=body_client,
            map_state=self.map_state,
            panel_config={"enable_live_localizer": False},
            encoder_factory=lambda: _FakeEncoder(self.g1, self.p1),
            require_auth=True,
        )
        self.port = self.panel.server_address[1]
        self.thread = threading.Thread(target=self.panel.serve_forever, daemon=True)
        self.thread.start()
        tok = base64.b64encode(b"tester:secret123").decode("ascii")
        self.auth_headers = {"Authorization": f"Basic {tok}"}

    def tearDown(self) -> None:
        self.panel.shutdown()
        self.panel.server_close()
        self.mock_body.close()
        self._tmp.cleanup()

    def _req(
        self,
        path: str,
        method: str = "GET",
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        with_auth: bool = True,
    ) -> tuple[int, bytes, str]:
        hdrs = dict(self.auth_headers if with_auth else {})
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=body, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read(), resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), exc.headers.get("Content-Type", "")

    def test_auth_required_and_ui_served(self) -> None:
        code, _, _ = self._req("/", with_auth=False)
        self.assertEqual(code, 401)
        code, _, _ = self._req("/brain/health", with_auth=False)
        self.assertEqual(code, 401)
        code, svg, ctype = self._req("/sleep.svg", with_auth=False)
        self.assertEqual(code, 200)
        self.assertIn("image/svg+xml", ctype)
        self.assertIn(b"<svg", svg)

        code, html, ctype = self._req("/", with_auth=True)
        self.assertEqual(code, 200)
        self.assertIn("text/html", ctype)
        html_txt = html.decode("utf-8")
        self.assertIn("minimapSvg", html_txt)
        self.assertIn("mmPrompt", html_txt)
        self.assertIn("brain/events", html_txt)
        self.assertIn('value="45"', html_txt)
        self.assertIn('closedby="any"', html_txt)
        self.assertNotIn("secret123", html_txt)

    def test_proxy_info_drive_stop_and_whep(self) -> None:
        code, raw, _ = self._req("/info")
        self.assertEqual(code, 200)
        info = json.loads(raw.decode("utf-8"))
        self.assertEqual(info["battery"], 88)

        code, _, _ = self._req(
            "/drive",
            method="POST",
            body=json.dumps({"ly": 0.35, "rx": 0.1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(len(self.mock_body.drive_calls), 1)
        self.assertAlmostEqual(self.mock_body.drive_calls[0]["ly"], 0.35)

        code, _, _ = self._req("/stop", method="POST")
        self.assertEqual(code, 200)
        self.assertEqual(self.mock_body.stop_calls, 1)

        code, ans, ctype = self._req(
            "/whep",
            method="POST",
            body=b"v=0\r\ns=offer\r\n",
            headers={"Content-Type": "application/sdp"},
        )
        self.assertEqual(code, 201)
        self.assertIn("application/sdp", ctype)
        self.assertIn(b"answer", ans)
        self.assertIn("offer", self.mock_body.whep_sdp)

    def test_brain_map_localize_goal_forbidden_and_label(self) -> None:
        # 1. On-demand localization hits corridor N01 with fake encoder
        code, raw, _ = self._req("/brain/localize", method="POST", body=b"{}")
        self.assertEqual(code, 200)
        loc = json.loads(raw.decode("utf-8"))
        self.assertTrue(loc["ok"])
        self.assertEqual(loc["map"]["pose"]["status"], "localized")
        self.assertEqual(loc["map"]["pose"]["node_id"], "N01")
        self.assertEqual(loc["map"]["pose"]["zone_name"], "走廊")

        # 2. Forbidden zones (厨房 / 卫生间 / 洗手间) are strictly rejected as goals
        for forbidden_name in ("厨房", "卫生间", "洗手间", "kitchen", "bathroom"):
            code, raw, _ = self._req(
                "/brain/goal",
                method="POST",
                body=json.dumps({"target": forbidden_name}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(code, 400, f"Expected 400 for forbidden zone {forbidden_name}")
            err = json.loads(raw.decode("utf-8"))
            self.assertEqual(err["reason"], "target_in_forbidden_zone")

        # 3. Allowed whole-room alias goal ('卧室') and specific landmark goal set active route & Skydive advice
        code, raw, _ = self._req(
            "/brain/goal",
            method="POST",
            body=json.dumps({"target": "卧室"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(code, 200)
        bed_res = json.loads(raw.decode("utf-8"))
        self.assertTrue(bed_res["map"]["goal"]["active"])
        self.assertEqual(bed_res["map"]["goal"]["short_label"], "卧室")
        self.assertIn("short_prompt", bed_res["map"]["advice"])
        self.assertEqual(len(bed_res["map"]["layout"]["rooms"]), 6)

        code, raw, _ = self._req(
            "/brain/goal",
            method="POST",
            body=json.dumps({"target": "客厅-电视充电座"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(code, 200)
        goal_res = json.loads(raw.decode("utf-8"))
        self.assertTrue(goal_res["map"]["goal"]["active"])
        self.assertTrue(goal_res["map"]["goal"]["reachable"])
        self.assertEqual(goal_res["map"]["goal"]["short_label"], "充电座")
        self.assertGreaterEqual(len(goal_res["map"]["goal"]["path_points"]), 2)
        quick_queries = [q["query"] for q in goal_res["map"]["summary"]["quick_room_targets"]]
        self.assertIn("卧室", quick_queries)
        self.assertIn("客厅", quick_queries)

        # 4. Node relabeling persists to graph.json and blocks forbidden zone assignment
        code, _, _ = self._req(
            "/brain/label",
            method="POST",
            body=json.dumps({"node_id": "N01", "zone": "kitchen"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(code, 400)

        code, raw, _ = self._req(
            "/brain/label",
            method="POST",
            body=json.dumps({"node_id": "N01", "label": "走廊-近客厅口"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(code, 200)
        reloaded = TopologicalMemory.load(self.store_dir)
        self.assertEqual(reloaded.nodes["N01"].label, "走廊-近客厅口")

    def test_heading_turn_left_rotates_counter_clockwise(self) -> None:
        base_x, base_y, base_h = self.map_state.project_node("N08", "corridor")
        self.assertEqual(base_h, 90.0)
        snap = self.map_state.update_live_query(
            {
                "status": "localized",
                "confidence": 0.9,
                "best_node": "N01",
                "best_zone": "corridor",
                "heading_hint": "turned_left_by_20pct_turn_right_to_align",
                "median_dx_pct": 20.0,
                "fused_score": 0.88,
                "coherent_count": 40,
            }
        )
        _, _, n1_base = self.map_state.project_node("N01", "corridor")
        expected = round((n1_base - 20.0 * 0.75) % 360.0, 1)
        self.assertEqual(snap["pose"]["heading_deg"], expected)

    def test_charging_on_dock_snaps_pose_to_dock_anchor(self) -> None:
        self.mock_body.charge = 1
        code, raw, _ = self._req("/brain/localize", method="POST", body=b"{}")
        self.assertEqual(code, 200)
        res = json.loads(raw.decode("utf-8"))
        self.assertEqual(res["reason"], "charging_on_dock")
        self.assertEqual(res["map"]["pose"]["status"], "localized")
        self.assertEqual(res["map"]["pose"]["zone_name"], "客厅")
        self.assertEqual(res["map"]["pose"]["x"], 20.0)
        self.assertEqual(res["map"]["pose"]["y"], 24.0)
        self.assertEqual(res["map"]["pose"]["heading_deg"], 0.0)

    def test_http11_keepalive_localize_body_does_not_corrupt_next_post(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = {**self.auth_headers, "Content-Type": "application/json"}
            conn.request("POST", "/brain/localize", body=b"{}", headers=hdrs)
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 200)

            conn.request(
                "POST",
                "/brain/goal",
                body=json.dumps({"target": "厨房"}).encode("utf-8"),
                headers=hdrs,
            )
            r2 = conn.getresponse()
            body2 = json.loads(r2.read().decode("utf-8"))
            self.assertEqual(r2.status, 400)
            self.assertEqual(body2["reason"], "target_in_forbidden_zone")
        finally:
            conn.close()

    def test_unanchored_node_inherits_neighbor_heading_and_cross_room_anti_teleport(self) -> None:
        # Ensure N00 has an explicit heading anchor even when running on public map_layout.example.json
        self.map_state.layout.setdefault("node_anchors", {})["N00"] = {"x": 22, "y": 62, "heading_deg": 70}
        # Insert an explicitly unanchored node connected to anchored N00 (living_room heading=70)
        rng = np.random.default_rng(91)
        g = rng.standard_normal(64).astype(np.float32)
        g /= np.linalg.norm(g)
        p = rng.standard_normal((8, 14, 16)).astype(np.float32)
        p /= np.linalg.norm(p, axis=-1, keepdims=True)
        n_new = self.map_state.memory.add_node(g, p.astype(np.float16), "s", "t", label="客厅-新视角", zone="living_room")
        # Ensure the test node ID is not in default map_layout.json anchors
        self.map_state.layout["node_anchors"].pop(n_new.node_id, None)
        self.map_state.memory.add_edge("N00", n_new.node_id, duration_sec=0.5, action_summary="forward(0.4)")
        _, _, inherited_h = self.map_state.project_node(n_new.node_id, "living_room")
        # Should inherit N00's heading (70 deg) instead of living_room default (0 deg)
        self.assertEqual(inherited_h, 70.0)

        # Cross-room 2-frame anti-teleport guard
        self.map_state.update_live_query(
            {"status": "localized", "confidence": 0.9, "best_node": "N01", "best_zone": "corridor", "median_dx_pct": 0.0},
            force=True,
        )
        # 1st frame claiming bedroom -> held in corridor with transition_pending='bedroom'
        snap1 = self.map_state.update_live_query(
            {"status": "localized", "confidence": 0.85, "best_node": "N02", "best_zone": "bedroom", "median_dx_pct": 0.0},
            force=False,
        )
        self.assertEqual(snap1["pose"]["zone"], "corridor")
        self.assertEqual(snap1["pose"]["transition_pending"], "bedroom")
        # 2nd consecutive frame confirming bedroom -> accepted cleanly
        snap2 = self.map_state.update_live_query(
            {"status": "localized", "confidence": 0.88, "best_node": "N02", "best_zone": "bedroom", "median_dx_pct": 0.0},
            force=False,
        )
        self.assertEqual(snap2["pose"]["zone"], "bedroom")
        self.assertIsNone(snap2["pose"]["transition_pending"])

    def test_sse_events_resident_daemon_apis_and_encoder_unload(self) -> None:
        # 1. Resident daemon topology, status, and advisory goto (syncs minimap goal)
        code, raw, _ = self._req("/brain/topology")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw.decode("utf-8"))["topology"]["total_rooms"], 6)

        code, raw, _ = self._req("/brain/api/status")
        self.assertEqual(code, 200)
        st = json.loads(raw.decode("utf-8"))
        self.assertTrue(st["daemon"]["resident"])

        # Open SSE stream in background and verify initial + live pushed goal update
        received: list[dict[str, Any]] = []
        done = threading.Event()

        def _read_sse() -> None:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                conn.request("GET", "/brain/events", headers=self.auth_headers)
                resp = conn.getresponse()
                while len(received) < 2:
                    line = resp.readline()
                    if not line:
                        break
                    txt = line.decode("utf-8", errors="replace").strip()
                    if txt.startswith("data: "):
                        received.append(json.loads(txt[6:]))
            finally:
                done.set()
                conn.close()

        t = threading.Thread(target=_read_sse, daemon=True)
        t.start()
        # Wait briefly for initial SSE event, then trigger advisory /brain/api/goto to push 2nd event
        import time as _t

        for _ in range(30):
            if len(received) >= 1:
                break
            _t.sleep(0.05)
        self.assertGreaterEqual(len(received), 1)

        code, raw, _ = self._req(
            "/brain/api/goto",
            method="POST",
            body=json.dumps({"target": "卧室"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(code, 200)
        goto_res = json.loads(raw.decode("utf-8"))
        self.assertEqual(goto_res["mode"], "advisory")
        self.assertTrue(goto_res["daemon_reused"])
        self.assertTrue(goto_res.get("minimap_goal_synced"))

        done.wait(timeout=3.0)
        self.assertGreaterEqual(len(received), 2)
        self.assertEqual(received[-1]["goal"]["target_query"], "卧室")

        # 2. Post-stop localization scheduling and GPU encoder auto-unload
        self.panel.mark_drive_active(0.4, 0.0)
        self.assertTrue(self.panel._driving_active)
        self.panel.mark_stop_received()
        self.assertFalse(self.panel._driving_active)
        self.assertGreater(self.panel._post_stop_due_ts, 0.0)

        self.panel._get_encoder()
        self.assertTrue(self.panel.encoder_loaded())
        self.assertTrue(self.panel.unload_encoder())
        self.assertFalse(self.panel.encoder_loaded())

    def test_public_example_map_layout_template_and_store_override(self) -> None:
        from panel.map_state import EXAMPLE_LAYOUT_PATH, load_map_layout

        self.assertTrue(EXAMPLE_LAYOUT_PATH.exists())
        self.assertIn("data_example", EXAMPLE_LAYOUT_PATH.parts)
        layout = load_map_layout(store_dir=None, layout_path=EXAMPLE_LAYOUT_PATH)
        self.assertEqual(len(layout["rooms"]), 6)
        self.assertEqual(layout["node_anchors"], {})
        ms = BrainMapState(store_dir=self.store_dir, layout_path=EXAMPLE_LAYOUT_PATH)
        x, y, h = ms.project_node("N01", "corridor")
        self.assertEqual(h, 90.0)
        self.assertGreater(x, 0.0)
        self.assertGreater(y, 0.0)

        # Verify store_dir/map_layout.json overrides dock & node anchors over data_example
        override = {
            "dock": {"label": "充电座", "node_id": "N00", "zone": "living_room", "x": 25, "y": 60, "heading_deg": 45},
            "node_anchors": {"N01": {"x": 95, "y": 50, "heading_deg": 123}},
        }
        (self.store_dir / "map_layout.json").write_text(json.dumps(override, ensure_ascii=False), encoding="utf-8")
        ms_override = BrainMapState(store_dir=self.store_dir)
        ox, oy, oh = ms_override.project_node("N01", "corridor")
        self.assertEqual((ox, oy, oh), (95.0, 50.0, 123.0))
        self.assertEqual(ms_override.layout["dock"]["heading_deg"], 45)

        # Hot-reload when only map_layout.json changes (without touching graph.json)
        override_v2 = {
            "dock": {"label": "充电座", "node_id": "N00", "zone": "living_room", "x": 14, "y": 64, "heading_deg": 0},
            "node_anchors": {"N01": {"x": 114, "y": 82, "heading_deg": 90}},
        }
        (self.store_dir / "map_layout.json").write_text(json.dumps(override_v2, ensure_ascii=False), encoding="utf-8")
        snap = ms_override.snapshot()
        self.assertEqual(snap["layout"]["dock"]["heading_deg"], 0)
        self.assertEqual(ms_override.project_node("N01", "corridor"), (114.0, 82.0, 90.0))


if __name__ == "__main__":
    unittest.main()
