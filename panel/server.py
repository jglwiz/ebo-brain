"""Local HTTP web panel, resident Brain daemon API, SSE live push, and reverse proxy for EBO Brain.

Serves the Skydive-first dark cockpit web UI with 8-room compact read-only spatial
minimap and on-screen guidance prompt, transparently proxies live media and control
requests to ebo_body, pushes pose/advice updates over SSE (/brain/events), hosts
warm-GPU resident Brain APIs (/brain/api/*) for millisecond Brain Skill CLI calls,
and auto-unloads GPU VRAM when idle or sleeping.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hmac
import http.client
import json
import os
import queue
import signal
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from body_client import BodyClient, BodyClientConfig, BodyClientError
from brain.navigator import BrainConfig, BrainService
from memory import DinoSpatialEncoder, compute_sharpness

from .map_state import BrainMapState, DEFAULT_LAYOUT_PATH

DEFAULT_PANEL_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "panel.json"
DEFAULT_WEB_DIR = Path(__file__).resolve().parent / "web"

ALLOWED_PROXY_GET_PREFIXES = (
    "/info",
    "/telemetry",
    "/params",
    "/snapshot.jpg",
    "/record/status",
    "/hls/",
    "/events",
)
ALLOWED_PROXY_POST_PREFIXES = (
    "/whep",
    "/drive",
    "/stop",
    "/move",
    "/trajectory",
    "/action/",
    "/quality",
    "/speed",
    "/record/",
    "/connection/",
    "/viewing",
)


def load_panel_config(config_path: Path = DEFAULT_PANEL_CONFIG_PATH) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    if config_path.exists():
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "host": os.environ.get("EBO_BRAIN_HOST") or str(raw.get("host", "127.0.0.1")),
        "port": int(os.environ.get("EBO_BRAIN_PORT") or raw.get("port", 18588)),
        "localize_interval_idle_sec": float(raw.get("localize_interval_idle_sec", 3.0)),
        "localize_interval_driving_sec": float(raw.get("localize_interval_driving_sec", 0.40)),
        "post_stop_settle_sec": float(raw.get("post_stop_settle_sec", 0.30)),
        "idle_change_check_sec": float(raw.get("idle_change_check_sec", 0.8)),
        "idle_change_mad_threshold": float(raw.get("idle_change_mad_threshold", 8.0)),
        "gpu_idle_unload_sec": float(raw.get("gpu_idle_unload_sec", 120.0)),
        "active_viewer_window_sec": float(raw.get("active_viewer_window_sec", 15.0)),
        "enable_live_localizer": bool(raw.get("enable_live_localizer", True)),
        "minimap_default_visible": bool(raw.get("minimap_default_visible", True)),
        "default_goal": str(raw.get("default_goal", "")),
    }


def _read_basic_credentials(body_cfg: BodyClientConfig) -> tuple[str, str]:
    """Read local web Basic Auth credentials strictly in memory; never logs secrets."""
    acc_path = body_cfg.access_json_path
    if acc_path is not None and acc_path.exists():
        try:
            acc = json.loads(acc_path.read_text(encoding="utf-8"))
            u = str(acc.get("web_user", ""))
            p = str(acc.get("web_pass", ""))
            if u and p:
                return u, p
        except Exception:
            pass
    env_path = body_cfg.body_repo_root / "config" / "bridge.env"
    if env_path.exists():
        user = password = ""
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip("\"'")
            if k == "WEB_USER":
                user = v
            elif k == "WEB_PASS":
                password = v
        if user and password:
            return user, password
    return "", ""


class _SharedServerEncoder:
    """Thin proxy forwarding encode calls to BrainPanelServer's lazy/unloadable encoder."""

    def __init__(self, server: "BrainPanelServer") -> None:
        self._server = server

    def encode_bgr_batch(self, images_bgr: list[np.ndarray], batch_size: int = 32, return_patches: bool = True):
        enc = self._server._get_encoder()
        return enc.encode_bgr_batch(images_bgr, batch_size=batch_size, return_patches=return_patches)


class BrainPanelServer(ThreadingHTTPServer):
    """Threaded HTTP server hosting EBO Brain web UI, SSE live push, proxy, and resident Brain API."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        body_client: BodyClient,
        map_state: BrainMapState,
        panel_config: dict[str, Any],
        web_dir: Path = DEFAULT_WEB_DIR,
        encoder_factory: Callable[[], Any] | None = None,
        require_auth: bool = True,
    ) -> None:
        self.body_client = body_client
        self.map_state = map_state
        self.panel_config = panel_config
        self.web_dir = Path(web_dir)
        self.require_auth = require_auth
        self._encoder_factory = encoder_factory or (lambda: DinoSpatialEncoder())
        self._encoder: Any | None = None
        self._encoder_lock = threading.Lock()
        self._loc_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()

        self._last_viewer_ts: float = 0.0
        self._last_drive_ts: float = 0.0
        self._driving_active: bool = False
        self._post_stop_due_ts: float = 0.0
        self._last_localize_ts: float = 0.0
        self._last_gpu_use_ts: float = 0.0
        self._last_idle_gray: np.ndarray | None = None
        self._last_body_info: dict[str, Any] = {}

        self._sse_lock = threading.Lock()
        self._sse_clients: list[queue.Queue[str | None]] = []
        self._worker: threading.Thread | None = None
        super().__init__(server_address, _BrainPanelHandler)

    def mark_viewer_active(self) -> None:
        self._last_viewer_ts = time.monotonic()

    def mark_drive_active(self, ly: float, rx: float) -> None:
        now = time.monotonic()
        settle = max(0.15, float(self.panel_config.get("post_stop_settle_sec", 0.30)))
        if abs(ly) > 1e-3 or abs(rx) > 1e-3:
            self._driving_active = True
            self._last_drive_ts = now
            self._post_stop_due_ts = 0.0
            self._wake_event.set()
        elif self._driving_active:
            self._driving_active = False
            self._post_stop_due_ts = now + settle
            self._wake_event.set()

    def mark_stop_received(self) -> None:
        now = time.monotonic()
        settle = max(0.15, float(self.panel_config.get("post_stop_settle_sec", 0.30)))
        self._driving_active = False
        self._post_stop_due_ts = now + settle
        self._wake_event.set()

    def register_sse_client(self) -> queue.Queue[str | None]:
        q: queue.Queue[str | None] = queue.Queue(maxsize=8)
        with self._sse_lock:
            self._sse_clients.append(q)
        self.mark_viewer_active()
        self._wake_event.set()
        return q

    def unregister_sse_client(self, q: queue.Queue[str | None]) -> None:
        with self._sse_lock:
            self._sse_clients = [c for c in self._sse_clients if c is not q]

    def has_sse_clients(self) -> bool:
        with self._sse_lock:
            return bool(self._sse_clients)

    def broadcast_map(self, snap: dict[str, Any] | None = None) -> None:
        """Push updated minimap/pose/advice snapshot to all connected SSE browsers."""
        with self._sse_lock:
            clients = list(self._sse_clients)
        if not clients:
            return
        payload = snap if snap is not None else self.map_state.snapshot()
        msg = f"event: map\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        for q in clients:
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                q.put_nowait(msg)
            except Exception:
                pass

    def check_auth(self, header_value: str | None) -> bool:
        if not self.require_auth:
            return True
        user, password = _read_basic_credentials(self.body_client.config)
        if not user or not password:
            return False
        if not header_value or not header_value.startswith("Basic "):
            return False
        try:
            decoded = base64.b64decode(header_value[6:].strip()).decode("utf-8")
        except Exception:
            return False
        if ":" not in decoded:
            return False
        got_user, got_pass = decoded.split(":", 1)
        return hmac.compare_digest(got_user, user) and hmac.compare_digest(got_pass, password)

    def _get_encoder(self) -> Any:
        with self._encoder_lock:
            if self._encoder is None:
                self._encoder = self._encoder_factory()
            self._last_gpu_use_ts = time.monotonic()
            return self._encoder

    def encoder_loaded(self) -> bool:
        with self._encoder_lock:
            return self._encoder is not None

    def unload_encoder(self) -> bool:
        """Release cached GPU encoder & CUDA memory during sleep or extended idle."""
        with self._encoder_lock:
            if self._encoder is None:
                return False
            self._encoder = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return True

    def _make_brain_service(self, auto_start_body: bool = True) -> BrainService:
        cfg = BrainConfig.load(store_dir=self.map_state.store_dir)
        body = BodyClient(config=self.body_client.config, auto_start=auto_start_body)
        return BrainService(brain_config=cfg, body_client=body, encoder=_SharedServerEncoder(self))

    @staticmethod
    def _small_gray(bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)

    def localize_once(
        self,
        force_fresh: bool = False,
        *,
        force_pose: bool = False,
        skip_blur: bool = False,
        idle_change_gate: bool = False,
    ) -> dict[str, Any]:
        """Run one non-waking visual localization pass against the current live frame."""
        with self._loc_lock:
            st = self.body_client.status()
            self._last_body_info = st
            if not st.get("running") or st.get("paused") or not st.get("connected"):
                self.map_state.set_runtime_state("disconnected", "body_disconnected")
                snap = self.map_state.snapshot()
                self.broadcast_map(snap)
                return {"ok": False, "reason": "body_disconnected", "map": snap}
            if int(st.get("charge") or 0) > 0:
                self._last_idle_gray = None
                snap = self.map_state.update_docked_pose()
                self._last_localize_ts = time.monotonic()
                self.broadcast_map(snap)
                return {"ok": True, "reason": "charging_on_dock", "inference_ms": 0.0, "map": snap}
            if not st.get("awake"):
                self._last_idle_gray = None
                self.map_state.set_runtime_state("sleeping", "robot_sleeping")
                snap = self.map_state.snapshot()
                self.broadcast_map(snap)
                return {"ok": False, "reason": "robot_sleeping", "map": snap}
            self.map_state.reload_if_changed()
            if not self.map_state.memory.nodes:
                self.map_state.set_runtime_state("idle", "empty_memory")
                snap = self.map_state.snapshot()
                self.broadcast_map(snap)
                return {"ok": False, "reason": "empty_memory", "map": snap}

            snap_path = "/snapshot.jpg?fresh=1" if force_fresh else "/snapshot.jpg"
            try:
                _, _, raw = self.body_client._request(snap_path, method="GET", timeout=5.0)
            except Exception as exc:
                return {"ok": False, "reason": "snapshot_unavailable", "error": str(exc), "map": self.map_state.snapshot()}

            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return {"ok": False, "reason": "decode_failed", "map": self.map_state.snapshot()}

            # Lightweight idle scene-change check: avoid GPU wake when scene is completely static
            cur_small = self._small_gray(bgr)
            if idle_change_gate and self._last_idle_gray is not None:
                mad = float(np.mean(np.abs(cur_small.astype(np.float32) - self._last_idle_gray.astype(np.float32))))
                mad_thr = float(self.panel_config.get("idle_change_mad_threshold", 8.0))
                idle_keepalive = max(1.0, float(self.panel_config.get("localize_interval_idle_sec", 3.0)))
                if mad < mad_thr and (time.monotonic() - self._last_localize_ts) < idle_keepalive:
                    return {"ok": True, "skipped": "static_scene", "mad": round(mad, 2), "map": self.map_state.snapshot()}
            self._last_idle_gray = cur_small

            sharp = compute_sharpness(bgr)
            if skip_blur and sharp < self.map_state.memory.min_sharpness:
                return {
                    "ok": True,
                    "skipped": "motion_blur",
                    "sharpness": round(sharp, 2),
                    "map": self.map_state.snapshot(),
                }

            t0 = time.perf_counter()
            enc = self._get_encoder()
            g_arr, p_arr = enc.encode_bgr_batch([bgr], batch_size=1, return_patches=True)
            assert p_arr is not None
            q_res = self.map_state.memory.query_frame(
                g_arr[0],
                p_arr[0],
                top_k=5,
                use_temporal_prior=True,
                sharpness=sharp,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._last_localize_ts = time.monotonic()
            snap = self.map_state.update_live_query(q_res, inference_ms=elapsed_ms, force=force_pose)
            self.broadcast_map(snap)
            return {"ok": True, "query": q_res, "inference_ms": round(elapsed_ms, 1), "map": snap}

    def start_background_localizer(self) -> None:
        if not self.panel_config.get("enable_live_localizer", True):
            return
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._localizer_loop, name="brain-live-localizer", daemon=True)
        self._worker.start()

    def _localizer_loop(self) -> None:
        drive_interval = max(0.25, float(self.panel_config.get("localize_interval_driving_sec", 0.40)))
        post_stop_settle = max(0.15, float(self.panel_config.get("post_stop_settle_sec", 0.30)))
        idle_check_interval = max(0.35, float(self.panel_config.get("idle_change_check_sec", 0.8)))
        active_window = max(3.0, float(self.panel_config.get("active_viewer_window_sec", 15.0)))
        gpu_unload_sec = max(10.0, float(self.panel_config.get("gpu_idle_unload_sec", 120.0)))

        while not self._stop_event.is_set():
            self._wake_event.clear()
            now = time.monotonic()

            # Detect implicit stop when /drive keepalives cease (watchdog timeout > 0.65s)
            if self._driving_active and (now - self._last_drive_ts) > 0.65:
                self._driving_active = False
                self._post_stop_due_ts = now + post_stop_settle

            viewer_active = self.has_sse_clients() or ((now - self._last_viewer_ts) <= active_window)

            # Priority 1: post-stop precision localization (0.3s after stop/release)
            if self._post_stop_due_ts > 0.0:
                remaining = self._post_stop_due_ts - now
                if remaining > 0.02:
                    self._wake_event.wait(min(remaining, 0.25))
                    continue
                self._post_stop_due_ts = 0.0
                if viewer_active:
                    try:
                        self.localize_once(force_fresh=True, force_pose=True, skip_blur=True)
                    except Exception:
                        pass
                continue

            # Priority 2: driving sharp-frame visual localization (~0.4s)
            if viewer_active and (self._driving_active or (now - self._last_drive_ts) <= 1.5):
                try:
                    self.localize_once(force_fresh=False, force_pose=False, skip_blur=True)
                except Exception:
                    pass
                self._wake_event.wait(drive_interval)
                continue

            # Priority 3: idle lightweight scene-change check + low-power keepalive
            if viewer_active:
                try:
                    res = self.localize_once(force_fresh=False, force_pose=False, skip_blur=True, idle_change_gate=True)
                    if res.get("reason") in ("robot_sleeping", "charging_on_dock", "body_disconnected") and self.encoder_loaded():
                        if (time.monotonic() - self._last_gpu_use_ts) >= min(30.0, gpu_unload_sec):
                            self.unload_encoder()
                except Exception:
                    pass
                self._wake_event.wait(idle_check_interval)
                continue

            # Priority 4: no active viewer -> unload GPU encoder after idle threshold
            if self.encoder_loaded() and (now - max(self._last_gpu_use_ts, self._last_viewer_ts)) >= gpu_unload_sec:
                self.unload_encoder()
            self._wake_event.wait(1.0)

    def server_close(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._sse_lock:
            for q in self._sse_clients:
                try:
                    q.put_nowait(None)
                except Exception:
                    pass
            self._sse_clients.clear()
        super().server_close()


class _BrainPanelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: BrainPanelServer

    def log_message(self, format: str, *args: Any) -> None:
        if os.environ.get("EBO_BRAIN_PANEL_VERBOSE") == "1":
            super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if data:
            self.wfile.write(data)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8")

    def _require_auth(self) -> bool:
        if self.server.check_auth(self.headers.get("Authorization")):
            return True
        self.close_connection = True
        self._send_bytes(
            401,
            b"Unauthorized",
            "text/plain; charset=utf-8",
            extra_headers={"WWW-Authenticate": 'Basic realm="EBO Brain Panel"'},
        )
        return False

    def _read_request_body(self, max_bytes: int = 1_048_576) -> bytes:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return b""
        if length > max_bytes:
            raise ValueError("Request body too large")
        return self.rfile.read(length)

    def _read_json_body(self) -> dict[str, Any]:
        raw = self._read_request_body()
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _handle_sse_events(self) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        q = self.server.register_sse_client()
        try:
            init_snap = self.server.map_state.snapshot()
            init_msg = f"event: map\ndata: {json.dumps(init_snap, ensure_ascii=False)}\n\n"
            self.wfile.write(init_msg.encode("utf-8"))
            self.wfile.flush()

            while not self.server._stop_event.is_set():
                try:
                    msg = q.get(timeout=15.0)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                if msg is None:
                    break
                self.wfile.write(msg.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            self.server.unregister_sse_client(q)

    def _proxy_to_body(self, method: str) -> None:
        parsed = urllib.parse.urlsplit(self.server.body_client.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        body_bytes = self._read_request_body() if method in ("POST", "PUT", "PATCH") else b""

        clean_path = self.path.split("?", 1)[0]
        if method == "POST" and clean_path == "/drive" and body_bytes:
            try:
                cmd = json.loads(body_bytes.decode("utf-8"))
                self.server.mark_drive_active(float(cmd.get("ly", 0.0)), float(cmd.get("rx", 0.0)))
            except Exception:
                pass
        elif method == "POST" and clean_path == "/stop":
            self.server.mark_stop_received()

        out_headers: dict[str, str] = {}
        out_headers.update(self.server.body_client._auth_header())
        if "Content-Type" in self.headers:
            out_headers["Content-Type"] = self.headers["Content-Type"]
        if "Accept" in self.headers:
            out_headers["Accept"] = self.headers["Accept"]
        if "X-Keep-Recording" in self.headers:
            out_headers["X-Keep-Recording"] = self.headers["X-Keep-Recording"]

        timeout = 12.0 if self.path.startswith("/whep") else 8.0
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=timeout)
        try:
            conn.request(method, self.path, body=body_bytes if body_bytes else None, headers=out_headers)
            resp = conn.getresponse()
            raw = resp.read()
            ctype = resp.getheader("Content-Type") or "application/octet-stream"
            if method == "GET" and clean_path == "/info" and resp.status == 200:
                self.server.mark_viewer_active()
                try:
                    info = json.loads(raw.decode("utf-8"))
                    if not info.get("connected") or info.get("paused"):
                        self.server.map_state.set_runtime_state("disconnected", "body_disconnected")
                    elif int(info.get("charge") or 0) > 0:
                        snap = self.server.map_state.update_docked_pose()
                        self.server.broadcast_map(snap)
                    elif not info.get("awake"):
                        self.server.map_state.set_runtime_state("sleeping", "robot_sleeping")
                except Exception:
                    pass
            self._send_bytes(resp.status, raw, ctype)
        except Exception as exc:
            self._send_json(502, {"ok": False, "error": f"ebo_body unreachable: {exc}"})
        finally:
            conn.close()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        if path == "/favicon.ico":
            self._send_bytes(204, b"", "image/x-icon")
            return
        if path == "/sleep.svg":
            svg_path = self.server.web_dir / "sleep.svg"
            if svg_path.exists():
                self._send_bytes(200, svg_path.read_bytes(), "image/svg+xml; charset=utf-8")
                return
            self._send_bytes(404, b"Not Found", "text/plain; charset=utf-8")
            return

        if not self._require_auth():
            return

        if path in ("/", "/index.html"):
            html_path = self.server.web_dir / "index.html"
            if not html_path.exists():
                self._send_bytes(404, b"Panel HTML missing", "text/plain; charset=utf-8")
                return
            self.server.mark_viewer_active()
            self._send_bytes(200, html_path.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/brain/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "service": "ebo-brain-panel",
                    "body_url": self.server.body_client.base_url,
                    "store_dir": str(self.server.map_state.store_dir),
                    "nodes": len(self.server.map_state.memory.nodes),
                    "encoder_loaded": self.server.encoder_loaded(),
                },
            )
            return

        if path == "/brain/map":
            self.server.mark_viewer_active()
            self._send_json(200, self.server.map_state.snapshot())
            return

        if path == "/brain/events":
            self._handle_sse_events()
            return

        if path == "/brain/topology":
            self.server.map_state.reload_if_changed()
            self._send_json(200, {"ok": True, "topology": self.server.map_state.memory.describe_macro_topology()})
            return

        if path == "/brain/advice":
            qs = urllib.parse.parse_qs(parsed.query)
            target = (qs.get("target") or [""])[0]
            live = (qs.get("live") or ["0"])[0] in ("1", "true", "yes")
            wake = (qs.get("wake") or ["0"])[0] in ("1", "true", "yes")
            try:
                svc = self.server._make_brain_service(auto_start_body=live or wake)
                res = svc.navigation_advice(target=target, live=live, wake=wake)
                self._send_json(200, res)
            except (BodyClientError, FileNotFoundError, ValueError, KeyError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/brain/api/status":
            svc = self.server._make_brain_service(auto_start_body=False)
            res = svc.status()
            res["daemon"] = {
                "resident": True,
                "encoder_loaded": self.server.encoder_loaded(),
            }
            self._send_json(200, res)
            return

        if any(path == p or path.startswith(p) for p in ALLOWED_PROXY_GET_PREFIXES):
            self._proxy_to_body("GET")
            return

        self.close_connection = True
        self._send_json(404, {"ok": False, "error": f"Not found: {path}"})

    def do_POST(self) -> None:
        if not self._require_auth():
            return

        path = urllib.parse.urlsplit(self.path).path

        if path == "/brain/goal":
            try:
                data = self._read_json_body()
            except Exception:
                self._send_json(400, {"ok": False, "error": "Invalid JSON body"})
                return
            res = self.server.map_state.set_goal(str(data.get("target", "")))
            if res.get("ok"):
                self.server.broadcast_map(res.get("map"))
            self._send_json(200 if res.get("ok") else 400, res)
            return

        if path == "/brain/localize":
            try:
                self._read_request_body()
            except Exception:
                self.close_connection = True
                self._send_json(413, {"ok": False, "error": "Request body too large"})
                return
            self.server.mark_viewer_active()
            res = self.server.localize_once(force_fresh=True, force_pose=True)
            self._send_json(200 if res.get("ok") else 409, res)
            return

        if path == "/brain/label":
            try:
                data = self._read_json_body()
            except Exception:
                self._send_json(400, {"ok": False, "error": "Invalid JSON body"})
                return
            node_id = str(data.get("node_id", "")).strip()
            if not node_id:
                self._send_json(400, {"ok": False, "error": "node_id is required"})
                return
            res = self.server.map_state.update_node_label(
                node_id=node_id,
                label=data.get("label"),
                zone=data.get("zone"),
                notes=data.get("notes"),
            )
            if res.get("ok"):
                self.server.broadcast_map(res.get("map"))
            self._send_json(200 if res.get("ok") else 400, res)
            return

        # --- Resident Brain Daemon APIs (reused by ebo_brain CLI & skill for warm GPU speed) ---

        if path == "/brain/api/localize":
            try:
                data = self._read_json_body()
                svc = self.server._make_brain_service(auto_start_body=bool(data.get("live", False)))
                if data.get("image_path"):
                    res = svc.localize_image(Path(str(data["image_path"])))
                else:
                    save_p = Path(str(data["save_snapshot"])) if data.get("save_snapshot") else None
                    res = svc.localize_live(
                        wake=bool(data.get("wake", False)),
                        save_snapshot_path=save_p,
                        update_memory=bool(data.get("update_memory", False)),
                        zone_hint=str(data.get("zone", "explore")),
                    )
                    self.server.map_state.reload_if_changed(force=True)
                    snap = self.server.map_state.update_live_query(
                        res["query"], inference_ms=res.get("elapsed_ms"), force=True
                    )
                    self.server.broadcast_map(snap)
                res["daemon_reused"] = True
                self._send_json(200, res)
            except (BodyClientError, FileNotFoundError, ValueError, KeyError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/brain/api/route":
            try:
                data = self._read_json_body()
                svc = self.server._make_brain_service(auto_start_body=False)
                res = svc.memory_route(target=str(data.get("target", "")), start=data.get("start"))
                res["daemon_reused"] = True
                self._send_json(200, res)
            except (BodyClientError, FileNotFoundError, ValueError, KeyError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/brain/api/advice":
            try:
                data = self._read_json_body()
                live = bool(data.get("live", False))
                wake = bool(data.get("wake", False))
                save_p = Path(str(data["save_snapshot"])) if data.get("save_snapshot") else None
                svc = self.server._make_brain_service(auto_start_body=live or wake)
                res = svc.navigation_advice(
                    target=str(data.get("target", "")),
                    live=live,
                    wake=wake,
                    save_snapshot_path=save_p,
                )
                if res.get("last_localization"):
                    self.server.map_state.reload_if_changed(force=True)
                    snap = self.server.map_state.update_live_query(res["last_localization"], force=True)
                    self.server.broadcast_map(snap)
                res["daemon_reused"] = True
                self._send_json(200, res)
            except (BodyClientError, FileNotFoundError, ValueError, KeyError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/brain/api/goto":
            try:
                data = self._read_json_body()
                target = str(data.get("target", ""))
                snap_dir = Path(str(data["snapshot_dir"])) if data.get("snapshot_dir") else None
                wake = bool(data.get("wake", False))
                svc = self.server._make_brain_service(auto_start_body=wake)
                res = svc.goto(target=target, wake=wake, snapshot_dir=snap_dir)
                # Sync goal to Skydive minimap whenever allowed & reachable
                if res.get("reason") != "target_in_forbidden_zone" and (res.get("route") or {}).get("matched_targets"):
                    goal_sync = self.server.map_state.set_goal(target)
                    if res.get("last_localization"):
                        self.server.map_state.update_live_query(res["last_localization"], force=True)
                    if goal_sync.get("ok"):
                        self.server.broadcast_map(self.server.map_state.snapshot())
                        res["minimap_goal_synced"] = True
                res["daemon_reused"] = True
                self._send_json(200, res)
            except (BodyClientError, FileNotFoundError, ValueError, KeyError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/brain/api/step":
            try:
                data = self._read_json_body()
                save_p = Path(str(data["save_snapshot"])) if data.get("save_snapshot") else None
                svc = self.server._make_brain_service(auto_start_body=True)
                res = svc.guided_step(
                    ly=float(data.get("ly", 0.0)),
                    rx=float(data.get("rx", 0.0)),
                    duration=float(data.get("duration", 0.7)),
                    zone_hint=str(data.get("zone", "explore")),
                    wake=bool(data.get("wake", False)),
                    new_session=bool(data.get("new_session", False)),
                    save_snapshot_path=save_p,
                )
                self.server.map_state.reload_if_changed(force=True)
                snap = self.server.map_state.update_live_query(res["query"], force=True)
                self.server.broadcast_map(snap)
                res["daemon_reused"] = True
                self._send_json(200, res)
            except (BodyClientError, FileNotFoundError, ValueError, KeyError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/brain/api/label":
            try:
                data = self._read_json_body()
                node_id = str(data.get("node_id", "")).strip()
                if not node_id:
                    raise ValueError("node_id is required")
                res = self.server.map_state.update_node_label(
                    node_id=node_id,
                    label=data.get("label"),
                    zone=data.get("zone"),
                    notes=data.get("notes"),
                )
                if res.get("ok"):
                    self.server.broadcast_map(res.get("map"))
                    res["daemon_reused"] = True
                    self._send_json(200, res)
                else:
                    self._send_json(400, res)
            except (BodyClientError, FileNotFoundError, ValueError, KeyError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/brain/api/block-edge":
            try:
                data = self._read_json_body()
                svc = self.server._make_brain_service(auto_start_body=False)
                res = svc.memory_block_edge(
                    src=str(data.get("src", "")),
                    dst=str(data.get("dst", "")),
                    blocked=bool(data.get("blocked", True)),
                )
                if res.get("ok"):
                    self.server.map_state.reload_if_changed(force=True)
                    self.server.broadcast_map()
                res["daemon_reused"] = True
                self._send_json(200 if res.get("ok") else 400, res)
            except (BodyClientError, FileNotFoundError, ValueError, KeyError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if any(path == p or path.startswith(p) for p in ALLOWED_PROXY_POST_PREFIXES):
            self._proxy_to_body("POST")
            return

        self.close_connection = True
        self._send_json(404, {"ok": False, "error": f"Not found: {path}"})


def create_panel_server(
    *,
    host: str | None = None,
    port: int | None = None,
    store_dir: Path | None = None,
    body_url: str | None = None,
    body_repo: Path | None = None,
    layout_path: Path = DEFAULT_LAYOUT_PATH,
    enable_live_localizer: bool | None = None,
    require_auth: bool = True,
    encoder_factory: Callable[[], Any] | None = None,
) -> BrainPanelServer:
    cfg = load_panel_config()
    if host is not None:
        cfg["host"] = host
    if port is not None:
        cfg["port"] = int(port)
    if enable_live_localizer is not None:
        cfg["enable_live_localizer"] = bool(enable_live_localizer)

    brain_root = Path(__file__).resolve().parents[1]
    resolved_store = Path(store_dir) if store_dir is not None else (brain_root / "data" / "memory_store" / "default")
    body_cfg = BodyClientConfig.load(body_repo_root=body_repo, base_url=body_url)
    body_client = BodyClient(config=body_cfg, auto_start=False)
    map_state = BrainMapState(
        store_dir=resolved_store,
        layout_path=layout_path,
        default_goal=str(cfg.get("default_goal", "")),
    )
    return BrainPanelServer(
        (str(cfg["host"]), int(cfg["port"])),
        body_client=body_client,
        map_state=map_state,
        panel_config=cfg,
        encoder_factory=encoder_factory,
        require_auth=require_auth,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EBO Brain local web control panel & resident daemon server")
    parser.add_argument("--host", default=None, help="Bind host (default from panel/config/panel.json)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default 18588)")
    parser.add_argument("--store", default=None, help="Spatial memory store directory")
    parser.add_argument("--body-url", default=None, help="ebo_body HTTP bridge URL")
    parser.add_argument("--body-repo", default=None, help="ebo_body repository root")
    parser.add_argument("--no-localizer", action="store_true", help="Disable background live GPU localizer")
    args = parser.parse_args(argv)

    server = create_panel_server(
        host=args.host,
        port=args.port,
        store_dir=Path(args.store) if args.store else None,
        body_url=args.body_url,
        body_repo=Path(args.body_repo) if args.body_repo else None,
        enable_live_localizer=not args.no_localizer,
    )
    server.start_background_localizer()

    def _shutdown(*_a: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _shutdown)
        except Exception:
            pass

    actual_host, actual_port = server.server_address
    print(
        json.dumps(
            {
                "ok": True,
                "service": "ebo-brain-panel",
                "url": f"http://{actual_host}:{actual_port}/",
                "body_url": server.body_client.base_url,
                "nodes": len(server.map_state.memory.nodes),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
