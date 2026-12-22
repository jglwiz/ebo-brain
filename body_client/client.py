"""Local HTTP API client and safety guardrails for talking to ebo_body."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_BODY_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "body.json"
ALLOWED_ACTIONS = frozenset(
    {
        "wake",
        "sleep",
        "dock",
        "undock",
        "eyes_on",
        "eyes_off",
        "night_on",
        "night_off",
        "avoid_on",
        "avoid_off",
        "fall_on",
        "fall_off",
        "patrol_on",
        "patrol_off",
    }
)


class BodyClientError(RuntimeError):
    """Structured error raised when ebo_body HTTP API or safety checks fail."""

    def __init__(self, message: str, status_code: int | None = None, payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload or {}


@dataclass
class BodyClientConfig:
    body_repo_root: Path
    base_url: str = "http://127.0.0.1:18580"
    access_json_path: Path | None = None
    idle_release_sec: int = 120
    max_speed: float = 0.8
    min_move_duration_sec: float = 0.05
    max_move_duration_sec: float = 2.0
    max_trajectory_duration_sec: float = 15.0
    request_timeout_sec: float = 15.0
    default_settle_sec: float = 0.35

    @classmethod
    def load(
        cls,
        config_path: Path = DEFAULT_BODY_CONFIG_PATH,
        body_repo_root: Path | None = None,
        base_url: str | None = None,
        access_json_path: Path | None = None,
    ) -> "BodyClientConfig":
        raw: dict[str, Any] = {}
        if config_path.exists():
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        brain_root = Path(__file__).resolve().parents[1]

        env_repo = os.environ.get("EBO_BODY_ROOT")
        if body_repo_root is not None:
            resolved_repo = Path(body_repo_root)
        elif env_repo:
            resolved_repo = Path(env_repo)
        else:
            rel = raw.get("body_repo_root", "../ebo_body")
            resolved_repo = (brain_root / rel).resolve()

        resolved_url = base_url or os.environ.get("EBO_BRIDGE_URL") or raw.get("base_url", "http://127.0.0.1:18580")

        env_acc = os.environ.get("EBO_ACCESS_JSON")
        if access_json_path is not None:
            resolved_acc: Path | None = Path(access_json_path)
        elif env_acc:
            resolved_acc = Path(env_acc)
        else:
            resolved_acc = resolved_repo / "config" / "bridge_access.json"

        return cls(
            body_repo_root=resolved_repo,
            base_url=resolved_url.rstrip("/"),
            access_json_path=resolved_acc,
            idle_release_sec=int(raw.get("idle_release_sec", 120)),
            max_speed=float(raw.get("max_speed", 0.8)),
            min_move_duration_sec=float(raw.get("min_move_duration_sec", 0.05)),
            max_move_duration_sec=float(raw.get("max_move_duration_sec", 2.0)),
            max_trajectory_duration_sec=float(raw.get("max_trajectory_duration_sec", 15.0)),
            request_timeout_sec=float(raw.get("request_timeout_sec", 15.0)),
            default_settle_sec=float(raw.get("default_settle_sec", 0.35)),
        )


def _read_env_value(env_path: Path, key: str) -> str:
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        if k.strip() == key:
            return v.strip().strip("\"'")
    return ""


class BodyClient:
    """HTTP client for ebo_body local bridge with in-memory auth and safety caps."""

    def __init__(self, config: BodyClientConfig | None = None, auto_start: bool = True) -> None:
        self.config = config or BodyClientConfig.load()
        self.auto_start = auto_start

    @property
    def base_url(self) -> str:
        return self.config.base_url

    def _auth_header(self) -> dict[str, str]:
        """Build Basic Auth header strictly in memory; never logs or returns secrets."""
        user = ""
        password = ""
        acc_path = self.config.access_json_path
        if acc_path is not None and acc_path.exists():
            try:
                acc = json.loads(acc_path.read_text(encoding="utf-8"))
                user = str(acc.get("web_user", ""))
                password = str(acc.get("web_pass", ""))
            except Exception:
                user = ""
                password = ""
        if not user:
            env_path = self.config.body_repo_root / "config" / "bridge.env"
            user = _read_env_value(env_path, "WEB_USER")
            password = _read_env_value(env_path, "WEB_PASS")
        if user:
            tok = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
            return {"Authorization": f"Basic {tok}"}
        return {}

    def _request(
        self,
        path: str,
        method: str = "GET",
        body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, str, bytes]:
        headers = self._auth_header()
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.config.request_timeout_sec) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), resp.read()
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            payload: dict[str, Any] = {}
            try:
                payload = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception:
                pass
            msg = payload.get("error") or payload.get("detail") or f"HTTP {exc.code} on {method} {path}"
            raise BodyClientError(str(msg), status_code=exc.code, payload=payload) from exc
        except urllib.error.URLError as exc:
            raise BodyClientError(f"Cannot reach ebo_body bridge at {self.base_url}: {exc.reason}") from exc

    def _request_json(
        self,
        path: str,
        method: str = "GET",
        body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        _, _, raw = self._request(path, method=method, body=body, timeout=timeout)
        if not raw:
            return {"ok": True}
        return json.loads(raw.decode("utf-8"))

    # --- Pure read-only status methods (never auto-start or wake) ---

    def status(self) -> dict[str, Any]:
        """Query /info without starting the bridge or waking the robot."""
        try:
            info = self._request_json("/info", method="GET", timeout=5.0)
            info["running"] = True
            info["url"] = self.base_url
            return info
        except BodyClientError as exc:
            if exc.status_code is not None:
                raise
            return {
                "running": False,
                "connected": False,
                "awake": False,
                "paused": False,
                "url": self.base_url,
                "error": str(exc),
            }

    def telemetry(self) -> dict[str, Any]:
        return self._request_json("/telemetry", method="GET", timeout=5.0)

    def record_status(self) -> dict[str, Any]:
        return self._request_json("/record/status", method="GET", timeout=5.0)

    # --- Lifecycle & session control ---

    def ensure_running(self, connect: bool = True, wait_video_sec: float = 3.0) -> dict[str, Any]:
        """Ensure ebo_body bridge is running, connected, and past cold-start frame arrival."""
        st = self.status()
        if not st.get("running"):
            if not self.auto_start:
                raise BodyClientError(
                    f"ebo_body bridge is not running at {self.base_url} and auto_start is disabled"
                )
            cli_exe = self.config.body_repo_root / "local" / "bin" / "ebo-cli.exe"
            if not cli_exe.exists():
                raise BodyClientError(
                    f"ebo_body bridge is not running and CLI binary not found: {cli_exe}"
                )
            cmd = [
                str(cli_exe),
                "--repo",
                str(self.config.body_repo_root),
                "--url",
                self.base_url,
                "start",
                "--mode",
                "native",
                "--idle-release",
                str(self.config.idle_release_sec),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
            if proc.returncode != 0:
                detail = (proc.stdout or proc.stderr or "").strip()
                raise BodyClientError(f"Failed to start ebo_body bridge via ebo-cli.exe: {detail}")
            st = self.status()
        if connect and st.get("paused"):
            self.reconnect()
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                st = self.status()
                if st.get("connected"):
                    break
                time.sleep(0.3)
        if connect and st.get("connected") and not st.get("awake") and wait_video_sec > 0:
            deadline = time.monotonic() + wait_video_sec
            while time.monotonic() < deadline:
                st = self.status()
                if st.get("awake"):
                    break
                sleep_param = (st.get("params") or {}).get("power-sleep") or {}
                if sleep_param.get("value") == 1:
                    break
                time.sleep(0.25)
        return st

    def reconnect(self) -> dict[str, Any]:
        return self._request_json("/connection/start", method="POST", timeout=20.0)

    def release(self) -> dict[str, Any]:
        st = self.status()
        if not st.get("running"):
            return {"ok": True, "running": False, "released": True}
        return self._request_json("/connection/stop", method="POST", timeout=15.0)

    # --- Perception & camera ---

    def snapshot(
        self,
        output_path: Path | None = None,
        fresh: bool = True,
        wake: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Grab a live JPEG frame from ebo_body, honoring sleep guard unless wake=True."""
        st = self.ensure_running(connect=True, wait_video_sec=0.0 if not self.auto_start else 3.0)
        if not st.get("awake", False):
            if not wake:
                raise BodyClientError(
                    "Robot is currently asleep (awake=false). Pass wake=True explicitly to wake it."
                )
            self.wake()

        path = "/snapshot.jpg?fresh=1" if fresh else "/snapshot.jpg"
        _, _, raw = self._request(path, method="GET", timeout=15.0)
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise BodyClientError("Failed to decode JPEG returned by ebo_body /snapshot.jpg")

        saved_to: str | None = None
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(raw)
            saved_to = str(out)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_luma = float(gray.mean())
        h, w = bgr.shape[:2]
        meta = {
            "width": int(w),
            "height": int(h),
            "bytes": len(raw),
            "mean_luma": round(mean_luma, 2),
            "low_light": bool(mean_luma < 25.0),
            "saved_path": saved_to,
        }
        return bgr, meta

    # --- Safety-capped motion & actions ---

    def _validate_motion_params(self, ly: float, rx: float, duration: float) -> None:
        if abs(ly) > self.config.max_speed + 1e-6 or abs(rx) > self.config.max_speed + 1e-6:
            raise BodyClientError(
                f"Speed out of safe bounds [-{self.config.max_speed}, {self.config.max_speed}]: ly={ly}, rx={rx}"
            )
        if duration < self.config.min_move_duration_sec - 1e-6 or duration > self.config.max_move_duration_sec + 1e-6:
            raise BodyClientError(
                f"Move duration out of safe bounds [{self.config.min_move_duration_sec}, "
                f"{self.config.max_move_duration_sec}]s: duration={duration}"
            )

    def move(
        self,
        ly: float,
        rx: float,
        duration: float = 0.4,
        detect_stall: bool = True,
        settle_sec: float | None = None,
    ) -> dict[str, Any]:
        self._validate_motion_params(ly, rx, duration)
        self.ensure_running(connect=True)
        res = self._request_json(
            "/move",
            method="POST",
            body={
                "ly": float(ly),
                "rx": float(rx),
                "duration": float(duration),
                "detect_stall": bool(detect_stall),
            },
            timeout=max(10.0, duration + 10.0),
        )
        wait_s = self.config.default_settle_sec if settle_sec is None else max(0.0, float(settle_sec))
        if wait_s > 0:
            time.sleep(wait_s)
        return res

    def trajectory(
        self,
        segments: list[dict[str, float]],
        detect_stall: bool = True,
        settle_sec: float | None = None,
    ) -> dict[str, Any]:
        if not segments:
            raise BodyClientError("Trajectory requires at least one segment")
        total_dur = 0.0
        clean_segs = []
        for seg in segments:
            ly = float(seg.get("ly", 0.0))
            rx = float(seg.get("rx", 0.0))
            dur = float(seg.get("duration", 0.0))
            if abs(ly) > self.config.max_speed + 1e-6 or abs(rx) > self.config.max_speed + 1e-6:
                raise BodyClientError(f"Trajectory segment speed exceeds safe cap {self.config.max_speed}")
            if dur < self.config.min_move_duration_sec - 1e-6:
                raise BodyClientError(f"Trajectory segment duration too short: {dur}s")
            total_dur += dur
            clean_segs.append({"ly": ly, "rx": rx, "duration": dur})
        if total_dur > self.config.max_trajectory_duration_sec + 1e-6:
            raise BodyClientError(
                f"Trajectory total duration {total_dur:.2f}s exceeds safe cap {self.config.max_trajectory_duration_sec}s"
            )
        self.ensure_running(connect=True)
        res = self._request_json(
            "/trajectory",
            method="POST",
            body={"segments": clean_segs, "detect_stall": bool(detect_stall)},
            timeout=max(15.0, total_dur + 12.0),
        )
        wait_s = self.config.default_settle_sec if settle_sec is None else max(0.0, float(settle_sec))
        if wait_s > 0:
            time.sleep(wait_s)
        return res

    def stop(self) -> dict[str, Any]:
        return self._request_json("/stop", method="POST", timeout=5.0)

    def action(self, name: str) -> dict[str, Any]:
        if name not in ALLOWED_ACTIONS:
            raise BodyClientError(f"Unsupported action: {name}")
        self.ensure_running(connect=True)
        return self._request_json(f"/action/{name}", method="POST", timeout=15.0)

    def wake(self, timeout_sec: float = 15.0) -> dict[str, Any]:
        res = self.action("wake")
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            st = self.status()
            if st.get("awake") and int(st.get("frames_received", 0)) > 0:
                return {"ok": True, "action": "wake", "status": st}
            time.sleep(0.3)
        return {"ok": True, "action": "wake", "raw": res, "status": self.status()}

    def sleep(self) -> dict[str, Any]:
        return self.action("sleep")

    def dock(self, wait: bool = False, timeout_sec: float = 60.0) -> dict[str, Any]:
        res = self.action("dock")
        if not wait:
            return res
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            st = self.status()
            if int(st.get("charge", 0)) > 0:
                return {"ok": True, "docked": True, "status": st}
            time.sleep(1.0)
        return {"ok": False, "docked": False, "error": "dock timeout", "status": self.status()}

    def undock(self, settle_sec: float = 0.45) -> dict[str, Any]:
        res = self.action("undock")
        if settle_sec > 0:
            time.sleep(settle_sec)
        return res

    # --- World-model episode recording ---

    def record_start(
        self,
        episode_dir: Path | None = None,
        tag: str = "",
        notes: str = "",
        audio: bool = True,
        max_duration_sec: int = 180,
    ) -> dict[str, Any]:
        self.ensure_running(connect=True)
        body: dict[str, Any] = {
            "tag": tag,
            "notes": notes,
            "audio": bool(audio),
            "max_duration_sec": int(max_duration_sec),
        }
        if episode_dir is not None:
            body["episode_dir"] = str(Path(episode_dir).resolve())
        return self._request_json("/record/start", method="POST", body=body, timeout=15.0)

    def record_stop(self, discard: bool = False, reason: str = "") -> dict[str, Any]:
        return self._request_json(
            "/record/stop",
            method="POST",
            body={"discard": bool(discard), "reason": reason},
            timeout=20.0,
        )

    def record_marker(self, label: str, note: str = "") -> dict[str, Any]:
        return self._request_json(
            "/record/marker",
            method="POST",
            body={"label": label, "note": note},
            timeout=10.0,
        )
