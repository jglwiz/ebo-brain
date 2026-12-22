"""Unified UTF-8 JSON CLI entry point for EBO Brain (python -m brain.cli).

Automatically reuses the local resident EBO Brain panel daemon (127.0.0.1:18588)
when available to eliminate ~8s GPU model cold-start latency and stay synchronized
with the Skydive web minimap; falls back seamlessly to standalone in-process execution.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from body_client import BodyClient, BodyClientConfig, BodyClientError
from .navigator import BRAIN_ROOT, BrainConfig, BrainService


def _emit(payload: dict[str, Any], code: int = 0) -> int:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
    return code


class _ResidentDaemonClient:
    """Thin HTTP client for reusing the local resident BrainPanelServer."""

    def __init__(self, base_url: str, auth_headers: dict[str, str]) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth_headers = dict(auth_headers)

    def _req(self, path: str, method: str = "GET", body: dict[str, Any] | None = None, timeout: float = 25.0) -> tuple[int, dict[str, Any]]:
        headers = dict(self.auth_headers)
        raw: bytes | None = None
        if body is not None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base_url + path, data=raw, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return resp.status, data
        except urllib.error.HTTPError as exc:
            try:
                data = json.loads(exc.read().decode("utf-8", errors="replace"))
            except Exception:
                data = {"ok": False, "error": f"HTTP {exc.code}"}
            return exc.code, data

    def is_healthy(self, expected_store: Path | None = None) -> bool:
        try:
            code, data = self._req("/brain/health", method="GET", timeout=1.2)
            if code != 200 or not data.get("ok"):
                return False
            if expected_store is not None and data.get("store_dir"):
                try:
                    if Path(data["store_dir"]).resolve() != expected_store.resolve():
                        return False
                except Exception:
                    pass
            return True
        except Exception:
            return False

    def ensure_started(self, expected_store: Path, wait_sec: float = 8.0) -> bool:
        if self.is_healthy(expected_store):
            return True
        start_ps1 = BRAIN_ROOT / "scripts" / "start_panel.ps1"
        try:
            if start_ps1.exists() and os.name == "nt":
                subprocess.run(
                    ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(start_ps1)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
            else:
                creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.Popen(
                    [sys.executable, "-m", "panel.server"],
                    cwd=str(BRAIN_ROOT),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creationflags,
                )
        except Exception:
            return False

        deadline = time.monotonic() + wait_sec
        while time.monotonic() < deadline:
            if self.is_healthy(expected_store):
                return True
            time.sleep(0.25)
        return False


def _try_dispatch_via_daemon(
    args: argparse.Namespace,
    brain_cfg: BrainConfig,
    body: BodyClient,
) -> tuple[bool, int]:
    """Forward hot-path Brain CLI calls to the resident panel daemon when applicable."""
    if args.no_daemon or os.environ.get("EBO_BRAIN_NO_DAEMON") == "1":
        return False, 0
    if args.store is not None or args.body_repo is not None or args.url is not None:
        return False, 0

    daemon_url = os.environ.get("EBO_BRAIN_PANEL_URL") or brain_cfg.panel_url
    client = _ResidentDaemonClient(daemon_url, body._auth_header())

    gpu_cmds = {"localize", "step", "goto"}
    needs_auto_start = (args.cmd in gpu_cmds) or (args.cmd == "advice" and bool(getattr(args, "live", False)))
    if not client.is_healthy(brain_cfg.store_dir):
        if needs_auto_start and brain_cfg.auto_start_panel:
            if not client.ensure_started(brain_cfg.store_dir):
                return False, 0
        else:
            return False, 0

    try:
        if args.cmd == "status":
            code, res = client._req("/brain/api/status", method="GET", timeout=8.0)
            return True, _emit(res, code=0 if code == 200 and res.get("ok") else 1)

        if args.cmd == "memory":
            if args.mem_cmd == "topology":
                code, res = client._req("/brain/topology", method="GET", timeout=5.0)
                return True, _emit(res, code=0 if code == 200 and res.get("ok") else 1)
            if args.mem_cmd == "route":
                code, res = client._req(
                    "/brain/api/route",
                    method="POST",
                    body={"target": args.target, "start": args.start},
                    timeout=8.0,
                )
                return True, _emit(res, code=0 if code == 200 and res.get("ok") else 1)
            if args.mem_cmd == "label":
                code, res = client._req(
                    "/brain/api/label",
                    method="POST",
                    body={"node_id": args.node_id, "zone": args.zone, "label": args.label, "notes": args.notes},
                    timeout=8.0,
                )
                return True, _emit(res, code=0 if code == 200 and res.get("ok") else 1)
            if args.mem_cmd == "block-edge":
                code, res = client._req(
                    "/brain/api/block-edge",
                    method="POST",
                    body={"src": args.src, "dst": args.dst, "blocked": not args.unblock},
                    timeout=8.0,
                )
                return True, _emit(res, code=0 if code == 200 and res.get("ok") else 1)
            return False, 0

        if args.cmd == "localize":
            payload: dict[str, Any] = {}
            if args.image is not None:
                payload["image_path"] = str(Path(args.image).resolve())
            else:
                payload["live"] = True
                payload["wake"] = bool(args.wake)
                payload["update_memory"] = bool(args.update_memory)
                payload["zone"] = args.zone
                if args.save_snapshot is not None:
                    payload["save_snapshot"] = str(Path(args.save_snapshot).resolve())
            code, res = client._req("/brain/api/localize", method="POST", body=payload, timeout=30.0)
            return True, _emit(res, code=0 if code == 200 and res.get("ok") else 1)

        if args.cmd == "advice":
            payload = {
                "target": args.target or "",
                "live": bool(args.live),
                "wake": bool(args.wake),
            }
            if args.save_snapshot is not None:
                payload["save_snapshot"] = str(Path(args.save_snapshot).resolve())
            code, res = client._req("/brain/api/advice", method="POST", body=payload, timeout=30.0)
            return True, _emit(res, code=0 if code == 200 and res.get("ok") else 1)

        if args.cmd == "goto":
            payload = {
                "target": args.target,
                "wake": bool(args.wake),
            }
            if args.snapshot_dir is not None:
                payload["snapshot_dir"] = str(Path(args.snapshot_dir).resolve())
            code, res = client._req("/brain/api/goto", method="POST", body=payload, timeout=30.0)
            return True, _emit(res, code=0 if code == 200 and res.get("ok") else 1)

        if args.cmd == "step":
            payload = {
                "ly": args.ly,
                "rx": args.rx,
                "duration": args.duration,
                "zone": args.zone,
                "wake": bool(args.wake),
                "new_session": bool(args.new_session),
            }
            if args.save_snapshot is not None:
                payload["save_snapshot"] = str(Path(args.save_snapshot).resolve())
            code, res = client._req("/brain/api/step", method="POST", body=payload, timeout=35.0)
            return True, _emit(res, code=0 if code == 200 and res.get("ok") else 1)

    except Exception:
        return False, 0

    return False, 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ebo_brain", description="EBO Brain spatial memory, guidance, and CLI")
    ap.add_argument("--store", type=Path, default=None, help="Spatial memory store directory")
    ap.add_argument("--data", type=Path, default=None, help="Shared local data root directory")
    ap.add_argument("--body-repo", type=Path, default=None, help="Path to ebo_body repository root")
    ap.add_argument("--url", type=str, default=None, help="ebo_body local HTTP base URL")
    ap.add_argument("--no-auto-start", action="store_true", help="Do not auto-start ebo_body bridge")
    ap.add_argument("--no-daemon", action="store_true", help="Bypass resident Brain daemon and run in-process")

    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Read-only status of ebo_body bridge and spatial memory store")

    # memory subcommands
    sp_mem = sub.add_parser("memory", help="Inspect, seed, import, label, and route on spatial memory")
    mem_sub = sp_mem.add_subparsers(dest="mem_cmd", required=True)

    mem_sub.add_parser("list", help="List all known places, thumbnails, edges, and room priors")
    mem_sub.add_parser("topology", help="Concise 8-room macro topology summary for Agents")

    sp_seed = mem_sub.add_parser("init-seed", help="Build initial home memory from local data/ recordings")
    sp_seed.add_argument("--force", action="store_true", help="Overwrite existing memory store")

    sp_imp_ep = mem_sub.add_parser("import-episode", help="Import an ebo.worldmodel.v1 episode directory")
    sp_imp_ep.add_argument("episode_dir", type=Path)
    sp_imp_ep.add_argument("--zone", default="explore")
    sp_imp_ep.add_argument("--stride", type=int, default=1)

    sp_imp_dir = mem_sub.add_parser("import-dir", help="Import an image folder or ACE dataset manifest")
    sp_imp_dir.add_argument("directory", type=Path)
    sp_imp_dir.add_argument("--zone", default="explore")
    sp_imp_dir.add_argument("--manifest-split", default=None)
    sp_imp_dir.add_argument("--contains", default=None)
    sp_imp_dir.add_argument("--stride", type=int, default=1)

    sp_lbl = mem_sub.add_parser("label", help="Assign room zone, readable label, or notes to a node")
    sp_lbl.add_argument("node_id")
    sp_lbl.add_argument("--zone", default=None)
    sp_lbl.add_argument("--label", default=None)
    sp_lbl.add_argument("--notes", default=None)

    sp_route = mem_sub.add_parser("route", help="Plan shortest unblocked route and forward-only navigation advice")
    sp_route.add_argument("--to", required=True, dest="target")
    sp_route.add_argument("--from", default=None, dest="start")

    sp_blk = mem_sub.add_parser("block-edge", help="Mark or clear a blocked passage between two nodes")
    sp_blk.add_argument("src")
    sp_blk.add_argument("dst")
    sp_blk.add_argument("--unblock", action="store_true")

    # localize
    sp_loc = sub.add_parser("localize", help="Localize from a local image file or live camera frame")
    loc_grp = sp_loc.add_mutually_exclusive_group(required=True)
    loc_grp.add_argument("--image", type=Path, default=None, help="Offline image file path")
    loc_grp.add_argument("--live", action="store_true", help="Capture live frame from ebo_body")
    sp_loc.add_argument("--wake", action="store_true", help="Allow waking sleeping robot for --live")
    sp_loc.add_argument("--save-snapshot", type=Path, default=None, help="Save live JPEG to absolute path")
    sp_loc.add_argument("--update-memory", action="store_true", help="Ingest live frame into memory")
    sp_loc.add_argument("--zone", default="explore", help="Zone hint when --update-memory creates a node")

    # advice (Navigation Advice Card for Agent)
    sp_adv = sub.add_parser("advice", help="Get forward-only Navigation Advice Card and 8-room macro topology")
    sp_adv.add_argument("--to", default="", dest="target", help="Optional target room or landmark")
    sp_adv.add_argument("--live", action="store_true", help="Refresh localization from live camera first")
    sp_adv.add_argument("--wake", action="store_true", help="Allow waking robot when --live is set")
    sp_adv.add_argument("--save-snapshot", type=Path, default=None, help="Optional snapshot save path")

    # step (agent-guided single step with backward cap & visual turn-resistance check)
    sp_step = sub.add_parser("step", help="Execute one guarded agent-driven step and record into memory")
    sp_step.add_argument("--ly", type=float, default=0.0)
    sp_step.add_argument("--rx", type=float, default=0.0)
    sp_step.add_argument("--duration", type=float, default=0.5)
    sp_step.add_argument("--zone", default="explore")
    sp_step.add_argument("--wake", action="store_true")
    sp_step.add_argument("--new-session", action="store_true")
    sp_step.add_argument("--save-snapshot", type=Path, default=None)

    # explore
    sp_exp = sub.add_parser("explore", help="Run bounded safe look-localize-move-map exploration loop")
    sp_exp.add_argument("--max-steps", type=int, default=None)
    sp_exp.add_argument("--step-duration", type=float, default=None)
    sp_exp.add_argument("--zone", default="explore")
    sp_exp.add_argument("--strategy", choices=["auto", "pan_right", "pan_left"], default="auto")
    sp_exp.add_argument("--record", action="store_true")
    sp_exp.add_argument("--wake", action="store_true")
    sp_exp.add_argument("--snapshot-dir", type=Path, default=None)

    # goto (advisory route + minimap goal sync; never blind-drives)
    sp_goto = sub.add_parser("goto", help="Plan route, sync Skydive minimap goal, and return Navigation Advice Card")
    sp_goto.add_argument("target")
    sp_goto.add_argument("--max-steps", type=int, default=None, help="Deprecated (advisory mode executes 0 blind steps)")
    sp_goto.add_argument("--wake", action="store_true")
    sp_goto.add_argument("--snapshot-dir", type=Path, default=None)

    # lifecycle pass-throughs for single-entry ebo_brain skill
    sp_snap = sub.add_parser("snapshot", help="Capture a live JPEG snapshot via ebo_body")
    sp_snap.add_argument("--output", type=Path, required=True)
    sp_snap.add_argument("--wake", action="store_true")

    sub.add_parser("wake", help="Wake sleeping EBO robot")
    sub.add_parser("sleep", help="Put EBO robot to sleep")

    sp_dock = sub.add_parser("dock", help="Send EBO back to charging dock")
    sp_dock.add_argument("--wait", action="store_true")
    sp_dock.add_argument("--timeout", type=float, default=60.0)

    sub.add_parser("undock", help="Gently roll EBO off the charging dock")
    sub.add_parser("release", help="Release robot single-client session to mobile ROLA app")
    return ap


def main(argv: list[str] | None = None, service: BrainService | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if service is None:
        brain_cfg = BrainConfig.load(store_dir=args.store, data_root=args.data)
        body_cfg = BodyClientConfig.load(body_repo_root=args.body_repo, base_url=args.url)
        body = BodyClient(body_cfg, auto_start=not args.no_auto_start)
        handled, rc = _try_dispatch_via_daemon(args, brain_cfg, body)
        if handled:
            return rc
        service = BrainService(brain_config=brain_cfg, body_client=body)

    try:
        if args.cmd == "status":
            return _emit(service.status())

        if args.cmd == "memory":
            if args.mem_cmd == "list":
                return _emit(service.memory_list())
            if args.mem_cmd == "topology":
                return _emit(service.memory_topology())
            if args.mem_cmd == "init-seed":
                return _emit(service.memory_init_seed(force=args.force))
            if args.mem_cmd == "import-episode":
                return _emit(
                    service.memory_import_episode(
                        args.episode_dir, zone_hint=args.zone, stride=args.stride
                    )
                )
            if args.mem_cmd == "import-dir":
                return _emit(
                    service.memory_import_dir(
                        args.directory,
                        zone_hint=args.zone,
                        manifest_split=args.manifest_split,
                        filename_contains=args.contains,
                        stride=args.stride,
                    )
                )
            if args.mem_cmd == "label":
                return _emit(
                    service.memory_label(
                        args.node_id, zone=args.zone, label=args.label, notes=args.notes
                    )
                )
            if args.mem_cmd == "route":
                return _emit(service.memory_route(target=args.target, start=args.start))
            if args.mem_cmd == "block-edge":
                res = service.memory_block_edge(args.src, args.dst, blocked=not args.unblock)
                return _emit(res, code=0 if res.get("ok") else 1)

        if args.cmd == "localize":
            if args.image is not None:
                return _emit(service.localize_image(args.image))
            return _emit(
                service.localize_live(
                    wake=args.wake,
                    save_snapshot_path=args.save_snapshot,
                    update_memory=args.update_memory,
                    zone_hint=args.zone,
                )
            )

        if args.cmd == "advice":
            return _emit(
                service.navigation_advice(
                    target=args.target,
                    live=args.live,
                    wake=args.wake,
                    save_snapshot_path=args.save_snapshot,
                )
            )

        if args.cmd == "step":
            return _emit(
                service.guided_step(
                    ly=args.ly,
                    rx=args.rx,
                    duration=args.duration,
                    zone_hint=args.zone,
                    wake=args.wake,
                    new_session=args.new_session,
                    save_snapshot_path=args.save_snapshot,
                )
            )

        if args.cmd == "explore":
            return _emit(
                service.explore(
                    max_steps=args.max_steps,
                    step_duration=args.step_duration,
                    zone_hint=args.zone,
                    strategy=args.strategy,
                    record=args.record,
                    wake=args.wake,
                    snapshot_dir=args.snapshot_dir,
                )
            )

        if args.cmd == "goto":
            return _emit(
                service.goto(
                    target=args.target,
                    max_steps=args.max_steps,
                    wake=args.wake,
                    snapshot_dir=args.snapshot_dir,
                )
            )

        if args.cmd == "snapshot":
            _, meta = service.body.snapshot(output_path=args.output, fresh=True, wake=args.wake)
            return _emit({"ok": True, "snapshot": meta})

        if args.cmd == "wake":
            return _emit(service.body.wake())

        if args.cmd == "sleep":
            return _emit(service.body.sleep())

        if args.cmd == "dock":
            res = service.body.dock(wait=args.wait, timeout_sec=args.timeout)
            return _emit(res, code=0 if res.get("ok", True) else 1)

        if args.cmd == "undock":
            return _emit(service.body.undock())

        if args.cmd == "release":
            return _emit(service.body.release())

        return _emit({"ok": False, "error": f"Unknown command: {args.cmd}"}, code=1)

    except (BodyClientError, FileNotFoundError, FileExistsError, KeyError, ValueError) as exc:
        return _emit({"ok": False, "error": str(exc)}, code=1)
    except Exception as exc:
        return _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, code=1)


if __name__ == "__main__":
    raise SystemExit(main())
