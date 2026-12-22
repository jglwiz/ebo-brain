"""Offline unit tests for ebo_brain.brain service, advisory navigation, turn checks, and JSON CLI."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BRAIN_ROOT = Path(__file__).resolve().parents[2]
if str(BRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(BRAIN_ROOT))

from brain import BrainConfig, BrainService, build_navigation_advice, estimate_horizontal_shift
from brain.cli import main as cli_main
from memory import TopologicalMemory


def _unit_vec(rng: np.random.Generator, dim: int = 32) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _patch_grid(rng: np.random.Generator, h: int = 8, w: int = 14, d: int = 128) -> np.ndarray:
    g = rng.standard_normal((h, w, d)).astype(np.float32)
    g /= np.linalg.norm(g, axis=-1, keepdims=True)
    return g.astype(np.float16)


def _sharp_frame(tag: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + tag)
    img = rng.integers(0, 255, size=(180, 320, 3), dtype=np.uint8)
    img[0, 0, 0] = tag % 255
    return img


def _textured_scene(shift_px: int = 0, tag: int = 0) -> np.ndarray:
    """Deterministic richly textured room-like canvas shifted horizontally to test yaw estimation."""
    canvas = np.full((360, 960, 3), 40, dtype=np.uint8)
    rng = np.random.default_rng(555)
    for _ in range(120):
        x = int(rng.integers(40, 920))
        y = int(rng.integers(30, 330))
        w = int(rng.integers(14, 48))
        h = int(rng.integers(14, 48))
        color = tuple(int(c) for c in rng.integers(80, 245, size=3))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (15, 15, 15), 2)
    x0 = max(0, min(320, 160 - shift_px))
    crop = canvas[:, x0 : x0 + 640].copy()
    crop[0, 0, 0] = tag % 255
    return crop


class _FakeSceneEncoder:
    def __init__(self, scene_bank: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        self.scene_bank = scene_bank

    def encode_bgr_batch(self, images_bgr: list[np.ndarray], batch_size: int = 32, return_patches: bool = True):
        gs, ps = [], []
        for img in images_bgr:
            tag = int(img[0, 0, 0])
            g, p = self.scene_bank[tag]
            gs.append(g)
            ps.append(p)
        return np.stack(gs, axis=0), (np.stack(ps, axis=0) if return_patches else None)


class _FakeBody:
    """Simulates a 3-place linear hallway (scene 0 <-> 1 <-> 2) with optional stall/turn shift control."""

    def __init__(
        self,
        initial_scene: int = 0,
        stall_on_move_idx: set[int] | None = None,
        textured_shifts: list[int] | None = None,
    ) -> None:
        self.scene = initial_scene
        self.stall_on_move_idx = set(stall_on_move_idx or set())
        self.textured_shifts = list(textured_shifts) if textured_shifts is not None else None
        self._snap_cursor = 0
        self.moves: list[dict[str, Any]] = []
        self.stopped_count = 0
        self.awake = True

    def status(self) -> dict[str, Any]:
        return {"running": True, "connected": True, "awake": self.awake, "battery": 80, "charge": 0, "url": "http://mock"}

    def undock(self, settle_sec: float = 0.0) -> dict[str, Any]:
        return {"ok": True, "action": "undock"}

    def ensure_running(self, connect: bool = True, wait_video_sec: float = 0.0) -> dict[str, Any]:
        return self.status()

    def snapshot(self, output_path: Path | None = None, fresh: bool = True, wake: bool = False):
        if self.textured_shifts is not None:
            idx = min(self._snap_cursor, len(self.textured_shifts) - 1)
            self._snap_cursor += 1
            bgr = _textured_scene(shift_px=self.textured_shifts[idx], tag=self.scene)
        else:
            bgr = _sharp_frame(self.scene)
        saved = None
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", bgr)
            assert ok
            output_path.write_bytes(buf.tobytes())
            saved = str(output_path)
        return bgr, {"width": bgr.shape[1], "height": bgr.shape[0], "bytes": 1000, "mean_luma": 120.0, "low_light": False, "saved_path": saved}

    def move(self, ly: float, rx: float, duration: float = 0.4, detect_stall: bool = True, settle_sec: float | None = None):
        move_idx = len(self.moves) + 1
        self.moves.append({"ly": ly, "rx": rx, "duration": duration})
        if move_idx in self.stall_on_move_idx:
            return {"ok": True, "possible_stall": True, "visual_change_mad": 0.2}
        if ly > 0.05:
            self.scene = min(2, self.scene + 1)
        elif ly < -0.05:
            self.scene = max(0, self.scene - 1)
        return {"ok": True, "possible_stall": False, "visual_change_mad": 18.0}

    def stop(self) -> dict[str, Any]:
        self.stopped_count += 1
        return {"ok": True, "stopped": True}


class TestBrainServiceAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        rng = np.random.default_rng(2026)
        self.bank = {i: (_unit_vec(rng), _patch_grid(rng)) for i in range(4)}
        self.encoder = _FakeSceneEncoder(self.bank)
        self.cfg = BrainConfig(store_dir=self.tmp / "store", data_root=self.tmp / "data")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_visual_horizontal_shift_detects_left_and_right_turns(self) -> None:
        f0 = _textured_scene(shift_px=0)
        f_left = _textured_scene(shift_px=+64)   # Scene moved RIGHT -> robot turned LEFT
        f_right = _textured_scene(shift_px=-64)  # Scene moved LEFT -> robot turned RIGHT
        s_left = estimate_horizontal_shift(f0, f_left)
        s_right = estimate_horizontal_shift(f0, f_right)
        self.assertGreater(s_left["dx_pct"], 8.0)
        self.assertLess(s_right["dx_pct"], -8.0)

    def test_explore_maps_nodes_and_handles_stall_escape(self) -> None:
        body = _FakeBody(initial_scene=0, stall_on_move_idx={2})
        svc = BrainService(brain_config=self.cfg, body_client=body, encoder=self.encoder)

        res = svc.explore(max_steps=3, zone_hint="corridor", snapshot_dir=self.tmp / "snaps")
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["graph_summary"]["total_nodes"], 2)
        self.assertTrue(any(step.get("possible_stall") for step in res["trace"][1:]))
        self.assertTrue(any(m["ly"] < 0 for m in body.moves))
        self.assertTrue((self.cfg.store_dir / "graph.json").exists())
        self.assertTrue((self.cfg.store_dir / "thumbnails" / "N00_v0.jpg").exists())

    def test_explore_resets_prior_session_to_prevent_fake_teleport_edge(self) -> None:
        mem = TopologicalMemory(new_node_hysteresis=1)
        mem.ingest_stream_frame(*self.bank[3], source="corridor0", session="old_session", zone_hint="corridor")
        mem.save(self.cfg.store_dir)

        body = _FakeBody(initial_scene=0)
        svc = BrainService(brain_config=self.cfg, body_client=body, encoder=self.encoder)
        res = svc.explore(max_steps=1, zone_hint="living_room")
        self.assertTrue(res["ok"])
        reloaded = TopologicalMemory.load(self.cfg.store_dir)
        self.assertNotIn(("N00", "N01"), reloaded.edges)
        self.assertNotIn(("N01", "N00"), reloaded.edges)
        self.assertIn(("N01", "N02"), reloaded.edges)

    def test_guided_step_records_edge_caps_backward_and_retries_stalled_turn(self) -> None:
        mem = TopologicalMemory(new_node_hysteresis=1)
        mem.ingest_stream_frame(*self.bank[0], source="start", session="s0", zone_hint="living_room")
        mem.save(self.cfg.store_dir)

        # 1. Forward guided step records edge and thumbnail
        body = _FakeBody(initial_scene=0)
        svc = BrainService(brain_config=self.cfg, body_client=body, encoder=self.encoder)
        snap = self.tmp / "guided_1.jpg"
        res = svc.guided_step(ly=0.4, rx=-0.1, duration=0.8, zone_hint="corridor", save_snapshot_path=snap)
        self.assertTrue(res["ok"])
        self.assertTrue(snap.exists())
        self.assertEqual(res["event"], "created_node:N01")
        reloaded = TopologicalMemory.load(self.cfg.store_dir)
        self.assertIn(("N00", "N01"), reloaded.edges)

        # 2. Long blind reverse (> max_backward_duration_sec) is refused before moving
        with self.assertRaises(ValueError):
            svc.guided_step(ly=-0.4, rx=0.0, duration=0.9, zone_hint="living_room")
        # Short unstuck reverse (<= 0.5s) is allowed
        res_back = svc.guided_step(ly=-0.4, rx=0.0, duration=0.45, zone_hint="living_room")
        self.assertTrue(res_back["ok"])

        # 3. Stalled right turn (shift 0px first, then -60px after auto-boost retry) triggers 1 safe retry + warning
        body_turn = _FakeBody(initial_scene=0, textured_shifts=[0, 0, -60])
        svc_turn = BrainService(brain_config=self.cfg, body_client=body_turn, encoder=self.encoder)
        res_turn = svc_turn.guided_step(ly=0.0, rx=0.45, duration=0.45, zone_hint="living_room")
        self.assertTrue(res_turn["ok"])
        self.assertEqual(len(body_turn.moves), 2)
        self.assertGreater(body_turn.moves[1]["rx"], body_turn.moves[0]["rx"])
        diag = res_turn["turn_diagnostics"]
        self.assertIsNotNone(diag)
        self.assertTrue(diag["retried"])
        self.assertIn("右转", diag["resistance_warning"])
        self.assertGreater(diag["final_shift_pct"], 5.0)

    def test_goto_is_advisory_only_never_blind_drives_and_forbids_reverse_advice(self) -> None:
        mem = TopologicalMemory(new_node_hysteresis=1)
        mem.ingest_stream_frame(*self.bank[0], source="s0", session="init", zone_hint="living_room")
        mem.ingest_stream_frame(*self.bank[1], source="s1", session="init", zone_hint="corridor", dt_sec=0.6, action_ly=0.3)
        mem.ingest_stream_frame(*self.bank[2], source="s2", session="init", zone_hint="bedroom", dt_sec=0.6, action_ly=0.3)
        mem.save(self.cfg.store_dir)

        # Forward route: living_room -> corridor -> 卧室
        body = _FakeBody(initial_scene=0)
        svc = BrainService(brain_config=self.cfg, body_client=body, encoder=self.encoder)
        res = svc.goto("卧室")
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "advisory")
        self.assertEqual(res["steps_executed"], 0)
        self.assertEqual(len(body.moves), 0)
        self.assertTrue(res["route"]["reachable"])
        self.assertEqual(res["advice"]["room_path"], ["客厅", "走廊", "卧室"])
        self.assertEqual(res["macro_topology"]["total_rooms"], 6)

        # Reverse route: bedroom -> corridor -> 客厅 must advise turning around, NEVER blind reversing
        body_rev = _FakeBody(initial_scene=2)
        svc_rev = BrainService(brain_config=self.cfg, body_client=body_rev, encoder=self.encoder)
        res_rev = svc_rev.goto("客厅")
        self.assertEqual(len(body_rev.moves), 0)
        self.assertEqual(res_rev["advice"]["action"], "turn_around_and_forward")
        self.assertIn("掉头", res_rev["advice"]["next_step_text"])

        # Bearing-based rear target also advises turning around (180 deg) instead of reversing
        adv_rear = build_navigation_advice(
            mem,
            target="客厅",
            current_node="N02",
            current_xyh=(150.0, 55.0, 0.0),   # facing +x (right)
            next_waypoint_xy=(90.0, 55.0),    # target is directly behind (-x)
        )
        self.assertEqual(adv_rear["action"], "turn_around")
        self.assertIn("掉头", adv_rear["short_prompt"])

    def test_cli_json_commands_end_to_end(self) -> None:
        mem = TopologicalMemory(new_node_hysteresis=1)
        mem.ingest_stream_frame(*self.bank[0], source="s0", session="init", zone_hint="living_room")
        mem.ingest_stream_frame(*self.bank[1], source="s1", session="init", zone_hint="corridor", dt_sec=0.5, action_ly=0.3)
        mem.save(self.cfg.store_dir)

        body = _FakeBody(initial_scene=0)
        svc = BrainService(brain_config=self.cfg, body_client=body, encoder=self.encoder)

        def run_cli(argv: list[str]) -> tuple[int, dict[str, Any]]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv, service=svc)
            return rc, json.loads(buf.getvalue())

        rc, st = run_cli(["status"])
        self.assertEqual(rc, 0)
        self.assertTrue(st["ok"])
        self.assertEqual(st["memory"]["total_nodes"], 2)

        rc, topo = run_cli(["memory", "topology"])
        self.assertEqual(rc, 0)
        self.assertEqual(topo["topology"]["total_rooms"], 6)

        rc, lbl = run_cli(["memory", "label", "N00", "--zone", "living_room", "--notes", "电视旁"])
        self.assertEqual(rc, 0)
        self.assertEqual(lbl["node"]["notes"], "电视旁")

        rc, rt = run_cli(["memory", "route", "--from", "N01", "--to", "客厅"])
        self.assertEqual(rc, 0)
        self.assertTrue(rt["route"]["reachable"])
        self.assertEqual(rt["route"]["path"], ["N01", "N00"])
        self.assertIn("advice", rt)

        rc, adv = run_cli(["advice", "--to", "走廊"])
        self.assertEqual(rc, 0)
        self.assertTrue(adv["ok"])
        self.assertEqual(adv["mode"], "advisory")

        img_path = self.tmp / "query_scene0.png"
        ok, enc_buf = cv2.imencode(".png", _sharp_frame(0))
        assert ok
        img_path.write_bytes(enc_buf.tobytes())
        rc, loc = run_cli(["localize", "--image", str(img_path)])
        self.assertEqual(rc, 0)
        self.assertEqual(loc["query"]["status"], "localized")
        self.assertEqual(loc["query"]["best_node"], "N00")
        self.assertEqual(loc["zone_name"], "客厅")

    def test_forbidden_zones_refused_before_moving_or_waking_robot(self) -> None:
        mem = TopologicalMemory(new_node_hysteresis=1)
        mem.ingest_stream_frame(*self.bank[0], source="s0", session="init", zone_hint="living_room")
        mem.save(self.cfg.store_dir)

        body = _FakeBody(initial_scene=0)
        body.awake = False
        svc = BrainService(brain_config=self.cfg, body_client=body, encoder=self.encoder)

        for target in ("厨房", "卫生间", "洗手间", "浴室", "kitchen", "bathroom"):
            res = svc.goto(target, wake=True)
            self.assertFalse(res["reached"])
            self.assertEqual(res["reason"], "target_in_forbidden_zone")
            self.assertEqual(res["steps_executed"], 0)
        self.assertEqual(len(body.moves), 0)

        with self.assertRaises(ValueError):
            svc.guided_step(ly=0.4, rx=0.0, duration=0.5, zone_hint="kitchen", wake=True)
        with self.assertRaises(ValueError):
            svc.guided_step(ly=0.4, rx=0.0, duration=0.5, zone_hint="卫生间", wake=True)
        with self.assertRaises(ValueError):
            svc.explore(max_steps=2, zone_hint="bathroom", wake=True)
        self.assertEqual(len(body.moves), 0)


if __name__ == "__main__":
    unittest.main()
