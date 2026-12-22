"""EBO Brain coordinator: spatial memory, advisory navigation, and guarded single-step control."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from body_client import BodyClient, BodyClientConfig, BodyClientError
from memory import (
    DinoSpatialEncoder,
    TopologicalMemory,
    compute_sharpness,
    encode_thumbnail_jpeg,
    ingest_episode,
    ingest_image_dir,
    read_bgr_image,
    seed_default_home_memory,
)

DEFAULT_BRAIN_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "brain.json"
BRAIN_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class BrainConfig:
    store_dir: Path
    data_root: Path
    explore_forward_speed: float = 0.45
    explore_turn_speed: float = 0.55
    explore_backup_speed: float = -0.40
    explore_step_duration_sec: float = 0.7
    explore_turn_duration_sec: float = 0.5
    explore_backup_duration_sec: float = 0.45
    max_backward_duration_sec: float = 0.5
    turn_min_visual_shift_pct: float = 2.5
    turn_boost_delta: float = 0.15
    turn_boost_max_speed: float = 0.70
    explore_max_steps_default: int = 6
    explore_max_steps_hard: int = 20
    panel_url: str = "http://127.0.0.1:18588"
    auto_start_panel: bool = True

    @classmethod
    def load(
        cls,
        config_path: Path = DEFAULT_BRAIN_CONFIG_PATH,
        store_dir: Path | None = None,
        data_root: Path | None = None,
    ) -> "BrainConfig":
        raw: dict[str, Any] = {}
        if config_path.exists():
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        resolved_store = (
            Path(store_dir)
            if store_dir is not None
            else (BRAIN_ROOT / raw.get("default_store_rel", "data/memory_store/default")).resolve()
        )
        resolved_data = (
            Path(data_root)
            if data_root is not None
            else (BRAIN_ROOT / raw.get("default_data_rel", "data")).resolve()
        )
        return cls(
            store_dir=resolved_store,
            data_root=resolved_data,
            explore_forward_speed=float(raw.get("explore_forward_speed", 0.45)),
            explore_turn_speed=float(raw.get("explore_turn_speed", 0.55)),
            explore_backup_speed=float(raw.get("explore_backup_speed", -0.40)),
            explore_step_duration_sec=float(raw.get("explore_step_duration_sec", 0.7)),
            explore_turn_duration_sec=float(raw.get("explore_turn_duration_sec", 0.5)),
            explore_backup_duration_sec=float(raw.get("explore_backup_duration_sec", 0.45)),
            max_backward_duration_sec=float(raw.get("max_backward_duration_sec", 0.5)),
            turn_min_visual_shift_pct=float(raw.get("turn_min_visual_shift_pct", 2.5)),
            turn_boost_delta=float(raw.get("turn_boost_delta", 0.15)),
            turn_boost_max_speed=float(raw.get("turn_boost_max_speed", 0.70)),
            explore_max_steps_default=int(raw.get("explore_max_steps_default", 6)),
            explore_max_steps_hard=int(raw.get("explore_max_steps_hard", 20)),
            panel_url=str(raw.get("panel_url", "http://127.0.0.1:18588")).rstrip("/"),
            auto_start_panel=bool(raw.get("auto_start_panel", True)),
        )


def estimate_horizontal_shift(before_bgr: np.ndarray, after_bgr: np.ndarray) -> dict[str, Any]:
    """Estimate horizontal camera yaw shift between two frames.

    Positive dx_pct means scene moved RIGHT (robot turned LEFT, rx < 0).
    Negative dx_pct means scene moved LEFT (robot turned RIGHT, rx > 0).
    """
    w_target, h_target = 640, 360
    g1 = cv2.cvtColor(cv2.resize(before_bgr, (w_target, h_target)), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cv2.resize(after_bgr, (w_target, h_target)), cv2.COLOR_BGR2GRAY)
    mad = float(np.mean(np.abs(g1.astype(np.float32) - g2.astype(np.float32))))

    orb = cv2.ORB_create(nfeatures=600)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)
    orb_dx_px = 0.0
    good_matches = 0
    inliers = 0
    if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = bf.knnMatch(des1, des2, k=2)
        dxs: list[float] = []
        dys: list[float] = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance:
                p1 = kp1[m.queryIdx].pt
                p2 = kp2[m.trainIdx].pt
                dxs.append(float(p2[0] - p1[0]))
                dys.append(float(p2[1] - p1[1]))
        good_matches = len(dxs)
        if good_matches >= 6:
            arr_x = np.array(dxs, dtype=np.float32)
            arr_y = np.array(dys, dtype=np.float32)
            med_x = float(np.median(arr_x))
            med_y = float(np.median(arr_y))
            mask = (np.abs(arr_x - med_x) < 18.0) & (np.abs(arr_y - med_y) < 15.0)
            inliers = int(np.sum(mask))
            orb_dx_px = float(np.median(arr_x[mask])) if inliers >= 5 else med_x

    y0, y1 = int(h_target * 0.2), int(h_target * 0.8)
    b1 = g1[y0:y1, :].astype(np.float32)
    b2 = g2[y0:y1, :].astype(np.float32)
    win = cv2.createHanningWindow((b1.shape[1], b1.shape[0]), cv2.CV_32F)
    (pc_dx, _), pc_resp = cv2.phaseCorrelate(b1, b2, window=win)

    chosen_dx_px = orb_dx_px if inliers >= 10 else float(pc_dx)
    dx_pct = (chosen_dx_px / float(w_target)) * 100.0
    return {
        "mad": round(mad, 2),
        "orb_good_matches": good_matches,
        "orb_inliers": inliers,
        "phase_resp": round(float(pc_resp), 4),
        "dx_pct": round(dx_pct, 2),
        "abs_dx_pct": round(abs(dx_pct), 2),
        "est_yaw_deg": round(dx_pct * 0.85, 1),
        "method": "orb" if inliers >= 10 else "phase_correlate",
    }


def _normalize_delta_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def build_navigation_advice(
    mem: TopologicalMemory,
    *,
    target: str = "",
    current_node: str | None = None,
    heading_hint: str = "unknown",
    current_xyh: tuple[float, float, float] | None = None,
    next_waypoint_xy: tuple[float, float] | None = None,
    route: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build unified forward-only navigation advice for both Brain Skill and Skydive HUD."""
    nid = current_node or mem.current_node_id
    cur_zone = mem.nodes[nid].zone if nid in mem.nodes else None
    cur_zone_name = mem.zone_display(cur_zone) if cur_zone else "待定位"
    cur_label = mem.nodes[nid].label if nid in mem.nodes else None

    nearby_forb = mem.nearby_forbidden_for_zone(cur_zone) if cur_zone else []
    forb_names = [item["display_name"] for item in nearby_forb]

    target_clean = (target or "").strip()
    if route is None and target_clean:
        route = mem.plan_route_to_target(nid, target_clean)

    # Combine forbidden zone reminders from current room and planned route
    if route and route.get("nearby_forbidden"):
        seen = {item["zone"] for item in nearby_forb}
        for item in route["nearby_forbidden"]:
            if item["zone"] not in seen:
                seen.add(item["zone"])
                nearby_forb.append(item)
                forb_names.append(item["display_name"])

    forb_short = ""
    if nearby_forb:
        first_forb = nearby_forb[0]
        short_label = str(first_forb.get("short_name") or first_forb.get("display_name") or "").strip()
        if short_label:
            forb_short = f"{short_label}禁入"
    elif forb_names:
        forb_short = f"{forb_names[0]}禁入"

    warning_text = f"禁止驶入: {', '.join(forb_names)}" if forb_names else ""

    # Case 1: No target set -> show concise room & nearby forbidden reminder
    if not target_clean:
        short_prompt = f"注意: {forb_short}" if forb_short else f"当前在{cur_zone_name}"
        next_step_text = (
            f"当前位于{cur_zone_name} ({cur_label or '待定位'}). "
            + (f"附近有禁止区 ({', '.join(forb_names)}), 请勿拐入." if forb_names else "请结合实时画面安全驾驶.")
        )
        return {
            "has_goal": False,
            "target": "",
            "reachable": False,
            "arrived": False,
            "action": "standby",
            "current_node": nid,
            "current_label": cur_label,
            "current_zone": cur_zone,
            "current_zone_name": cur_zone_name,
            "heading_hint": heading_hint,
            "room_path": [cur_zone_name] if cur_zone else [],
            "hops": None,
            "short_prompt": short_prompt,
            "warning_short": forb_short,
            "warning_text": warning_text,
            "next_step_text": next_step_text,
            "nearby_forbidden": nearby_forb,
            "reverse_policy": "禁止长距离盲倒; 需反向行驶时先原地掉头再正向看路前进",
        }

    # Case 2: Target blocked or unreachable
    if not route or not route.get("reachable"):
        reason = (route or {}).get("reason", "target_not_found")
        if reason == "target_in_forbidden_zone":
            f_info = (route or {}).get("forbidden_zone") or {}
            f_name = f_info.get("display_name", target_clean)
            short_prompt = f"禁止前往: {f_name}"
            next_step_text = f"目标 {f_name} 属于禁止区, 已拦截拒绝规划."
        else:
            short_prompt = f"暂不可达: {target_clean}"
            next_step_text = f"当前无法规划通往 {target_clean} 的安全路线 ({reason}), 请先环视确认位置或探索连通通道."
        return {
            "has_goal": True,
            "target": target_clean,
            "reachable": False,
            "arrived": False,
            "reason": reason,
            "action": "refused" if reason == "target_in_forbidden_zone" else "replan_needed",
            "current_node": nid,
            "current_label": cur_label,
            "current_zone": cur_zone,
            "current_zone_name": cur_zone_name,
            "heading_hint": heading_hint,
            "room_path": [cur_zone_name] if cur_zone else [],
            "hops": None,
            "short_prompt": short_prompt,
            "warning_short": forb_short,
            "warning_text": warning_text,
            "next_step_text": next_step_text,
            "nearby_forbidden": nearby_forb,
            "reverse_policy": "禁止长距离盲倒; 需反向行驶时先原地掉头再正向看路前进",
        }

    room_path = list(route.get("room_path") or [])
    hops = int(route.get("hops") or 0)
    goal_zone = route.get("goal_zone")
    goal_zone_name = route.get("goal_zone_name") or (route.get("goal_label") or target_clean)
    steps = list(route.get("steps") or [])

    # Case 3: Already at goal node or inside requested whole-room target
    resolved_target_zone = mem.resolve_allowed_zone(target_clean)
    already_arrived = hops == 0 or (resolved_target_zone is not None and cur_zone == resolved_target_zone)
    if already_arrived:
        arrived_name = mem.zone_display(resolved_target_zone) if resolved_target_zone else goal_zone_name
        short_prompt = f"已到达{arrived_name}"
        next_step_text = f"已到达目标区域 ({arrived_name}), 可停止前进并根据画面微调朝向."
        return {
            "has_goal": True,
            "target": target_clean,
            "reachable": True,
            "arrived": True,
            "reason": "already_at_target",
            "action": "arrived",
            "current_node": nid,
            "current_label": cur_label,
            "current_zone": cur_zone,
            "current_zone_name": cur_zone_name,
            "goal_node": route.get("goal_node"),
            "goal_label": route.get("goal_label"),
            "goal_zone": goal_zone,
            "heading_hint": heading_hint,
            "room_path": room_path,
            "hops": 0,
            "short_prompt": short_prompt,
            "warning_short": forb_short,
            "warning_text": warning_text,
            "next_step_text": next_step_text,
            "nearby_forbidden": nearby_forb,
            "reverse_policy": "禁止长距离盲倒; 需反向行驶时先原地掉头再正向看路前进",
        }

    # Determine next room/waypoint display label
    next_room_name = goal_zone_name
    if len(room_path) >= 2:
        next_room_name = room_path[1]
    elif steps:
        dst_id = steps[0]["dst"]
        if dst_id in mem.nodes:
            next_room_name = mem.zone_display(mem.nodes[dst_id].zone) or mem.nodes[dst_id].label

    # Case 4: Bearing-aware forward-only direction guidance (when map coordinates are available)
    action = "forward_guided"
    short_prompt = f"正向 -> 去{next_room_name}"
    next_step_text = f"沿路线 {' -> '.join(room_path)} 前进, 看实时画面对准通道中心正向驶向{next_room_name}."

    if current_xyh is not None and next_waypoint_xy is not None:
        cx, cy, cur_h = current_xyh
        wx, wy = next_waypoint_xy
        dx = wx - cx
        dy = wy - cy
        if math.hypot(dx, dy) >= 2.0:
            desired_h = math.degrees(math.atan2(dy, dx)) % 360.0
            delta = _normalize_delta_deg(desired_h - cur_h)
            if abs(delta) <= 35.0:
                action = "forward"
                short_prompt = f"直行 -> 去{next_room_name}"
                next_step_text = (
                    f"当前朝向已基本对准{next_room_name}方向, 沿 {' -> '.join(room_path)} 确认前方无障碍后正向缓慢直行."
                )
            elif -135.0 <= delta < -35.0:
                action = "turn_left"
                short_prompt = f"左转 -> 去{next_room_name}"
                next_step_text = (
                    f"目标路线 ({' -> '.join(room_path)}) 在左侧, 请先原地向左转向面对{next_room_name}方向, 再正向看路前进."
                )
            elif 35.0 < delta <= 135.0:
                action = "turn_right"
                short_prompt = f"右转 -> 去{next_room_name}"
                next_step_text = (
                    f"目标路线 ({' -> '.join(room_path)}) 在右侧, 请先原地向右转向面对{next_room_name}方向, 再正向看路前进."
                )
            else:
                action = "turn_around"
                short_prompt = f"掉头 -> 去{next_room_name}"
                next_step_text = (
                    f"目标路线 ({' -> '.join(room_path)}) 在机身正后方, 禁止盲目倒车, 请先原地掉头约 180 度转为正向视野再驶向{next_room_name}."
                )
    elif steps and bool(steps[0].get("reverse")):
        action = "turn_around_and_forward"
        short_prompt = f"掉头正向 -> {next_room_name}"
        next_step_text = (
            f"路线 {' -> '.join(room_path)} 首段为历史反向路段, 禁止长距离盲倒, 请先原地掉头面向{next_room_name}方向再正向看路前进."
        )

    if forb_short:
        next_step_text += f" 注意: {warning_text}."

    return {
        "has_goal": True,
        "target": target_clean,
        "reachable": True,
        "arrived": False,
        "reason": "ok",
        "action": action,
        "current_node": nid,
        "current_label": cur_label,
        "current_zone": cur_zone,
        "current_zone_name": cur_zone_name,
        "goal_node": route.get("goal_node"),
        "goal_label": route.get("goal_label"),
        "goal_zone": goal_zone,
        "heading_hint": heading_hint,
        "room_path": room_path,
        "hops": hops,
        "short_prompt": short_prompt,
        "warning_short": forb_short,
        "warning_text": warning_text,
        "next_step_text": next_step_text,
        "nearby_forbidden": nearby_forb,
        "reverse_policy": "禁止长距离盲倒; 需反向行驶时先原地掉头再正向看路前进",
    }


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class BrainService:
    """High-level spatial memory, exploration, advisory navigation, and guarded step service."""

    def __init__(
        self,
        brain_config: BrainConfig | None = None,
        body_client: BodyClient | None = None,
        encoder: Any | None = None,
    ) -> None:
        self.config = brain_config or BrainConfig.load()
        self.body = body_client or BodyClient(BodyClientConfig.load())
        self._encoder = encoder

    def _get_encoder(self) -> Any:
        if self._encoder is None:
            self._encoder = DinoSpatialEncoder()
        return self._encoder

    def load_memory(self, create_if_missing: bool = False) -> TopologicalMemory:
        graph_path = self.config.store_dir / "graph.json"
        if graph_path.exists():
            return TopologicalMemory.load(self.config.store_dir)
        if create_if_missing:
            store_priors = self.config.store_dir / "room_priors.json"
            mem = (
                TopologicalMemory(room_priors_path=store_priors)
                if store_priors.exists()
                else TopologicalMemory()
            )
            mem.store_dir = self.config.store_dir
            return mem
        raise FileNotFoundError(
            f"Memory store not initialized at {self.config.store_dir}. "
            "Run 'memory init-seed' or 'memory import-episode' first."
        )

    def status(self) -> dict[str, Any]:
        """Pure read-only status across ebo_body bridge and local spatial memory store."""
        body_st = self.body.status()
        graph_path = self.config.store_dir / "graph.json"
        if graph_path.exists():
            mem = TopologicalMemory.load(self.config.store_dir)
            mem_info = {
                "initialized": True,
                "store_dir": str(self.config.store_dir),
                "total_nodes": len(mem.nodes),
                "total_edges": len(mem.edges),
                "current_node_id": mem.current_node_id,
                "current_label": mem.nodes[mem.current_node_id].label
                if mem.current_node_id in mem.nodes
                else None,
                "forbidden_zones": list(mem.forbidden_zones().keys()),
                "macro_topology": mem.describe_macro_topology(),
            }
        else:
            mem_info = {
                "initialized": False,
                "store_dir": str(self.config.store_dir),
                "total_nodes": 0,
                "total_edges": 0,
                "current_node_id": None,
                "current_label": None,
            }
        return {"ok": True, "body": body_st, "memory": mem_info}

    # --- Memory inspection & management ---

    def memory_list(self) -> dict[str, Any]:
        mem = self.load_memory(create_if_missing=True)
        return {"ok": True, "graph": mem.describe_graph(self.config.store_dir)}

    def memory_topology(self) -> dict[str, Any]:
        mem = self.load_memory(create_if_missing=True)
        return {"ok": True, "topology": mem.describe_macro_topology()}

    def memory_init_seed(self, force: bool = False) -> dict[str, Any]:
        res = seed_default_home_memory(
            data_root=self.config.data_root,
            store_dir=self.config.store_dir,
            encoder=self._get_encoder(),
            force=force,
        )
        return {"ok": True, **res}

    def memory_import_episode(
        self,
        episode_dir: Path,
        zone_hint: str = "explore",
        stride: int = 1,
    ) -> dict[str, Any]:
        mem = self.load_memory(create_if_missing=True)
        stats = ingest_episode(
            mem,
            self._get_encoder(),
            Path(episode_dir),
            zone_hint=zone_hint,
            stride=stride,
            reset_session_before=True,
        )
        mem.save(self.config.store_dir)
        return {"ok": True, "stats": stats, "summary": mem.describe_graph(self.config.store_dir)}

    def memory_import_dir(
        self,
        directory: Path,
        zone_hint: str = "explore",
        manifest_split: str | None = None,
        filename_contains: str | None = None,
        stride: int = 1,
    ) -> dict[str, Any]:
        mem = self.load_memory(create_if_missing=True)
        stats = ingest_image_dir(
            mem,
            self._get_encoder(),
            Path(directory),
            zone_hint=zone_hint,
            manifest_split=manifest_split,
            filename_contains=filename_contains,
            stride=stride,
            reset_session_before=True,
        )
        mem.save(self.config.store_dir)
        return {"ok": True, "stats": stats, "summary": mem.describe_graph(self.config.store_dir)}

    def memory_label(
        self,
        node_id: str,
        zone: str | None = None,
        label: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        mem = self.load_memory(create_if_missing=False)
        if zone is not None and mem.is_zone_forbidden(zone):
            raise ValueError(f"Refused to assign node {node_id} to forbidden zone: {zone}")
        updated = mem.label_node(node_id, zone=zone, label=label, notes=notes)
        mem.save(self.config.store_dir)
        return {"ok": True, "node": updated, "store_dir": str(self.config.store_dir)}

    def memory_route(self, target: str, start: str | None = None) -> dict[str, Any]:
        mem = self.load_memory(create_if_missing=False)
        route = mem.plan_route_to_target(start=start, target=target)
        advice = build_navigation_advice(
            mem,
            target=target,
            current_node=start or mem.current_node_id,
            route=route,
        )
        return {
            "ok": True,
            "route": route,
            "advice": advice,
            "macro_topology": mem.describe_macro_topology(),
        }

    def memory_block_edge(self, src: str, dst: str, blocked: bool = True) -> dict[str, Any]:
        mem = self.load_memory(create_if_missing=False)
        updated = mem.set_edge_blocked(src, dst, blocked=blocked)
        if not updated:
            return {
                "ok": False,
                "error": f"No edge found between {src} and {dst}",
            }
        mem.save(self.config.store_dir)
        return {"ok": True, "src": src, "dst": dst, "blocked": blocked}

    # --- Localization (offline image or live camera) ---

    def _encode_single(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        sharp = compute_sharpness(bgr)
        enc = self._get_encoder()
        g_all, p_all = enc.encode_bgr_batch([bgr], batch_size=1, return_patches=True)
        if p_all is None:
            raise RuntimeError("Encoder returned no patch grid")
        return g_all[0], p_all[0], sharp

    def localize_image(self, image_path: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        mem = self.load_memory(create_if_missing=False)
        bgr = read_bgr_image(Path(image_path))
        g, p, sharp = self._encode_single(bgr)
        q = mem.query_frame(g, p, top_k=5, use_temporal_prior=False, sharpness=sharp)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best_zone = q.get("best_zone")
        return {
            "ok": True,
            "mode": "offline_image",
            "image_path": str(Path(image_path).resolve()),
            "sharpness": round(sharp, 2),
            "elapsed_ms": round(elapsed_ms, 1),
            "zone_name": mem.zone_display(best_zone),
            "query": q,
            "macro_topology": mem.describe_macro_topology(),
        }

    def localize_live(
        self,
        wake: bool = False,
        save_snapshot_path: Path | None = None,
        update_memory: bool = False,
        zone_hint: str = "explore",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        mem = self.load_memory(create_if_missing=update_memory)
        bgr, snap_meta = self.body.snapshot(output_path=save_snapshot_path, fresh=True, wake=wake)
        g, p, sharp = self._encode_single(bgr)
        event = "queried_only"
        if update_memory:
            prev_hyst = mem.new_node_hysteresis
            mem.new_node_hysteresis = 1
            try:
                thumb = encode_thumbnail_jpeg(bgr) if sharp >= mem.min_sharpness else None
                step = mem.ingest_stream_frame(
                    g,
                    p,
                    source=snap_meta.get("saved_path") or "live_snapshot",
                    session=f"live-{datetime.now().strftime('%Y%m%d')}",
                    zone_hint=zone_hint,
                    timestamp=_now_iso(),
                    sharpness=sharp,
                    allow_new_nodes=True,
                    allow_attach_appearance=True,
                    thumb_jpeg=thumb,
                )
                q = step["query"]
                event = step["event"]
                hud = step["hud"]
            finally:
                mem.new_node_hysteresis = prev_hyst
            mem.save(self.config.store_dir)
        else:
            q = mem.query_frame(g, p, top_k=5, use_temporal_prior=True, sharpness=sharp)
            if q["status"] == "localized" and q.get("best_node"):
                mem.current_node_id = q["best_node"]
                mem.save(self.config.store_dir)
            hud = mem.build_hud_snapshot(q)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "mode": "live",
            "event": event,
            "sharpness": round(sharp, 2),
            "elapsed_ms": round(elapsed_ms, 1),
            "snapshot": snap_meta,
            "zone_name": mem.zone_display(q.get("best_zone")),
            "query": q,
            "hud": hud,
            "macro_topology": mem.describe_macro_topology(),
        }

    def guided_step(
        self,
        ly: float,
        rx: float,
        duration: float = 0.7,
        zone_hint: str = "explore",
        wake: bool = False,
        new_session: bool = False,
        save_snapshot_path: Path | None = None,
    ) -> dict[str, Any]:
        """Execute one bounded agent-guided move with backward cap, visual turn-resistance check, and mapping."""
        ly_f = float(ly)
        rx_f = float(rx)
        dur_f = float(duration)

        if ly_f < -0.05 and dur_f > self.config.max_backward_duration_sec + 1e-6:
            raise ValueError(
                f"为防止无后视盲倒碰撞, 单步后退时长上限为 {self.config.max_backward_duration_sec:.2f} 秒 "
                f"(当前请求 {dur_f:.2f} 秒), 仅用于贴墙脱困短退; 若需反向行驶请先原地掉头再正向看路前进."
            )

        mem = self.load_memory(create_if_missing=True)
        forb = mem.resolve_forbidden_zone(zone_hint)
        if forb is not None:
            raise ValueError(
                f"Refused to move into forbidden zone '{forb['display_name']}' ({forb['zone']}): {forb['forbidden_reason']}"
            )
        if new_session:
            mem.reset_session()
        prev_hyst = mem.new_node_hysteresis
        mem.new_node_hysteresis = 1
        session_id = f"guided-{datetime.now().strftime('%Y%m%d')}"
        undocked = False
        turn_diagnostics: dict[str, Any] | None = None
        is_in_place_turn = abs(ly_f) <= 0.05 and abs(rx_f) >= 0.10

        try:
            st_pre = self.body.ensure_running(connect=True) if hasattr(self.body, "ensure_running") else self.body.status()
            if not st_pre.get("awake", False):
                if not wake:
                    raise BodyClientError(
                        "Robot is currently asleep (awake=false). Pass --wake explicitly before moving."
                    )
                self.body.wake()
                st_pre = self.body.status()

            if int(st_pre.get("charge", 0)) > 0:
                self.body.undock(settle_sec=1.2)
                undocked = True

            before_bgr: np.ndarray | None = None
            if is_in_place_turn:
                before_bgr, _ = self.body.snapshot(output_path=None, fresh=True, wake=False)

            prev_node = mem.current_node_id
            mv = self.body.move(ly=ly_f, rx=rx_f, duration=dur_f, detect_stall=True)
            stalled = bool(mv.get("possible_stall", False))

            bgr, snap_meta = self.body.snapshot(output_path=save_snapshot_path, fresh=True, wake=False)

            # Visual closed-loop turn-resistance detection + single safe boost retry (no periodic calibration needed)
            if is_in_place_turn and before_bgr is not None:
                direction_cn = "左转" if rx_f < 0 else "右转"
                expected_sign = 1.0 if rx_f < 0 else -1.0
                shift1 = estimate_horizontal_shift(before_bgr, bgr)
                signed1 = round(expected_sign * float(shift1["dx_pct"]), 2)
                retried = False
                retry_rx: float | None = None
                final_shift = signed1
                warning: str | None = None

                if signed1 < self.config.turn_min_visual_shift_pct:
                    retried = True
                    boost_mag = min(
                        self.config.turn_boost_max_speed,
                        max(0.50, abs(rx_f) + self.config.turn_boost_delta),
                    )
                    retry_rx = round((-1.0 if rx_f < 0 else 1.0) * boost_mag, 3)
                    retry_dur = min(dur_f, 0.5)
                    mv2 = self.body.move(ly=0.0, rx=retry_rx, duration=retry_dur, detect_stall=True)
                    bgr, snap_meta = self.body.snapshot(output_path=save_snapshot_path, fresh=True, wake=False)
                    shift2 = estimate_horizontal_shift(before_bgr, bgr)
                    final_shift = round(expected_sign * float(shift2["dx_pct"]), 2)
                    stalled = stalled and bool(mv2.get("possible_stall", False)) and (final_shift < self.config.turn_min_visual_shift_pct)
                    if final_shift < self.config.turn_min_visual_shift_pct:
                        warning = (
                            f"{direction_cn}几乎未转动 (初次位移 {signed1:.1f}%, 自动补推力 {abs(retry_rx):.2f} 后仍为 {final_shift:.1f}%), "
                            "疑似贴墙卡阻或履带缠绕毛发, 建议先小步后退脱困并检查履带."
                        )
                    else:
                        warning = (
                            f"{direction_cn}初始阻力偏大 (初次位移 {signed1:.1f}%), 已自动补一档推力完成转向 "
                            f"(累计位移 {final_shift:.1f}%), 建议留意地面摩擦或检查履带毛发."
                        )

                turn_diagnostics = {
                    "direction": direction_cn,
                    "initial_shift_pct": signed1,
                    "retried": retried,
                    "retry_rx": retry_rx,
                    "final_shift_pct": final_shift,
                    "est_yaw_deg": round(final_shift * 0.85, 1),
                    "resistance_warning": warning,
                }

            g, p, sharp = self._encode_single(bgr)
            thumb = encode_thumbnail_jpeg(bgr) if sharp >= mem.min_sharpness else None
            ing = mem.ingest_stream_frame(
                g,
                p,
                source=snap_meta.get("saved_path") or f"{session_id}:step",
                session=session_id,
                zone_hint=zone_hint,
                timestamp=_now_iso(),
                dt_sec=dur_f,
                action_ly=ly_f,
                action_rx=rx_f,
                sharpness=sharp,
                allow_new_nodes=True,
                allow_attach_appearance=True,
                thumb_jpeg=thumb,
            )
            if stalled and prev_node and mem.current_node_id and prev_node != mem.current_node_id:
                mem.set_edge_blocked(prev_node, mem.current_node_id, True)
        except Exception:
            try:
                self.body.stop()
            except Exception:
                pass
            raise
        finally:
            mem.new_node_hysteresis = prev_hyst
            mem.save(self.config.store_dir)

        return {
            "ok": True,
            "undocked": undocked,
            "action": {"ly": ly_f, "rx": rx_f, "duration": dur_f},
            "possible_stall": stalled,
            "visual_change_mad": mv.get("visual_change_mad"),
            "turn_diagnostics": turn_diagnostics,
            "event": ing["event"],
            "sharpness": round(sharp, 2),
            "snapshot": snap_meta,
            "query": ing["query"],
            "hud": ing["hud"],
        }

    # --- Closed-loop bounded exploration ---

    def explore(
        self,
        max_steps: int | None = None,
        step_duration: float | None = None,
        zone_hint: str = "explore",
        strategy: str = "auto",
        record: bool = False,
        wake: bool = False,
        snapshot_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Execute a bounded safe look -> localize -> move -> look -> map closed loop."""
        if strategy not in ("auto", "pan_right", "pan_left"):
            raise ValueError("strategy must be one of: auto, pan_right, pan_left")
        steps_cap = self.config.explore_max_steps_default if max_steps is None else int(max_steps)
        if steps_cap < 1 or steps_cap > self.config.explore_max_steps_hard:
            raise ValueError(f"max_steps must be in [1, {self.config.explore_max_steps_hard}]")
        dur = self.config.explore_step_duration_sec if step_duration is None else float(step_duration)

        mem = self.load_memory(create_if_missing=True)
        forb = mem.resolve_forbidden_zone(zone_hint)
        if forb is not None:
            raise ValueError(
                f"Refused to explore forbidden zone '{forb['display_name']}' ({forb['zone']}): {forb['forbidden_reason']}"
            )
        mem.reset_session()
        prev_hyst = mem.new_node_hysteresis
        mem.new_node_hysteresis = 1
        session_id = f"explore-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        snap_root = Path(snapshot_dir) if snapshot_dir is not None else None
        if snap_root is not None:
            snap_root.mkdir(parents=True, exist_ok=True)

        recording_started = False
        episode_info: dict[str, Any] | None = None
        trace: list[dict[str, Any]] = []
        created_nodes: list[str] = []
        consecutive_stalls = 0
        turn_sign = 1.0
        stop_reason = "max_steps_reached"
        undocked = False

        try:
            st_pre = self.body.ensure_running(connect=True) if hasattr(self.body, "ensure_running") else self.body.status()
            if not st_pre.get("awake", False):
                if not wake:
                    raise BodyClientError(
                        "Robot is currently asleep (awake=false). Pass --wake explicitly to wake before exploring."
                    )
                self.body.wake()
                st_pre = self.body.status()

            if record:
                ep_dir = self.config.data_root / "episodes" / f"ep-{datetime.now().strftime('%Y%m%d-%H%M%S')}-explore"
                episode_info = self.body.record_start(
                    episode_dir=ep_dir,
                    tag="explore",
                    notes=f"brain explore zone={zone_hint}",
                    audio=True,
                    max_duration_sec=max(60, int(steps_cap * (dur + 5)) + 30),
                )
                recording_started = True

            if int(st_pre.get("charge", 0)) > 0:
                self.body.undock(settle_sec=1.2)
                undocked = True

            out0 = (snap_root / "step_00.jpg") if snap_root else None
            bgr0, meta0 = self.body.snapshot(output_path=out0, fresh=True, wake=wake)
            g0, p0, sharp0 = self._encode_single(bgr0)
            thumb0 = encode_thumbnail_jpeg(bgr0) if sharp0 >= mem.min_sharpness else None
            init_step = mem.ingest_stream_frame(
                g0,
                p0,
                source=str(out0) if out0 else f"{session_id}:step00",
                session=session_id,
                zone_hint=zone_hint,
                timestamp=_now_iso(),
                dt_sec=1.0 if undocked else 0.0,
                action_ly=0.25 if undocked else 0.0,
                sharpness=sharp0,
                allow_new_nodes=True,
                allow_attach_appearance=True,
                thumb_jpeg=thumb0,
            )
            if init_step["event"] == "created_origin" or init_step["event"].startswith("created_node:"):
                created_nodes.append(init_step["query"]["best_node"])
            trace.append(
                {
                    "step": 0,
                    "action": None,
                    "event": init_step["event"],
                    "node": mem.current_node_id,
                    "sharpness": round(sharp0, 2),
                    "low_light": meta0["low_light"],
                    "snapshot": meta0["saved_path"],
                }
            )
            mem.save(self.config.store_dir)

            same_node_streak = 0
            for step_idx in range(1, steps_cap + 1):
                prev_node = mem.current_node_id
                if strategy in ("pan_right", "pan_left"):
                    used_ly = 0.0
                    used_rx = self.config.explore_turn_speed if strategy == "pan_right" else -self.config.explore_turn_speed
                    used_dur = max(0.5, dur)
                    mv = self.body.move(ly=used_ly, rx=used_rx, duration=used_dur, detect_stall=True)
                    stalled = bool(mv.get("possible_stall", False))
                elif consecutive_stalls > 0:
                    ly = self.config.explore_backup_speed
                    rx = 0.0
                    move_dur = min(self.config.explore_backup_duration_sec, self.config.max_backward_duration_sec)
                    mv_back = self.body.move(ly=ly, rx=rx, duration=move_dur, detect_stall=True)
                    turn_rx = turn_sign * self.config.explore_turn_speed
                    turn_sign = -turn_sign
                    mv = self.body.move(ly=0.0, rx=turn_rx, duration=self.config.explore_turn_duration_sec, detect_stall=True)
                    used_ly, used_rx, used_dur = ly, turn_rx, move_dur + self.config.explore_turn_duration_sec
                    stalled = bool(mv_back.get("possible_stall")) and bool(mv.get("possible_stall"))
                elif same_node_streak >= 1:
                    used_ly = 0.0
                    used_rx = turn_sign * self.config.explore_turn_speed
                    used_dur = max(0.5, self.config.explore_turn_duration_sec)
                    mv = self.body.move(ly=used_ly, rx=used_rx, duration=used_dur, detect_stall=True)
                    stalled = bool(mv.get("possible_stall", False))
                else:
                    used_ly = self.config.explore_forward_speed
                    used_rx = 0.0
                    used_dur = dur
                    mv = self.body.move(ly=used_ly, rx=used_rx, duration=used_dur, detect_stall=True)
                    stalled = bool(mv.get("possible_stall", False))

                out_i = (snap_root / f"step_{step_idx:02d}.jpg") if snap_root else None
                bgr_i, meta_i = self.body.snapshot(output_path=out_i, fresh=True, wake=False)
                g_i, p_i, sharp_i = self._encode_single(bgr_i)
                thumb_i = encode_thumbnail_jpeg(bgr_i) if sharp_i >= mem.min_sharpness else None
                ing = mem.ingest_stream_frame(
                    g_i,
                    p_i,
                    source=str(out_i) if out_i else f"{session_id}:step{step_idx:02d}",
                    session=session_id,
                    zone_hint=zone_hint,
                    timestamp=_now_iso(),
                    dt_sec=used_dur,
                    action_ly=used_ly,
                    action_rx=used_rx,
                    sharpness=sharp_i,
                    allow_new_nodes=True,
                    allow_attach_appearance=True,
                    thumb_jpeg=thumb_i,
                )
                ev = ing["event"]
                if ev.startswith("created_node:") or ev == "created_origin":
                    created_nodes.append(ing["query"]["best_node"])
                    same_node_streak = 0
                elif mem.current_node_id == prev_node:
                    same_node_streak += 1
                else:
                    same_node_streak = 0

                if stalled:
                    consecutive_stalls += 1
                    if prev_node and mem.current_node_id and prev_node != mem.current_node_id:
                        mem.set_edge_blocked(prev_node, mem.current_node_id, True)
                else:
                    consecutive_stalls = 0

                trace.append(
                    {
                        "step": step_idx,
                        "action": {"ly": used_ly, "rx": used_rx, "duration": round(used_dur, 2)},
                        "possible_stall": stalled,
                        "event": ev,
                        "node": mem.current_node_id,
                        "sharpness": round(sharp_i, 2),
                        "low_light": meta_i["low_light"],
                        "snapshot": meta_i["saved_path"],
                    }
                )
                mem.save(self.config.store_dir)

                if mem.current_node_id in mem.nodes and mem.is_zone_forbidden(mem.nodes[mem.current_node_id].zone):
                    stop_reason = "entered_forbidden_zone"
                    break

                if consecutive_stalls >= 3:
                    stop_reason = "aborted_repeated_stall"
                    break

        except Exception:
            try:
                self.body.stop()
            except Exception:
                pass
            raise
        finally:
            mem.new_node_hysteresis = prev_hyst
            mem.save(self.config.store_dir)
            if recording_started:
                try:
                    episode_info = self.body.record_stop()
                except Exception:
                    pass

        return {
            "ok": True,
            "session": session_id,
            "undocked": undocked,
            "stop_reason": stop_reason,
            "steps_executed": max(0, len(trace) - 1),
            "created_nodes": created_nodes,
            "current_node": mem.current_node_id,
            "current_label": mem.nodes[mem.current_node_id].label if mem.current_node_id in mem.nodes else None,
            "recording": episode_info,
            "trace": trace,
            "graph_summary": {
                "total_nodes": len(mem.nodes),
                "total_edges": len(mem.edges),
                "store_dir": str(self.config.store_dir),
            },
        }

    # --- Advisory navigation (Agent retains full motion authority; map & brain provide advice only) ---

    def navigation_advice(
        self,
        target: str = "",
        *,
        live: bool = False,
        wake: bool = False,
        save_snapshot_path: Path | None = None,
    ) -> dict[str, Any]:
        """Compute current localization + route + forward-only Navigation Advice Card without moving."""
        mem = self.load_memory(create_if_missing=False)
        if target:
            forb = mem.resolve_forbidden_zone(target)
            if forb is not None:
                advice = build_navigation_advice(
                    mem,
                    target=target,
                    current_node=mem.current_node_id,
                    route={
                        "reachable": False,
                        "reason": "target_in_forbidden_zone",
                        "forbidden_zone": forb,
                    },
                )
                return {
                    "ok": True,
                    "mode": "advisory",
                    "reached": False,
                    "reason": "target_in_forbidden_zone",
                    "target": target,
                    "forbidden_zone": forb,
                    "steps_executed": 0,
                    "advice": advice,
                    "macro_topology": mem.describe_macro_topology(),
                }

        last_q: dict[str, Any] | None = None
        last_meta: dict[str, Any] | None = None
        localization_source = "cached_node"
        heading_hint = "unknown"
        cur_node = mem.current_node_id

        if live or wake or save_snapshot_path is not None:
            st = self.body.status()
            can_snap = bool(st.get("running") and st.get("connected") and not st.get("paused") and (st.get("awake") or wake))
            if can_snap or wake:
                bgr0, meta0 = self.body.snapshot(output_path=save_snapshot_path, fresh=True, wake=wake)
                g0, p0, sharp0 = self._encode_single(bgr0)
                q0 = mem.query_frame(g0, p0, top_k=5, use_temporal_prior=True, sharpness=sharp0)
                last_q = q0
                last_meta = meta0
                heading_hint = str(q0.get("heading_hint") or "unknown")
                if q0["status"] == "localized" and q0.get("best_node"):
                    cur_node = q0["best_node"]
                    mem.current_node_id = cur_node
                    mem.save(self.config.store_dir)
                    localization_source = "live_visual"
                else:
                    localization_source = "live_uncertain"

        route = mem.plan_route_to_target(cur_node, target) if target else None
        advice = build_navigation_advice(
            mem,
            target=target,
            current_node=cur_node,
            heading_hint=heading_hint,
            route=route,
        )
        return {
            "ok": True,
            "mode": "advisory",
            "localization_source": localization_source,
            "reached": bool(advice.get("arrived")),
            "reason": advice.get("reason", "advisory_ready"),
            "target": target,
            "current_node": cur_node,
            "current_label": mem.nodes[cur_node].label if cur_node in mem.nodes else None,
            "steps_executed": 0,
            "route": route,
            "advice": advice,
            "macro_topology": mem.describe_macro_topology(),
            "last_localization": last_q,
            "last_snapshot": last_meta,
        }

    def goto(
        self,
        target: str,
        max_steps: int | None = None,
        wake: bool = False,
        snapshot_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Advisory target guidance: checks forbidden zones, plans route, and returns Navigation Advice Card.

        Motion authority belongs strictly to the Agent or Skydive; this method never drives the robot blindly.
        """
        _ = max_steps  # retained in signature for CLI backward compatibility; advisory mode executes 0 blind moves
        snap_path = (Path(snapshot_dir) / "goto_00.jpg") if snapshot_dir is not None else None
        return self.navigation_advice(
            target=target,
            live=True,
            wake=wake,
            save_snapshot_path=snap_path,
        )
