"""Schematic minimap projection, live pose tracking, anti-teleport, and Skydive guidance state."""

from __future__ import annotations

import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from brain.navigator import build_navigation_advice
from memory import TopologicalMemory

BRAIN_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_LAYOUT_PATH = BRAIN_ROOT / "data_example" / "memory_store" / "default" / "map_layout.json"
DEFAULT_LAYOUT_PATH = EXAMPLE_LAYOUT_PATH
FOV_DEGREES_PER_PCT = 0.75


def load_map_layout(store_dir: Path | None = None, layout_path: Path = DEFAULT_LAYOUT_PATH) -> dict[str, Any]:
    """Load base schematic layout (defaulting to data_example) and merge local store_dir/map_layout.json."""
    resolved = Path(layout_path)
    if not resolved.exists() and EXAMPLE_LAYOUT_PATH.exists():
        resolved = EXAMPLE_LAYOUT_PATH
    base: dict[str, Any] = json.loads(resolved.read_text(encoding="utf-8"))
    if store_dir is not None:
        override_path = Path(store_dir) / "map_layout.json"
        if override_path.exists():
            override = json.loads(override_path.read_text(encoding="utf-8"))
            if "view_box" in override:
                base["view_box"] = override["view_box"]
            if "dock" in override:
                base["dock"] = override["dock"]
            if "rooms" in override:
                base["rooms"] = override["rooms"]
            if "node_anchors" in override:
                merged = dict(base.get("node_anchors") or {})
                merged.update(override["node_anchors"])
                base["node_anchors"] = merged
    return base


def _circular_mean_deg(angles_deg: list[float]) -> float:
    if not angles_deg:
        return 0.0
    s = sum(math.sin(math.radians(a)) for a in angles_deg)
    c = sum(math.cos(math.radians(a)) for a in angles_deg)
    if abs(s) < 1e-6 and abs(c) < 1e-6:
        return angles_deg[0] % 360.0
    return math.degrees(math.atan2(s, c)) % 360.0


class BrainMapState:
    """Thread-safe holder of topological memory, schematic minimap pose, anti-teleport, and advice."""

    def __init__(
        self,
        store_dir: Path,
        layout_path: Path = DEFAULT_LAYOUT_PATH,
        default_goal: str = "",
    ) -> None:
        self.store_dir = Path(store_dir)
        self.layout_path = Path(layout_path)
        self._lock = threading.RLock()
        self._graph_mtime: float = 0.0
        self._store_sig: tuple[tuple[int, int] | None, ...] = ()
        self.memory: TopologicalMemory = TopologicalMemory()
        self.layout: dict[str, Any] = load_map_layout(self.store_dir, self.layout_path)
        self.goal_query: str = default_goal.strip()
        self._pending_zone_jump: tuple[str, int] | None = None
        self._last_candidates: list[dict[str, Any]] = []
        self._pose: dict[str, Any] = {
            "status": "idle",
            "reason": "waiting_for_live_frame",
            "confidence": 0.0,
            "node_id": None,
            "label": None,
            "zone": None,
            "zone_name": None,
            "heading_hint": "unknown",
            "median_dx_pct": 0.0,
            "fused_score": 0.0,
            "coherent_count": 0,
            "inference_ms": None,
            "updated_at": None,
            "transition_pending": None,
        }
        self.reload_if_changed(force=True)

    def _store_files_signature(self) -> tuple[tuple[int, int] | None, ...]:
        """Track graph.json, room_priors.json, and map_layout.json so edits hot-reload cleanly."""
        paths = (
            self.store_dir / "graph.json",
            self.store_dir / "room_priors.json",
            self.store_dir / "map_layout.json",
            self.layout_path,
        )
        sig: list[tuple[int, int] | None] = []
        for p in paths:
            try:
                st = p.stat()
                sig.append((st.st_mtime_ns, st.st_size))
            except OSError:
                sig.append(None)
        return tuple(sig)

    def reload_if_changed(self, force: bool = False) -> bool:
        """Reload persistent memory store and layout if graph, room priors, or layout changed on disk."""
        graph_file = self.store_dir / "graph.json"
        with self._lock:
            sig = self._store_files_signature()
            if not graph_file.exists():
                if force or sig != self._store_sig:
                    self.memory = TopologicalMemory()
                    self.layout = load_map_layout(self.store_dir, self.layout_path)
                    self._store_sig = sig
                    return True
                return False
            mtime = graph_file.stat().st_mtime
            if not force and sig == self._store_sig:
                return False
            self.memory = TopologicalMemory.load(self.store_dir)
            self.layout = load_map_layout(self.store_dir, self.layout_path)
            self._graph_mtime = mtime
            self._store_sig = sig
            if self._pose["node_id"] is None and self.memory.current_node_id in self.memory.nodes:
                cur = self.memory.nodes[self.memory.current_node_id]
                self._pose.update(
                    {
                        "node_id": cur.node_id,
                        "label": cur.label,
                        "zone": cur.zone,
                        "zone_name": self.memory.zone_display(cur.zone),
                    }
                )
            return True

    def _room_for_zone(self, zone: str | None) -> dict[str, Any] | None:
        if not zone:
            return None
        for r in self.layout.get("rooms", []):
            if r.get("zone") == zone and r.get("access") != "forbidden":
                return r
        for r in self.layout.get("rooms", []):
            if r.get("zone") == zone:
                return r
        return None

    def _infer_edge_heading_delta(self, src_id: str, dst_id: str) -> float:
        """Estimate rough heading adjustment from recorded edge action summary when inheriting pose."""
        if (src_id, dst_id) in self.memory.edges:
            act = (self.memory.edges[(src_id, dst_id)].action_summary or "").lower()
            if "left(" in act:
                return -25.0
            if "right(" in act:
                return 25.0
        elif (dst_id, src_id) in self.memory.edges:
            act = (self.memory.edges[(dst_id, src_id)].action_summary or "").lower()
            if "left(" in act:
                return 25.0
            if "right(" in act:
                return -25.0
        return 0.0

    def project_node(self, node_id: str | None, zone: str | None = None) -> tuple[float, float, float]:
        """Project a topological node onto schematic (x, y, base_heading_deg).

        For unanchored newly explored nodes, automatically inherits position and heading from
        anchored graph neighbors (preferring same-zone neighbors) or visually similar anchored
        candidates instead of blindly snapping to a single room-default heading.
        """
        anchors = self.layout.get("node_anchors") or {}
        if node_id and node_id in anchors:
            a = anchors[node_id]
            return float(a["x"]), float(a["y"]), float(a.get("heading_deg", 0.0))

        resolved_zone = zone
        if node_id and node_id in self.memory.nodes:
            resolved_zone = self.memory.nodes[node_id].zone
        room = self._room_for_zone(resolved_zone)

        def _clamp_to_room(x_val: float, y_val: float) -> tuple[float, float]:
            if not room:
                return round(x_val, 1), round(y_val, 1)
            rx0, ry0 = float(room["x"]) + 6.0, float(room["y"]) + 10.0
            rx1, ry1 = float(room["x"]) + float(room["w"]) - 6.0, float(room["y"]) + float(room["h"]) - 6.0
            return round(min(max(x_val, rx0), max(rx0, rx1)), 1), round(min(max(y_val, ry0), max(ry0, ry1)), 1)

        # Strategy 1: inherit from anchored topological neighbors (same-zone preferred)
        if node_id and node_id in self.memory.nodes:
            nbrs = sorted(self.memory._neighbors(node_id))
            same_zone_anc = [n for n in nbrs if n in anchors and n in self.memory.nodes and self.memory.nodes[n].zone == resolved_zone]
            any_anc = [n for n in nbrs if n in anchors]
            chosen = same_zone_anc or any_anc
            if chosen:
                xs = [float(anchors[n]["x"]) for n in chosen]
                ys = [float(anchors[n]["y"]) for n in chosen]
                hs = [
                    (float(anchors[n].get("heading_deg", 0.0)) + self._infer_edge_heading_delta(n, node_id)) % 360.0
                    for n in chosen
                ]
                cx = sum(xs) / len(xs)
                cy = sum(ys) / len(ys)
                if room and not same_zone_anc:
                    # Pull slightly toward target room interior when crossing from an adjacent room's anchor
                    anchor = room.get("anchor")
                    rcx = float(anchor[0]) if anchor else float(room["x"]) + float(room["w"]) * 0.5
                    rcy = float(anchor[1]) if anchor else float(room["y"]) + float(room["h"]) * 0.5
                    cx = 0.6 * cx + 0.4 * rcx
                    cy = 0.6 * cy + 0.4 * rcy
                fx, fy = _clamp_to_room(cx, cy)
                return fx, fy, round(_circular_mean_deg(hs), 1)

        # Strategy 2: inherit from most similar anchored live visual candidate in the same zone
        if self._last_candidates:
            for cand in self._last_candidates:
                cid = cand.get("node_id")
                if cid and cid in anchors and (not resolved_zone or cand.get("zone") == resolved_zone):
                    a = anchors[cid]
                    fx, fy = _clamp_to_room(float(a["x"]), float(a["y"]))
                    return fx, fy, float(a.get("heading_deg", 0.0))

        # Strategy 3: inherit mean heading from any anchored node in the same room
        if resolved_zone:
            room_anc = [
                anchors[nid]
                for nid in self.memory.node_order
                if nid in anchors and self.memory.nodes[nid].zone == resolved_zone
            ]
            if room_anc:
                cx = sum(float(a["x"]) for a in room_anc) / len(room_anc)
                cy = sum(float(a["y"]) for a in room_anc) / len(room_anc)
                ch = _circular_mean_deg([float(a.get("heading_deg", 0.0)) for a in room_anc])
                fx, fy = _clamp_to_room(cx, cy)
                return fx, fy, round(ch, 1)

        # Strategy 4: room center fallback for brand-new unmapped room
        if room:
            anchor = room.get("anchor")
            cx = float(anchor[0]) if anchor else float(room["x"]) + float(room["w"]) * 0.5
            cy = float(anchor[1]) if anchor else float(room["y"]) + float(room["h"]) * 0.5
            heading = float(room.get("default_heading_deg", 0.0))
            if node_id:
                seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(node_id))
                angle = (seed % 360) * math.pi / 180.0
                rx = max(2.0, float(room["w"]) * 0.16)
                ry = max(2.0, float(room["h"]) * 0.16)
                cx, cy = _clamp_to_room(cx + math.cos(angle) * rx, cy + math.sin(angle) * ry)
            return round(cx, 1), round(cy, 1), heading

        dock = self.layout.get("dock") or {"x": 18.0, "y": 58.0}
        return float(dock["x"]), float(dock["y"]), 0.0

    def update_live_query(
        self,
        query_res: dict[str, Any],
        inference_ms: float | None = None,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        """Apply a live visual localization result with 2-frame cross-room anti-teleport protection."""
        with self._lock:
            status = str(query_res.get("status") or "uncertain")
            best_node = query_res.get("best_node")
            self._last_candidates = list(query_res.get("candidates") or [])

            if best_node in self.memory.nodes:
                node = self.memory.nodes[best_node]
                zone = node.zone
                label = node.label
            else:
                zone = query_res.get("best_zone")
                label = query_res.get("best_label")

            prev_status = self._pose.get("status")
            prev_zone = self._pose.get("zone")
            now_iso = datetime.now().astimezone().isoformat(timespec="seconds")

            # Cross-room 2-frame anti-teleport guard (prevents single-frame occlusion jump)
            if (
                not force
                and status == "localized"
                and prev_status == "localized"
                and prev_zone
                and zone
                and zone != prev_zone
            ):
                if self._pending_zone_jump is not None and self._pending_zone_jump[0] == zone:
                    self._pending_zone_jump = None
                else:
                    self._pending_zone_jump = (zone, 1)
                    self._pose["transition_pending"] = zone
                    self._pose["inference_ms"] = round(float(inference_ms), 1) if inference_ms is not None else self._pose.get("inference_ms")
                    self._pose["updated_at"] = now_iso
                    return self.snapshot()
            else:
                if status == "localized" or force:
                    self._pending_zone_jump = None

            if status == "localized" and best_node in self.memory.nodes:
                self.memory.current_node_id = best_node

            self._pose = {
                "status": status,
                "reason": str(query_res.get("reason") or ""),
                "confidence": round(float(query_res.get("confidence", 0.0)), 3),
                "node_id": best_node if status == "localized" else (self.memory.current_node_id or best_node),
                "label": label if status == "localized" else (
                    self.memory.nodes[self.memory.current_node_id].label
                    if self.memory.current_node_id in self.memory.nodes
                    else label
                ),
                "zone": zone if status == "localized" else (
                    self.memory.nodes[self.memory.current_node_id].zone
                    if self.memory.current_node_id in self.memory.nodes
                    else zone
                ),
                "zone_name": self.memory.zone_display(
                    zone if status == "localized" else (
                        self.memory.nodes[self.memory.current_node_id].zone
                        if self.memory.current_node_id in self.memory.nodes
                        else zone
                    )
                ),
                "heading_hint": str(query_res.get("heading_hint") or "unknown"),
                "median_dx_pct": round(float(query_res.get("median_dx_pct", 0.0)), 2),
                "fused_score": round(float(query_res.get("fused_score", 0.0)), 4),
                "coherent_count": int(query_res.get("coherent_count", 0)),
                "inference_ms": round(float(inference_ms), 1) if inference_ms is not None else None,
                "updated_at": now_iso,
                "transition_pending": None,
            }
            return self.snapshot()

    def set_runtime_state(self, status: str, reason: str = "") -> None:
        """Update non-localized runtime state (e.g. sleeping/disconnected) without erasing last node."""
        with self._lock:
            self._pose["status"] = status
            self._pose["reason"] = reason

    def update_docked_pose(self) -> dict[str, Any]:
        """Snap reference pose to the known charging dock anchor while charge > 0."""
        with self._lock:
            self.reload_if_changed()
            self._pending_zone_jump = None
            dock = self.layout.get("dock") or {}
            nid = dock.get("node_id")
            zone = str(dock.get("zone") or "living_room")
            label = str(dock.get("label") or "充电座")
            if nid in self.memory.nodes:
                self.memory.current_node_id = nid
                zone = self.memory.nodes[nid].zone
                label = self.memory.nodes[nid].label
            self._pose = {
                "status": "localized",
                "reason": "charging_on_dock",
                "confidence": 1.0,
                "node_id": nid,
                "label": label,
                "zone": zone,
                "zone_name": self.memory.zone_display(zone),
                "heading_hint": "docked",
                "median_dx_pct": 0.0,
                "fused_score": 1.0,
                "coherent_count": 0,
                "inference_ms": 0.0,
                "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "transition_pending": None,
            }
            return self.snapshot()

    def set_goal(self, target: str) -> dict[str, Any]:
        """Set or clear the minimap navigation guide target, rejecting forbidden zones."""
        q = (target or "").strip()
        with self._lock:
            self.reload_if_changed()
            if not q:
                self.goal_query = ""
                return {"ok": True, "cleared": True, "map": self.snapshot()}
            forb = self.memory.resolve_forbidden_zone(q)
            if forb is not None:
                return {
                    "ok": False,
                    "error": f"目标位于禁止区 ({forb['display_name']}): {forb['forbidden_reason']}",
                    "reason": "target_in_forbidden_zone",
                    "forbidden_zone": forb,
                }
            start_node = self._pose.get("node_id") or self.memory.current_node_id or (
                self.memory.node_order[0] if self.memory.node_order else None
            )
            plan = self.memory.plan_route_to_target(start_node, q)
            if plan.get("reason") == "target_in_forbidden_zone":
                forb = plan.get("forbidden_zone") or {}
                return {
                    "ok": False,
                    "error": f"目标位于禁止区 ({forb.get('display_name', q)})",
                    "reason": "target_in_forbidden_zone",
                    "forbidden_zone": forb,
                }
            if not plan.get("matched_targets"):
                return {
                    "ok": False,
                    "error": f"记忆库中未找到目标: {q}",
                    "reason": "target_not_found",
                }
            self.goal_query = q
            return {"ok": True, "plan": plan, "map": self.snapshot()}

    def update_node_label(
        self,
        node_id: str,
        label: str | None = None,
        zone: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Rename a topological node and persist to graph.json."""
        with self._lock:
            self.reload_if_changed()
            if node_id not in self.memory.nodes:
                return {"ok": False, "error": f"未找到节点 {node_id}", "reason": "node_not_found"}
            if zone is not None and self.memory.is_zone_forbidden(zone):
                return {
                    "ok": False,
                    "error": f"禁止将已建图节点归类到禁止区: {zone}",
                    "reason": "zone_is_forbidden",
                }
            node = self.memory.nodes[node_id]
            if label is not None and label.strip():
                node.label = label.strip()
            if zone is not None and zone.strip():
                node.zone = zone.strip()
            if notes is not None:
                node.notes = notes.strip()
            self.memory.save(self.store_dir)
            graph_file = self.store_dir / "graph.json"
            if graph_file.exists():
                self._graph_mtime = graph_file.stat().st_mtime
            self._store_sig = self._store_files_signature()
            if self._pose.get("node_id") == node_id:
                self._pose["label"] = node.label
                self._pose["zone"] = node.zone
                self._pose["zone_name"] = self.memory.zone_display(node.zone)
            return {
                "ok": True,
                "node": {
                    "node_id": node.node_id,
                    "label": node.label,
                    "zone": node.zone,
                    "zone_name": self.memory.zone_display(node.zone),
                    "notes": node.notes,
                },
                "map": self.snapshot(),
            }

    def snapshot(self) -> dict[str, Any]:
        """Build compact JSON payload for the web minimap, Skydive prompt, and management drawer."""
        with self._lock:
            self.reload_if_changed()
            nid = self._pose.get("node_id") or self.memory.current_node_id
            zone = self._pose.get("zone")
            if self._pose.get("reason") == "charging_on_dock" and self.layout.get("dock"):
                dock = self.layout["dock"]
                x = float(dock.get("x", 18.0))
                y = float(dock.get("y", 58.0))
                base_heading = float(dock.get("heading_deg", 90.0))
            else:
                if nid in self.memory.nodes:
                    zone = self.memory.nodes[nid].zone
                x, y, base_heading = self.project_node(nid, zone)
            # In SVG top-down screen space (+x right, +y down), turning LEFT (dx > 0) is counter-clockwise (-angle).
            dx_pct = float(self._pose.get("median_dx_pct") or 0.0)
            heading_deg = round((base_heading - dx_pct * FOV_DEGREES_PER_PCT) % 360.0, 1)

            zone_counts: dict[str, int] = {}
            nodes_out: list[dict[str, Any]] = []
            for cur_id in self.memory.node_order:
                n = self.memory.nodes[cur_id]
                zone_counts[n.zone] = zone_counts.get(n.zone, 0) + 1
                nx, ny, nh = self.project_node(cur_id, n.zone)
                nodes_out.append(
                    {
                        "node_id": n.node_id,
                        "label": n.label,
                        "zone": n.zone,
                        "zone_name": self.memory.zone_display(n.zone),
                        "visit_count": n.visit_count,
                        "notes": n.notes,
                        "x": nx,
                        "y": ny,
                        "heading_deg": nh,
                    }
                )

            rooms_out = []
            for r in self.layout.get("rooms", []):
                rc = dict(r)
                rz = rc.get("zone")
                if rz and self.memory.is_zone_forbidden(rz):
                    rc["access"] = "forbidden"
                elif rc.get("access") == "unmapped" and zone_counts.get(str(rz), 0) > 0:
                    rc["access"] = "allowed"
                rc["node_count"] = zone_counts.get(str(rz), 0)
                rooms_out.append(rc)

            plan: dict[str, Any] | None = None
            pts: list[list[float]] = []
            goal_out: dict[str, Any] = {
                "active": False,
                "target_query": "",
                "target_node_id": None,
                "target_label": None,
                "short_label": "",
                "reachable": False,
                "hops": None,
                "room_path": [],
                "path_points": [],
            }
            if self.goal_query:
                plan = self.memory.plan_route_to_target(nid, self.goal_query)
                for step_nid in plan.get("path") or []:
                    px, py, _ = self.project_node(step_nid)
                    if not pts or abs(pts[-1][0] - px) > 0.5 or abs(pts[-1][1] - py) > 0.5:
                        pts.append([px, py])
                resolved_room_zone = self.memory.resolve_allowed_zone(self.goal_query)
                g_label = plan.get("goal_label") or self.goal_query
                if resolved_room_zone is not None:
                    short_goal = self.memory.zone_display(resolved_room_zone) or self.goal_query
                else:
                    short_goal = g_label.split("-", 1)[-1] if "-" in g_label else g_label
                    if "充电座" in short_goal:
                        short_goal = "充电座"
                goal_out = {
                    "active": True,
                    "target_query": self.goal_query,
                    "target_node_id": plan.get("goal_node"),
                    "target_label": g_label,
                    "short_label": short_goal,
                    "reachable": bool(plan.get("reachable")),
                    "reason": plan.get("reason", ""),
                    "hops": plan.get("hops"),
                    "room_path": list(plan.get("room_path") or []),
                    "path_points": pts,
                }

            # Choose first waypoint clearly ahead of current (x, y) for stable directional advice
            next_wp: tuple[float, float] | None = None
            for px, py in pts:
                if math.hypot(px - x, py - y) >= 6.0:
                    next_wp = (px, py)
                    break
            if next_wp is None and len(pts) >= 2:
                next_wp = (pts[1][0], pts[1][1])

            advice = build_navigation_advice(
                self.memory,
                target=self.goal_query,
                current_node=nid,
                heading_hint=str(self._pose.get("heading_hint") or "unknown"),
                current_xyh=(x, y, heading_deg),
                next_waypoint_xy=next_wp,
                route=plan,
            )

            # Quick whole-room destinations (shown first in goal dropdown) + specific landmarks below
            quick_room_targets: list[dict[str, str]] = []
            for z_key in self.memory.room_priors.keys():
                if zone_counts.get(z_key, 0) > 0 and not self.memory.is_zone_forbidden(z_key):
                    disp = self.memory.zone_display(z_key) or z_key
                    quick_room_targets.append({"query": disp, "label": f"整间房: {disp}", "zone": z_key})
            dock = self.layout.get("dock") or {}
            if dock.get("node_id") in self.memory.nodes:
                dock_zone = str(dock.get("zone") or "living_room")
                dock_zone_disp = self.memory.zone_display(dock_zone) or ""
                dock_lbl = f"快捷: {dock_zone_disp}充电座" if dock_zone_disp else "快捷: 充电座"
                quick_room_targets.append({"query": "充电座", "label": dock_lbl, "zone": dock_zone})

            named_targets = []
            seen_labels: set[str] = set()
            for n in nodes_out:
                if self.memory.is_zone_forbidden(n["zone"]):
                    continue
                if n["label"] != f"{n['zone_name']}-{n['node_id']}" and n["label"] not in seen_labels:
                    seen_labels.add(n["label"])
                    named_targets.append({"node_id": n["node_id"], "label": n["label"], "zone": n["zone"]})

            return {
                "ok": True,
                "layout": {
                    "view_box": self.layout.get("view_box", [0, 0, 200, 104]),
                    "dock": self.layout.get("dock"),
                    "rooms": rooms_out,
                },
                "pose": {
                    "status": self._pose["status"],
                    "reason": self._pose["reason"],
                    "confidence": self._pose["confidence"],
                    "node_id": nid,
                    "label": self.memory.nodes[nid].label if nid in self.memory.nodes else self._pose.get("label"),
                    "zone": zone,
                    "zone_name": self.memory.zone_display(zone) if zone else self._pose.get("zone_name"),
                    "x": x,
                    "y": y,
                    "heading_deg": heading_deg,
                    "heading_hint": self._pose["heading_hint"],
                    "fused_score": self._pose["fused_score"],
                    "coherent_count": self._pose["coherent_count"],
                    "inference_ms": self._pose["inference_ms"],
                    "updated_at": self._pose["updated_at"],
                    "transition_pending": self._pose.get("transition_pending"),
                },
                "goal": goal_out,
                "advice": advice,
                "macro_topology": self.memory.describe_macro_topology(),
                "summary": {
                    "total_nodes": len(self.memory.nodes),
                    "total_edges": len(self.memory.edges),
                    "forbidden_zones": self.memory.forbidden_zones(),
                    "quick_room_targets": quick_room_targets,
                    "named_targets": named_targets,
                },
                "nodes": nodes_out,
                "timestamp": time.time(),
            }
