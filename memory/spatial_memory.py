"""Incremental topological-semantic spatial memory for EBO SE.

Combines DINOv2-ViT-S/14 multi-region spatial GeM descriptors, dense mutual-NN
patch shift consensus verification, temporal continuity priors, explicit
unknown-area abstention, anti-poisoning appearance enrichment, and shortest-hop
return path planning.
"""

from __future__ import annotations

import json
import os
import shutil
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


BRAIN_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ROOM_PRIORS_PATH = BRAIN_ROOT / "data_example" / "memory_store" / "default" / "room_priors.json"
DEFAULT_ROOM_PRIORS_PATH = EXAMPLE_ROOM_PRIORS_PATH


def resolve_room_priors_path(
    path: Path | None = DEFAULT_ROOM_PRIORS_PATH,
    store_dir: Path | None = None,
) -> Path | None:
    """Resolve explicit path, else store_dir/room_priors.json, else data_example template."""
    if path is not None:
        p = Path(path)
        if p.exists():
            return p
    if store_dir is not None:
        store_p = Path(store_dir) / "room_priors.json"
        if store_p.exists():
            return store_p
    if path is not None and EXAMPLE_ROOM_PRIORS_PATH.exists():
        return EXAMPLE_ROOM_PRIORS_PATH
    return None
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def compute_sharpness(bgr: np.ndarray) -> float:
    """Return Laplacian variance on a normalized grayscale thumbnail."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def encode_thumbnail_jpeg(bgr: np.ndarray, max_width: int = 480, quality: int = 82) -> bytes:
    """Resize BGR image to a compact readable thumbnail and encode as JPEG bytes."""
    h, w = bgr.shape[:2]
    if w > max_width and max_width > 0:
        scale = max_width / float(w)
        bgr = cv2.resize(bgr, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode thumbnail JPEG")
    return buf.tobytes()


class DinoSpatialEncoder:
    """DINOv2-ViT-S/14 encoder producing global spatial descriptors + 8x14 patch grid."""

    def __init__(self, device: str | None = None, img_h: int = 224, img_w: int = 392) -> None:
        import warnings
        import torch

        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.img_h = img_h  # 16 * 14
        self.img_w = img_w  # 28 * 14 (16:9 aspect ratio matching EBO frames)
        self.grid_h = img_h // 14
        self.grid_w = img_w // 14
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="xFormers is not available.*")
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
        self.model.to(self.device).eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _preprocess_bgr_batch(self, images_bgr: list[np.ndarray]) -> Any:
        torch = self._torch
        tensors = []
        for bgr in images_bgr:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)
            arr = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
            tensors.append(arr)
        batch = torch.stack(tensors, dim=0).to(self.device, non_blocking=True)
        return (batch - self.mean) / self.std

    @staticmethod
    def _gem_pool(tokens: Any, p: float = 3.0, eps: float = 1e-6) -> Any:
        import torch
        import torch.nn.functional as F

        t_norm = F.normalize(tokens, dim=-1)
        mean_vec = t_norm.mean(dim=1)
        signed_p = torch.sign(t_norm) * (t_norm.abs().clamp(min=eps) ** p)
        signed_mean = signed_p.mean(dim=1)
        gem_vec = torch.sign(signed_mean) * (signed_mean.abs().clamp(min=eps) ** (1.0 / p))
        return F.normalize(0.5 * F.normalize(mean_vec, dim=-1) + 0.5 * F.normalize(gem_vec, dim=-1), dim=-1)

    def encode_bgr_batch(
        self,
        images_bgr: list[np.ndarray],
        batch_size: int = 32,
        return_patches: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        import torch
        import torch.nn.functional as F

        globals_out: list[np.ndarray] = []
        patches_out: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(images_bgr), batch_size):
                chunk = images_bgr[i : i + batch_size]
                x = self._preprocess_bgr_batch(chunk)
                feats = self.model.forward_features(x)
                cls_tok = F.normalize(feats["x_norm_clstoken"], dim=-1)
                patch_tok = F.normalize(feats["x_norm_patchtokens"], dim=-1)
                bsz = patch_tok.shape[0]
                grid = patch_tok.view(bsz, self.grid_h, self.grid_w, -1)

                parts = [cls_tok * 1.2, self._gem_pool(patch_tok) * 1.2]
                row_splits = [(0, self.grid_h // 2), (self.grid_h // 2, self.grid_h)]
                col_splits = [(0, 9), (9, 19), (19, self.grid_w)]
                for r0, r1 in row_splits:
                    for c0, c1 in col_splits:
                        region = grid[:, r0:r1, c0:c1, :].reshape(bsz, -1, grid.shape[-1])
                        parts.append(self._gem_pool(region) * 0.85)
                desc = F.normalize(torch.cat(parts, dim=-1), dim=-1)
                globals_out.append(desc.cpu().numpy().astype(np.float32))
                if return_patches:
                    pooled = F.avg_pool2d(
                        grid.permute(0, 3, 1, 2), kernel_size=2, stride=2
                    ).permute(0, 2, 3, 1)
                    pooled = F.normalize(pooled, dim=-1)
                    patches_out.append(pooled.cpu().numpy().astype(np.float16))
        g_all = np.concatenate(globals_out, axis=0)
        p_all = np.concatenate(patches_out, axis=0) if return_patches else None
        return g_all, p_all

    def encode_image_paths(
        self, paths: list[Path], batch_size: int = 32, return_patches: bool = True
    ) -> tuple[np.ndarray, np.ndarray | None, list[float]]:
        imgs = []
        sharpness = []
        for p in paths:
            data = np.fromfile(str(p), dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read image: {p}")
            imgs.append(bgr)
            sharpness.append(compute_sharpness(bgr))
        g, pt = self.encode_bgr_batch(imgs, batch_size=batch_size, return_patches=return_patches)
        return g, pt, sharpness


def verify_patch_geometry(
    q_patch: np.ndarray,
    r_patch: np.ndarray,
    sim_floor: float = 0.68,
    tol_cols: float = 2.0,
    tol_rows: float = 1.5,
) -> dict[str, float]:
    """Mutual nearest-neighbor dense patch matching with coherent 2D shift consensus."""
    h, w, d = q_patch.shape
    qf = q_patch.reshape(-1, d).astype(np.float32)
    rf = r_patch.reshape(-1, d).astype(np.float32)
    sim = qf @ rf.T
    n = sim.shape[0]

    q_best_r = np.argmax(sim, axis=1)
    q_best_s = sim[np.arange(n), q_best_r]
    r_best_q = np.argmax(sim, axis=0)

    idx = np.arange(n)
    mutual = (r_best_q[q_best_r] == idx) & (q_best_s >= sim_floor)
    mutual_idx = np.where(mutual)[0]
    if len(mutual_idx) < 4:
        return {
            "mutual_count": int(len(mutual_idx)),
            "mutual_ratio": float(len(mutual_idx) / n),
            "coherent_count": 0,
            "coherent_ratio": 0.0,
            "coherent_mean_sim": 0.0,
            "median_dx_pct": 0.0,
            "median_dy_pct": 0.0,
            "spatial_span_w": 0.0,
            "geo_score": 0.0,
        }

    q_rows = mutual_idx // w
    q_cols = mutual_idx % w
    r_matched = q_best_r[mutual_idx]
    r_rows = r_matched // w
    r_cols = r_matched % w

    dxs = (q_cols - r_cols).astype(np.float32)
    dys = (q_rows - r_rows).astype(np.float32)
    sims = q_best_s[mutual_idx]

    best_inliers = np.zeros(len(mutual_idx), dtype=bool)
    best_score = -1.0
    for k in range(len(mutual_idx)):
        mask = (np.abs(dxs - dxs[k]) <= tol_cols) & (np.abs(dys - dys[k]) <= tol_rows)
        sc = float(sims[mask].sum())
        if sc > best_score:
            best_score = sc
            best_inliers = mask

    inlier_count = int(best_inliers.sum())
    coherent_ratio = float(inlier_count / n)
    coherent_mean_sim = float(sims[best_inliers].mean()) if inlier_count > 0 else 0.0
    med_dx = float(np.median(dxs[best_inliers])) if inlier_count > 0 else 0.0
    med_dy = float(np.median(dys[best_inliers])) if inlier_count > 0 else 0.0
    span_w = (
        float((q_cols[best_inliers].max() - q_cols[best_inliers].min() + 1) / w)
        if inlier_count >= 2
        else 0.0
    )
    coverage_term = min(1.0, coherent_ratio / 0.35)
    spread_term = min(1.0, span_w / 0.50)
    geo_score = float(0.50 * coherent_mean_sim + 0.35 * coverage_term + 0.15 * spread_term)
    return {
        "mutual_count": int(len(mutual_idx)),
        "mutual_ratio": float(len(mutual_idx) / n),
        "coherent_count": inlier_count,
        "coherent_ratio": coherent_ratio,
        "coherent_mean_sim": coherent_mean_sim,
        "median_dx_pct": round(100.0 * med_dx / w, 2),
        "median_dy_pct": round(100.0 * med_dy / h, 2),
        "spatial_span_w": round(span_w, 3),
        "geo_score": round(geo_score, 4),
    }


@dataclass
class ViewPrototype:
    proto_id: str
    source: str
    session: str
    timestamp: str
    global_desc: np.ndarray
    patch_grid: np.ndarray
    sharpness: float = 0.0
    thumb_rel: str = ""
    thumb_jpeg: bytes | None = field(default=None, repr=False)


@dataclass
class PlaceNode:
    node_id: str
    label: str
    zone: str
    created_session: str
    prototypes: list[ViewPrototype] = field(default_factory=list)
    visit_count: int = 1
    last_seen: str = ""
    frontiers: list[str] = field(default_factory=list)
    notes: str = ""

    def max_global_sim(self, q_desc: np.ndarray) -> tuple[float, int]:
        sims = [float(np.dot(q_desc, p.global_desc)) for p in self.prototypes]
        best_i = int(np.argmax(sims))
        return sims[best_i], best_i


@dataclass
class DirectedEdge:
    src: str
    dst: str
    count: int = 1
    total_duration_sec: float = 0.0
    action_summary: str = ""
    blocked: bool = False
    last_verified: str = ""


class TopologicalMemory:
    """Incremental topological-semantic visual memory with temporal filtering and abstention."""

    def __init__(
        self,
        match_fused_threshold: float = 0.78,
        uncertain_fused_threshold: float = 0.68,
        min_coherent_patches: int = 15,
        new_node_sim_threshold: float = 0.84,
        new_node_hysteresis: int = 3,
        max_prototypes_per_node: int = 6,
        min_sharpness: float = 18.0,
        attach_min_fused: float = 0.84,
        attach_min_coherent: int = 25,
        loop_closure_min_fused: float = 0.82,
        loop_closure_min_coherent: int = 30,
        cross_lighting_min_fused: float = 0.72,
        cross_lighting_min_coherent: int = 24,
        cross_lighting_min_global: float = 0.66,
        cross_lighting_max_dx_pct: float = 16.0,
        room_priors_path: Path | None = DEFAULT_ROOM_PRIORS_PATH,
    ) -> None:
        self.match_fused_threshold = match_fused_threshold
        self.uncertain_fused_threshold = uncertain_fused_threshold
        self.min_coherent_patches = min_coherent_patches
        self.new_node_sim_threshold = new_node_sim_threshold
        self.new_node_hysteresis = new_node_hysteresis
        self.max_prototypes_per_node = max_prototypes_per_node
        self.min_sharpness = min_sharpness
        self.attach_min_fused = attach_min_fused
        self.attach_min_coherent = attach_min_coherent
        self.loop_closure_min_fused = loop_closure_min_fused
        self.loop_closure_min_coherent = loop_closure_min_coherent
        self.cross_lighting_min_fused = cross_lighting_min_fused
        self.cross_lighting_min_coherent = cross_lighting_min_coherent
        self.cross_lighting_min_global = cross_lighting_min_global
        self.cross_lighting_max_dx_pct = cross_lighting_max_dx_pct

        self.nodes: dict[str, PlaceNode] = {}
        self.node_order: list[str] = []
        self.edges: dict[tuple[str, str], DirectedEdge] = {}
        self.room_priors: dict[str, dict[str, Any]] = {}

        resolved_priors = resolve_room_priors_path(room_priors_path)
        if resolved_priors is not None:
            self.load_room_priors(resolved_priors)

        self.current_node_id: str | None = None
        self.novel_streak: int = 0
        self.pending_transition_sec: float = 0.0
        self.pending_actions: list[tuple[float, float]] = []
        self.store_dir: Path | None = None

    def reset_session(self) -> None:
        """Clear transient stream tracking between disconnected recording sessions."""
        self.current_node_id = None
        self.novel_streak = 0
        self.pending_transition_sec = 0.0
        self.pending_actions.clear()

    def load_room_priors(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.room_priors = dict(data.get("rooms", {}))

    def zone_display(self, zone: str | None) -> str | None:
        if not zone:
            return None
        info = self.room_priors.get(zone)
        return info["display_name"] if info and "display_name" in info else zone

    def is_zone_forbidden(self, zone: str | None) -> bool:
        if not zone:
            return False
        info = self.room_priors.get(zone)
        if info and info.get("access") == "forbidden":
            return True
        return self.resolve_forbidden_zone(zone) is not None

    def forbidden_zones(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k, v in self.room_priors.items():
            if v.get("access") == "forbidden":
                out[k] = {
                    "display_name": v.get("display_name", k),
                    "aliases": list(v.get("aliases", [])),
                    "visual_cues": list(v.get("visual_cues", [])),
                    "forbidden_reason": v.get("forbidden_reason", "用户设为禁止区"),
                }
        return out

    def resolve_allowed_zone(self, text: str | None) -> str | None:
        """Return canonical allowed zone key if text exactly matches a room key, display name, or alias."""
        if not text:
            return None
        q = text.strip().lower()
        if not q:
            return None
        for k, v in self.room_priors.items():
            if v.get("access") == "forbidden":
                continue
            tokens = [k, v.get("display_name", "")] + list(v.get("aliases", []))
            for tok in tokens:
                t = str(tok).strip().lower()
                if t and q == t:
                    return k
        return None

    def resolve_forbidden_zone(self, text: str | None) -> dict[str, Any] | None:
        """Return forbidden zone metadata if text names a forbidden room, alias, visual cue, or forbidden node."""
        if not text:
            return None
        q = text.strip().lower()
        if not q:
            return None
        # Direct node id pointing to a node in a forbidden zone
        for nid in self.node_order:
            if nid.lower() == q:
                z = self.nodes[nid].zone
                info = self.room_priors.get(z)
                if info and info.get("access") == "forbidden":
                    return {
                        "zone": z,
                        "display_name": info.get("display_name", z),
                        "forbidden_reason": info.get("forbidden_reason", "用户设为禁止区"),
                    }
        # Never block an exact allowed room name/alias (e.g. '主卧' must not substring-match '主卧卫生间')
        if self.resolve_allowed_zone(q) is not None:
            return None
        # Pass 1: exact match across all forbidden zones (so '主卧卫生间' matches master_bathroom before '卫生间')
        for k, v in self.room_priors.items():
            if v.get("access") != "forbidden":
                continue
            tokens = [k, v.get("display_name", "")] + list(v.get("aliases", [])) + list(v.get("visual_cues", []))
            for tok in tokens:
                t = str(tok).strip().lower()
                if t and q == t:
                    return {
                        "zone": k,
                        "display_name": v.get("display_name", k),
                        "forbidden_reason": v.get("forbidden_reason", "用户设为禁止区"),
                    }
        # Pass 2: longest substring token match (e.g. '去主卧卫生间' matches '主卧卫生间')
        best_match: tuple[int, dict[str, Any]] | None = None
        for k, v in self.room_priors.items():
            if v.get("access") != "forbidden":
                continue
            tokens = [k, v.get("display_name", "")] + list(v.get("aliases", [])) + list(v.get("visual_cues", []))
            for tok in tokens:
                t = str(tok).strip().lower()
                if t and t in q:
                    cand = {
                        "zone": k,
                        "display_name": v.get("display_name", k),
                        "forbidden_reason": v.get("forbidden_reason", "用户设为禁止区"),
                    }
                    if best_match is None or len(t) > best_match[0]:
                        best_match = (len(t), cand)
        return best_match[1] if best_match is not None else None

    def nearby_forbidden_for_zone(self, zone: str | None) -> list[dict[str, str]]:
        """Return forbidden rooms directly connected to the given zone."""
        if not zone:
            return []
        info = self.room_priors.get(zone) or {}
        connected = set(info.get("connected_to") or [])
        out: list[dict[str, str]] = []
        for k, v in self.room_priors.items():
            if v.get("access") != "forbidden":
                continue
            f_conn = set(v.get("connected_to") or [])
            if k in connected or zone in f_conn:
                out.append(
                    {
                        "zone": k,
                        "display_name": str(v.get("display_name", k)),
                        "forbidden_reason": str(v.get("forbidden_reason", "用户设为禁止区")),
                    }
                )
        return out

    @staticmethod
    def fuse_score(global_sim: float, geo: dict[str, float]) -> float:
        return float(0.55 * global_sim + 0.45 * geo["geo_score"])

    def _neighbors(self, node_id: str) -> set[str]:
        out = set()
        for (s, d), e in self.edges.items():
            if not e.blocked:
                if s == node_id:
                    out.add(d)
                elif d == node_id:
                    out.add(s)
        return out

    def add_node(
        self,
        global_desc: np.ndarray,
        patch_grid: np.ndarray,
        source: str,
        session: str,
        label: str = "",
        zone: str = "unknown",
        timestamp: str = "",
        sharpness: float = 100.0,
        thumb_jpeg: bytes | None = None,
        notes: str = "",
    ) -> PlaceNode:
        max_num = -1
        for existing in self.node_order:
            if existing.startswith("N") and existing[1:].isdigit():
                max_num = max(max_num, int(existing[1:]))
        idx = max(len(self.node_order), max_num + 1)
        node_id = f"N{idx:02d}"
        while node_id in self.nodes:
            idx += 1
            node_id = f"N{idx:02d}"
        if not label:
            prefix = self.zone_display(zone) or zone
            label = f"{prefix}-{node_id}"
        proto = ViewPrototype(
            proto_id=f"{node_id}_v0",
            source=source,
            session=session,
            timestamp=timestamp,
            global_desc=global_desc.astype(np.float32),
            patch_grid=patch_grid.astype(np.float16),
            sharpness=sharpness,
            thumb_jpeg=thumb_jpeg,
        )
        node = PlaceNode(
            node_id=node_id,
            label=label,
            zone=zone,
            created_session=session,
            prototypes=[proto],
            visit_count=1,
            last_seen=timestamp,
            notes=notes,
        )
        self.nodes[node_id] = node
        self.node_order.append(node_id)
        return node

    def add_edge(
        self,
        src: str,
        dst: str,
        duration_sec: float = 0.0,
        action_summary: str = "",
        timestamp: str = "",
    ) -> None:
        if src == dst or src not in self.nodes or dst not in self.nodes:
            return
        key = (src, dst)
        if key in self.edges:
            e = self.edges[key]
            e.count += 1
            e.total_duration_sec += duration_sec
            if action_summary:
                e.action_summary = action_summary
            e.blocked = False
            e.last_verified = timestamp
        else:
            self.edges[key] = DirectedEdge(
                src=src,
                dst=dst,
                count=1,
                total_duration_sec=duration_sec,
                action_summary=action_summary,
                blocked=False,
                last_verified=timestamp,
            )

    def set_edge_blocked(self, src: str, dst: str, blocked: bool = True) -> bool:
        updated = False
        for key in ((src, dst), (dst, src)):
            if key in self.edges:
                self.edges[key].blocked = blocked
                updated = True
        return updated

    def remove_edge(self, src: str, dst: str) -> bool:
        removed = False
        for key in ((src, dst), (dst, src)):
            if key in self.edges:
                del self.edges[key]
                removed = True
        return removed

    def attach_prototype(
        self,
        node_id: str,
        global_desc: np.ndarray,
        patch_grid: np.ndarray,
        source: str,
        session: str,
        timestamp: str = "",
        sharpness: float = 100.0,
        min_diversity_sim: float = 0.90,
        anchor_min_sim: float = 0.72,
        anchor_max_dx_pct: float = 12.0,
        thumb_jpeg: bytes | None = None,
    ) -> bool:
        """Attach a new appearance prototype only if anchored near v0 (prevents node creep)."""
        node = self.nodes[node_id]
        max_sim, _ = node.max_global_sim(global_desc)
        if max_sim >= min_diversity_sim or len(node.prototypes) >= self.max_prototypes_per_node:
            return False
        if node.prototypes:
            anchor = node.prototypes[0]
            anchor_sim = float(np.dot(global_desc, anchor.global_desc))
            if anchor_sim < anchor_min_sim:
                return False
            anchor_geo = verify_patch_geometry(patch_grid, anchor.patch_grid)
            if abs(anchor_geo["median_dx_pct"]) > anchor_max_dx_pct or anchor_geo["coherent_count"] < self.min_coherent_patches:
                return False
        proto = ViewPrototype(
            proto_id=f"{node_id}_v{len(node.prototypes)}",
            source=source,
            session=session,
            timestamp=timestamp,
            global_desc=global_desc.astype(np.float32),
            patch_grid=patch_grid.astype(np.float16),
            sharpness=sharpness,
            thumb_jpeg=thumb_jpeg,
        )
        node.prototypes.append(proto)
        return True

    def merge_node_into(self, src_node_id: str, dst_node_id: str) -> dict[str, Any]:
        """Absorb a duplicate node into dst_node_id, transferring unique appearance prototypes and edges."""
        if src_node_id == dst_node_id:
            raise ValueError("src_node_id and dst_node_id must differ")
        if src_node_id not in self.nodes:
            raise KeyError(f"Unknown src_node_id: {src_node_id}")
        if dst_node_id not in self.nodes:
            raise KeyError(f"Unknown dst_node_id: {dst_node_id}")

        src = self.nodes[src_node_id]
        dst = self.nodes[dst_node_id]
        added_protos = 0
        for pr in src.prototypes:
            if len(dst.prototypes) >= self.max_prototypes_per_node:
                break
            max_sim, _ = dst.max_global_sim(pr.global_desc)
            if max_sim >= 0.96:
                continue
            thumb_bytes = pr.thumb_jpeg
            if thumb_bytes is None and pr.thumb_rel and self.store_dir is not None:
                tp = self.store_dir / pr.thumb_rel
                if tp.exists():
                    thumb_bytes = tp.read_bytes()
            new_pr = ViewPrototype(
                proto_id=f"{dst.node_id}_v{len(dst.prototypes)}",
                source=pr.source,
                session=pr.session,
                timestamp=pr.timestamp,
                global_desc=pr.global_desc.astype(np.float32),
                patch_grid=pr.patch_grid.astype(np.float16),
                sharpness=pr.sharpness,
                thumb_rel="" if thumb_bytes is not None else pr.thumb_rel,
                thumb_jpeg=thumb_bytes,
            )
            dst.prototypes.append(new_pr)
            added_protos += 1

        dst.visit_count += src.visit_count
        if src.last_seen and (not dst.last_seen or src.last_seen > dst.last_seen):
            dst.last_seen = src.last_seen
        if src.notes and src.notes not in dst.notes:
            dst.notes = f"{dst.notes}; {src.notes}".strip("; ").strip()

        # Rewire all edges referencing src_node_id onto dst_node_id (dropping self-loops)
        old_edges = list(self.edges.items())
        for key, e in old_edges:
            if src_node_id not in key:
                continue
            del self.edges[key]
            new_s = dst_node_id if e.src == src_node_id else e.src
            new_d = dst_node_id if e.dst == src_node_id else e.dst
            if new_s == new_d:
                continue
            if (new_s, new_d) in self.edges:
                existing = self.edges[(new_s, new_d)]
                existing.count += e.count
                existing.total_duration_sec += e.total_duration_sec
                if e.last_verified and e.last_verified > existing.last_verified:
                    existing.last_verified = e.last_verified
            else:
                self.edges[(new_s, new_d)] = DirectedEdge(
                    src=new_s,
                    dst=new_d,
                    count=e.count,
                    total_duration_sec=e.total_duration_sec,
                    action_summary=e.action_summary,
                    blocked=e.blocked,
                    last_verified=e.last_verified,
                )

        if self.current_node_id == src_node_id:
            self.current_node_id = dst_node_id
        del self.nodes[src_node_id]
        self.node_order = [nid for nid in self.node_order if nid != src_node_id]
        return {
            "merged_from": src_node_id,
            "merged_into": dst_node_id,
            "added_prototypes": added_protos,
            "dst_prototype_count": len(dst.prototypes),
        }

    def label_node(
        self,
        node_id: str,
        zone: str | None = None,
        label: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        if node_id not in self.nodes:
            raise KeyError(f"Unknown node_id: {node_id}")
        node = self.nodes[node_id]
        old_zone = node.zone
        old_default = f"{self.zone_display(old_zone) or old_zone}-{node.node_id}"
        if zone is not None and zone.strip():
            node.zone = zone.strip()
            if label is None and (node.label == old_default or node.label.endswith(f"-{node.node_id}")):
                prefix = self.zone_display(node.zone) or node.zone
                node.label = f"{prefix}-{node.node_id}"
        if label is not None and label.strip():
            node.label = label.strip()
        if notes is not None:
            node.notes = notes.strip()
        return {
            "node_id": node.node_id,
            "label": node.label,
            "zone": node.zone,
            "zone_name": self.zone_display(node.zone),
            "notes": node.notes,
        }

    def find_nodes_by_target(self, target: str) -> list[str]:
        q = target.strip()
        if not q:
            return []
        q_low = q.lower()
        for nid in self.node_order:
            if nid.lower() == q_low:
                return [nid]
        # Exact room zone, display name, or colloquial alias match -> return all nodes in that room
        resolved_zone = self.resolve_allowed_zone(q)
        if resolved_zone is not None:
            zone_nodes = [nid for nid in self.node_order if self.nodes[nid].zone == resolved_zone]
            if zone_nodes:
                return zone_nodes
        exact_label = [
            nid
            for nid in self.node_order
            if self.nodes[nid].label.lower() == q_low
            or self.nodes[nid].zone.lower() == q_low
            or (self.zone_display(self.nodes[nid].zone) or "").lower() == q_low
        ]
        if exact_label:
            return exact_label
        fuzzy = []
        for nid in self.node_order:
            n = self.nodes[nid]
            prior = self.room_priors.get(n.zone, {})
            disp = (self.zone_display(n.zone) or "").lower()
            aliases = " ".join(str(a) for a in prior.get("aliases", [])).lower()
            cues = " ".join(str(c) for c in prior.get("visual_cues", [])).lower()
            haystack = f"{n.node_id} {n.label} {n.zone} {disp} {aliases} {n.notes} {cues}".lower()
            if q_low in haystack:
                fuzzy.append(nid)
        return fuzzy

    def plan_route_to_target(self, start: str | None, target: str) -> dict[str, Any]:
        src = start or self.current_node_id
        forb = self.resolve_forbidden_zone(target)
        if forb is not None:
            return {
                "reachable": False,
                "reason": "target_in_forbidden_zone",
                "forbidden_zone": forb,
                "start": src,
                "target": target,
                "matched_targets": [],
                "goal_node": None,
                "path": [],
                "hops": None,
                "steps": [],
            }
        candidates = self.find_nodes_by_target(target)
        if not candidates:
            return {
                "reachable": False,
                "reason": "target_not_found",
                "start": src,
                "target": target,
                "matched_targets": [],
                "goal_node": None,
                "path": [],
                "hops": None,
                "steps": [],
            }
        allowed_candidates = [nid for nid in candidates if not self.is_zone_forbidden(self.nodes[nid].zone)]
        if not allowed_candidates:
            first_z = self.nodes[candidates[0]].zone
            return {
                "reachable": False,
                "reason": "target_in_forbidden_zone",
                "forbidden_zone": self.resolve_forbidden_zone(first_z),
                "start": src,
                "target": target,
                "matched_targets": candidates,
                "goal_node": None,
                "path": [],
                "hops": None,
                "steps": [],
            }
        candidates = allowed_candidates
        if not src or src not in self.nodes:
            return {
                "reachable": False,
                "reason": "start_unknown",
                "start": src,
                "target": target,
                "matched_targets": candidates,
                "goal_node": candidates[0],
                "path": [],
                "hops": None,
                "steps": [],
            }
        best_path: list[str] = []
        best_goal: str | None = None
        for goal in candidates:
            p = self.shortest_path(src, goal)
            if p and (not best_path or len(p) < len(best_path)):
                best_path = p
                best_goal = goal
        if not best_path:
            return {
                "reachable": False,
                "reason": "no_unblocked_path",
                "start": src,
                "target": target,
                "matched_targets": candidates,
                "goal_node": candidates[0],
                "path": [],
                "hops": None,
                "steps": [],
            }
        steps = []
        for i in range(len(best_path) - 1):
            a, b = best_path[i], best_path[i + 1]
            if (a, b) in self.edges and not self.edges[(a, b)].blocked:
                e = self.edges[(a, b)]
                steps.append(
                    {
                        "src": a,
                        "src_label": self.nodes[a].label,
                        "dst": b,
                        "dst_label": self.nodes[b].label,
                        "action_summary": e.action_summary,
                        "duration_sec": round(e.total_duration_sec / max(1, e.count), 2),
                        "reverse": False,
                    }
                )
            elif (b, a) in self.edges and not self.edges[(b, a)].blocked:
                e = self.edges[(b, a)]
                steps.append(
                    {
                        "src": a,
                        "src_label": self.nodes[a].label,
                        "dst": b,
                        "dst_label": self.nodes[b].label,
                        "action_summary": f"reverse_of:{e.action_summary}",
                        "duration_sec": round(e.total_duration_sec / max(1, e.count), 2),
                        "reverse": True,
                    }
                )
        room_path: list[str] = []
        room_zones_along: list[str] = []
        for nid in best_path:
            z = self.nodes[nid].zone
            if not room_zones_along or room_zones_along[-1] != z:
                room_zones_along.append(z)
                room_path.append(self.zone_display(z) or z)

        nearby_forbidden: list[dict[str, str]] = []
        seen_forb: set[str] = set()
        for z in room_zones_along:
            for item in self.nearby_forbidden_for_zone(z):
                if item["zone"] not in seen_forb:
                    seen_forb.add(item["zone"])
                    nearby_forbidden.append(item)

        return {
            "reachable": True,
            "reason": "ok",
            "start": src,
            "target": target,
            "matched_targets": candidates,
            "goal_node": best_goal,
            "goal_label": self.nodes[best_goal].label if best_goal else None,
            "goal_zone": self.nodes[best_goal].zone if best_goal else None,
            "goal_zone_name": self.zone_display(self.nodes[best_goal].zone) if best_goal else None,
            "path": best_path,
            "path_labels": [self.nodes[n].label for n in best_path],
            "room_path": room_path,
            "room_zones": room_zones_along,
            "nearby_forbidden": nearby_forbidden,
            "hops": max(0, len(best_path) - 1),
            "steps": steps,
        }

    def describe_macro_topology(self) -> dict[str, Any]:
        """Return a concise room-level topology for Agents without dumping internal fine nodes."""
        zone_counts: dict[str, int] = {}
        for nid in self.node_order:
            z = self.nodes[nid].zone
            zone_counts[z] = zone_counts.get(z, 0) + 1

        rooms: list[dict[str, Any]] = []
        summary_parts: list[str] = []
        for z_key, info in self.room_priors.items():
            disp = str(info.get("display_name", z_key))
            access = str(info.get("access", "allowed"))
            ncount = zone_counts.get(z_key, 0)
            mapped = ncount > 0
            cues = [str(c) for c in info.get("visual_cues", [])]
            conn_keys = [str(c) for c in info.get("connected_to", [])]
            conn_names = [self.zone_display(c) or c for c in conn_keys]
            rooms.append(
                {
                    "zone": z_key,
                    "display_name": disp,
                    "access": access,
                    "mapped": mapped,
                    "node_count": ncount,
                    "aliases": list(info.get("aliases", [])),
                    "visual_cues": cues,
                    "connected_to": conn_keys,
                    "connected_names": conn_names,
                    "forbidden_reason": info.get("forbidden_reason") if access == "forbidden" else None,
                }
            )
            tag = "禁" if access == "forbidden" else ("已建图" if mapped else "待探索")
            cue_txt = "/".join(cues[:2])
            conn_txt = "、".join(conn_names)
            part = f"{disp}({tag}"
            if cue_txt:
                part += f", 特征:{cue_txt}"
            if conn_txt:
                part += f", 连:{conn_txt}"
            part += ")"
            summary_parts.append(part)

        cur_zone = self.nodes[self.current_node_id].zone if self.current_node_id in self.nodes else None
        return {
            "total_rooms": len(rooms),
            "current_zone": cur_zone,
            "current_zone_name": self.zone_display(cur_zone) if cur_zone else None,
            "rooms": rooms,
            "forbidden_zones": self.forbidden_zones(),
            "summary_text": "; ".join(summary_parts),
        }

    def describe_graph(self, store_dir: Path | None = None) -> dict[str, Any]:
        base = Path(store_dir) if store_dir is not None else self.store_dir
        nodes_out = []
        for nid in self.node_order:
            n = self.nodes[nid]
            thumbs = []
            for pr in n.prototypes:
                if pr.thumb_rel:
                    tp = (base / pr.thumb_rel) if base is not None else Path(pr.thumb_rel)
                    thumbs.append(str(tp))
            nodes_out.append(
                {
                    "node_id": n.node_id,
                    "label": n.label,
                    "zone": n.zone,
                    "zone_name": self.zone_display(n.zone),
                    "notes": n.notes,
                    "created_session": n.created_session,
                    "visit_count": n.visit_count,
                    "last_seen": n.last_seen,
                    "prototype_count": len(n.prototypes),
                    "neighbors": sorted(self._neighbors(n.node_id)),
                    "primary_thumbnail": thumbs[0] if thumbs else None,
                    "thumbnails": thumbs,
                }
            )
        edges_out = [
            {
                "src": e.src,
                "dst": e.dst,
                "count": e.count,
                "total_duration_sec": round(e.total_duration_sec, 3),
                "action_summary": e.action_summary,
                "blocked": e.blocked,
                "last_verified": e.last_verified,
            }
            for e in self.edges.values()
        ]
        return {
            "store_dir": str(base) if base is not None else None,
            "current_node_id": self.current_node_id,
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "room_priors": self.room_priors,
            "forbidden_zones": self.forbidden_zones(),
            "nodes": nodes_out,
            "edges": edges_out,
        }

    def query_frame(
        self,
        global_desc: np.ndarray,
        patch_grid: np.ndarray,
        top_k: int = 5,
        use_temporal_prior: bool = False,
        sharpness: float | None = None,
    ) -> dict[str, Any]:
        if not self.nodes:
            return {
                "status": "new_area",
                "reason": "empty_memory",
                "confidence": 0.0,
                "best_node": None,
                "best_label": None,
                "best_zone": None,
                "global_sim": 0.0,
                "geo_score": 0.0,
                "fused_score": 0.0,
                "coherent_count": 0,
                "heading_hint": "unknown",
                "median_dx_pct": 0.0,
                "candidates": [],
                "return_path": [],
            }

        if sharpness is not None and sharpness < self.min_sharpness:
            return {
                "status": "uncertain",
                "reason": "motion_blur_or_low_detail",
                "confidence": 0.0,
                "best_node": self.current_node_id,
                "best_label": self.nodes[self.current_node_id].label if self.current_node_id in self.nodes else None,
                "best_zone": self.nodes[self.current_node_id].zone if self.current_node_id in self.nodes else None,
                "global_sim": 0.0,
                "geo_score": 0.0,
                "fused_score": 0.0,
                "coherent_count": 0,
                "heading_hint": "hold_blur",
                "median_dx_pct": 0.0,
                "candidates": [],
                "return_path": self.shortest_path(self.current_node_id, self.node_order[0]) if self.current_node_id else [],
            }

        raw_scores: list[tuple[float, str, int]] = []
        for nid in self.node_order:
            sim, p_idx = self.nodes[nid].max_global_sim(global_desc)
            raw_scores.append((sim, nid, p_idx))
        raw_scores.sort(key=lambda x: x[0], reverse=True)
        shortlist = raw_scores[:top_k]

        if use_temporal_prior and self.current_node_id in self.nodes:
            in_list = {nid for _, nid, _ in shortlist}
            local_set = {self.current_node_id} | self._neighbors(self.current_node_id)
            for nid in local_set:
                if nid not in in_list:
                    sim, p_idx = self.nodes[nid].max_global_sim(global_desc)
                    shortlist.append((sim, nid, p_idx))

        verified = []
        neighbors = self._neighbors(self.current_node_id) if (use_temporal_prior and self.current_node_id) else set()
        for g_sim, nid, p_idx in shortlist:
            proto = self.nodes[nid].prototypes[p_idx]
            geo = verify_patch_geometry(patch_grid, proto.patch_grid)
            fused = self.fuse_score(g_sim, geo)
            prior_bonus = 0.0
            if use_temporal_prior and self.current_node_id:
                if nid == self.current_node_id:
                    prior_bonus = 0.03
                elif nid in neighbors:
                    prior_bonus = 0.015
            verified.append(
                {
                    "node_id": nid,
                    "label": self.nodes[nid].label,
                    "zone": self.nodes[nid].zone,
                    "proto_id": proto.proto_id,
                    "proto_source": proto.source,
                    "global_sim": round(float(g_sim), 4),
                    "geo_score": geo["geo_score"],
                    "fused_score": round(fused, 4),
                    "rank_score": round(fused + prior_bonus, 4),
                    "coherent_count": geo["coherent_count"],
                    "coherent_ratio": round(geo["coherent_ratio"], 3),
                    "median_dx_pct": geo["median_dx_pct"],
                    "spatial_span_w": geo["spatial_span_w"],
                }
            )

        verified.sort(key=lambda r: r["rank_score"], reverse=True)
        top = verified[0]
        dx = top["median_dx_pct"]
        if abs(dx) < 7.0:
            heading_hint = "aligned"
        elif dx > 0:
            heading_hint = f"turned_left_by_{abs(dx):.0f}pct_turn_right_to_align"
        else:
            heading_hint = f"turned_right_by_{abs(dx):.0f}pct_turn_left_to_align"

        if top["fused_score"] >= self.match_fused_threshold and top["coherent_count"] >= self.min_coherent_patches:
            status = "localized"
            reason = "visual_and_geometric_match"
        elif top["fused_score"] >= self.uncertain_fused_threshold and top["coherent_count"] >= max(6, self.min_coherent_patches - 4):
            status = "uncertain"
            reason = "borderline_similarity_scan_recommended"
        else:
            status = "new_area"
            reason = "below_match_gate"

        conf = float(np.clip((top["fused_score"] - 0.35) / 0.50, 0.0, 1.0))
        origin = self.node_order[0]
        return_path = self.shortest_path(top["node_id"], origin) if status == "localized" else []

        return {
            "status": status,
            "reason": reason,
            "confidence": round(conf, 3),
            "best_node": top["node_id"],
            "best_label": top["label"],
            "best_zone": top["zone"],
            "best_proto_source": top["proto_source"],
            "global_sim": top["global_sim"],
            "geo_score": top["geo_score"],
            "fused_score": top["fused_score"],
            "coherent_count": top["coherent_count"],
            "heading_hint": heading_hint,
            "median_dx_pct": dx,
            "candidates": verified[:3],
            "return_path": return_path,
        }

    def ingest_stream_frame(
        self,
        global_desc: np.ndarray,
        patch_grid: np.ndarray,
        source: str,
        session: str,
        zone_hint: str = "explore",
        timestamp: str = "",
        dt_sec: float = 0.0,
        action_ly: float = 0.0,
        action_rx: float = 0.0,
        sharpness: float = 100.0,
        allow_new_nodes: bool = True,
        allow_attach_appearance: bool = False,
        thumb_jpeg: bytes | None = None,
    ) -> dict[str, Any]:
        """Process one exploration frame, updating topological graph & HUD state."""
        self.pending_transition_sec += max(0.0, dt_sec)
        if abs(action_ly) > 1e-3 or abs(action_rx) > 1e-3:
            self.pending_actions.append((action_ly, action_rx))

        res = self.query_frame(
            global_desc,
            patch_grid,
            top_k=5,
            use_temporal_prior=True,
            sharpness=sharpness,
        )

        event = "tracked"
        if sharpness < self.min_sharpness:
            return {"query": res, "event": "skipped_blur", "hud": self.build_hud_snapshot(res)}

        if not self.nodes:
            node = self.add_node(
                global_desc,
                patch_grid,
                source=source,
                session=session,
                zone=zone_hint,
                timestamp=timestamp,
                sharpness=sharpness,
                thumb_jpeg=thumb_jpeg,
            )
            self.current_node_id = node.node_id
            self.novel_streak = 0
            self.pending_transition_sec = 0.0
            self.pending_actions.clear()
            res["status"] = "localized"
            res["best_node"] = node.node_id
            res["best_label"] = node.label
            res["best_zone"] = node.zone
            res["confidence"] = 1.0
            res["return_path"] = [node.node_id]
            return {"query": res, "event": "created_origin", "hud": self.build_hud_snapshot(res)}

        needs_new_node = False
        if res["status"] != "localized":
            needs_new_node = True
        elif (
            self.current_node_id is not None
            and res.get("best_node") is not None
            and res["best_node"] != self.current_node_id
            and res["best_node"] not in self._neighbors(self.current_node_id)
            and (
                res["fused_score"] < self.loop_closure_min_fused
                or res["coherent_count"] < self.loop_closure_min_coherent
            )
        ):
            # Stricter bar for non-local loop closures to suppress plain-wall visual aliasing.
            res["status"] = "uncertain"
            res["reason"] = "weak_nonlocal_loop_closure_rejected"
            needs_new_node = True

        # Cross-illumination same-room prototype absorption (prevents day/night node explosion)
        if needs_new_node and allow_attach_appearance and res["status"] == "uncertain" and res.get("candidates"):
            cand = res["candidates"][0]
            cand_id = cand["node_id"]
            cand_zone = cand["zone"]
            hint_zone = self.resolve_allowed_zone(zone_hint) or (
                zone_hint if zone_hint not in ("", "explore", "unknown") else None
            )
            zone_ok = hint_zone is None or hint_zone == cand_zone
            cur_zone = self.nodes[self.current_node_id].zone if self.current_node_id in self.nodes else None
            local_ok = (
                self.current_node_id is None
                or cand_id == self.current_node_id
                or cand_id in self._neighbors(self.current_node_id)
                or cur_zone == cand_zone
            )
            if (
                zone_ok
                and local_ok
                and float(cand["fused_score"]) >= self.cross_lighting_min_fused
                and int(cand["coherent_count"]) >= self.cross_lighting_min_coherent
                and float(cand["global_sim"]) >= self.cross_lighting_min_global
                and abs(float(cand["median_dx_pct"])) <= self.cross_lighting_max_dx_pct
            ):
                absorbed = self.attach_prototype(
                    cand_id,
                    global_desc,
                    patch_grid,
                    source=source,
                    session=session,
                    timestamp=timestamp,
                    sharpness=sharpness,
                    min_diversity_sim=0.92,
                    anchor_min_sim=self.cross_lighting_min_global,
                    anchor_max_dx_pct=self.cross_lighting_max_dx_pct,
                    thumb_jpeg=thumb_jpeg,
                )
                if self.current_node_id is not None and cand_id != self.current_node_id:
                    act_desc = self._summarize_actions(self.pending_actions)
                    self.add_edge(
                        self.current_node_id,
                        cand_id,
                        duration_sec=round(self.pending_transition_sec, 2),
                        action_summary=act_desc,
                        timestamp=timestamp,
                    )
                    self.pending_transition_sec = 0.0
                    self.pending_actions.clear()
                self.current_node_id = cand_id
                self.novel_streak = 0
                self.nodes[cand_id].visit_count += 1
                self.nodes[cand_id].last_seen = timestamp
                res["status"] = "localized"
                res["reason"] = "cross_lighting_appearance_absorbed"
                res["best_node"] = cand_id
                res["best_label"] = self.nodes[cand_id].label
                res["best_zone"] = cand_zone
                res["return_path"] = self.shortest_path(cand_id, self.node_order[0])
                event = f"enriched_cross_lighting:{cand_id}" if absorbed else f"matched_cross_lighting:{cand_id}"
                return {"query": res, "event": event, "hud": self.build_hud_snapshot(res)}

        if needs_new_node and allow_new_nodes:
            self.novel_streak += 1
            if self.novel_streak >= self.new_node_hysteresis:
                prev_id = self.current_node_id
                node = self.add_node(
                    global_desc,
                    patch_grid,
                    source=source,
                    session=session,
                    zone=zone_hint,
                    timestamp=timestamp,
                    sharpness=sharpness,
                    thumb_jpeg=thumb_jpeg,
                )
                act_desc = self._summarize_actions(self.pending_actions)
                if prev_id is not None:
                    self.add_edge(
                        prev_id,
                        node.node_id,
                        duration_sec=round(self.pending_transition_sec, 2),
                        action_summary=act_desc,
                        timestamp=timestamp,
                    )
                self.current_node_id = node.node_id
                self.novel_streak = 0
                self.pending_transition_sec = 0.0
                self.pending_actions.clear()
                event = f"created_node:{node.node_id}"
                res["best_node"] = node.node_id
                res["best_label"] = node.label
                res["best_zone"] = node.zone
                res["status"] = "new_node_added"
                res["return_path"] = self.shortest_path(node.node_id, self.node_order[0])
            else:
                event = f"novel_pending:{self.novel_streak}/{self.new_node_hysteresis}"
        else:
            self.novel_streak = 0
            if res["status"] == "localized":
                matched_id = res["best_node"]
                if self.current_node_id is not None and matched_id != self.current_node_id:
                    act_desc = self._summarize_actions(self.pending_actions)
                    self.add_edge(
                        self.current_node_id,
                        matched_id,
                        duration_sec=round(self.pending_transition_sec, 2),
                        action_summary=act_desc,
                        timestamp=timestamp,
                    )
                    self.pending_transition_sec = 0.0
                    self.pending_actions.clear()
                    event = f"transition:{self.current_node_id}->{matched_id}"
                self.current_node_id = matched_id
                self.nodes[matched_id].visit_count += 1
                self.nodes[matched_id].last_seen = timestamp
                if (
                    allow_attach_appearance
                    and res["fused_score"] >= self.attach_min_fused
                    and res["coherent_count"] >= self.attach_min_coherent
                ):
                    added = self.attach_prototype(
                        matched_id,
                        global_desc,
                        patch_grid,
                        source=source,
                        session=session,
                        timestamp=timestamp,
                        sharpness=sharpness,
                        thumb_jpeg=thumb_jpeg,
                    )
                    if added:
                        event = f"enriched_node:{matched_id}"

        return {"query": res, "event": event, "hud": self.build_hud_snapshot(res)}

    @staticmethod
    def _summarize_actions(actions: list[tuple[float, float]]) -> str:
        if not actions:
            return "passive_or_unknown"
        mean_ly = float(np.mean([a[0] for a in actions]))
        mean_rx = float(np.mean([a[1] for a in actions]))
        parts = []
        if mean_ly > 0.05:
            parts.append(f"forward({mean_ly:.2f})")
        elif mean_ly < -0.05:
            parts.append(f"backward({mean_ly:.2f})")
        if mean_rx < -0.05:
            parts.append(f"left({mean_rx:.2f})")
        elif mean_rx > 0.05:
            parts.append(f"right({mean_rx:.2f})")
        return "+".join(parts) if parts else f"mixed({len(actions)}f)"

    def shortest_path(self, start: str | None, goal: str | None, allow_forbidden: bool = False) -> list[str]:
        if not start or not goal or start not in self.nodes or goal not in self.nodes:
            return []
        if not allow_forbidden and self.is_zone_forbidden(self.nodes[goal].zone):
            return []
        if start == goal:
            return [start]
        adj: dict[str, list[str]] = {nid: [] for nid in self.node_order}
        for (s, d), e in self.edges.items():
            if not e.blocked:
                adj[s].append(d)
                adj[d].append(s)
        q = deque([[start]])
        seen = {start}
        while q:
            path = q.popleft()
            cur = path[-1]
            for nxt in adj.get(cur, []):
                if not allow_forbidden and self.is_zone_forbidden(self.nodes[nxt].zone):
                    continue
                if nxt == goal:
                    return path + [nxt]
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(path + [nxt])
        return []

    def build_hud_snapshot(self, query_res: dict[str, Any]) -> dict[str, Any]:
        """Compact JSON payload suitable for both Agent queries and Skydive HUD."""
        cur = self.current_node_id
        origin = self.node_order[0] if self.node_order else None
        ret_path = self.shortest_path(cur, origin) if (cur and origin) else []
        neighbors = sorted(self._neighbors(cur)) if cur else []
        cur_zone = self.nodes[cur].zone if cur in self.nodes else None
        zone_info = self.room_priors.get(cur_zone, {}) if cur_zone else {}
        return {
            "status": query_res["status"],
            "confidence": query_res["confidence"],
            "current_node": cur,
            "current_label": self.nodes[cur].label if cur in self.nodes else None,
            "current_zone": cur_zone,
            "current_zone_name": self.zone_display(cur_zone),
            "current_zone_cues": zone_info.get("visual_cues", []),
            "heading_hint": query_res["heading_hint"],
            "neighbors": [{"node_id": n, "label": self.nodes[n].label} for n in neighbors],
            "return_to_origin_path": [
                {"node_id": n, "label": self.nodes[n].label} for n in ret_path
            ],
            "hops_to_origin": max(0, len(ret_path) - 1) if ret_path else None,
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "known_room_priors": {
                k: {
                    "display_name": v.get("display_name", k),
                    "access": v.get("access", "allowed"),
                    "visual_cues": v.get("visual_cues", []),
                }
                for k, v in self.room_priors.items()
            },
            "forbidden_zones": self.forbidden_zones(),
        }

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        prev_store = self.store_dir
        thumb_dir = out_dir / "thumbnails"
        meta_nodes = []
        g_list, p_list = [], []
        idx = 0
        for nid in self.node_order:
            n = self.nodes[nid]
            proto_meta = []
            for pr in n.prototypes:
                if pr.thumb_jpeg is not None:
                    thumb_dir.mkdir(parents=True, exist_ok=True)
                    rel = f"thumbnails/{pr.proto_id}.jpg"
                    (out_dir / rel).write_bytes(pr.thumb_jpeg)
                    pr.thumb_rel = rel
                elif pr.thumb_rel and prev_store is not None and prev_store.resolve() != out_dir.resolve():
                    src_thumb = prev_store / pr.thumb_rel
                    dst_thumb = out_dir / pr.thumb_rel
                    if src_thumb.exists() and not dst_thumb.exists():
                        dst_thumb.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_thumb, dst_thumb)
                proto_meta.append(
                    {
                        "proto_id": pr.proto_id,
                        "source": pr.source,
                        "session": pr.session,
                        "timestamp": pr.timestamp,
                        "sharpness": pr.sharpness,
                        "thumb_rel": pr.thumb_rel,
                        "vec_idx": idx,
                    }
                )
                g_list.append(pr.global_desc)
                p_list.append(pr.patch_grid)
                idx += 1
            meta_nodes.append(
                {
                    "node_id": n.node_id,
                    "label": n.label,
                    "zone": n.zone,
                    "created_session": n.created_session,
                    "visit_count": n.visit_count,
                    "last_seen": n.last_seen,
                    "notes": n.notes,
                    "prototypes": proto_meta,
                }
            )
        meta_edges = [
            {
                "src": e.src,
                "dst": e.dst,
                "count": e.count,
                "total_duration_sec": round(e.total_duration_sec, 3),
                "action_summary": e.action_summary,
                "blocked": e.blocked,
                "last_verified": e.last_verified,
            }
            for e in self.edges.values()
        ]
        payload = {
            "schema": "ebo.spatial_memory.v1",
            "config": {
                "match_fused_threshold": self.match_fused_threshold,
                "uncertain_fused_threshold": self.uncertain_fused_threshold,
                "min_coherent_patches": self.min_coherent_patches,
                "new_node_sim_threshold": self.new_node_sim_threshold,
                "new_node_hysteresis": self.new_node_hysteresis,
                "attach_min_fused": self.attach_min_fused,
                "attach_min_coherent": self.attach_min_coherent,
                "loop_closure_min_fused": self.loop_closure_min_fused,
                "loop_closure_min_coherent": self.loop_closure_min_coherent,
                "cross_lighting_min_fused": self.cross_lighting_min_fused,
                "cross_lighting_min_coherent": self.cross_lighting_min_coherent,
                "cross_lighting_min_global": self.cross_lighting_min_global,
                "cross_lighting_max_dx_pct": self.cross_lighting_max_dx_pct,
            },
            "room_priors": self.room_priors,
            "current_node_id": self.current_node_id,
            "nodes": meta_nodes,
            "edges": meta_edges,
        }
        tmp_graph = out_dir / "graph.json.tmp"
        tmp_graph.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_graph, out_dir / "graph.json")
        if g_list:
            np.savez_compressed(
                out_dir / "features.npz",
                globals=np.stack(g_list, axis=0).astype(np.float16),
                patches=np.stack(p_list, axis=0).astype(np.float16),
            )
        self.store_dir = out_dir

    @classmethod
    def load(cls, in_dir: Path) -> "TopologicalMemory":
        in_dir = Path(in_dir)
        payload = json.loads((in_dir / "graph.json").read_text(encoding="utf-8"))
        cfg = payload["config"]
        mem = cls(
            match_fused_threshold=cfg["match_fused_threshold"],
            uncertain_fused_threshold=cfg["uncertain_fused_threshold"],
            min_coherent_patches=cfg["min_coherent_patches"],
            new_node_sim_threshold=cfg["new_node_sim_threshold"],
            new_node_hysteresis=cfg["new_node_hysteresis"],
            attach_min_fused=cfg.get("attach_min_fused", 0.84),
            attach_min_coherent=cfg.get("attach_min_coherent", 25),
            loop_closure_min_fused=cfg.get("loop_closure_min_fused", 0.82),
            loop_closure_min_coherent=cfg.get("loop_closure_min_coherent", 30),
            cross_lighting_min_fused=cfg.get("cross_lighting_min_fused", 0.72),
            cross_lighting_min_coherent=cfg.get("cross_lighting_min_coherent", 24),
            cross_lighting_min_global=cfg.get("cross_lighting_min_global", 0.66),
            cross_lighting_max_dx_pct=cfg.get("cross_lighting_max_dx_pct", 16.0),
            room_priors_path=None,
        )
        feat_path = in_dir / "features.npz"
        g_arr = p_arr = None
        if feat_path.exists():
            feats = np.load(feat_path)
            g_arr = feats["globals"].astype(np.float32)
            p_arr = feats["patches"].astype(np.float16)
        for nm in payload["nodes"]:
            protos = [
                ViewPrototype(
                    proto_id=pm["proto_id"],
                    source=pm["source"],
                    session=pm["session"],
                    timestamp=pm["timestamp"],
                    global_desc=g_arr[pm["vec_idx"]],
                    patch_grid=p_arr[pm["vec_idx"]],
                    sharpness=pm.get("sharpness", 100.0),
                    thumb_rel=pm.get("thumb_rel", ""),
                )
                for pm in nm["prototypes"]
            ]
            node = PlaceNode(
                node_id=nm["node_id"],
                label=nm["label"],
                zone=nm["zone"],
                created_session=nm["created_session"],
                prototypes=protos,
                visit_count=nm["visit_count"],
                last_seen=nm["last_seen"],
                notes=nm.get("notes", ""),
            )
            mem.nodes[node.node_id] = node
            mem.node_order.append(node.node_id)
        for em in payload["edges"]:
            e = DirectedEdge(**em)
            mem.edges[(e.src, e.dst)] = e
        priors = dict(payload.get("room_priors") or {})
        priors_sources: list[Path] = []
        if EXAMPLE_ROOM_PRIORS_PATH.exists():
            priors_sources.append(EXAMPLE_ROOM_PRIORS_PATH)
        store_priors_path = in_dir / "room_priors.json"
        if store_priors_path.exists():
            priors_sources.append(store_priors_path)
        for src_path in priors_sources:
            default_priors = json.loads(src_path.read_text(encoding="utf-8")).get("rooms", {})
            for k, v in default_priors.items():
                if k not in priors:
                    priors[k] = dict(v)
                else:
                    merged = dict(priors[k])
                    for field in (
                        "display_name",
                        "access",
                        "forbidden_reason",
                        "aliases",
                        "connected_to",
                        "visual_cues",
                        "spatial_traits",
                        "disambiguation_note",
                    ):
                        if field in v:
                            merged[field] = v[field]
                    priors[k] = merged
        mem.room_priors = priors
        mem.current_node_id = payload.get("current_node_id")
        mem.store_dir = in_dir
        return mem
