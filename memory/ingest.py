"""Offline dataset and episode ingestion helpers for EBO Brain spatial memory."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .spatial_memory import (
    DinoSpatialEncoder,
    TopologicalMemory,
    compute_sharpness,
    encode_thumbnail_jpeg,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_bgr_image(path: Path) -> np.ndarray:
    """Read an image from any Unicode path into a BGR numpy array."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    return bgr


def decode_jpeg_bytes(raw: bytes) -> np.ndarray:
    """Decode JPEG bytes into a BGR numpy array."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode JPEG bytes")
    return bgr


def ingest_bgr_sequence(
    memory: TopologicalMemory,
    encoder: Any,
    images_bgr: list[np.ndarray],
    sources: list[str],
    session: str,
    zone_hint: str = "explore",
    timestamps: list[str] | None = None,
    dt_secs: list[float] | None = None,
    actions: list[tuple[float, float]] | None = None,
    allow_new_nodes: bool = True,
    allow_attach_appearance: bool = False,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Encode and incrementally ingest a chronological sequence of BGR frames."""
    t0 = time.perf_counter()
    if not images_bgr:
        return {
            "session": session,
            "frames_processed": 0,
            "nodes_before": len(memory.nodes),
            "nodes_after": len(memory.nodes),
            "nodes_added": 0,
            "edges_before": len(memory.edges),
            "edges_after": len(memory.edges),
            "blur_skipped": 0,
            "elapsed_ms": 0.0,
        }

    nodes_before = len(memory.nodes)
    edges_before = len(memory.edges)
    sharpness_list = [compute_sharpness(img) for img in images_bgr]
    g_all, p_all = encoder.encode_bgr_batch(images_bgr, batch_size=batch_size, return_patches=True)
    if p_all is None:
        raise RuntimeError("Encoder returned no patch grid")

    blur_skipped = 0
    created_nodes: list[str] = []
    for i, img in enumerate(images_bgr):
        ts = timestamps[i] if timestamps is not None else f"{session}#{i:05d}"
        dt = float(dt_secs[i]) if dt_secs is not None else 0.0
        ly, rx = actions[i] if actions is not None else (0.0, 0.0)
        sharp = sharpness_list[i]
        thumb = encode_thumbnail_jpeg(img) if sharp >= memory.min_sharpness else None
        step = memory.ingest_stream_frame(
            g_all[i],
            p_all[i],
            source=sources[i],
            session=session,
            zone_hint=zone_hint,
            timestamp=ts,
            dt_sec=dt,
            action_ly=ly,
            action_rx=rx,
            sharpness=sharp,
            allow_new_nodes=allow_new_nodes,
            allow_attach_appearance=allow_attach_appearance,
            thumb_jpeg=thumb,
        )
        ev = step["event"]
        if ev == "skipped_blur":
            blur_skipped += 1
        elif ev == "created_origin" or ev.startswith("created_node:"):
            created_nodes.append(step["query"]["best_node"])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "session": session,
        "frames_processed": len(images_bgr),
        "nodes_before": nodes_before,
        "nodes_after": len(memory.nodes),
        "nodes_added": len(memory.nodes) - nodes_before,
        "created_nodes": created_nodes,
        "edges_before": edges_before,
        "edges_after": len(memory.edges),
        "edges_added": len(memory.edges) - edges_before,
        "blur_skipped": blur_skipped,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def ingest_image_dir(
    memory: TopologicalMemory,
    encoder: Any,
    directory: Path,
    zone_hint: str = "explore",
    session: str | None = None,
    manifest_split: str | None = None,
    filename_contains: str | None = None,
    stride: int = 1,
    allow_attach_appearance: bool = False,
    reset_session_before: bool = True,
) -> dict[str, Any]:
    """Ingest a chronological image folder or ACE dataset manifest into memory."""
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Image directory not found: {directory}")

    paths: list[Path] = []
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest.get("frames", []):
            split = entry.get("split", "")
            fname = entry.get("file", "")
            if manifest_split and split != manifest_split:
                continue
            if filename_contains and filename_contains not in fname:
                continue
            candidate = directory / split / "rgb" / fname if split else directory / fname
            if candidate.exists():
                paths.append(candidate)
    else:
        for p in sorted(directory.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                if filename_contains and filename_contains not in p.name:
                    continue
                paths.append(p)

    if stride > 1:
        paths = paths[::stride]

    if reset_session_before:
        memory.reset_session()

    imgs = [read_bgr_image(p) for p in paths]
    sources = [p.name for p in paths]
    dt_secs = [0.25 * max(1, stride)] * len(paths)
    return ingest_bgr_sequence(
        memory,
        encoder,
        images_bgr=imgs,
        sources=sources,
        session=session or directory.name,
        zone_hint=zone_hint,
        dt_secs=dt_secs,
        allow_attach_appearance=allow_attach_appearance,
    )


def ingest_episode(
    memory: TopologicalMemory,
    encoder: Any,
    episode_dir: Path,
    zone_hint: str = "explore",
    stride: int = 1,
    allow_attach_appearance: bool = False,
    reset_session_before: bool = True,
) -> dict[str, Any]:
    """Ingest an ebo.worldmodel.v1 episode directory (video.mp4 + optional aligned.jsonl)."""
    import av

    episode_dir = Path(episode_dir)
    video_path = episode_dir / "video.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Episode video.mp4 not found: {video_path}")

    aligned_rows: list[dict[str, Any]] = []
    aligned_path = episode_dir / "aligned.jsonl"
    if aligned_path.exists():
        with aligned_path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    aligned_rows.append(json.loads(line))

    frames_bgr: list[np.ndarray] = []
    container = av.open(str(video_path))
    try:
        for frame in container.decode(video=0):
            frames_bgr.append(frame.to_ndarray(format="bgr24"))
    finally:
        container.close()

    stride = max(1, int(stride))
    selected_idx = list(range(0, len(frames_bgr), stride))
    imgs = [frames_bgr[i] for i in selected_idx]
    sources = [f"{episode_dir.name}:f{i:04d}" for i in selected_idx]
    timestamps: list[str] = []
    dt_secs: list[float] = []
    actions: list[tuple[float, float]] = []

    prev_t_ms: float | None = None
    for idx in selected_idx:
        if idx < len(aligned_rows):
            row = aligned_rows[idx]
            t_ms = float(row.get("video_pts_ms", idx * 50.0))
            dt = 0.0 if prev_t_ms is None else max(0.0, (t_ms - prev_t_ms) / 1000.0)
            prev_t_ms = t_ms
            act = row.get("action_mean") or row.get("action_zoh") or {}
            ly = float(act.get("ly", 0.0))
            rx = float(act.get("rx", 0.0))
            timestamps.append(f"{episode_dir.name}@{t_ms:.0f}ms")
            dt_secs.append(dt)
            actions.append((ly, rx))
        else:
            timestamps.append(f"{episode_dir.name}:f{idx:04d}")
            dt_secs.append(0.05 * stride)
            actions.append((0.0, 0.0))

    if reset_session_before:
        memory.reset_session()

    return ingest_bgr_sequence(
        memory,
        encoder,
        images_bgr=imgs,
        sources=sources,
        session=episode_dir.name,
        zone_hint=zone_hint,
        timestamps=timestamps,
        dt_secs=dt_secs,
        actions=actions,
        allow_attach_appearance=allow_attach_appearance,
    )


def seed_default_home_memory(
    data_root: Path,
    store_dir: Path,
    encoder: Any | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build the initial local home spatial memory from verified real recordings in data/."""
    data_root = Path(data_root)
    store_dir = Path(store_dir)
    graph_path = store_dir / "graph.json"
    if graph_path.exists() and not force:
        raise FileExistsError(
            f"Memory store already exists at {store_dir}; pass force=True to rebuild."
        )

    enc = encoder if encoder is not None else DinoSpatialEncoder()
    store_priors = store_dir / "room_priors.json"
    mem = TopologicalMemory(room_priors_path=store_priors) if store_priors.exists() else TopologicalMemory()
    batches: list[dict[str, Any]] = []

    living_dir = data_root / "ace_samples" / "datasets" / "2026-11-27-livingroom-ac"
    if living_dir.exists():
        batches.append(
            ingest_image_dir(
                mem,
                enc,
                living_dir,
                zone_hint="living_room",
                session="2026-11-27-livingroom-ac",
                manifest_split="mapping",
                filename_contains="_map_",
                reset_session_before=True,
            )
        )

    corridor_ep = data_root / "episodes" / "ep-20261221-1408-proto"
    if corridor_ep.exists():
        batches.append(
            ingest_episode(
                mem,
                enc,
                corridor_ep,
                zone_hint="corridor",
                stride=1,
                reset_session_before=True,
            )
        )

    if not batches:
        raise FileNotFoundError(
            f"No known seed datasets found under {data_root}"
        )

    mem.save(store_dir)
    return {
        "store_dir": str(store_dir),
        "batches": batches,
        "summary": mem.describe_graph(store_dir),
    }
