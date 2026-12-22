"""Unit tests for formal ebo_brain.memory spatial memory engine & ingestion (CPU-only, offline)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

BRAIN_ROOT = Path(__file__).resolve().parents[2]
if str(BRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(BRAIN_ROOT))

from memory import (
    TopologicalMemory,
    encode_thumbnail_jpeg,
    ingest_bgr_sequence,
    verify_patch_geometry,
)


def _unit_vec(rng: np.random.Generator, dim: int = 32) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _patch_grid(rng: np.random.Generator, h: int = 8, w: int = 14, d: int = 128) -> np.ndarray:
    g = rng.standard_normal((h, w, d)).astype(np.float32)
    g /= np.linalg.norm(g, axis=-1, keepdims=True)
    return g.astype(np.float16)


def _sharp_bgr(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(240, 426, 3), dtype=np.uint8)


class _FakeEncoder:
    def __init__(self, vecs: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self._vecs = vecs
        self._cursor = 0

    def encode_bgr_batch(self, images_bgr: list[np.ndarray], batch_size: int = 32, return_patches: bool = True):
        n = len(images_bgr)
        sl = self._vecs[self._cursor : self._cursor + n]
        self._cursor += n
        g = np.stack([x[0] for x in sl], axis=0)
        p = np.stack([x[1] for x in sl], axis=0) if return_patches else None
        return g, p


class TestTopologicalMemory(unittest.TestCase):
    def test_patch_geometry_accepts_coherent_shift_and_rejects_scrambled(self) -> None:
        rng = np.random.default_rng(7)
        ref = _patch_grid(rng)
        shifted = _patch_grid(rng)
        shifted[:, 2:, :] = ref[:, :-2, :]
        res_ok = verify_patch_geometry(shifted, ref)
        self.assertGreaterEqual(res_ok["coherent_count"], 60)
        self.assertGreater(res_ok["geo_score"], 0.85)
        self.assertGreater(res_ok["median_dx_pct"], 10.0)

        flat = ref.reshape(-1, ref.shape[-1]).copy()
        perm = rng.permutation(len(flat))
        scrambled = flat[perm].reshape(ref.shape)
        res_bad = verify_patch_geometry(scrambled, ref)
        self.assertLess(res_bad["coherent_count"], res_ok["coherent_count"] // 3)
        self.assertLess(res_bad["coherent_ratio"], 0.20)
        self.assertLess(res_bad["geo_score"], res_ok["geo_score"] - 0.15)

        unrelated = _patch_grid(rng)
        res_unrel = verify_patch_geometry(unrelated, ref)
        self.assertEqual(res_unrel["coherent_count"], 0)
        self.assertEqual(res_unrel["geo_score"], 0.0)

    def test_room_priors_blur_hysteresis_and_disconnected_return_path(self) -> None:
        rng = np.random.default_rng(42)
        mem = TopologicalMemory(new_node_hysteresis=3)
        self.assertEqual(mem.zone_display("living_room"), "客厅")
        self.assertEqual(mem.zone_display("corridor"), "走廊")

        g0, p0 = _unit_vec(rng), _patch_grid(rng)
        step0 = mem.ingest_stream_frame(g0, p0, source="f0", session="s1", zone_hint="living_room", sharpness=200.0)
        self.assertEqual(step0["event"], "created_origin")
        self.assertEqual(step0["hud"]["current_label"], "客厅-N00")

        g_blur, p_blur = _unit_vec(rng), _patch_grid(rng)
        blur_step = mem.ingest_stream_frame(g_blur, p_blur, source="blur", session="s1", zone_hint="corridor", sharpness=8.0)
        self.assertEqual(blur_step["event"], "skipped_blur")
        self.assertEqual(blur_step["query"]["status"], "uncertain")
        self.assertEqual(len(mem.nodes), 1)

        g1, p1 = _unit_vec(rng), _patch_grid(rng)
        st1 = mem.ingest_stream_frame(g1, p1, source="c1", session="s1", zone_hint="corridor", dt_sec=0.2, action_ly=0.3)
        self.assertEqual(st1["event"], "novel_pending:1/3")
        self.assertEqual(len(mem.nodes), 1)

        mem.ingest_stream_frame(g0, p0, source="f0b", session="s1", zone_hint="living_room")
        self.assertEqual(mem.novel_streak, 0)

        for k in range(3):
            st = mem.ingest_stream_frame(
                g1, p1, source=f"c{k}", session="s1", zone_hint="corridor", dt_sec=0.5, action_ly=0.3, action_rx=-0.2
            )
        self.assertEqual(st["event"], "created_node:N01")
        self.assertEqual(st["hud"]["current_label"], "走廊-N01")
        self.assertEqual(st["hud"]["current_zone_cues"], ["房门", "窄通道"])
        self.assertEqual(mem.shortest_path("N01", "N00"), ["N01", "N00"])
        self.assertIn("forward", mem.edges[("N00", "N01")].action_summary)

        self.assertTrue(mem.set_edge_blocked("N00", "N01", True))
        self.assertEqual(mem.shortest_path("N01", "N00"), [])

    def test_save_reload_thumbnails_labeling_and_route_planning(self) -> None:
        rng = np.random.default_rng(99)
        mem = TopologicalMemory(new_node_hysteresis=1)
        g0, p0 = _unit_vec(rng), _patch_grid(rng)
        g1, p1 = _unit_vec(rng), _patch_grid(rng)
        thumb0 = encode_thumbnail_jpeg(_sharp_bgr(1))
        thumb1 = encode_thumbnail_jpeg(_sharp_bgr(2))

        mem.ingest_stream_frame(g0, p0, source="a0", session="s1", zone_hint="explore", thumb_jpeg=thumb0)
        mem.ingest_stream_frame(g1, p1, source="b0", session="s1", zone_hint="explore", dt_sec=1.0, action_ly=0.25, thumb_jpeg=thumb1)

        labeled = mem.label_node("N00", zone="living_room", notes="电视柜正前方")
        self.assertEqual(labeled["label"], "客厅-N00")
        self.assertEqual(labeled["zone_name"], "客厅")
        mem.label_node("N01", zone="corridor", label="走廊-浴室门外")

        with tempfile.TemporaryDirectory() as td:
            save_dir = Path(td) / "mem_store"
            mem.save(save_dir)
            self.assertTrue((save_dir / "thumbnails" / "N00_v0.jpg").exists())
            self.assertTrue((save_dir / "thumbnails" / "N01_v0.jpg").exists())
            reloaded = TopologicalMemory.load(save_dir)

            self.assertEqual(len(reloaded.nodes), 2)
            self.assertEqual(len(reloaded.edges), 1)
            self.assertEqual(reloaded.nodes["N00"].notes, "电视柜正前方")
            self.assertEqual(reloaded.nodes["N01"].label, "走廊-浴室门外")

            desc = reloaded.describe_graph()
            self.assertTrue(Path(desc["nodes"][0]["primary_thumbnail"]).exists())

            # Plan route by Chinese display name and by room visual cue ("电视")
            route_cn = reloaded.plan_route_to_target("N01", "客厅")
            self.assertTrue(route_cn["reachable"])
            self.assertEqual(route_cn["path"], ["N01", "N00"])
            self.assertTrue(route_cn["steps"][0]["reverse"])

            route_cue = reloaded.plan_route_to_target("N01", "电视")
            self.assertTrue(route_cue["reachable"])
            self.assertEqual(route_cue["goal_node"], "N00")

            # Blocking edge makes route honestly unreachable
            reloaded.set_edge_blocked("N00", "N01", True)
            route_blocked = reloaded.plan_route_to_target("N01", "客厅")
            self.assertFalse(route_blocked["reachable"])
            self.assertEqual(route_blocked["reason"], "no_unblocked_path")

    def test_ingest_sequence_and_session_reset_prevents_fake_cross_session_edge(self) -> None:
        rng = np.random.default_rng(123)
        v0 = (_unit_vec(rng), _patch_grid(rng))
        v1 = (_unit_vec(rng), _patch_grid(rng))
        enc = _FakeEncoder([v0, v1])
        mem = TopologicalMemory(new_node_hysteresis=1)

        s1 = ingest_bgr_sequence(mem, enc, [_sharp_bgr(10)], ["f0"], session="day1", zone_hint="living_room")
        self.assertEqual(s1["nodes_added"], 1)
        mem.reset_session()
        s2 = ingest_bgr_sequence(mem, enc, [_sharp_bgr(20)], ["f1"], session="day2", zone_hint="corridor")
        self.assertEqual(s2["nodes_added"], 1)
        self.assertEqual(len(mem.edges), 0)

    def test_attach_prototype_rejects_large_yaw_shift_to_prevent_node_creep(self) -> None:
        rng = np.random.default_rng(55)
        mem = TopologicalMemory(new_node_hysteresis=1)
        g0, p0 = _unit_vec(rng), _patch_grid(rng)
        mem.add_node(g0, p0, source="v0", session="s1", zone="living_room")

        # Shifted by 3 columns (~21.4% > 12% anchor cap) must be rejected so node cannot creep across viewpoints
        p_shifted = _patch_grid(rng)
        p_shifted[:, 3:, :] = p0[:, :-3, :]
        orth = _unit_vec(rng)
        orth = orth - float(np.dot(orth, g0)) * g0
        orth /= np.linalg.norm(orth)
        g_near = (0.82 * g0 + np.sqrt(1.0 - 0.82**2) * orth).astype(np.float32)
        self.assertFalse(mem.attach_prototype("N00", g_near, p_shifted, source="creep", session="s1"))

        # Same viewpoint (0 shift, ~0.82 cosine sim under new lighting) is accepted
        self.assertTrue(mem.attach_prototype("N00", g_near, p0.copy(), source="night", session="s2"))

    def test_nonlocal_loop_closure_guard_remove_edge_and_priors_merge(self) -> None:
        rng = np.random.default_rng(77)
        mem = TopologicalMemory(new_node_hysteresis=1)
        self.assertEqual(mem.zone_display("bedroom"), "卧室")

        g0, p0 = _unit_vec(rng), _patch_grid(rng)
        g1, p1 = _unit_vec(rng), _patch_grid(rng)
        g2, p2 = _unit_vec(rng), _patch_grid(rng)

        mem.ingest_stream_frame(g0, p0, source="s0", session="s1", zone_hint="corridor")
        mem.ingest_stream_frame(g1, p1, source="s1", session="s1", zone_hint="corridor", dt_sec=1.0, action_ly=0.6)
        mem.ingest_stream_frame(g2, p2, source="s2", session="s1", zone_hint="bedroom", dt_sec=1.0, action_ly=0.6)
        # Current node is N02; N00 is non-local (2 hops away, not a direct neighbor).

        # Craft a weak aliasing match to N00: global_sim ~0.79, only 24 identical patches -> fused ~0.79-0.80 (< 0.82)
        orth = _unit_vec(rng)
        orth = orth - float(np.dot(orth, g0)) * g0
        orth /= np.linalg.norm(orth)
        g_weak = (0.79 * g0 + np.sqrt(1.0 - 0.79**2) * orth).astype(np.float32)
        p_weak = _patch_grid(rng)
        p_weak[:2, :12, :] = p0[:2, :12, :]  # 24 coherent patches (< 30)

        weak_step = mem.ingest_stream_frame(
            g_weak, p_weak, source="alias_wall", session="s1", zone_hint="bedroom", dt_sec=1.0, action_rx=0.5
        )
        self.assertEqual(weak_step["event"], "created_node:N03")
        self.assertNotIn(("N02", "N00"), mem.edges)

        # Craft a strong genuine non-local loop closure back to N00: global_sim ~0.86, 56 identical patches -> passes >=0.82 & >=30
        orth2 = _unit_vec(rng)
        orth2 = orth2 - float(np.dot(orth2, g0)) * g0 - float(np.dot(orth2, orth)) * orth
        orth2 /= np.linalg.norm(orth2)
        g_strong = (0.86 * g0 + np.sqrt(1.0 - 0.86**2) * orth2).astype(np.float32)
        p_strong = _patch_grid(rng)
        p_strong[4:, :, :] = p0[4:, :, :]  # 56 coherent patches disjoint from p_weak[:2, :12]
        strong_step = mem.ingest_stream_frame(
            g_strong, p_strong, source="real_loop", session="s1", zone_hint="corridor", dt_sec=1.0, action_ly=0.6
        )
        self.assertEqual(strong_step["event"], "transition:N03->N00")
        self.assertIn(("N03", "N00"), mem.edges)

        # Verify remove_edge deletes the edge cleanly
        self.assertTrue(mem.remove_edge("N03", "N00"))
        self.assertFalse(mem.remove_edge("N03", "N00"))
        self.assertNotIn(("N03", "N00"), mem.edges)

        # Verify save & load merges newly added room priors from DEFAULT_ROOM_PRIORS_PATH
        with tempfile.TemporaryDirectory() as td:
            save_dir = Path(td) / "store"
            mem.room_priors.pop("bedroom", None)
            mem.save(save_dir)
            reloaded = TopologicalMemory.load(save_dir)
            self.assertIn("bedroom", reloaded.room_priors)
            self.assertEqual(reloaded.zone_display("bedroom"), "卧室")

    def test_forbidden_zones_block_routing_and_transit(self) -> None:
        rng = np.random.default_rng(314)
        mem = TopologicalMemory(new_node_hysteresis=1)
        self.assertTrue(mem.is_zone_forbidden("kitchen"))
        self.assertTrue(mem.is_zone_forbidden("bathroom"))
        self.assertIsNotNone(mem.resolve_forbidden_zone("厨房"))
        self.assertEqual(mem.resolve_forbidden_zone("卫生间")["zone"], "bathroom")
        self.assertEqual(mem.resolve_forbidden_zone("洗手间")["zone"], "bathroom")
        self.assertIsNone(mem.resolve_forbidden_zone("卧室"))
        self.assertIsNone(mem.resolve_forbidden_zone("主卧"))
        self.assertFalse(mem.is_zone_forbidden("living_room"))

        # Regression: an allowed room ('主卧') must NEVER be blocked by an overlapping forbidden alias ('主卧卫生间')
        with tempfile.TemporaryDirectory() as td:
            custom_priors = Path(td) / "room_priors.json"
            custom_priors.write_text(
                '{"schema":"ebo.room_priors.v2","rooms":{'
                '"bedroom":{"display_name":"主卧","access":"allowed","aliases":["卧室"]},'
                '"ensuite_bath":{"display_name":"主卧卫生间","access":"forbidden","aliases":["内卫"]}'
                '}}',
                encoding="utf-8",
            )
            mem_custom = TopologicalMemory(room_priors_path=custom_priors)
            self.assertIsNone(mem_custom.resolve_forbidden_zone("主卧"))
            self.assertEqual(mem_custom.resolve_forbidden_zone("主卧卫生间")["zone"], "ensuite_bath")
            self.assertEqual(mem_custom.resolve_forbidden_zone("内卫")["zone"], "ensuite_bath")

        g0, p0 = _unit_vec(rng), _patch_grid(rng)
        g1, p1 = _unit_vec(rng), _patch_grid(rng)
        g2, p2 = _unit_vec(rng), _patch_grid(rng)
        mem.ingest_stream_frame(g0, p0, source="lr", session="s1", zone_hint="living_room")
        mem.ingest_stream_frame(g1, p1, source="bath", session="s1", zone_hint="bathroom", dt_sec=1.0, action_ly=0.5)
        mem.ingest_stream_frame(g2, p2, source="bed", session="s1", zone_hint="bedroom", dt_sec=1.0, action_ly=0.5)

        # Direct routing to forbidden rooms must be refused
        for target in ("厨房", "kitchen", "卫生间", "洗手间", "bathroom", "N01"):
            rt = mem.plan_route_to_target("N00", target)
            self.assertFalse(rt["reachable"])
            self.assertEqual(rt["reason"], "target_in_forbidden_zone")

        # Transit through a forbidden node (N00 -> N01[bathroom] -> N02[bedroom]) must be blocked
        rt_through = mem.plan_route_to_target("N00", "卧室")
        self.assertFalse(rt_through["reachable"])
        self.assertEqual(rt_through["reason"], "no_unblocked_path")

    def test_aliases_closest_entry_macro_topology_cross_lighting_and_merge(self) -> None:
        rng = np.random.default_rng(2027)
        mem = TopologicalMemory(new_node_hysteresis=1)
        g0, p0 = _unit_vec(rng), _patch_grid(rng)
        g1, p1 = _unit_vec(rng), _patch_grid(rng)
        g2, p2 = _unit_vec(rng), _patch_grid(rng)
        g3, p3 = _unit_vec(rng), _patch_grid(rng)
        mem.ingest_stream_frame(g0, p0, source="lr", session="s1", zone_hint="living_room")
        mem.ingest_stream_frame(g1, p1, source="cor", session="s1", zone_hint="corridor", dt_sec=1.0, action_ly=0.4)
        mem.ingest_stream_frame(g2, p2, source="bed_door", session="s1", zone_hint="bedroom", dt_sec=1.0, action_ly=0.4)
        mem.ingest_stream_frame(g3, p3, source="bed_inner", session="s1", zone_hint="bedroom", dt_sec=1.0, action_ly=0.4)

        # Whole-room aliases ('卧室', '主卧', '大卧室') must all pick closest entry node N02
        for alias in ("卧室", "主卧", "大卧室"):
            rt = mem.plan_route_to_target("N00", alias)
            self.assertTrue(rt["reachable"])
            self.assertEqual(rt["goal_node"], "N02")
            self.assertEqual(rt["room_path"], ["客厅", "走廊", "卧室"])

        # Macro topology contains all 6 configured sample rooms (including unmapped 书房)
        macro = mem.describe_macro_topology()
        self.assertEqual(macro["total_rooms"], 6)
        zones = {r["zone"]: r for r in macro["rooms"]}
        self.assertIn("study", zones)
        self.assertIn("bathroom", zones)
        self.assertFalse(zones["study"]["mapped"])
        self.assertTrue(zones["bedroom"]["mapped"])
        self.assertIn("书房", macro["summary_text"])

        # Cross-illumination frame matching N03 (global_sim ~0.68, 25 coherent patches -> fused ~0.767 in [0.72, 0.78))
        # falls into borderline 'uncertain' and must be absorbed into N03 rather than creating a duplicate node
        orth = _unit_vec(rng)
        orth = orth - float(np.dot(orth, g3)) * g3
        orth /= np.linalg.norm(orth)
        g_day = (0.68 * g3 + np.sqrt(1.0 - 0.68**2) * orth).astype(np.float32)
        p_day = _patch_grid(rng)
        p_day[:2, :12, :] = p3[:2, :12, :]
        p_day[2, 0, :] = p3[2, 0, :]  # 25 coherent patches -> fused ~0.767 (< 0.78, >= 0.72)
        step = mem.ingest_stream_frame(
            g_day,
            p_day,
            source="bed_inner_day",
            session="s2",
            zone_hint="bedroom",
            allow_new_nodes=True,
            allow_attach_appearance=True,
        )
        self.assertEqual(step["event"], "enriched_cross_lighting:N03")
        self.assertEqual(len(mem.nodes), 4)
        self.assertEqual(len(mem.nodes["N03"].prototypes), 2)

        # Merge N03 into N02 and verify next add_node allocates N03 (no ID collision)
        m_res = mem.merge_node_into("N03", "N02")
        self.assertEqual(m_res["merged_into"], "N02")
        self.assertNotIn("N03", mem.nodes)
        g4, p4 = _unit_vec(rng), _patch_grid(rng)
        n_new = mem.add_node(g4, p4, source="study0", session="s3", zone="study")
        self.assertNotEqual(n_new.node_id, "N02")
        self.assertEqual(n_new.node_id, "N03")

    def test_public_example_room_priors_template_is_valid_and_store_override_wins(self) -> None:
        import json as _json
        from memory.spatial_memory import EXAMPLE_ROOM_PRIORS_PATH

        self.assertTrue(EXAMPLE_ROOM_PRIORS_PATH.exists())
        self.assertIn("data_example", EXAMPLE_ROOM_PRIORS_PATH.parts)
        mem_ex = TopologicalMemory(room_priors_path=EXAMPLE_ROOM_PRIORS_PATH)
        self.assertEqual(mem_ex.zone_display("living_room"), "客厅")
        self.assertEqual(mem_ex.zone_display("bedroom"), "卧室")
        self.assertTrue(mem_ex.is_zone_forbidden("kitchen"))
        self.assertTrue(mem_ex.is_zone_forbidden("bathroom"))
        self.assertEqual(mem_ex.describe_macro_topology()["total_rooms"], 6)

        # Verify store_dir/room_priors.json overrides data_example cues cleanly on load()
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "store"
            mem_ex.save(sd)
            custom = {
                "schema": "ebo.room_priors.v2",
                "rooms": {
                    "study": {
                        "display_name": "书房",
                        "access": "allowed",
                        "aliases": ["书房", "工作室"],
                        "connected_to": ["corridor"],
                        "visual_cues": ["定制工作台"],
                    }
                },
            }
            (sd / "room_priors.json").write_text(_json.dumps(custom, ensure_ascii=False), encoding="utf-8")
            loaded = TopologicalMemory.load(sd)
            self.assertEqual(loaded.room_priors["study"]["visual_cues"], ["定制工作台"])
            self.assertIn("工作室", loaded.room_priors["study"]["aliases"])


if __name__ == "__main__":
    unittest.main()
