"""Regression tests for dispersal 9.0s max duration cap and distant-outlier member pruning."""
from __future__ import annotations

import numpy as np

from mouse_behavior.behavior.segment_clipping_common import (
    InMemoryTrackStore,
    MAX_DURATION_S_BY_BEHAVIOR,
    qualify_clip_duration,
)
from mouse_behavior.behavior.segment_clipping_group_dispersal import refine_dispersal_segments
from mouse_behavior.evaluation.exported_dataset_models import ExportedFeatures, HeuristicParameters
from mouse_behavior.evaluation.group_event_dispersal import _departure_origins, _prune_chain_outliers
from mouse_behavior.evaluation.group_event_rules import group_rule_candidates


def _det(tid: int, x: float, y: float) -> dict:
    return {
        "track_id": tid,
        "box": [x - 20.0, y - 20.0, x + 20.0, y + 20.0],
        "keypoints": [[x, y, 0.9]] * 7,
    }


def _make_dispersal_rows_with_corner_outlier(
    total_frames: int,
    *,
    fps: float = 30.0,
    include_mouse_3: bool = True,
    outlier_dropout_frame: int | None = None,
) -> list[dict]:
    """Top-right pile around (1000, 120) dispersing outward; mouse 9 far away in bottom-left (140, 880)."""
    rows: list[dict] = []
    compact_frames = int(round(1.0 * fps))
    for f in range(total_frames):
        progress = max(0.0, min(1.0, (f - compact_frames) / max(1.0, 5.5 * fps)))
        # Top-right cluster (1, 2, 3) disperses outward by ~220 px
        dets = [
            _det(1, 1000.0 - 20.0 - 220.0 * progress, 120.0 + 10.0 + 120.0 * progress),
            _det(2, 1000.0 + 20.0 + 160.0 * progress, 120.0 - 15.0 + 180.0 * progress),
        ]
        if include_mouse_3:
            dets.append(_det(3, 1000.0 + 5.0 - 120.0 * progress, 120.0 + 25.0 + 210.0 * progress))
        # Distant mouse 9 in bottom-left corner (~1150 px away from top-right pile)
        if outlier_dropout_frame is None or f != outlier_dropout_frame:
            dets.append(_det(9, 140.0 + 15.0 * np.sin(f / 15.0), 880.0 + 10.0 * np.cos(f / 15.0)))
        rows.append({"frame": f, "source_frame": f, "detections": dets})
    return rows


def test_dispersal_max_duration_is_9_seconds() -> None:
    assert MAX_DURATION_S_BY_BEHAVIOR["dispersal"] == 9.0
    fps = 30.0
    ev_ok = {"canonical_behavior": "dispersal", "behavior": "Dispersal", "start_frame": 0, "end_frame": 270, "mouse_ids": [1, 2, 3]}
    ev_over = {"canonical_behavior": "dispersal", "behavior": "Dispersal", "start_frame": 0, "end_frame": 271, "mouse_ids": [1, 2, 3]}
    assert qualify_clip_duration(ev_ok, fps)["ok"] is True
    res_over = qualify_clip_duration(ev_over, fps)
    assert res_over["ok"] is False
    assert res_over["max_duration_s"] == 9.0

    # Long 14-second dispersal episode must be cropped to <= 9.0s by refine_dispersal_segments
    rows = _make_dispersal_rows_with_corner_outlier(total_frames=420, fps=fps)
    ev = {
        "event_id": "disp_long",
        "canonical_behavior": "dispersal",
        "behavior": "Dispersal",
        "start_frame": 0,
        "end_frame": 420,
        "mouse_ids": [1, 2, 3],
    }
    refined = refine_dispersal_segments([ev], InMemoryTrackStore(rows), {"source_video": {"fps": fps}})
    assert len(refined) == 1
    dur_s = (refined[0]["end_frame"] - refined[0]["start_frame"]) / fps
    assert 5.0 < dur_s <= 9.0 + 1e-9


def test_refine_dispersal_prunes_bottom_left_outlier_from_top_right_cluster() -> None:
    fps = 30.0
    # Include a single-frame dropout of outlier mouse 9 at onset (the old bug trigger!)
    rows = _make_dispersal_rows_with_corner_outlier(total_frames=240, fps=fps, outlier_dropout_frame=5)
    ev = {
        "event_id": "disp_with_outlier",
        "canonical_behavior": "dispersal",
        "behavior": "Dispersal",
        "start_frame": 0,
        "end_frame": 240,
        "mouse_ids": [1, 2, 3, 9],
    }
    refined = refine_dispersal_segments([ev], InMemoryTrackStore(rows), {"source_video": {"fps": fps}})
    assert len(refined) == 1
    assert refined[0]["mouse_ids"] == [1, 2, 3]
    assert refined[0]["pruned_distant_mouse_ids"] == [9]

    # When only 2 top-right mice + 1 bottom-left outlier are supplied, pruning leaves <3 -> reject
    rows_2 = _make_dispersal_rows_with_corner_outlier(total_frames=240, fps=fps, include_mouse_3=False)
    ev_2 = {
        "event_id": "disp_only_two_plus_outlier",
        "canonical_behavior": "dispersal",
        "behavior": "Dispersal",
        "start_frame": 0,
        "end_frame": 240,
        "mouse_ids": [1, 2, 9],
    }
    assert refine_dispersal_segments([ev_2], InMemoryTrackStore(rows_2), {"source_video": {"fps": fps}}) == []


def test_prune_chain_outliers_keeps_connected_chain_and_excludes_disconnected_outlier() -> None:
    # Mice 0..4 form a connected elongated wall-hugging chain ("string-of-pearls" / 葫芦串)
    # with ~8 cm adjacent spacing spanning 32 cm; mouse 5 is physically disconnected (45 cm away).
    positions = np.array(
        [
            [80.0, 10.0],
            [72.0, 10.0],
            [64.0, 10.0],
            [56.0, 10.0],
            [48.0, 10.0],
            [10.0, 80.0],
        ],
        dtype=float,
    )
    kept, _ = _prune_chain_outliers(positions, [0, 1, 2, 3, 4, 5], neighbor_cm=10.0)
    assert set(kept) == {0, 1, 2, 3, 4}
    assert 5 not in kept


def test_elongated_chain_region_supported_across_dispersal_huddling_and_clustering() -> None:
    """Elongated wall-hugging chains ("葫芦串") must be treated as valid connected pile regions
    across Dispersal (including perpendicular departure), Huddling (including dropout hold and
    clipping), and Social clustering (joining one end of a chain), while disconnected outliers
    stay excluded."""
    from mouse_behavior.behavior.segment_clipping_group_clustering import refine_social_clustering_segments
    from mouse_behavior.evaluation.group_event_geometry import _inside_pile_envelope
    from mouse_behavior.visualization.behavior_packages import huddle_output_events

    fps = 10.0

    # 1. Dispersal: 4-mouse wall-hugging chain along y=10 (x=0, 8, 16, 24; span=24cm)
    #    End mouse 0 and middle mouse 1 walk PERPENDICULAR away from the wall (+y by 12 cm).
    #    Disconnected mouse 9 sits at (80, 80) and must stay excluded.
    n_frames = 75
    centers = np.zeros((n_frames, 5, 2), dtype=float)
    valid = np.ones((n_frames, 5), dtype=bool)
    for f in range(n_frames):
        p = max(0.0, min(1.0, (f - 5) / 60.0))
        centers[f, 0] = [0.0, 10.0 + 12.0 * p]       # perpendicular departure from chain end!
        centers[f, 1] = [8.0, 10.0 + 12.0 * p]       # perpendicular departure from chain middle!
        centers[f, 2] = [16.0 + 10.0 * p, 10.0 + 6.0 * p]
        centers[f, 3] = [24.0 + 12.0 * p, 10.0 + 2.0 * p]
        centers[f, 4] = [80.0, 80.0]                 # disconnected outlier
    pi, pj = zip(*[(i, j) for i in range(5) for j in range(i + 1, 5)])
    pair_i, pair_j = np.array(pi, dtype=int), np.array(pj, dtype=int)
    pair_dist = np.linalg.norm(centers[:, pair_i] - centers[:, pair_j], axis=2)
    f_disp = ExportedFeatures(
        fps=fps,
        track_ids=np.array([1, 2, 3, 4, 9], dtype=int),
        valid=valid,
        centers_cm=centers,
        speed_cm_s=np.zeros((n_frames, 5), dtype=float),
        velocity_cm_s=np.zeros((n_frames, 5, 2), dtype=float),
        pair_i=pair_i,
        pair_j=pair_j,
        pair_distance_cm=pair_dist,
        pair_closing_speed_cm_s=np.zeros_like(pair_dist),
        pair_direction_similarity=np.zeros_like(pair_dist),
        pair_nose_head_cm=np.full_like(pair_dist, np.nan),
        pair_nose_tail_cm=np.full_like(pair_dist, np.nan),
        nearest_distance_cm=np.zeros((n_frames, 5), dtype=float),
        mean_nearest_distance_cm=np.zeros(n_frames, dtype=float),
        cm_per_pixel=0.1,
        track_selection_truncated=False,
        selected_track_count=5,
        reference_body_cm=7.918,
    )
    disp_cands = [c for c in group_rule_candidates(f_disp, HeuristicParameters(), (), behaviors=("dispersal",))]
    assert any(c.target_ids == (1, 2, 3, 4) for c in disp_cands), (
        f"Expected 4-mouse elongated chain dispersal (1,2,3,4), got {[c.target_ids for c in disp_cands]}"
    )
    assert all(9 not in c.target_ids for c in disp_cands)

    # 2. Huddling: 5-mouse chain along y=10 (x=0, 6, 12, 18, 24; span=24cm, edge is 12cm from centroid > 10cm)
    #    Edge mouse 4 drops out briefly at frames 25..34; must stay inside connected pile envelope
    #    and survive huddle_output_events clipping.
    c_hud = np.tile(np.array([[0.0, 10.0], [6.0, 10.0], [12.0, 10.0], [18.0, 10.0], [24.0, 10.0]]), (10, 1, 1))
    obs_hud = np.ones((10, 5), dtype=bool)
    assert _inside_pile_envelope(c_hud, obs_hud, 0, 4, neighbor_cm=10.0) is True
    # Far outlier at x=60 must still be rejected by _inside_pile_envelope
    c_hud_far = c_hud.copy()
    c_hud_far[:, 4] = [60.0, 10.0]
    assert _inside_pile_envelope(c_hud_far, obs_hud, 0, 4, neighbor_cm=10.0) is False

    hud_rows = []
    for f in range(80):
        dets = [
            {"track_id": i + 1, "box": [i * 60.0, 80.0, i * 60.0 + 70.0, 120.0]}
            for i in range(5)
        ]
        if 25 <= f < 30:
            dets = dets[:4]  # edge mouse 5 briefly occluded
        hud_rows.append({"frame": f, "source_frame": f, "detections": dets})
    hud_ev = {
        "event_id": "hud_chain",
        "canonical_behavior": "huddle",
        "behavior": "Huddling",
        "mouse_ids": [1, 2, 3, 4, 5],
        "start_frame": 0,
        "end_frame": 80,
        "canonical_support_frame_intervals": [[0, 80]],
        "canonical_support_frame_count": 80,
    }
    hud_out, _ = huddle_output_events([hud_ev], InMemoryTrackStore(hud_rows), {"source_video": {"fps": fps}}, {"cm_per_pixel": 0.1})
    assert len(hud_out) == 1
    assert hud_out[0]["mouse_ids"] == [1, 2, 3, 4, 5]

    # 3. Social clustering: 3-mouse chain along y=10 (x=0, 8, 16) + 4th mouse walks from x=40 to x=24
    #    forming a 24 cm 4-mouse chain (maxR=12 cm, diam=24 cm) and holds for 1.5s.
    sc_frames = 80
    c_sc = np.zeros((sc_frames, 4, 2), dtype=float)
    v_sc = np.ones((sc_frames, 4), dtype=bool)
    sc_rows = []
    for f in range(sc_frames):
        x4 = 40.0 - 16.0 * min(1.0, f / 25.0)
        c_sc[f] = [[0.0, 10.0], [8.0, 10.0], [16.0, 10.0], [x4, 10.0]]
        sc_rows.append({
            "frame": f,
            "source_frame": f,
            "detections": [
                _det(1, 0.0, 100.0),
                _det(2, 80.0, 100.0),
                _det(3, 160.0, 100.0),
                _det(4, x4 * 10.0, 100.0),
            ],
        })
    pi4, pj4 = zip(*[(i, j) for i in range(4) for j in range(i + 1, 4)])
    p4_i, p4_j = np.array(pi4, dtype=int), np.array(pj4, dtype=int)
    p4_d = np.linalg.norm(c_sc[:, p4_i] - c_sc[:, p4_j], axis=2)
    f_sc = ExportedFeatures(
        fps=fps,
        track_ids=np.array([1, 2, 3, 4], dtype=int),
        valid=v_sc,
        centers_cm=c_sc,
        speed_cm_s=np.zeros((sc_frames, 4), dtype=float),
        velocity_cm_s=np.zeros((sc_frames, 4, 2), dtype=float),
        pair_i=p4_i,
        pair_j=p4_j,
        pair_distance_cm=p4_d,
        pair_closing_speed_cm_s=np.zeros_like(p4_d),
        pair_direction_similarity=np.zeros_like(p4_d),
        pair_nose_head_cm=np.full_like(p4_d, np.nan),
        pair_nose_tail_cm=np.full_like(p4_d, np.nan),
        nearest_distance_cm=np.zeros((sc_frames, 4), dtype=float),
        mean_nearest_distance_cm=np.zeros(sc_frames, dtype=float),
        cm_per_pixel=0.1,
        track_selection_truncated=False,
        selected_track_count=4,
        reference_body_cm=7.918,
    )
    sc_cands = [c for c in group_rule_candidates(f_sc, HeuristicParameters(), (), behaviors=("social_clustering",))]
    assert any(c.target_ids == (1, 2, 3, 4) for c in sc_cands), (
        f"Expected 4-mouse elongated chain social_clustering (1,2,3,4), got {[c.target_ids for c in sc_cands]}"
    )
    sc_ev = {
        "event_id": "sc_chain",
        "canonical_behavior": "social_clustering",
        "behavior": "Social clustering",
        "mouse_ids": [1, 2, 3, 4],
        "start_frame": 0,
        "end_frame": sc_frames,
    }
    sc_ref = refine_social_clustering_segments(
        [sc_ev],
        InMemoryTrackStore(sc_rows),
        {"source_video": {"fps": fps, "frame_count": sc_frames}},
        scale={"cm_per_pixel": 0.1},
    )
    assert len(sc_ref) == 1
    assert sc_ref[0]["mouse_ids"] == [1, 2, 3, 4]


def test_group_rule_candidates_dispersal_excludes_distant_non_cluster_mouse() -> None:
    fps = 10.0
    n_frames = 75  # 7.5s
    centers = np.zeros((n_frames, 4, 2), dtype=float)
    valid = np.ones((n_frames, 4), dtype=bool)
    # Tight top-right pile (0, 1, 2) dispersing radially by 12 cm over 6.5s
    for f in range(n_frames):
        p = max(0.0, min(1.0, (f - 5) / 60.0))
        centers[f, 0] = [80.0 - 1.5 - 12.0 * p, 10.0 + 1.0 + 6.0 * p]
        centers[f, 1] = [80.0 + 1.5 + 12.0 * p, 10.0 - 1.0 + 6.0 * p]
        centers[f, 2] = [80.0 + 0.0, 10.0 + 2.0 + 14.0 * p]
        # Mouse 3 is far away in bottom-left corner (10, 90), moving gently
        centers[f, 3] = [10.0 + 3.0 * p, 90.0 - 2.0 * p]

    pair_i = np.array([0, 0, 0, 1, 1, 2], dtype=int)
    pair_j = np.array([1, 2, 3, 2, 3, 3], dtype=int)
    pair_dist = np.linalg.norm(centers[:, pair_i] - centers[:, pair_j], axis=2)
    f_obj = ExportedFeatures(
        fps=fps,
        track_ids=np.array([1, 2, 3, 9], dtype=int),
        valid=valid,
        centers_cm=centers,
        speed_cm_s=np.zeros((n_frames, 4), dtype=float),
        velocity_cm_s=np.zeros((n_frames, 4, 2), dtype=float),
        pair_i=pair_i,
        pair_j=pair_j,
        pair_distance_cm=pair_dist,
        pair_closing_speed_cm_s=np.zeros_like(pair_dist),
        pair_direction_similarity=np.zeros_like(pair_dist),
        pair_nose_head_cm=np.full_like(pair_dist, np.nan),
        pair_nose_tail_cm=np.full_like(pair_dist, np.nan),
        nearest_distance_cm=np.zeros((n_frames, 4), dtype=float),
        mean_nearest_distance_cm=np.zeros(n_frames, dtype=float),
        cm_per_pixel=0.1,
        track_selection_truncated=False,
        selected_track_count=4,
        reference_body_cm=7.918,
    )
    cands = [c for c in group_rule_candidates(f_obj, HeuristicParameters(), ()) if c.behavior == "dispersal"]
    assert len(cands) >= 1
    for c in cands:
        assert 9 not in c.target_ids


def test_pile_boundary_attachment_retains_large_pile_edge_mouse_and_occluded_member() -> None:
    """Genuine edge mouse of a 4-mouse pile (~12.5 cm from core median, <=9.5 cm from adjacent pile member)
    and an occluded-at-start pile member must be retained, while a far-corner mouse remains excluded."""
    # Core mice 0,1,2 around x=80..85; edge mouse 3 at x=94 (9 cm from mouse 2, ~13 cm from median); far mouse 4 at x=20
    positions = np.array(
        [
            [78.0, 10.0],
            [81.0, 11.0],
            [85.0, 10.5],
            [94.0, 10.5],
            [20.0, 80.0],
        ],
        dtype=float,
    )
    kept, _ = _prune_chain_outliers(positions, [0, 1, 2, 3, 4], neighbor_cm=10.0)
    assert set(kept) == {0, 1, 2, 3}
    assert 4 not in kept

    # _departure_origins must also admit edge mouse 3 (>10cm from median, attached at 9cm to mouse 2)
    # AND occluded mouse 2 appearing at frame 4 inside the pile, while rejecting far mouse 4.
    n_frames = 75
    fps = 10.0
    centers = np.zeros((n_frames, 5, 2), dtype=float)
    valid = np.ones((n_frames, 5), dtype=bool)
    valid[:4, 2] = False  # Mouse 2 occluded at frame 0, appears at frame 4 inside pile
    for f in range(n_frames):
        p = max(0.0, min(1.0, (f - 5) / 60.0))
        centers[f, 0] = [78.0 - 14.0 * p, 10.0 - 4.0 * p]
        centers[f, 1] = [81.0 - 4.0 * p, 11.0 + 15.0 * p]
        centers[f, 2] = [85.0 + 6.0 * p, 10.5 - 12.0 * p]
        centers[f, 3] = [94.0 + 14.0 * p, 10.5 + 8.0 * p]
        centers[f, 4] = [20.0 + 2.0 * p, 80.0 - 2.0 * p]

    joins, origins = _departure_origins(centers, valid, 0, radius_cm=10.0)
    assert joins[0] == 0 and joins[1] == 0 and joins[2] == 4 and joins[3] == 0
    assert joins[4] == n_frames  # Far corner mouse rejected
    assert np.isfinite(origins[:4]).all()

    # Full group_rule_candidates test: 4-mouse connected pile at frame 0 (edge mouse 4 at x=94,
    # ~12.5 cm from core median > fixed 10 cm) + occluded 5th pile mouse (id=5) appearing at frame 4
    # + far corner mouse 9 at (20, 80) -> must emit 5-mouse pile (1,2,3,4,5) and exclude 9.
    centers_5 = np.zeros((n_frames, 6, 2), dtype=float)
    valid_5 = np.ones((n_frames, 6), dtype=bool)
    valid_5[:4, 4] = False  # Mouse 5 occluded at frame 0, appears at frame 4 inside pile
    for f in range(n_frames):
        p = max(0.0, min(1.0, (f - 5) / 60.0))
        centers_5[f, 0] = [78.0 - 14.0 * p, 10.0 - 4.0 * p]
        centers_5[f, 1] = [81.0 - 4.0 * p, 11.0 + 15.0 * p]
        centers_5[f, 2] = [85.0 + 4.0 * p, 10.5 - 14.0 * p]
        centers_5[f, 3] = [94.0 + 14.0 * p, 10.5 + 8.0 * p]
        centers_5[f, 4] = [83.0 - 12.0 * p, 12.0 + 12.0 * p]
        centers_5[f, 5] = [20.0 + 2.0 * p, 80.0 - 2.0 * p]

    pair_i_list, pair_j_list = [], []
    for i in range(6):
        for j in range(i + 1, 6):
            pair_i_list.append(i)
            pair_j_list.append(j)
    pair_i = np.array(pair_i_list, dtype=int)
    pair_j = np.array(pair_j_list, dtype=int)
    pair_dist = np.linalg.norm(centers_5[:, pair_i] - centers_5[:, pair_j], axis=2)
    f_obj = ExportedFeatures(
        fps=fps,
        track_ids=np.array([1, 2, 3, 4, 5, 9], dtype=int),
        valid=valid_5,
        centers_cm=centers_5,
        speed_cm_s=np.zeros((n_frames, 6), dtype=float),
        velocity_cm_s=np.zeros((n_frames, 6, 2), dtype=float),
        pair_i=pair_i,
        pair_j=pair_j,
        pair_distance_cm=pair_dist,
        pair_closing_speed_cm_s=np.zeros_like(pair_dist),
        pair_direction_similarity=np.zeros_like(pair_dist),
        pair_nose_head_cm=np.full_like(pair_dist, np.nan),
        pair_nose_tail_cm=np.full_like(pair_dist, np.nan),
        nearest_distance_cm=np.zeros((n_frames, 6), dtype=float),
        mean_nearest_distance_cm=np.zeros(n_frames, dtype=float),
        cm_per_pixel=0.1,
        track_selection_truncated=False,
        selected_track_count=6,
        reference_body_cm=7.918,
    )
    cands = [c for c in group_rule_candidates(f_obj, HeuristicParameters(), (), behaviors=("dispersal",))]
    assert any(c.target_ids == (1, 2, 3, 4, 5) for c in cands), (
        f"Expected 5-mouse pile (1,2,3,4,5), got {[c.target_ids for c in cands]}"
    )
    assert all(9 not in c.target_ids for c in cands)
