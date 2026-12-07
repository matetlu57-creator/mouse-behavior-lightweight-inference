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
from mouse_behavior.evaluation.group_event_dispersal import _prune_chain_outliers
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


def test_prune_chain_outliers_excludes_far_corner_mouse() -> None:
    # Mice 0,1,2 form a tight top-right pile (~2 cm radius); 3,4 form a sparse bridge to far mouse 5 (30 cm away)
    positions = np.array(
        [
            [80.0, 10.0],
            [82.0, 11.0],
            [81.0, 12.0],
            [72.0, 16.0],
            [63.0, 20.0],
            [54.0, 24.0],
        ],
        dtype=float,
    )
    kept, _ = _prune_chain_outliers(positions, [0, 1, 2, 3, 4, 5], neighbor_cm=10.0)
    assert {0, 1, 2}.issubset(set(kept))
    assert 5 not in kept
    assert 4 not in kept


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
