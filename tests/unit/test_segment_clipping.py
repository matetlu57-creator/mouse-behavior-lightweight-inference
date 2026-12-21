"""Unit and regression tests for modular behavior segment clipping and selection."""
from __future__ import annotations

import math

import numpy as np
import pytest

from mouse_behavior.behavior import (
    endpoint_observations,
    endpoints_fully_observed,
    is_process_boundary_closed,
    refine_attack_segments,
    refine_behavior_segments,
    refine_dispersal_segments,
    refine_group_locomotion_segments,
    refine_isolation_segments,
    refine_locomotion_segments,
    refine_rearing_segments,
    refine_social_clustering_segments,
    refine_static_segments,
    select_behavior_segments,
    update_segment_bounds,
)
from mouse_behavior.canonical_video_pipeline import infer_window_events
from mouse_behavior.evaluation.exported_dataset_models import HeuristicParameters


class _DummyStore:
    def __init__(self, frame_rows: list[dict]):
        self._rows = frame_rows

    def rows(self, start: int, end: int, *, rebase: bool = False):
        for idx in range(max(0, start), min(len(self._rows), end)):
            row = dict(self._rows[idx])
            if rebase:
                row["frame"] = idx - start
            yield row


def _make_detection(
    track_id: int,
    center: tuple[float, float] = (100.0, 100.0),
    box_size: tuple[float, float] = (20.0, 20.0),
    keypoints: np.ndarray | None = None,
) -> dict:
    cx, cy = center
    w, h = box_size
    box = [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
    if keypoints is None:
        # 0: nose, 1: right_ear, 2: left_ear, 3: neck, 4: left_hip, 5: right_hip, 6: tail_base
        kps = [
            [cx, cy - 10.0, 0.9],
            [cx + 3.0, cy - 6.0, 0.9],
            [cx - 3.0, cy - 6.0, 0.9],
            [cx, cy - 4.0, 0.9],
            [cx - 4.0, cy + 4.0, 0.9],
            [cx + 4.0, cy + 4.0, 0.9],
            [cx, cy + 12.0, 0.9],
        ]
    else:
        kps = keypoints.tolist()
    return {
        "track_id": int(track_id),
        "box": box,
        "keypoints": kps,
        "detection_confidence": 0.95,
        "class_id": 0,
    }


def test_endpoint_observations_and_boundary_checks():
    rows = []
    for f in range(20):
        dets = [_make_detection(1, (100.0, 100.0))]
        if 2 <= f < 18:
            dets.append(_make_detection(2, (115.0, 100.0)))
        rows.append({"frame": f, "source_frame": f, "time": f / 30.0, "detections": dets})
    store = _DummyStore(rows)
    info = {"fps": 30.0, "frame_count": 20}

    # Frames [2, 18) have both mice observed at start=2 and end-1=17
    ev_good = {"canonical_behavior": "chase", "mouse_ids": [1, 2], "start_frame": 2, "end_frame": 18}
    obs_good = endpoint_observations(store, ev_good, info)
    assert obs_good["start_observed"] and obs_good["end_observed"]
    assert endpoints_fully_observed(store, ev_good, info)

    # Frames [0, 18) miss mouse 2 at start=0
    ev_bad_start = {"canonical_behavior": "chase", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 18}
    assert not endpoints_fully_observed(store, ev_bad_start, info)

    # Isolation checks target_mouse_id rather than context mouse_ids
    ev_iso_target = {
        "canonical_behavior": "isolation",
        "mouse_ids": [1, 2],
        "target_mouse_id": 1,
        "start_frame": 0,
        "end_frame": 20,
    }
    assert endpoints_fully_observed(store, ev_iso_target, info)

    # Boundary closure checks
    assert is_process_boundary_closed({"canonical_behavior": "attack"})
    assert not is_process_boundary_closed({
        "canonical_behavior": "approach",
        "process_boundary_status": {
            "requalified_on_source_store": True,
            "clipped_by_inference_window": True,
            "no_body_contact_throughout": True,
        },
    })
    assert is_process_boundary_closed({
        "canonical_behavior": "approach",
        "process_boundary_status": {
            "requalified_on_source_store": True,
            "clipped_by_inference_window": False,
            "no_body_contact_throughout": True,
        },
    })
    assert is_process_boundary_closed({
        "canonical_behavior": "huddle",
        "process_boundary_status": {"output_revision": "huddle-sliding-output-v37"},
    })
    assert not is_process_boundary_closed({
        "canonical_behavior": "huddle",
        "process_boundary_status": {"output_revision": "legacy"},
    })


def test_update_segment_bounds_clips_intervals_and_updates_metadata():
    ev = {
        "event_id": "attack_00000010_00000050_abcdef1234",
        "canonical_behavior": "attack",
        "behavior": "Attack",
        "mouse_ids": [1, 2],
        "start_frame": 10,
        "end_frame": 50,
        "canonical_support_frame_intervals": [[5, 25], [30, 55]],
        "observed_all_participants_frame_intervals": [[10, 50]],
        "observed_all_participants_frame_count": 40,
    }
    cropped = update_segment_bounds(ev, 15, 45, 30.0, suffix="test")
    assert cropped["start_frame"] == 15
    assert cropped["end_frame"] == 45
    assert cropped["frame_count"] == 30
    assert cropped["duration_s"] == pytest.approx(1.0)
    assert cropped["parent_candidate_event_id"] == ev["event_id"]
    assert cropped["canonical_support_frame_intervals"] == [[15, 25], [30, 45]]
    assert cropped["canonical_support_frame_count"] == 25
    assert cropped["observed_all_participants_frame_intervals"] == [[15, 45]]
    assert cropped["observed_all_participants_frame_count"] == 30


def test_refine_rearing_segments_standalone_vs_mounted_and_curled():
    fps = 30.0
    n_frames = 60
    # Upright standing keypoints: nose (0) forward of neck (3), tail (6) behind neck (3) -> cos_ang ~ -1.0
    upright_kps = np.array([
        [100.0, 92.0, 0.9],   # nose
        [102.0, 95.0, 0.9],   # right ear
        [98.0, 95.0, 0.9],    # left ear
        [100.0, 100.0, 0.9],  # neck
        [97.0, 108.0, 0.9],   # left hip
        [103.0, 108.0, 0.9],  # right hip
        [100.0, 115.0, 0.9],  # tail base
    ])
    rows_standalone = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [
                _make_detection(1, (100.0, 104.0), (18.0, 24.0), upright_kps),
                _make_detection(2, (300.0, 300.0), (20.0, 20.0)),
            ],
        }
        for f in range(n_frames)
    ]
    ev = {
        "event_id": "rearing_00000000_00000060_1111111111",
        "canonical_behavior": "rearing",
        "behavior": "Rearing",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": n_frames,
    }
    res_ok = refine_rearing_segments([ev], _DummyStore(rows_standalone), {"source_video": {"fps": fps}})
    assert len(res_ok) == 1
    assert res_ok[0]["start_frame"] == 0
    assert res_ok[0]["end_frame"] == n_frames

    # Mounted case: mouse 2 box overlaps mouse 1 box on every frame -> rejected
    rows_mounted = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [
                _make_detection(1, (100.0, 104.0), (18.0, 24.0), upright_kps),
                _make_detection(2, (101.0, 104.0), (18.0, 24.0)),
            ],
        }
        for f in range(n_frames)
    ]
    res_mounted = refine_rearing_segments([ev], _DummyStore(rows_mounted), {"source_video": {"fps": fps}})
    assert len(res_mounted) == 0

    # Curled dorsal grooming case: nose curled back toward tail (cos_ang > 0.15) -> rejected
    curled_kps = upright_kps.copy()
    curled_kps[0, :2] = [101.0, 112.0]  # nose near tail base on same side of neck
    rows_curled = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [_make_detection(1, (100.0, 104.0), (18.0, 24.0), curled_kps)],
        }
        for f in range(n_frames)
    ]
    res_curled = refine_rearing_segments([ev], _DummyStore(rows_curled), {"source_video": {"fps": fps}})
    assert len(res_curled) == 0


def test_refine_attack_dispersal_and_group_locomotion():
    fps = 30.0
    # 1. Attack: >0.5s genuine clinch fight with heavy box overlap, 3 occlusion frames & active struggle (cm_per_px ~ 0.36)
    attack_rows = []
    for f in range(45):
        if f < 8:
            x1, x2 = 50.0, 74.0
        elif f < 14:
            x1 = 50.0 + (f - 8) * 5.0
            x2 = 74.0 + (f - 8) * 1.5
        elif f < 28:
            x1 = 80.0 + (f - 14) * 3.8
            x2 = 83.0 + (f - 14) * 3.6
        else:
            x1 = 133.2 + (f - 28) * 2.5
            x2 = 133.4 + (f - 28) * 6.0
        dets = [_make_detection(1, (x1, 100.0), (26.0, 20.0))]
        if f not in (18, 19, 20):
            dets.append(_make_detection(2, (x2, 100.0), (26.0, 20.0)))
        attack_rows.append(
            {
                "frame": f,
                "source_frame": f,
                "time": f / fps,
                "detections": dets,
            }
        )
    attack_ev = {
        "event_id": "attack_00000000_00000045_aa",
        "canonical_behavior": "attack",
        "behavior": "Attack",
        "mouse_ids": [1, 2],
        "start_frame": 12,
        "end_frame": 28,
    }
    res_attack = refine_attack_segments([attack_ev], _DummyStore(attack_rows), {"source_video": {"fps": fps}})
    assert len(res_attack) == 1
    assert res_attack[0]["roles"]["initiator_role"] == "Attacker"
    assert res_attack[0]["roles"]["target_role"] == "Attacked"
    assert [p["role_name"] for p in res_attack[0]["participants"]] == ["Attacker", "Attacked"]

    # 2. Dispersal: 180 frames (6.0s > 5.0s), starts compact, expands outward > 35px
    disp_rows = []
    for f in range(180):
        spread = min(80.0, max(0.0, (f - 10) * 1.2))
        disp_rows.append({
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [
                _make_detection(1, (200.0 - spread, 200.0)),
                _make_detection(2, (200.0 + spread, 200.0)),
                _make_detection(3, (200.0, 200.0 + spread)),
            ],
        })
    disp_ev = {
        "event_id": "dispersal_00000000_00000180_bb",
        "canonical_behavior": "dispersal",
        "behavior": "Dispersal",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": 180,
    }
    res_disp = refine_dispersal_segments([disp_ev], _DummyStore(disp_rows), {"source_video": {"fps": fps}})
    assert len(res_disp) == 1
    assert (res_disp[0]["end_frame"] - res_disp[0]["start_frame"]) / fps > 5.0

    # 3. Group Locomotion: 120 frames (4.0s > 3.0s), 3 mice moving together cohesively
    gloco_rows = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [
                _make_detection(1, (50.0 + f * 1.5, 100.0)),
                _make_detection(2, (60.0 + f * 1.5, 105.0)),
                _make_detection(3, (55.0 + f * 1.5, 110.0)),
            ],
        }
        for f in range(120)
    ]
    gloco_ev = {
        "event_id": "group_locomotion_00000000_00000120_cc",
        "canonical_behavior": "group_locomotion",
        "behavior": "GroupLocomotion",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": 120,
        "canonical_support_frame_intervals": [[0, 120]],
        "canonical_support_frame_count": 120,
    }
    res_gloco, audit_gloco = refine_behavior_segments(
        [gloco_ev],
        _DummyStore(gloco_rows),
        {"source_video": {"fps": fps}},
        enable_huddle_sliding=False,
        enable_approach_requalification=False,
        enable_fine_cropping=True,
    )
    assert len(res_gloco) == 1
    assert audit_gloco["output_count"] == 1


def test_select_behavior_segments_has_no_default_count_cap():
    """Verify that >30 qualifying segments per behavior are all retained by default (no 30-clip cap)."""
    fps = 30.0
    events = []
    # Create 45 distinct non-overlapping nose_head_contact segments
    for i in range(45):
        s = i * 30
        e = s + 15  # 0.5s >= 0.25s minimum
        events.append({
            "event_id": f"nose_head_contact_{s:08d}_{e:08d}_{i:04d}",
            "canonical_behavior": "nose_head_contact",
            "behavior": "NoseHeadContact",
            "mouse_ids": [1, 2],
            "start_frame": s,
            "end_frame": e,
            "observed_all_participants_frame_count": 15,
            "canonical_support_frame_count": 15,
        })
    # Also add an overlapping duplicate on the same pair [1, 2] with weaker support
    events.append({
        "event_id": "nose_head_contact_overlap_weak",
        "canonical_behavior": "nose_head_contact",
        "behavior": "NoseHeadContact",
        "mouse_ids": [1, 2],
        "start_frame": 5,
        "end_frame": 20,
        "observed_all_participants_frame_count": 8,
        "canonical_support_frame_count": 8,
    })

    selected, summary = select_behavior_segments(
        events,
        binding={"source_video": {"fps": fps}},
        require_endpoint_visibility=False,
    )
    assert summary["max_per_behavior"] is None
    assert len(selected) == 45
    assert summary["counts_by_behavior"]["nose_head_contact"] == 45
    assert summary["rejected_counts"]["duplicate_or_overlapping"] == 1


def test_infer_window_events_calibrated_posture_mode():
    fps = 30.0
    rows = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [_make_detection(1, (100.0, 100.0))],
        }
        for f in range(90)
    ]
    scale = {"cm_per_pixel": 0.1, "reference_body_cm": 7.918}
    events, audit = infer_window_events(rows, fps, scale, HeuristicParameters(), posture_mode="calibrated")
    assert audit["track_ids"] == [1]
    assert any(e["canonical_behavior"] == "stationary" for e in events)


def test_segment_clipping_edge_cases_and_error_paths():
    # Empty inputs
    selected_empty, summary_empty = select_behavior_segments([])
    assert selected_empty == []
    assert summary_empty["total_input_events"] == 0
    assert summary_empty["total_selected_events"] == 0

    store_empty = _DummyStore([])
    assert refine_rearing_segments([], store_empty) == []
    assert refine_attack_segments([], store_empty) == []
    assert refine_dispersal_segments([], store_empty) == []
    assert refine_group_locomotion_segments([], store_empty) == []

    # Invalid bounds in update_segment_bounds
    with pytest.raises(ValueError, match="invalid segment bounds"):
        update_segment_bounds({"start_frame": 10, "end_frame": 20}, 20, 20, 30.0)
    with pytest.raises(ValueError, match="invalid segment bounds"):
        update_segment_bounds({"start_frame": 10, "end_frame": 20}, 25, 20, 30.0)

    # Invalid max_per_behavior and time_bucket_seconds
    with pytest.raises(ValueError, match="max_per_behavior"):
        select_behavior_segments([], max_per_behavior=0)
    with pytest.raises(ValueError, match="max_per_behavior"):
        select_behavior_segments([], max_per_behavior=True)
    with pytest.raises(ValueError, match="time_bucket_seconds"):
        select_behavior_segments([], time_bucket_seconds=0.0)
    with pytest.raises(ValueError, match="time_bucket_seconds"):
        select_behavior_segments([], time_bucket_seconds=float("nan"))

    # Simultaneous segments on different mouse_ids survive strict_non_overlapping_same_ids=True
    ev_pair_a = {
        "event_id": "chase_pair_a",
        "canonical_behavior": "chase",
        "behavior": "Chase",
        "mouse_ids": [1, 2],
        "start_frame": 0,
        "end_frame": 40,
    }
    ev_pair_b = {
        "event_id": "chase_pair_b",
        "canonical_behavior": "chase",
        "behavior": "Chase",
        "mouse_ids": [3, 4],
        "start_frame": 0,
        "end_frame": 40,
    }
    selected_pairs, _ = select_behavior_segments(
        [ev_pair_a, ev_pair_b],
        binding={"source_video": {"fps": 30.0}},
        require_endpoint_visibility=False,
    )
    assert len(selected_pairs) == 2


def test_exact_duration_boundaries_dispersal_and_group_locomotion():
    fps = 30.0
    # Qualified >5.0s dispersal (155 frames > 150 at 30 fps)
    disp_rows = []
    for f in range(155):
        spread = min(60.0, max(0.0, (f - 10) * 1.5))
        disp_rows.append({
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [
                _make_detection(1, (200.0 - spread, 200.0)),
                _make_detection(2, (200.0 + spread, 200.0)),
                _make_detection(3, (200.0, 200.0 + spread)),
            ],
        })
    disp_ev = {
        "event_id": "dispersal_qual_155",
        "canonical_behavior": "dispersal",
        "behavior": "Dispersal",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": 155,
    }
    res_disp = refine_dispersal_segments([disp_ev], _DummyStore(disp_rows), {"source_video": {"fps": fps}})
    assert len(res_disp) == 1
    assert (res_disp[0]["end_frame"] - res_disp[0]["start_frame"]) / fps > 5.0

    # Group locomotion with explicit 1.0s duration requirement override
    gloco_rows = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [
                _make_detection(1, (50.0 + f * 2.0, 100.0)),
                _make_detection(2, (60.0 + f * 2.0, 105.0)),
                _make_detection(3, (55.0 + f * 2.0, 110.0)),
            ],
        }
        for f in range(35)
    ]
    gloco_ev = {
        "event_id": "group_loco_35",
        "canonical_behavior": "group_locomotion",
        "behavior": "GroupLocomotion",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": 35,
        "canonical_support_frame_intervals": [[0, 35]],
        "canonical_support_frame_count": 35,
    }
    binding_1s = {
        "source_video": {"fps": fps},
        "effective_parameters": {"group_locomotion_min_duration_s": 1.0},
    }
    res_gloco = refine_group_locomotion_segments(
        [gloco_ev],
        _DummyStore(gloco_rows),
        binding_1s,
        min_duration_s=1.0,
        min_support_frames=15,
    )
    assert len(res_gloco) == 1
    assert (res_gloco[0]["end_frame"] - res_gloco[0]["start_frame"]) / fps > 1.0


def test_symmetrical_mouse_ids_deduplication():
    fps = 30.0
    ev1 = {
        "event_id": "nhc_1",
        "canonical_behavior": "nose_head_contact",
        "behavior": "NoseHeadContact",
        "mouse_ids": [1, 2],
        "start_frame": 0,
        "end_frame": 30,
        "observed_all_participants_frame_count": 30,
        "canonical_support_frame_count": 30,
    }
    # ev2 has reversed mouse_ids [2, 1] and overlaps
    ev2 = {
        "event_id": "nhc_2",
        "canonical_behavior": "nose_head_contact",
        "behavior": "NoseHeadContact",
        "mouse_ids": [2, 1],
        "start_frame": 10,
        "end_frame": 40,
        "observed_all_participants_frame_count": 25,
        "canonical_support_frame_count": 25,
    }
    selected, summary = select_behavior_segments(
        [ev1, ev2],
        binding={"source_video": {"fps": fps}},
        require_endpoint_visibility=False,
    )
    assert len(selected) == 1
    assert summary["rejected_counts"]["duplicate_or_overlapping"] == 1


def test_update_segment_bounds_does_not_synthesize_canonical_support():
    fps = 30.0
    event_without_support = {
        "event_id": "huddle_test",
        "canonical_behavior": "huddle",
        "behavior": "Huddling",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": 150,
    }
    updated = update_segment_bounds(event_without_support, 10, 140, fps)
    assert "canonical_support_frame_intervals" not in updated
    assert "canonical_support_frame_count" not in updated


def test_refine_isolation_segments_clean():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # 360 frames = 12.0s (> 10.0s isolation duration policy gate)
    for f in range(360):
        dets = [
            _make_detection(1, (500.0, 500.0)),
            _make_detection(2, (100.0, 100.0)),
            _make_detection(3, (120.0, 100.0)),
        ]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "iso_test_1",
        "canonical_behavior": "isolation",
        "behavior": "Isolation",
        "mouse_ids": [1],
        "target_mouse_id": 1,
        "start_frame": 0,
        "end_frame": 360,
    }
    binding = {
        "source_video": {"fps": fps, "scale_px_per_cm": px_per_cm},
    }

    res = refine_isolation_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["target_mouse_id"] == 1
    assert res[0]["start_frame"] == 0
    assert res[0]["end_frame"] == 360
    assert res[0]["canonical_support_frame_count"] == 360
    assert res[0]["canonical_support_frame_intervals"] == [[0, 360]]


def test_refine_isolation_segments_rejects_non_isolated():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    for f in range(360):
        # Mouse 1 is at (105, 100), Mouse 2 is at (100, 100) (0.5 cm away -> not isolated)
        dets = [
            _make_detection(1, (105.0, 100.0)),
            _make_detection(2, (100.0, 100.0)),
        ]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "iso_test_fail",
        "canonical_behavior": "isolation",
        "behavior": "Isolation",
        "mouse_ids": [1],
        "target_mouse_id": 1,
        "start_frame": 0,
        "end_frame": 360,
    }
    binding = {
        "source_video": {"fps": fps, "scale_px_per_cm": px_per_cm},
    }

    res = refine_isolation_segments([ev], store, binding)
    assert len(res) == 0


def test_refine_isolation_segments_tolerates_brief_glitch():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    for f in range(360):
        # 350 frames isolated, 10 frames glitch
        pos1 = (105.0, 100.0) if 100 <= f < 110 else (500.0, 500.0)
        dets = [
            _make_detection(1, pos1),
            _make_detection(2, (100.0, 100.0)),
        ]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "iso_glitch_test",
        "canonical_behavior": "isolation",
        "behavior": "Isolation",
        "mouse_ids": [1],
        "target_mouse_id": 1,
        "start_frame": 0,
        "end_frame": 360,
    }
    binding = {
        "source_video": {"fps": fps, "scale_px_per_cm": px_per_cm},
    }

    res = refine_isolation_segments([ev], store, binding, min_isolated_fraction=0.85)
    assert len(res) == 1
    assert res[0]["canonical_support_frame_count"] >= 350


def test_refine_behavior_segments_isolation_dispatch():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    for f in range(360):
        dets = [
            _make_detection(1, (400.0, 400.0)),
            _make_detection(2, (100.0, 100.0)),
        ]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "iso_dispatch",
        "canonical_behavior": "isolation",
        "behavior": "Isolation",
        "mouse_ids": [1],
        "target_mouse_id": 1,
        "start_frame": 0,
        "end_frame": 360,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    refined, audit = refine_behavior_segments([ev], store, binding, enable_fine_cropping=True)
    assert len(refined) == 1
    assert refined[0]["event_id"] == "iso_dispatch"
    assert audit["output_count"] == 1


def test_refine_isolation_segments_rejects_multi_mouse_without_target_id():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    for f in range(360):
        dets = [
            _make_detection(1, (500.0, 500.0)),
            _make_detection(2, (100.0, 100.0)),
            _make_detection(3, (120.0, 100.0)),
        ]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "iso_multi_fail",
        "canonical_behavior": "isolation",
        "behavior": "Isolation",
        "mouse_ids": [1, 2, 3],  # Multi-mouse without explicit target_mouse_id
        "start_frame": 0,
        "end_frame": 360,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_isolation_segments([ev], store, binding)
    assert len(res) == 0


def test_refine_isolation_segments_snaps_small_head_dropout():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Drop frames 0..4 (5 frames = 0.16s <= 2.0s)
    for f in range(360):
        dets = []
        if f >= 5:
            dets.append(_make_detection(1, (500.0, 500.0)))
        dets.append(_make_detection(2, (100.0, 100.0)))
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "iso_snap_head",
        "canonical_behavior": "isolation",
        "behavior": "Isolation",
        "mouse_ids": [1],
        "target_mouse_id": 1,
        "start_frame": 0,
        "end_frame": 360,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_isolation_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["start_frame"] == 0  # Snapped back to candidate start
    assert res[0]["end_frame"] == 360


def test_refine_group_locomotion_segments_snaps_small_head_dropout():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # 3 mice moving together along x axis at 20 px/frame (> 12 px/s)
    # One mouse has a 3-frame dropout at the start (frames 0..2)
    for f in range(120):
        x = 100.0 + f * 2.0
        dets = []
        if f >= 3:
            dets.append(_make_detection(1, (x, 100.0)))
        dets.append(_make_detection(2, (x + 20.0, 100.0)))
        dets.append(_make_detection(3, (x + 40.0, 100.0)))
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "gloco_snap_test",
        "canonical_behavior": "group_locomotion",
        "behavior": "Group locomotion",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": 120,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_group_locomotion_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["start_frame"] == 0  # Symmetrically snapped to start
    assert res[0]["end_frame"] == 120


def test_refine_static_segments_clean():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # 60 frames (2.0s >= 1.0s) of mouse staying virtually still at (100, 100)
    for f in range(60):
        # subtle sub-pixel jitter
        dx = 0.2 * np.sin(f)
        dy = 0.2 * np.cos(f)
        dets = [_make_detection(1, (100.0 + dx, 100.0 + dy))]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "static_clean",
        "canonical_behavior": "static",
        "behavior": "Static",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 60,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_static_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["start_frame"] == 0
    assert res[0]["end_frame"] == 60
    assert res[0]["canonical_support_frame_count"] == 60


def test_refine_static_segments_rejects_large_movement():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Mouse moves 10 cm away (> max_radius_cm = 4.0 cm)
    for f in range(60):
        dets = [_make_detection(1, (100.0 + f * 1.5, 100.0))]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "static_large_movement",
        "canonical_behavior": "static",
        "behavior": "Static",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 60,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_static_segments([ev], store, binding)
    assert len(res) == 0


def test_refine_static_segments_rejects_excessive_speed():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Rapid back and forth oscillation within 3.5cm radius, but speed is high (> 6.0 cm/s)
    # 30 px = 3 cm oscillation at 30 fps
    for f in range(60):
        x = 100.0 + 30.0 if (f % 2 == 0) else 100.0 - 30.0
        dets = [_make_detection(1, (x, 100.0))]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "static_high_speed",
        "canonical_behavior": "static",
        "behavior": "Static",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 60,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_static_segments([ev], store, binding)
    assert len(res) == 0


def test_refine_static_segments_snaps_dropout():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Missing first 4 frames (0.13s <= 2.0s)
    for f in range(60):
        dets = []
        if f >= 4:
            dets.append(_make_detection(1, (100.0, 100.0)))
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "static_snap",
        "canonical_behavior": "static",
        "behavior": "Static",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 60,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_static_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["start_frame"] == 0  # Snapped back to 0
    assert res[0]["end_frame"] == 60


def test_refine_locomotion_segments_clean():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Mouse moves 10 cm in 30 frames (1.0s, speed = 10 cm/s >= 3.0 cm/s, displacement = 10 cm >= 3.0 cm)
    for f in range(30):
        dets = [_make_detection(1, (100.0 + f * 3.33, 100.0))]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "loco_clean",
        "canonical_behavior": "locomotion",
        "behavior": "Locomotion",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 30,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_locomotion_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["start_frame"] == 0
    assert res[0]["end_frame"] == 30
    assert res[0]["canonical_support_frame_count"] == 30


def test_refine_locomotion_segments_rejects_static():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Mouse is static (displacement = 0.5 cm < 3.0 cm, speed < 3.0 cm/s)
    for f in range(30):
        dets = [_make_detection(1, (100.0 + 0.1 * f, 100.0))]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "loco_reject_static",
        "canonical_behavior": "locomotion",
        "behavior": "Locomotion",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 30,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_locomotion_segments([ev], store, binding)
    assert len(res) == 0


def test_refine_locomotion_segments_snaps_dropout():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Missing first 3 frames (0.1s <= 2.0s)
    for f in range(30):
        dets = []
        if f >= 3:
            dets.append(_make_detection(1, (100.0 + f * 3.33, 100.0)))
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "loco_snap",
        "canonical_behavior": "locomotion",
        "behavior": "Locomotion",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 30,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_locomotion_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["start_frame"] == 0  # Snapped back to 0
    assert res[0]["end_frame"] == 30


def test_refine_behavior_segments_static_and_locomotion_dispatch():
    fps = 30.0
    px_per_cm = 10.0
    # Two mice: mouse 1 stationary at (100, 100), mouse 2 moving from 200 to 300
    rows = []
    for f in range(40):
        dets = [
            _make_detection(1, (100.0, 100.0)),
            _make_detection(2, (200.0 + f * 2.5, 200.0)),
        ]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev_static = {
        "event_id": "dispatch_static",
        "canonical_behavior": "static",
        "behavior": "Static",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 40,
    }
    ev_loco = {
        "event_id": "dispatch_loco",
        "canonical_behavior": "locomotion",
        "behavior": "Locomotion",
        "mouse_ids": [2],
        "start_frame": 0,
        "end_frame": 40,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    refined, audit = refine_behavior_segments(
        [ev_static, ev_loco],
        store,
        binding,
        enable_fine_cropping=True,
    )
    assert len(refined) == 2
    assert audit["output_count"] == 2
    ids = {r["event_id"] for r in refined}
    assert ids == {"dispatch_static", "dispatch_loco"}


def test_refine_static_segments_snaps_trailing_dropout():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Missing last 4 frames (0.13s <= 2.0s)
    for f in range(60):
        dets = []
        if f < 56:
            dets.append(_make_detection(1, (100.0, 100.0)))
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "static_snap_tail",
        "canonical_behavior": "static",
        "behavior": "Static",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 60,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_static_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["start_frame"] == 0
    assert res[0]["end_frame"] == 60


def test_refine_locomotion_segments_slow_walking_not_swallowed():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Continuous slow walking at ~5.5 cm/s for 60 frames (total ~11 cm, 1s radius ~2.75 cm)
    for f in range(60):
        dets = [_make_detection(1, (100.0 + f * (5.5 * 10.0 / fps), 100.0))]
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    store = _DummyStore(rows)
    ev = {
        "event_id": "loco_slow_walk",
        "canonical_behavior": "locomotion",
        "behavior": "Locomotion",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 60,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_locomotion_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["start_frame"] == 0
    assert res[0]["end_frame"] == 60


def test_refine_locomotion_segments_trims_static_prefix():
    fps = 30.0
    px_per_cm = 10.0
    rows = []
    # Frames 0..44 stationary (1.5s), frames 45..89 active locomotion
    for f in range(90):
        if f < 45:
            pos = (100.0, 100.0)
        else:
            pos = (100.0 + (f - 44) * 5.0, 100.0)
        rows.append({"frame": f, "source_frame": f, "time": f / fps, "detections": [_make_detection(1, pos)]})

    store = _DummyStore(rows)
    ev = {
        "event_id": "loco_trim_prefix",
        "canonical_behavior": "locomotion",
        "behavior": "Locomotion",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 90,
    }
    binding = {"source_video": {"fps": fps, "scale_px_per_cm": px_per_cm}}

    res = refine_locomotion_segments([ev], store, binding)
    assert len(res) == 1
    assert res[0]["start_frame"] >= 40
    assert res[0]["end_frame"] == 90


def test_refine_attack_lookforward_is_bounded_on_long_videos():
    """Attack forward extension must stop cleanly at end + lookforward, not scan to frame_count."""
    fps = 30.0
    rows = []
    for f in range(1000):
        if f < 95:
            x1, x2 = 100.0, 160.0
        elif f < 104:
            x1 = 100.0 + (f - 95) * 5.0
            x2 = 160.0 - (f - 95) * 1.0
        elif f < 122:
            x1 = 145.0 + (f - 104) * 3.8
            x2 = 151.0 + (f - 104) * 3.6
        elif f < 140:
            x1 = 213.4 + (f - 122) * 2.5
            x2 = 215.8 + (f - 122) * 5.5
        else:
            x1, x2 = 258.4, 314.8
        dets = [_make_detection(1, (x1, 100.0), (40.0, 22.0))]
        if f not in (112, 113, 114):
            dets.append(_make_detection(2, (x2, 100.0), (40.0, 22.0)))
        rows.append({
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": dets,
        })
    ev = {
        "event_id": "att_bounded",
        "canonical_behavior": "attack",
        "behavior": "Attack",
        "mouse_ids": [1, 2],
        "start_frame": 102,
        "end_frame": 128,
    }
    res = refine_attack_segments([ev], _DummyStore(rows), {"source_video": {"fps": fps, "frame_count": 1000}})
    assert len(res) == 1
    assert res[0]["end_frame"] <= 130 + int(round(6.0 * fps))


def test_refine_behavior_segments_forwards_scale_and_1080p_rearing():
    """refine_behavior_segments must forward `scale` to submodules and support 1080p rearing."""
    fps = 30.0
    # 1. Isolation with explicit scale={"cm_per_pixel": 0.05}: 220px = 11cm (< 15cm), must reject
    rows_iso = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [
                {"track_id": 1, "box": [100, 100, 120, 120], "keypoints": []},
                {"track_id": 2, "box": [320, 100, 340, 120], "keypoints": []},
            ],
        }
        for f in range(360)
    ]
    ev_iso = {
        "event_id": "iso_scale_fwd",
        "canonical_behavior": "isolation",
        "behavior": "Isolation",
        "mouse_ids": [1],
        "target_mouse_id": 1,
        "start_frame": 0,
        "end_frame": 360,
    }
    res_iso, _ = refine_behavior_segments(
        [ev_iso],
        _DummyStore(rows_iso),
        {"source_video": {"fps": fps}},
        scale={"cm_per_pixel": 0.05},
        enable_huddle_sliding=False,
        enable_fine_cropping=True,
    )
    assert len(res_iso) == 0

    # 2. 1080p-scale rearing (ear_neck=22px, nose_tail=68px <= 0.55*132px) retained when scale=0.06 cm/px
    rear_kps = np.array([
        [500.0, 432.0, 0.9],
        [515.0, 430.0, 0.9],
        [485.0, 430.0, 0.9],
        [500.0, 452.0, 0.9],
        [482.0, 480.0, 0.9],
        [518.0, 480.0, 0.9],
        [500.0, 500.0, 0.9],
    ])
    rows_rear = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [_make_detection(1, (500.0, 466.0), (70.0, 100.0), rear_kps)],
        }
        for f in range(45)
    ]
    ev_rear = {
        "event_id": "rear_1080p",
        "canonical_behavior": "rearing",
        "behavior": "Rearing",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 45,
    }
    res_rear = refine_rearing_segments(
        [ev_rear],
        _DummyStore(rows_rear),
        {"source_video": {"fps": fps}},
        scale={"cm_per_pixel": 0.06},
    )
    assert len(res_rear) == 1

    # Fully stretched flat posture (box aspect = 2.0 > 1.65) must be rejected
    flat_kps = rear_kps.copy()
    flat_kps[0, 1] = 365.0
    rows_flat = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [_make_detection(1, (500.0, 435.0), (70.0, 140.0), flat_kps)],
        }
        for f in range(45)
    ]
    assert (
        refine_rearing_segments(
            [ev_rear],
            _DummyStore(rows_flat),
            {"source_video": {"fps": fps}},
            scale={"cm_per_pixel": 0.06},
        )
        == []
    )


def test_refine_rearing_segments_accepts_oblique_unshortened_nose_tail():
    """Oblique wall rearing without nose-tail shortening (< 0.95*ref) is retained when aspect/ear-neck/spine pass."""
    fps = 30.0
    # scale=0.06 -> ref_body_px=131.97; nose_tail=136px (> 0.95*ref_body_px), ear_neck=22px (<=0.26*ref), aspect=1.43<=1.65
    oblique_kps = np.array([
        [500.0, 364.0, 0.9],  # nose
        [515.0, 430.0, 0.9],  # right ear
        [485.0, 430.0, 0.9],  # left ear
        [500.0, 452.0, 0.9],  # neck
        [482.0, 480.0, 0.9],  # left hip
        [518.0, 480.0, 0.9],  # right hip
        [500.0, 500.0, 0.9],  # tail base
    ])
    rows_oblique = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [_make_detection(1, (500.0, 466.0), (70.0, 100.0), oblique_kps)],
        }
        for f in range(45)
    ]
    ev_rear = {
        "event_id": "rear_oblique",
        "canonical_behavior": "rearing",
        "behavior": "Rearing",
        "mouse_ids": [1],
        "start_frame": 0,
        "end_frame": 45,
    }
    res = refine_rearing_segments(
        [ev_rear],
        _DummyStore(rows_oblique),
        {"source_video": {"fps": fps}},
        scale={"cm_per_pixel": 0.06},
    )
    assert len(res) == 1


def test_refine_group_locomotion_respects_15fps_support_frames():
    """At 15 fps, ~3.5s (52 frames) with 24 support frames (> 0.933s * 15 = 14) must pass."""
    fps = 15.0
    rows = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [
                _make_detection(1, (50.0 + f * 3.0, 100.0)),
                _make_detection(2, (60.0 + f * 3.0, 105.0)),
                _make_detection(3, (55.0 + f * 3.0, 110.0)),
            ],
        }
        for f in range(52)
    ]
    ev = {
        "event_id": "gloco_15fps",
        "canonical_behavior": "group_locomotion",
        "behavior": "Group locomotion",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": 52,
        "canonical_support_frame_intervals": [[0, 24]],
        "canonical_support_frame_count": 24,
    }
    res = refine_group_locomotion_segments([ev], _DummyStore(rows), {"source_video": {"fps": fps}})
    assert len(res) == 1


def test_refine_social_clustering_retains_convergence_and_dense_cluster_and_dispatches():
    fps = 30.0
    n = 120
    scale = {"cm_per_pixel": 0.1}
    rows = []
    for f in range(n):
        t = min(1.0, f / 35.0)
        x3 = 600.0 + (320.0 - 600.0) * t
        y3 = 300.0 + (320.0 - 300.0) * t
        rows.append(
            {
                "frame": f,
                "source_frame": f,
                "time": f / fps,
                "detections": [
                    _make_detection(1, (300.0, 300.0)),
                    _make_detection(2, (330.0, 300.0)),
                    _make_detection(3, (x3, y3)),
                ],
            }
        )
    ev = {
        "event_id": "sc_v33",
        "canonical_behavior": "social_clustering",
        "behavior": "Social clustering",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": n,
    }
    store = _DummyStore(rows)
    binding = {"source_video": {"fps": fps, "frame_count": n}}

    res_direct = refine_social_clustering_segments([ev], store, binding, scale=scale)
    assert len(res_direct) == 1
    assert res_direct[0]["start_frame"] == 0
    assert 100 <= res_direct[0]["end_frame"] <= 120
    assert res_direct[0]["duration_s"] > 3.0

    res_unbounded_hold = refine_social_clustering_segments(
        [ev], store, binding, scale=scale, max_post_arrival_hold_s=None
    )
    assert len(res_unbounded_hold) == 1
    assert res_unbounded_hold[0]["end_frame"] == 120

    res_pipeline, _ = refine_behavior_segments(
        [ev],
        store,
        binding,
        scale=scale,
        enable_huddle_sliding=False,
        enable_approach_requalification=False,
        enable_fine_cropping=True,
    )
    assert len(res_pipeline) == 1
    assert res_pipeline[0]["start_frame"] == 0
    assert res_pipeline[0]["end_frame"] == res_direct[0]["end_frame"]


def test_refine_social_clustering_coalesces_short_dropout_without_fabricating_frames():
    fps = 30.0
    scale = {"cm_per_pixel": 0.1}

    # Short occlusion gap (20 frames = 0.67s <= 2.0s): coalesce while keeping exact support (> 3.0s total)
    rows_gap = []
    for f in range(120):
        dets = [
            _make_detection(1, (300.0, 300.0)),
            _make_detection(2, (330.0, 300.0)),
        ]
        if f < 40:
            t = min(1.0, f / 29.0)
            dets.append(_make_detection(3, (600.0 - 280.0 * t, 300.0 + 20.0 * t)))
        elif f >= 60:
            dets.append(_make_detection(3, (320.0, 320.0)))
        rows_gap.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    frag_a = {
        "event_id": "sc_frag_a",
        "canonical_behavior": "social_clustering",
        "behavior": "Social clustering",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": 40,
        "canonical_support_frame_intervals": [[0, 40]],
    }
    frag_b = {
        "event_id": "sc_frag_b",
        "canonical_behavior": "social_clustering",
        "behavior": "Social clustering",
        "mouse_ids": [1, 2, 3],
        "start_frame": 60,
        "end_frame": 120,
        "canonical_support_frame_intervals": [[60, 120]],
    }
    res_coalesced = refine_social_clustering_segments(
        [frag_b, frag_a],
        _DummyStore(rows_gap),
        {"source_video": {"fps": fps, "frame_count": 120}},
        scale=scale,
    )
    assert len(res_coalesced) == 1
    assert res_coalesced[0]["start_frame"] == 0
    assert 100 <= res_coalesced[0]["end_frame"] <= 120
    assert res_coalesced[0]["duration_s"] > 3.0
    assert res_coalesced[0]["canonical_support_frame_intervals"] == [[0, 40], [60, res_coalesced[0]["end_frame"]]]

    # Confirmed all-observed dispersal in the gap must prevent coalescing + reject zero-motion teleport
    rows_disp = []
    for f in range(170):
        dets = [
            _make_detection(1, (300.0, 300.0)),
            _make_detection(2, (330.0, 300.0)),
        ]
        if f < 25:
            t = f / 24.0
            dets.append(_make_detection(3, (550.0 - 230.0 * t, 300.0 + 20.0 * t)))
        elif f < 105:
            dets.append(_make_detection(3, (320.0, 320.0)))
        elif f < 120:
            # All 3 mice observed dispersed > 1.25 * 10 cm
            dets.append(_make_detection(3, (600.0, 300.0)))
        elif f >= 125:
            # Frames 120..124 drop out, then mouse 3 reappears dense with zero adjacent convergence
            dets.append(_make_detection(3, (320.0, 320.0)))
        rows_disp.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})

    res_split = refine_social_clustering_segments(
        [
            {
                "event_id": "sc_1",
                "canonical_behavior": "social_clustering",
                "behavior": "Social clustering",
                "mouse_ids": [1, 2, 3],
                "start_frame": 0,
                "end_frame": 105,
            },
            {
                "event_id": "sc_2",
                "canonical_behavior": "social_clustering",
                "behavior": "Social clustering",
                "mouse_ids": [1, 2, 3],
                "start_frame": 125,
                "end_frame": 170,
            },
        ],
        _DummyStore(rows_disp),
        {"source_video": {"fps": fps, "frame_count": 170}},
        scale=scale,
    )
    assert len(res_split) == 1
    assert res_split[0]["start_frame"] == 0
    assert res_split[0]["end_frame"] <= 110


def test_refine_social_clustering_trims_tail_redispersal_and_rejects_invalid():
    fps = 30.0
    scale = {"cm_per_pixel": 0.1}
    binding_120 = {"source_video": {"fps": fps, "frame_count": 120}}
    binding_150 = {"source_video": {"fps": fps, "frame_count": 150}}

    # 1. Sustained tail re-dispersal is trimmed cleanly after >3.0s convergence + dense hold
    rows_redisp = []
    for f in range(150):
        if f < 30:
            t = f / 29.0
            x3, y3 = 600.0 - 280.0 * t, 300.0 + 20.0 * t
        elif f < 105:
            x3, y3 = 320.0, 320.0
        else:
            x3, y3 = 600.0, 300.0
        rows_redisp.append(
            {
                "frame": f,
                "source_frame": f,
                "time": f / fps,
                "detections": [
                    _make_detection(1, (300.0, 300.0)),
                    _make_detection(2, (330.0, 300.0)),
                    _make_detection(3, (x3, y3)),
                ],
            }
        )
    res_redisp = refine_social_clustering_segments(
        [
            {
                "event_id": "sc_redisp",
                "canonical_behavior": "social_clustering",
                "behavior": "Social clustering",
                "mouse_ids": [1, 2, 3],
                "start_frame": 0,
                "end_frame": 150,
            }
        ],
        _DummyStore(rows_redisp),
        binding_150,
        scale=scale,
    )
    assert len(res_redisp) == 1
    assert 100 <= res_redisp[0]["end_frame"] <= 110
    assert res_redisp[0]["duration_s"] > 3.0

    # 2. Brief <0.5s pass-through rejected (rad <= 10 cm for 12 frames = 0.40s < 0.50s)
    rows_brief = []
    for f in range(60):
        if f < 10:
            x3 = 750.0 - 45.0 * f
        elif f < 16:
            x3 = 320.0
        elif f < 26:
            x3 = 345.0 + 45.0 * (f - 16)
        else:
            x3 = 750.0
        rows_brief.append(
            {
                "frame": f,
                "source_frame": f,
                "time": f / fps,
                "detections": [
                    _make_detection(1, (300.0, 300.0)),
                    _make_detection(2, (330.0, 300.0)),
                    _make_detection(3, (x3, 300.0)),
                ],
            }
        )
    assert (
        refine_social_clustering_segments(
            [
                {
                    "event_id": "sc_brief",
                    "canonical_behavior": "social_clustering",
                    "behavior": "Social clustering",
                    "mouse_ids": [1, 2, 3],
                    "start_frame": 0,
                    "end_frame": 60,
                }
            ],
            _DummyStore(rows_brief),
            {"source_video": {"fps": fps, "frame_count": 60}},
            scale=scale,
        )
        == []
    )

    # 3. Already-dense static cluster and missing ghost ID rejected
    rows_dense = [
        {
            "frame": f,
            "source_frame": f,
            "time": f / fps,
            "detections": [
                _make_detection(1, (300.0, 300.0)),
                _make_detection(2, (320.0, 300.0)),
                _make_detection(3, (310.0, 315.0)),
            ],
        }
        for f in range(90)
    ]
    assert (
        refine_social_clustering_segments(
            [
                {
                    "event_id": "sc_static",
                    "canonical_behavior": "social_clustering",
                    "behavior": "Social clustering",
                    "mouse_ids": [1, 2, 3],
                    "start_frame": 0,
                    "end_frame": 90,
                }
            ],
            _DummyStore(rows_dense),
            {"source_video": {"fps": fps, "frame_count": 90}},
            scale=scale,
        )
        == []
    )
    assert (
        refine_social_clustering_segments(
            [
                {
                    "event_id": "sc_ghost",
                    "canonical_behavior": "social_clustering",
                    "behavior": "Social clustering",
                    "mouse_ids": [1, 2, 99],
                    "start_frame": 0,
                    "end_frame": 120,
                }
            ],
            _DummyStore(rows_redisp),
            binding_120,
            scale=scale,
        )
        == []
    )

    # 3b. Already-dense huddle whose pre-dense occlusion never exceeded env_cm is rejected
    rows_inner_huddle = []
    for f in range(90):
        dets = [
            _make_detection(1, (300.0, 300.0)),
            _make_detection(2, (330.0, 300.0)),
        ]
        if 15 <= f < 30:
            x3 = 385.0 - 60.0 * ((f - 15) / 14.0)
            dets.append(_make_detection(3, (x3, 300.0)))
        elif f >= 30:
            x3 = 325.0 + 40.0 * ((f % 6) / 5.0) if f < 60 else 320.0
            dets.append(_make_detection(3, (x3, 305.0)))
        rows_inner_huddle.append({"frame": f, "source_frame": f, "time": f / fps, "detections": dets})
    assert (
        refine_social_clustering_segments(
            [
                {
                    "event_id": "sc_inner_huddle",
                    "canonical_behavior": "social_clustering",
                    "behavior": "Social clustering",
                    "mouse_ids": [1, 2, 3],
                    "start_frame": 0,
                    "end_frame": 90,
                }
            ],
            _DummyStore(rows_inner_huddle),
            {"source_video": {"fps": fps, "frame_count": 90}},
            scale=scale,
        )
        == []
    )

    # 4. Synchronous parallel group locomotion (>3.0s) masquerading as formation rejected
    rows_gloco = []
    for f in range(120):
        t = f / 119.0
        dx = 250.0 * t
        s = min(1.0, f / 30.0)
        rows_gloco.append(
            {
                "frame": f,
                "source_frame": f,
                "time": f / fps,
                "detections": [
                    _make_detection(1, (100.0 + dx, 80.0 + 20.0 * s)),
                    _make_detection(2, (100.0 + dx, 280.0 - 60.0 * s)),
                    _make_detection(3, (220.0 + dx, 180.0 - 20.0 * s)),
                ],
            }
        )
    assert (
        refine_social_clustering_segments(
            [
                {
                    "event_id": "sc_gloco",
                    "canonical_behavior": "social_clustering",
                    "behavior": "Social clustering",
                    "mouse_ids": [1, 2, 3],
                    "start_frame": 0,
                    "end_frame": 120,
                }
            ],
            _DummyStore(rows_gloco),
            binding_120,
            scale=scale,
        )
        == []
    )

    # 5. Convergence + dense gathering <= 3.0s (90 frames at 30fps) must be rejected
    assert (
        refine_social_clustering_segments(
            [
                {
                    "event_id": "sc_exact_3s",
                    "canonical_behavior": "social_clustering",
                    "behavior": "Social clustering",
                    "mouse_ids": [1, 2, 3],
                    "start_frame": 0,
                    "end_frame": 90,
                }
            ],
            _DummyStore(rows_redisp[:90]),
            {"source_video": {"fps": fps, "frame_count": 90}},
            scale=scale,
        )
        == []
    )


def test_refine_dispersal_preserves_post_peak_expansion_and_prestart_compact_lookback():
    fps = 30.0
    n = 270
    scale = {"cm_per_pixel": 0.1}
    binding = {"source_video": {"fps": fps, "frame_count": n}}

    rows_sustained = []
    for f in range(n):
        if f < 30:
            p1, p2, p3 = (300.0, 300.0), (320.0, 300.0), (310.0, 315.0)
        elif f < 120:
            t = (f - 29) / 90.0
            p1 = (300.0 - 150.0 * t, 300.0 - 150.0 * t)
            p2 = (320.0 + 180.0 * t, 300.0 - 150.0 * t)
            p3 = (310.0, 315.0 + 185.0 * t)
        else:
            p1, p2, p3 = (180.0, 180.0), (460.0, 180.0), (310.0, 440.0)
        rows_sustained.append(
            {
                "frame": f,
                "source_frame": f,
                "time": f / fps,
                "detections": [
                    _make_detection(1, p1),
                    _make_detection(2, p2),
                    _make_detection(3, p3),
                ],
            }
        )

    store_sus = _DummyStore(rows_sustained)
    res_full = refine_dispersal_segments(
        [
            {
                "event_id": "disp_full",
                "canonical_behavior": "dispersal",
                "behavior": "Dispersal",
                "mouse_ids": [1, 2, 3],
                "start_frame": 0,
                "end_frame": n,
            }
        ],
        store_sus,
        binding,
        scale=scale,
    )
    assert len(res_full) == 1
    assert res_full[0]["start_frame"] == 0
    assert res_full[0]["end_frame"] == n

    # Pre-start compact lookback: event starts after radial expansion exceeded cluster_radius_px
    res_lookback = refine_dispersal_segments(
        [
            {
                "event_id": "disp_trimmed_start",
                "canonical_behavior": "dispersal",
                "behavior": "Dispersal",
                "mouse_ids": [1, 2, 3],
                "start_frame": 90,
                "end_frame": n,
            }
        ],
        store_sus,
        binding,
        scale=scale,
    )
    assert len(res_lookback) == 1
    assert res_lookback[0]["start_frame"] == 90
    assert res_lookback[0]["end_frame"] == n

    # Parameters duration forwarding & missing-ID rejection
    assert (
        refine_dispersal_segments(
            [
                {
                    "event_id": "disp_short_param",
                    "canonical_behavior": "dispersal",
                    "behavior": "Dispersal",
                    "mouse_ids": [1, 2, 3],
                    "start_frame": 0,
                    "end_frame": n,
                }
            ],
            store_sus,
            binding,
            scale=scale,
            parameters=HeuristicParameters(dispersal_min_duration_s=10.0),
        )
        == []
    )
    assert (
        refine_dispersal_segments(
            [
                {
                    "event_id": "disp_ghost",
                    "canonical_behavior": "dispersal",
                    "behavior": "Dispersal",
                    "mouse_ids": [1, 2, 99],
                    "start_frame": 0,
                    "end_frame": n,
                }
            ],
            store_sus,
            binding,
            scale=scale,
        )
        == []
    )

    # Sustained tail reconvergence trimmed cleanly before reconvergence onset (>5.0s retained)
    rows_reconv = []
    for f in range(n):
        if f < 165:
            rows_reconv.append(rows_sustained[f])
        else:
            rows_reconv.append(
                {
                    "frame": f,
                    "source_frame": f,
                    "time": f / fps,
                    "detections": [
                        _make_detection(1, (300.0, 300.0)),
                        _make_detection(2, (320.0, 300.0)),
                        _make_detection(3, (310.0, 315.0)),
                    ],
                }
            )
    res_reconv = refine_dispersal_segments(
        [
            {
                "event_id": "disp_reconv",
                "canonical_behavior": "dispersal",
                "behavior": "Dispersal",
                "mouse_ids": [1, 2, 3],
                "start_frame": 0,
                "end_frame": n,
            }
        ],
        _DummyStore(rows_reconv),
        binding,
        scale=scale,
    )
    assert len(res_reconv) == 1
    assert 160 <= res_reconv[0]["end_frame"] <= 170


def test_refine_group_locomotion_respects_strict_duration_and_parameters():
    fps = 30.0
    n = 105
    scale = {"cm_per_pixel": 0.1}
    rows = []
    for f in range(n):
        shift = 4.0 * f
        rows.append(
            {
                "frame": f,
                "source_frame": f,
                "time": f / fps,
                "detections": [
                    _make_detection(1, (100.0 + shift, 100.0 + shift * 0.5)),
                    _make_detection(2, (125.0 + shift, 100.0 + shift * 0.5)),
                    _make_detection(3, (112.0 + shift, 125.0 + shift * 0.5)),
                ],
            }
        )
    store = _DummyStore(rows)
    binding = {"source_video": {"fps": fps, "frame_count": n}}
    ev_exact_3s = {
        "event_id": "gl_exact_3s",
        "canonical_behavior": "group_locomotion",
        "behavior": "Group locomotion",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": 90,
    }
    ev_over_3s = {
        "event_id": "gl_over_3s",
        "canonical_behavior": "group_locomotion",
        "behavior": "Group locomotion",
        "mouse_ids": [1, 2, 3],
        "start_frame": 0,
        "end_frame": n,
    }

    assert refine_group_locomotion_segments([ev_exact_3s], store, binding, scale=scale) == []
    assert (
        len(
            refine_group_locomotion_segments(
                [ev_exact_3s],
                store,
                binding,
                scale=scale,
                parameters=HeuristicParameters(group_locomotion_min_duration_s=2.5),
            )
        )
        == 1
    )
    assert len(refine_group_locomotion_segments([ev_over_3s], store, binding, scale=scale)) == 1
    assert (
        refine_group_locomotion_segments(
            [ev_over_3s],
            store,
            binding,
            scale=scale,
            parameters=HeuristicParameters(group_locomotion_min_duration_s=4.0),
        )
        == []
    )


def test_all_15_behaviors_have_explicit_clip_min_duration_and_strict_enforcement() -> None:
    from mouse_behavior.behavior.duration_policy import resolve_duration_policy
    from mouse_behavior.behavior.segment_clipping_common import (
        MAX_DURATION_S_BY_BEHAVIOR,
        MIN_CLIP_DURATION_S_BY_BEHAVIOR,
        MIN_PARTICIPANTS_BY_BEHAVIOR,
        min_clip_duration_policy_for_behavior,
        min_clip_duration_s_for_behavior,
        qualify_clip_duration,
    )

    assert set(MIN_CLIP_DURATION_S_BY_BEHAVIOR) == set(MIN_PARTICIPANTS_BY_BEHAVIOR)
    assert len(MIN_CLIP_DURATION_S_BY_BEHAVIOR) == 15
    assert MIN_CLIP_DURATION_S_BY_BEHAVIOR["head_contact"] == (0.4, ">")
    assert MIN_CLIP_DURATION_S_BY_BEHAVIOR["tail_contact"] == (0.4, ">")
    assert MIN_CLIP_DURATION_S_BY_BEHAVIOR["social_clustering"] == (3.0, ">")
    assert MAX_DURATION_S_BY_BEHAVIOR == {
        "huddle": 15.0,
        "dispersal": 9.0,
        "group_locomotion": 9.0,
        "isolation": 20.0,
    }
    assert resolve_duration_policy("head_contact").behavior == "nose_head_contact"
    assert resolve_duration_policy("tail_contact").behavior == "nose_tail_contact"

    fps = 30.0
    for beh, (req_s, comp) in MIN_CLIP_DURATION_S_BY_BEHAVIOR.items():
        assert req_s > 0.0
        assert comp in {">", ">="}
        assert min_clip_duration_policy_for_behavior(beh) == (req_s, comp)
        assert min_clip_duration_s_for_behavior(beh) == req_s

        mids = list(range(1, MIN_PARTICIPANTS_BY_BEHAVIOR[beh] + 1))
        exact_frames = max(1, int(round(req_s * fps)))
        bad_frames = exact_frames if comp == ">" else max(1, exact_frames - 1)
        if comp == ">=" and bad_frames / fps >= req_s - 1e-9:
            bad_frames = max(1, exact_frames - 1)
        good_frames = exact_frames + 1 if comp == ">" else max(1, int(math.ceil(req_s * fps - 1e-9)))
        if bad_frames < good_frames and not (comp == ">=" and (bad_frames / fps) >= req_s - 1e-9):
            bad_ev = {
                "event_id": f"{beh}_bad",
                "canonical_behavior": beh,
                "behavior": beh,
                "mouse_ids": mids,
                "start_frame": 0,
                "end_frame": bad_frames,
                "canonical_support_frame_intervals": [[0, bad_frames]],
            }
            assert qualify_clip_duration(bad_ev, fps)["ok"] is False, f"{beh} accepted {bad_frames} frames"

        good_ev = {
            "event_id": f"{beh}_good",
            "canonical_behavior": beh,
            "behavior": beh,
            "mouse_ids": mids,
            "start_frame": 0,
            "end_frame": good_frames,
            "canonical_support_frame_intervals": [[0, good_frames]],
        }
        assert qualify_clip_duration(good_ev, fps)["ok"] is True, f"{beh} rejected {good_frames} frames"

    # select_behavior_segments enforces calibrated clip minimums across updated thresholds
    candidates = [
        {"event_id": "app_short", "canonical_behavior": "approach", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 24},
        {"event_id": "app_ok", "canonical_behavior": "approach", "mouse_ids": [3, 4], "start_frame": 30, "end_frame": 60},
        {"event_id": "att_exact_05", "canonical_behavior": "attack", "mouse_ids": [1, 2], "start_frame": 100, "end_frame": 115},
        {"event_id": "att_ok", "canonical_behavior": "attack", "mouse_ids": [3, 4], "start_frame": 130, "end_frame": 146},
        {"event_id": "ch_exact_07", "canonical_behavior": "chase", "mouse_ids": [1, 2], "start_frame": 200, "end_frame": 221},
        {"event_id": "ch_ok", "canonical_behavior": "chase", "mouse_ids": [3, 4], "start_frame": 240, "end_frame": 262},
        {"event_id": "hc_exact_04", "canonical_behavior": "nose_head_contact", "mouse_ids": [1, 2], "start_frame": 300, "end_frame": 312},
        {"event_id": "hc_ok", "canonical_behavior": "nose_head_contact", "mouse_ids": [3, 4], "start_frame": 300, "end_frame": 313},
        {"event_id": "tc_exact_04", "canonical_behavior": "nose_tail_contact", "mouse_ids": [1, 2], "start_frame": 400, "end_frame": 412},
        {"event_id": "tc_ok", "canonical_behavior": "nose_tail_contact", "mouse_ids": [3, 4], "start_frame": 400, "end_frame": 413},
        {"event_id": "sc_exact_30", "canonical_behavior": "social_clustering", "mouse_ids": [1, 2, 3], "start_frame": 500, "end_frame": 590},
        {"event_id": "sc_ok", "canonical_behavior": "social_clustering", "mouse_ids": [4, 5, 6], "start_frame": 500, "end_frame": 591},
    ]
    selected, summary = select_behavior_segments(
        candidates,
        binding={"source_video": {"fps": fps}},
        require_closed_boundaries=False,
        require_endpoint_visibility=False,
    )
    assert [e["event_id"] for e in selected] == ["app_ok", "att_ok", "ch_ok", "hc_ok", "tc_ok", "sc_ok"]
    assert summary["rejected_counts"]["duration_policy"] == 6
    assert summary["max_per_behavior"] is None

    # Max duration cap enforcement in qualify_clip_duration (default enforce_max_duration=True)
    for over_ev in (
        {"event_id": "hud_16s", "canonical_behavior": "huddle", "mouse_ids": [1, 2, 3], "start_frame": 0, "end_frame": 480, "canonical_support_frame_intervals": [[0, 480]]},
        {"event_id": "disp_16s", "canonical_behavior": "dispersal", "mouse_ids": [1, 2, 3], "start_frame": 0, "end_frame": 480},
        {"event_id": "gl_10s", "canonical_behavior": "group_locomotion", "mouse_ids": [1, 2, 3], "start_frame": 0, "end_frame": 300, "canonical_support_frame_intervals": [[0, 300]]},
        {"event_id": "iso_21s", "canonical_behavior": "isolation", "mouse_ids": [1], "target_mouse_id": 1, "start_frame": 0, "end_frame": 630, "canonical_support_frame_intervals": [[0, 630]]},
    ):
        diag_rej = qualify_clip_duration(over_ev, fps)
        assert diag_rej["ok"] is False
        assert diag_rej["reason"] == "clip_duration_exceeds_max_cap"
        assert qualify_clip_duration(over_ev, fps, enforce_max_duration=False)["ok"] is True

