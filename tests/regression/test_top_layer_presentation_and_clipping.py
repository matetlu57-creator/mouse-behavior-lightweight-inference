"""Regression tests for 3-layer data preservation, top-layer-only overlay rendering, and top-layer clip projection."""
from __future__ import annotations

import inspect
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from mouse_behavior.behavior.hierarchy_schema import (
    GROUP_PRIORITY_ORDER,
    INDIVIDUAL_PRIORITY_ORDER,
    SOCIAL_PRIORITY_ORDER,
    behavior_layer,
    canonicalize_hierarchy_behavior,
)
from mouse_behavior.behavior.segment_clipping import (
    project_top_layer_clip_segments,
    select_behavior_segments,
)
from mouse_behavior.canonical_video_pipeline import (
    TrackStore,
    run_all_behaviors_pipeline,
    run_pipeline,
)
from mouse_behavior.preprocessing.constants import BEHAVIOR_DISPLAY_PRIORITY
from mouse_behavior.visualization import behavior_packages as packages
from mouse_behavior.visualization.overlay import (
    DISPLAY_PRIORITY,
    build_mouse_overlays,
    build_panel_lines,
    draw_behavior_sidebar,
    event_score,
    filter_top_layer_display_events,
    resolve_event_for_frame,
    select_display_events,
)


def _detections_for_tracks(track_ids: tuple[int, ...]) -> list[dict]:
    rows = []
    for idx, tid in enumerate(track_ids):
        cx = 60 + idx * 120
        cy = 180
        points = [
            [cx + 20, cy, 1.0],
            [cx + 12, cy - 8, 1.0],
            [cx + 12, cy + 8, 1.0],
            [cx, cy, 1.0],
            [cx - 12, cy - 8, 1.0],
            [cx - 12, cy + 8, 1.0],
            [cx - 20, cy, 1.0],
        ]
        rows.append(
            {
                "track_id": tid,
                "box": [cx - 30, cy - 25, cx + 30, cy + 25],
                "keypoints": points,
                "box_confidence": 0.95,
            }
        )
    return rows


def _ev(
    event_id: str,
    canonical: str,
    behavior: str,
    mouse_ids: list[int],
    start: int,
    end: int,
    **extra,
) -> dict:
    rec = {
        "event_id": event_id,
        "canonical_behavior": canonical,
        "behavior": behavior,
        "mouse_ids": list(mouse_ids),
        "start_frame": start,
        "end_frame": end,
        "observed_all_participants_frame_intervals": [[start, end]],
        "observed_all_participants_frame_count": end - start,
    }
    rec.update(extra)
    return rec


def test_default_signatures_enable_top_layer_clip_projection() -> None:
    assert inspect.signature(packages.export_packages).parameters["top_layer_only"].default is True
    assert inspect.signature(run_pipeline).parameters["top_layer_only"].default is True
    assert inspect.signature(run_all_behaviors_pipeline).parameters["top_layer_only"].default is True
    assert inspect.signature(select_behavior_segments).parameters["top_layer_only"].default is False


def test_overlay_and_constants_priority_strictly_align_with_hierarchy_schema() -> None:
    for order in (GROUP_PRIORITY_ORDER, SOCIAL_PRIORITY_ORDER, INDIVIDUAL_PRIORITY_ORDER):
        overlay_scores = [DISPLAY_PRIORITY[beh] for beh in order]
        const_scores = [BEHAVIOR_DISPLAY_PRIORITY[beh] for beh in order]
        assert overlay_scores == sorted(overlay_scores, reverse=True)
        assert len(set(overlay_scores)) == len(order)
        assert const_scores == overlay_scores


def test_overlay_build_mouse_overlays_top_layer_only_across_all_three_layers() -> None:
    events = [
        {"behavior": "huddle", "member_ids": [1, 2, 3], "start_frame": 0, "end_frame": 100, "score": 0.9},
        {"behavior": "attack", "actor_id": 1, "target_id": 2, "pair_key": "1_2", "start_frame": 0, "end_frame": 100, "score": 0.95},
        {"behavior": "stationary", "actor_id": 1, "start_frame": 0, "end_frame": 100, "score": 0.9},
        {"behavior": "approach", "actor_id": 4, "target_id": 5, "pair_key": "4_5", "start_frame": 0, "end_frame": 100, "score": 0.7},
        {"behavior": "chase", "actor_id": 4, "target_id": 5, "pair_key": "4_5", "start_frame": 0, "end_frame": 100, "score": 0.6},
        {"behavior": "moving", "actor_id": 4, "start_frame": 0, "end_frame": 100, "score": 0.8},
        {"behavior": "grooming", "actor_id": 6, "start_frame": 0, "end_frame": 100, "score": 0.5},
        {"behavior": "stationary", "actor_id": 6, "start_frame": 0, "end_frame": 100, "score": 0.9},
    ]
    selected, layer = select_display_events(events)
    overlays = build_mouse_overlays(selected, layer, [1, 2, 3, 4, 5, 6, 7])

    # Mice 1, 2, 3: Group wins; lower Social and Individual labels hidden.
    assert overlays[1].text == "ID 01｜群体：扎堆"
    assert overlays[2].text == "ID 02｜群体：扎堆"
    assert overlays[3].text == "ID 03｜群体：扎堆"
    # Mice 4, 5: No Group; Social wins with Chasing > Approach from hierarchy_schema; Individual hidden.
    assert overlays[4].text == "ID 04｜社交：追逐"
    assert overlays[5].text == "ID 05｜社交：被追逐"
    # Mouse 6: Individual only; Grooming > Static from hierarchy_schema.
    assert overlays[6].text == "ID 06｜个体：理毛"
    # Mouse 7: No active behavior.
    assert overlays[7].text == "ID 07｜仅追踪"


def test_draw_overlay_hides_lower_layer_labels_arrows_and_hud_when_group_active(monkeypatch) -> None:
    texts: list[str] = []
    arrows: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int, int]]] = []
    real_text = packages.cv2.putText
    real_arrow = packages.cv2.arrowedLine

    def text_spy(image, value, *args, **kwargs):
        texts.append(value)
        return real_text(image, value, *args, **kwargs)

    def arrow_spy(image, start, end, color, *args, **kwargs):
        arrows.append((start, end, color))
        return real_arrow(image, start, end, color, *args, **kwargs)

    monkeypatch.setattr(packages.cv2, "putText", text_spy)
    monkeypatch.setattr(packages.cv2, "arrowedLine", arrow_spy)

    dets = _detections_for_tracks((1, 2, 3, 4, 5))
    events = [
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 200),
        _ev(
            "s_atk_in_group",
            "attack",
            "Attack",
            [1, 2],
            0,
            200,
            actor_id=1,
            target_id=2,
            role_support_frame_intervals=[[0, 200]],
        ),
        _ev("i_st1", "stationary", "Static", [1], 0, 200),
        _ev("i_st2", "stationary", "Static", [2], 0, 200),
        _ev(
            "s_ch_out",
            "chase",
            "Chasing",
            [4, 5],
            0,
            200,
            actor_id=4,
            target_id=5,
            role_support_frame_intervals=[[0, 200]],
        ),
        _ev("i_mov4", "moving", "Moving", [4], 0, 200),
    ]
    packages.draw_overlay(np.zeros((360, 720, 3), np.uint8), {"detections": dets}, events, 50)

    # Box labels: single top-layer behavior per mouse, never ">" stacked layers.
    assert "V1 Huddling" in texts
    assert "V2 Huddling" in texts
    assert "V3 Huddling" in texts
    assert "V4 Chasing" in texts
    assert "V5 Chasing" in texts
    assert not any(">" in t and t.startswith(("V1 ", "V2 ", "V3 ", "V4 ", "V5 ")) for t in texts)
    assert not any("Static" in t for t in texts)
    assert not any("Moving" in t for t in texts)

    # Social arrows: Attack 1->2 inside Huddling is suppressed; Chasing 4->5 outside Huddling is drawn.
    social_arrows = [(a, b) for a, b, color in arrows if color == (0, 165, 255)]
    assert len(social_arrows) == 1
    assert social_arrows[0] == ((420, 180), (540, 180))
    assert "Attacker V1" not in texts and "Attacked V2" not in texts
    assert "Chasing V4" in texts and "Chased V5" in texts

    # HUD hides fully-covered Attack [1,2] and Static/Moving, keeps Huddling [1,2,3] and Chasing [4,5].
    assert any(t.startswith("Huddling [1,2,3]") for t in texts)
    assert any(t.startswith("Chasing [4,5]") for t in texts)
    assert not any(t.startswith("Attack [1,2]") for t in texts)


def test_draw_overlay_hides_cross_boundary_social_arrow_touching_group_mouse(monkeypatch) -> None:
    texts: list[str] = []
    arrows: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int, int]]] = []
    real_text = packages.cv2.putText
    real_arrow = packages.cv2.arrowedLine

    monkeypatch.setattr(packages.cv2, "putText", lambda img, val, *a, **kw: (texts.append(val), real_text(img, val, *a, **kw))[1])
    monkeypatch.setattr(packages.cv2, "arrowedLine", lambda img, s, e, c, *a, **kw: (arrows.append((s, e, c)), real_arrow(img, s, e, c, *a, **kw))[1])

    dets = _detections_for_tracks((1, 2, 3, 4))
    events = [
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 200),
        _ev(
            "s_app_cross",
            "approach",
            "Approach",
            [1, 4],
            0,
            200,
            actor_id=4,
            target_id=1,
            role_support_frame_intervals=[[0, 200]],
        ),
        _ev("i_mov4", "moving", "Moving", [4], 0, 200),
    ]
    packages.draw_overlay(np.zeros((360, 640, 3), np.uint8), {"detections": dets}, events, 25)

    assert "V1 Huddling" in texts
    assert "V4 Approach" in texts
    social_arrows = [(a, b) for a, b, color in arrows if color == (0, 165, 255)]
    assert social_arrows == []
    assert "Approached V1" not in texts
    assert "Approaching V4" not in texts


def test_draw_overlay_prefers_higher_priority_social_when_mouse_in_two_pairs(monkeypatch) -> None:
    texts: list[str] = []
    arrows: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int, int]]] = []
    real_text = packages.cv2.putText
    real_arrow = packages.cv2.arrowedLine

    monkeypatch.setattr(packages.cv2, "putText", lambda img, val, *a, **kw: (texts.append(val), real_text(img, val, *a, **kw))[1])
    monkeypatch.setattr(packages.cv2, "arrowedLine", lambda img, s, e, c, *a, **kw: (arrows.append((s, e, c)), real_arrow(img, s, e, c, *a, **kw))[1])

    dets = _detections_for_tracks((1, 2, 3))
    events = [
        _ev(
            "s_app",
            "approach",
            "Approach",
            [1, 3],
            0,
            100,
            actor_id=1,
            target_id=3,
            role_support_frame_intervals=[[0, 100]],
        ),
        _ev(
            "s_atk",
            "attack",
            "Attack",
            [1, 2],
            0,
            100,
            actor_id=1,
            target_id=2,
            role_support_frame_intervals=[[0, 100]],
        ),
    ]
    packages.draw_overlay(np.zeros((360, 480, 3), np.uint8), {"detections": dets}, events, 10)

    assert "V1 Attack" in texts
    assert "V2 Attack" in texts
    assert "V3 Approach" in texts
    social_arrows = [(a, b) for a, b, color in arrows if color == (0, 165, 255)]
    assert social_arrows == [((60, 180), (180, 180))]
    assert "Attacker V1" in texts and "Attacked V2" in texts
    assert "Approaching V1" not in texts


def test_overlay_accepts_canonical_mouse_ids_schema() -> None:
    events = [
        {"canonical_behavior": "huddle", "behavior": "Huddling", "mouse_ids": [1, 2, 3], "start_frame": 0, "end_frame": 50, "score": 1.0},
        {"canonical_behavior": "together", "behavior": "Together", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 50, "score": 0.9},
        {"canonical_behavior": "moving", "behavior": "Moving", "mouse_ids": [4], "start_frame": 0, "end_frame": 50, "score": 0.8},
    ]
    selected, layer = select_display_events(events)
    overlays = build_mouse_overlays(selected, layer, [1, 2, 3, 4])
    assert overlays[1].text == "ID 01｜群体：扎堆"
    assert overlays[2].text == "ID 02｜群体：扎堆"
    assert overlays[3].text == "ID 03｜群体：扎堆"
    assert overlays[4].text == "ID 04｜个体：移动"


def test_project_top_layer_clip_segments_full_containment_partial_split_and_short_residual() -> None:
    fps = 30.0
    events = [
        # Group: Huddling on [1, 2, 3] during [0, 300)
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 300),
        # Social completely inside Group -> suppressed
        _ev("s_tog_in", "together", "Together", [1, 2], 0, 300),
        # Individual completely inside Group -> suppressed
        _ev("i_st1", "stationary", "Static", [1], 0, 300),
        # Outside Group: Social Approach [4, 5] during [90, 150) (2.0s)
        _ev(
            "s_app_out",
            "approach",
            "Approach",
            [4, 5],
            90,
            150,
            actor_id=4,
            target_id=5,
            role_support_frame_intervals=[[90, 150]],
        ),
        # Mouse 4 Moving [0, 300): split around [90, 150) into [0, 90) (3.0s) and [150, 300) (5.0s)
        _ev("i_mov4", "moving", "Moving", [4], 0, 300),
        # Mouse 5 Moving [80, 155): residuals [80, 90) (0.33s) and [150, 155) (0.17s) < 0.5s -> both dropped
        _ev("i_mov5", "moving", "Moving", [5], 80, 155),
        # Mouse 6 untouched Individual
        _ev("i_mov6", "moving", "Moving", [6], 0, 120),
    ]

    projected, audit = project_top_layer_clip_segments(events, fps)
    summary = [
        (ev["canonical_behavior"], tuple(ev["mouse_ids"]), ev["start_frame"], ev["end_frame"])
        for ev in projected
    ]
    assert summary == [
        ("huddle", (1, 2, 3), 0, 300),
        ("approach", (4, 5), 90, 150),
        ("moving", (4,), 0, 90),
        ("moving", (4,), 150, 300),
        ("moving", (6,), 0, 120),
    ]
    assert audit["suppressed_social_by_group"] == 1
    assert audit["suppressed_individual_by_upper"] == 1
    assert audit["trimmed_or_split_individual_by_upper"] == 2
    assert audit["dropped_short_residuals_after_projection"] == 2
    assert audit["suppressed_events"] == 3

    # Trimmed fragments carry unique event_ids, parent reference, and clipped intervals.
    mov4_frags = [ev for ev in projected if ev["canonical_behavior"] == "moving" and ev["mouse_ids"] == [4]]
    assert len(mov4_frags) == 2
    assert mov4_frags[0]["event_id"] != mov4_frags[1]["event_id"]
    assert all(ev["parent_candidate_event_id"] == "i_mov4" for ev in mov4_frags)
    assert mov4_frags[0]["observed_all_participants_frame_intervals"] == [[0, 90]]
    assert mov4_frags[1]["observed_all_participants_frame_intervals"] == [[150, 300]]

    # Projection is strictly idempotent.
    projected_again, audit_again = project_top_layer_clip_segments(projected, fps)
    assert projected_again == projected
    assert audit_again["suppressed_events"] == 0


def test_project_top_layer_cascade_group_trims_social_which_trims_individual_and_isolation() -> None:
    fps = 30.0
    events = [
        # Group [1, 2, 3] on [0, 180) (6.0s)
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 180),
        # Social [1, 2] on [120, 240): masked on [120, 180) -> survives on [180, 240) (2.0s >= 1.0s)
        _ev(
            "s_app",
            "approach",
            "Approach",
            [1, 2],
            120,
            240,
            actor_id=1,
            target_id=2,
            role_support_frame_intervals=[[120, 240]],
            role_unknown_frame_intervals=[[130, 140], [190, 200]],
        ),
        # Individual [1] on [0, 300): masked by Group [0, 180) AND surviving Social [180, 240) -> [240, 300) (2.0s)
        _ev("i_mov1", "moving", "Moving", [1], 0, 300),
        # Isolation [9] on [0, 330) (11.0s) masks Static [9] on [0, 330)
        _ev("g_iso9", "isolation", "Isolation", [9], 0, 330, target_mouse_id=9),
        _ev("i_st9", "stationary", "Static", [9], 0, 330),
        # Non-canonical posture review event passes through untouched
        _ev("rev_1", "posture_review", "PostureReview", [8], 10, 40),
    ]

    projected, audit = project_top_layer_clip_segments(events, fps)
    assert [
        (ev["canonical_behavior"], tuple(ev["mouse_ids"]), ev["start_frame"], ev["end_frame"])
        for ev in projected
    ] == [
        ("huddle", (1, 2, 3), 0, 180),
        ("approach", (1, 2), 180, 240),
        ("moving", (1,), 240, 300),
        ("isolation", (9,), 0, 330),
        ("posture_review", (8,), 10, 40),
    ]
    app = next(ev for ev in projected if ev["canonical_behavior"] == "approach")
    assert app["role_support_frame_intervals"] == [[180, 240]]
    assert app["role_unknown_frame_intervals"] == [[190, 200]]
    assert audit["passthrough_non_canonical"] == 1

    # Also verify select_behavior_segments(..., top_layer_only=True) matches.
    selected, sel_summary = select_behavior_segments(
        events,
        binding={"source_video": {"fps": fps, "frame_count": 360}},
        require_closed_boundaries=False,
        require_endpoint_visibility=False,
        top_layer_only=True,
    )
    assert "top_layer_projection" in sel_summary
    assert {(ev["canonical_behavior"], tuple(ev["mouse_ids"]), ev["start_frame"], ev["end_frame"]) for ev in selected} == {
        ("huddle", (1, 2, 3), 0, 180),
        ("approach", (1, 2), 180, 240),
        ("moving", (1,), 240, 300),
        ("isolation", (9,), 0, 330),
        ("posture_review", (8,), 10, 40),
    }


def test_project_top_layer_edge_cases_empty_and_invalid_inputs(tmp_path: Path) -> None:
    empty, audit = project_top_layer_clip_segments([], 30.0)
    assert empty == []
    assert audit["input_count"] == 0 and audit["output_count"] == 0
    with pytest.raises(ValueError, match="fps"):
        project_top_layer_clip_segments([], 0.0)
    with pytest.raises(ValueError, match="top_layer_only"):
        select_behavior_segments([], top_layer_only="yes")  # type: ignore[arg-type]
    out_dir = tmp_path / "bad_pipeline_flag"
    with pytest.raises(ValueError, match="top_layer_only must be a boolean"):
        run_pipeline(
            tmp_path / "absent.mp4",
            None,
            out_dir,
            tmp_path / "config.yaml",
            top_layer_only=1,  # type: ignore[arg-type]
        )
    assert not out_dir.exists()


def test_export_packages_top_layer_only_default_and_opt_out(tmp_path: Path) -> None:
    fps, frame_count = 10.0, 120
    video = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 96))
    assert writer.isOpened()
    for idx in range(frame_count):
        writer.write(np.full((96, 160, 3), (idx * 2, 40, 220 - idx), np.uint8))
    writer.release()

    database = tmp_path / "tracks.sqlite"
    with sqlite3.connect(database) as conn:
        conn.execute("CREATE TABLE frames(frame INTEGER PRIMARY KEY,payload TEXT)")
        for idx in range(frame_count):
            row = {"frame": idx, "source_frame": idx, "time": idx / fps, "source_fps": fps, "detections": []}
            conn.execute("INSERT INTO frames VALUES(?,?)", (idx, json.dumps(row)))
    store = TrackStore(database)
    binding = {
        "source_video": {
            "path": str(video),
            "sha256": packages._sha256(video),
            "fps": fps,
            "frame_count": frame_count,
            "width": 160,
            "height": 96,
        },
        "cache_status_sha256": "synthetic",
        "chunk_sha256": {},
    }
    events = [
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 80),
        _ev("s_tog", "together", "Together", [1, 2], 0, 80),
        _ev("i_st1", "stationary", "Static", [1], 0, 80),
        _ev("i_mov4", "moving", "Moving", [4], 10, 40),
    ]

    # Invalid top_layer_only rejected before creating output directory.
    with pytest.raises(ValueError, match="top_layer_only must be a boolean"):
        packages.export_packages(tmp_path / "bad_flag", video, store, events, binding, {}, top_layer_only=1)  # type: ignore[arg-type]
    assert not (tmp_path / "bad_flag").exists()

    # Default top_layer_only=True exports only Huddling [1,2,3] and Moving [4].
    rows_top = packages.export_packages(
        tmp_path / "clips_top",
        video,
        store,
        events,
        binding,
        {},
        original_video=True,
        clip_preset="ultrafast",
    )
    assert [(r["canonical_behavior"], r["mouse_ids"]) for r in rows_top] == [
        ("huddle", [1, 2, 3]),
        ("moving", [4]),
    ]

    # Explicit top_layer_only=False exports all 4 events across all 3 layers.
    rows_all = packages.export_packages(
        tmp_path / "clips_all",
        video,
        store,
        events,
        binding,
        {},
        original_video=True,
        clip_preset="ultrafast",
        top_layer_only=False,
    )
    assert len(rows_all) == 4


def test_end_to_end_run_pipeline_preserves_3_layers_in_hierarchy_and_exports_top_layer_clips(tmp_path: Path) -> None:
    """Synthetic 4-mouse video: mice 1,2,3 huddle together while mouse 4 moves independently.

    Verifies:
      - hierarchical_events.json retains all 3 non-conflicting layers (Group + Social + Individual)
      - clips/ & manifest.json export strictly top-layer clips (zero lower-layer clips on covered frames)
      - run_receipt.json records clip_top_layer_only=True and projection audit
    """
    import gzip
    import pickle

    fps, frame_count = 10.0, 65
    video = tmp_path / "huddle_and_mover.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    assert writer.isOpened()
    for f in range(frame_count):
        writer.write(np.full((240, 320, 3), (20 + f * 2, 30, 210 - f * 2), np.uint8))
    writer.release()

    cache = tmp_path / "cache"
    cache.mkdir()
    model = tmp_path / "model.pt"
    model.write_bytes(b"synthetic model fixture")

    def _mouse_det(tid: int, cx: float, cy: float) -> dict:
        pts = np.array(
            [
                [cx + 15.0, cy],
                [cx + 10.0, cy - 4.0],
                [cx + 10.0, cy + 4.0],
                [cx + 5.0, cy],
                [cx - 6.0, cy - 4.0],
                [cx - 6.0, cy + 4.0],
                [cx - 15.0, cy],
            ],
            dtype=float,
        )
        return {
            "visual_track_id": tid,
            "keypoints_px": pts,
            "keypoint_conf": np.ones(7),
            "bbox_xyxy": [cx - 18.0, cy - 10.0, cx + 18.0, cy + 10.0],
            "box_conf": 0.95,
        }

    rows = []
    for f in range(frame_count):
        dets = [
            _mouse_det(1, 60.0, 60.0),
            _mouse_det(2, 66.0, 62.0),
            _mouse_det(3, 62.0, 66.0),
            _mouse_det(4, 150.0 + f * 2.2, 200.0),
        ]
        rows.append({"frame": f, "timestamp_seconds": f / fps, "pose_detections": dets})

    with gzip.open(cache / "yolo_results.000000.000000.pkl.gz", "wb") as handle:
        pickle.dump(rows, handle)
    (cache / "yolo_results_status.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "video": str(video),
                "total_frames": frame_count,
                "next_frame": frame_count,
                "chunk_count": 1,
                "fps": fps,
                "trajectory_schema_version": 1,
                "tracking_backend": "ultralytics",
                "model": str(model),
            }
        ),
        encoding="utf-8",
    )
    receipt_path = tmp_path / "source_receipt.json"
    receipt_path.write_text(
        json.dumps(
            {
                "source_video": {
                    "path": str(video),
                    "sha256": packages._sha256(video),
                    "fps": fps,
                    "frame_count": frame_count,
                },
                "model": {"path": str(model), "sha256": packages._sha256(model)},
                "cache_directory": str(cache),
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "run_top_layer"
    config = Path(__file__).resolve().parents[2] / "configs/default.yaml"
    receipt = run_pipeline(
        video,
        cache,
        out_dir,
        config,
        mode="all",
        source_receipt=receipt_path,
        clip_preset="ultrafast",
    )
    assert receipt["status"] == "complete"
    assert receipt["clip_top_layer_only"] is True
    assert receipt["clip_top_layer_projection"]["enabled"] is True

    hier = json.loads((out_dir / "hierarchical_events.json").read_text(encoding="utf-8"))
    assert hier["containment_consistency"]["all_invariants_clean"] is True
    assert hier["layers"]["group"], "expected Huddling group event on mice 1,2,3"
    assert hier["layers"]["social"], "expected underlying social event(s) inside group"
    assert hier["layers"]["individual"], "expected underlying individual events for all mice"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    clips = manifest["clips"]
    assert clips
    assert len(clips) < receipt["event_count"]

    # Strict cross-layer non-overlap invariant across all exported clips for every mouse and frame.
    from mouse_behavior.behavior.hierarchy_schema import behavior_layer

    by_mouse_frame: dict[tuple[int, int], set[str]] = {}
    for clip in clips:
        layer = behavior_layer(clip["canonical_behavior"])
        assert layer is not None
        for mid in clip["mouse_ids"]:
            for fn in range(clip["start_frame"], clip["end_frame"]):
                by_mouse_frame.setdefault((int(mid), fn), set()).add(layer)
    for (mid, fn), layers in by_mouse_frame.items():
        assert len(layers) == 1, f"mouse {mid} frame {fn} exported multiple clip layers: {layers}"

    # Mouse 4 (outside huddle) still gets its Moving clip.
    assert any(clip["canonical_behavior"] == "moving" and clip["mouse_ids"] == [4] for clip in clips)

    # Verify scripts/run_canonical_behavior_video.py CLI flags (--all-layer-clips and --top-layer-only)
    # via real subprocess execution reusing the completed inference run (--events-from).
    script_path = Path(__file__).resolve().parents[2] / "scripts/run_canonical_behavior_video.py"
    cli_all_dir = tmp_path / "cli_all_layers"
    res_all = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--video",
            str(video),
            "--events-from",
            str(out_dir),
            "--output",
            str(cli_all_dir),
            "--config",
            str(config),
            "--mode",
            "clips",
            "--clip-preset",
            "ultrafast",
            "--all-layer-clips",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_all.returncode == 0, res_all.stderr
    receipt_all = json.loads((cli_all_dir / "run_receipt.json").read_text(encoding="utf-8"))
    assert receipt_all["status"] == "complete"
    assert receipt_all["clip_top_layer_only"] is False
    assert receipt_all["clip_count"] == receipt_all["event_count"] > receipt["clip_count"]

    cli_top_dir = tmp_path / "cli_top_layer"
    res_top = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--video",
            str(video),
            "--events-from",
            str(out_dir),
            "--output",
            str(cli_top_dir),
            "--config",
            str(config),
            "--mode",
            "clips",
            "--clip-preset",
            "ultrafast",
            "--top-layer-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_top.returncode == 0, res_top.stderr
    receipt_top = json.loads((cli_top_dir / "run_receipt.json").read_text(encoding="utf-8"))
    assert receipt_top["status"] == "complete"
    assert receipt_top["clip_top_layer_only"] is True
    assert receipt_top["clip_count"] == receipt["clip_count"]


def test_overlay_event_score_honors_canonical_score_and_breaks_same_layer_ties() -> None:
    assert event_score({"behavior": "huddle", "score": 0.95}) == pytest.approx(0.95)
    assert event_score({"behavior": "huddle", "mean_score": 0.82}) == pytest.approx(0.82)
    assert event_score({"behavior": "huddle", "mean_behavior_confidence": 0.71}) == pytest.approx(0.71)
    assert event_score({"behavior": "huddle", "peak_score": 0.5, "score": 0.95}) == pytest.approx(0.5)
    assert event_score({"behavior": "huddle", "peak_score": True, "score": 0.64}) == pytest.approx(0.64)
    assert event_score({"behavior": "huddle", "peak_score": None, "score": 0.42}) == pytest.approx(0.42)
    assert event_score({"behavior": "huddle"}) == 0.0

    # Mouse 1 is actor in high-score Attack (0.95) and target in low-score Attack (0.10).
    # Must choose actor ("攻击"), never tie-break alphabetically to "被攻击".
    hi = {"behavior": "attack", "actor_id": 1, "target_id": 2, "pair_key": "1_2", "score": 0.95}
    lo = {"behavior": "attack", "actor_id": 3, "target_id": 1, "pair_key": "3_1", "score": 0.10}
    selected, layer = select_display_events([lo, hi])
    assert selected[0]["pair_key"] == "1_2"
    overlays = build_mouse_overlays(selected, layer, [1, 2, 3])
    assert overlays[1].text == "ID 01｜社交：攻击"


def test_overlay_group_participant_schemas_and_sidebar_top_layer_filtering(monkeypatch) -> None:
    # Isolation with target_mouse_id (even if mouse_ids contains extra context IDs) and actor_id.
    iso_tid = {"behavior": "isolation", "target_mouse_id": 5, "mouse_ids": [1, 2, 5], "score": 1.0}
    iso_actor = {"behavior": "isolation", "actor_id": 6, "score": 1.0}
    hud_pid = {"behavior": "huddle", "participant_ids": [1, 2, 3], "score": 1.0}
    atk = {"behavior": "attack", "actor_id": 1, "target_id": 2, "pair_key": "1_2", "score": 0.9}
    stat_1 = {"behavior": "stationary", "actor_id": 1, "score": 0.8}
    stat_5 = {"behavior": "stationary", "actor_id": 5, "score": 0.8}
    stat_6 = {"behavior": "stationary", "actor_id": 6, "score": 0.8}

    selected, layer = select_display_events([iso_tid, iso_actor, hud_pid, atk, stat_1, stat_5, stat_6])
    overlays = build_mouse_overlays(selected, layer, [1, 2, 3, 5, 6])
    assert overlays[1].text == "ID 01｜群体：扎堆"
    assert overlays[2].text == "ID 02｜群体：扎堆"
    assert overlays[3].text == "ID 03｜群体：扎堆"
    assert overlays[5].text == "ID 05｜群体：孤立"
    assert overlays[6].text == "ID 06｜群体：孤立"

    # Top-layer display filtering hides covered Attack & Static while retaining Group events.
    visible, vis_layer = filter_top_layer_display_events(selected, [1, 2, 3, 5, 6])
    assert vis_layer == "group"
    assert {ev["behavior"] for ev in visible} == {"huddle", "isolation"}
    panel = build_panel_lines(visible, vis_layer)
    assert "群体行为" in panel[0]
    assert "攻击" not in panel[1]
    assert "静止" not in panel[1]

    # Legacy group event without member IDs stays visible in summary.
    legacy_group = {"behavior": "huddle", "pair_key": "group", "peak_score": 1.0}
    vis_legacy, lay_legacy = filter_top_layer_display_events([legacy_group], [1, 2])
    assert len(vis_legacy) == 1 and lay_legacy == "group"

    # resolve_event_for_frame clears stale target_mouse_id when member_trace resolves.
    traced_iso = {
        "behavior": "isolation",
        "target_mouse_id": 99,
        "member_trace": [{"member_ids": [7], "start_frame": 0, "end_frame": 10}],
    }
    resolved = resolve_event_for_frame(traced_iso, 5)
    assert resolved is not None
    assert "target_mouse_id" not in resolved
    assert build_mouse_overlays([resolved], "group", [7, 99])[7].text == "ID 07｜群体：孤立"
    assert build_mouse_overlays([resolved], "group", [7, 99])[99].text == "ID 99｜仅追踪"

    # draw_behavior_sidebar uses filtered top-layer events for its summary lines.
    captured_panel_args: list[tuple[list[dict], str]] = []
    real_build_panel = build_panel_lines

    def panel_spy(ev_list, lay_str, empty_text=None):
        captured_panel_args.append((list(ev_list), lay_str))
        return real_build_panel(ev_list, lay_str, empty_text)

    monkeypatch.setattr("mouse_behavior.visualization.overlay.build_panel_lines", panel_spy)
    draw_behavior_sidebar(
        np.zeros((240, 320, 3), dtype=np.uint8),
        frame_index=0,
        total_frames=10,
        fps=30.0,
        active_event_count=len(selected),
        display_events=selected,
        display_layer=layer,
        mouse_overlays=overlays,
        valid_ids=[1, 2, 3, 5, 6],
    )
    assert captured_panel_args
    shown_events, shown_layer = captured_panel_args[-1]
    assert shown_layer == "group"
    assert {ev["behavior"] for ev in shown_events} == {"huddle", "isolation"}


def test_draw_overlay_handles_missing_optional_fields_none_roles_and_isolation_target_mouse_id(monkeypatch) -> None:
    texts: list[str] = []
    real_text = packages.cv2.putText
    monkeypatch.setattr(
        packages.cv2,
        "putText",
        lambda img, val, *a, **kw: (texts.append(val), real_text(img, val, *a, **kw))[1],
    )
    dets = _detections_for_tracks((1, 2, 3, 9))
    events = [
        # Missing event_id and mouse_ids (legacy unattributed group event)
        {"behavior": "Huddling", "start_frame": 0, "end_frame": 20},
        # Isolation carrying target_mouse_id=9 with extra context mouse_ids=[1,2,3,9]: only mouse 9 is isolated
        {"behavior": "Isolation", "canonical_behavior": "isolation", "target_mouse_id": 9, "mouse_ids": [1, 2, 3, 9], "start_frame": 0, "end_frame": 20},
        # Directed social event with explicit None actor_id/target_id
        {"behavior": "Attack", "canonical_behavior": "attack", "mouse_ids": [1, 2], "actor_id": None, "target_id": None, "start_frame": 0, "end_frame": 20},
        # Contact alias nose_head without canonical_behavior
        {"behavior": "nose_head", "mouse_ids": [2, 3], "start_frame": 0, "end_frame": 20},
        # Individual Static on mouse 9 (must be hidden by Isolation) and mouse 3 (must be hidden by nose_head)
        {"behavior": "Static", "mouse_ids": [9], "start_frame": 0, "end_frame": 20},
        {"behavior": "Static", "mouse_ids": [3], "start_frame": 0, "end_frame": 20},
    ]
    packages.draw_overlay(np.zeros((360, 640, 3), np.uint8), {"detections": dets}, events, 5)
    assert "V9 Isolation" in texts
    assert "V1 Attack" in texts
    assert "V2 Attack" in texts
    assert "V3 nose_head" in texts
    assert "V1 Isolation" not in texts
    assert not any("Static" in t for t in texts)


def test_hierarchy_schema_recognizes_contact_and_chinese_aliases() -> None:
    assert canonicalize_hierarchy_behavior("nose_head") == "nose_head_contact"
    assert canonicalize_hierarchy_behavior("nose_tail") == "nose_tail_contact"
    assert canonicalize_hierarchy_behavior("站立攀爬") == "rearing"
    assert behavior_layer("nose_head") == "social"
    assert behavior_layer("nose_tail") == "social"
    assert behavior_layer("站立攀爬") == "individual"


def test_project_top_layer_intra_layer_overlap_zero_evidence_boundary_status_and_validation() -> None:
    fps = 30.0

    # 1. Intra-layer different-behavior overlaps resolve strictly by hierarchy_schema priority.
    intra_events = [
        _ev("g_clu", "social_clustering", "Social clustering", [1, 2, 3], 0, 300),
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 300),
        _ev("s_tog", "together", "Together", [4, 5], 0, 120),
        _ev("s_atk", "attack", "Attack", [4, 5], 0, 120),
        _ev("i_sta", "stationary", "Static", [6], 0, 120),
        _ev("i_grm", "grooming", "Grooming", [6], 0, 120),
    ]
    proj_intra, aud_intra = project_top_layer_clip_segments(intra_events, fps)
    assert [(ev["canonical_behavior"], tuple(ev["mouse_ids"])) for ev in proj_intra] == [
        ("huddle", (1, 2, 3)),
        ("attack", (4, 5)),
        ("grooming", (6,)),
    ]
    assert aud_intra["suppressed_intra_layer"] == 3
    assert aud_intra["suppressed_events"] == 3

    # 2. Zero-observed / zero-support trimmed residuals are dropped instead of exported empty.
    zero_evidence_events = [
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 180),
        _ev(
            "i_mov_empty_tail",
            "moving",
            "Moving",
            [1],
            0,
            240,
            observed_all_participants_frame_intervals=[[0, 180]],
            observed_all_participants_frame_count=180,
            canonical_support_frame_intervals=[[0, 180]],
            canonical_support_frame_count=180,
        ),
    ]
    proj_zero, aud_zero = project_top_layer_clip_segments(zero_evidence_events, fps)
    assert [ev["event_id"] for ev in proj_zero] == ["g_hud"]
    assert aud_zero["dropped_unsupported_residuals_after_projection"] == 1
    assert aud_zero["suppressed_events"] == 1

    # 3. Trimmed fragments update process_boundary_status honestly and handle canonical_behavior=None.
    boundary_events = [
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 180),
        {
            "event_id": "i_mov_none_cb",
            "canonical_behavior": None,
            "behavior": "Moving",
            "mouse_ids": [1],
            "start_frame": 0,
            "end_frame": 240,
            "observed_all_participants_frame_intervals": [[0, 240]],
            "observed_all_participants_frame_count": 240,
            "process_boundary_status": {
                "starts_at_source_boundary": True,
                "ends_at_source_boundary": True,
            },
        },
    ]
    proj_bnd, _ = project_top_layer_clip_segments(boundary_events, fps)
    assert len(proj_bnd) == 2
    trimmed = proj_bnd[1]
    assert trimmed["event_id"].startswith("moving_top_layer_")
    assert trimmed["process_boundary_status"]["starts_at_source_boundary"] is False
    assert trimmed["process_boundary_status"]["start_trimmed_by_top_layer"] is True
    assert trimmed["process_boundary_status"]["ends_at_source_boundary"] is True
    assert trimmed["process_boundary_status"]["top_layer_projected"] is True

    # 4. Invalid frame bounds are rejected explicitly.
    with pytest.raises(ValueError, match="event bounds"):
        project_top_layer_clip_segments(
            [_ev("bad_bounds", "huddle", "Huddling", [1, 2, 3], 100, 100)],
            fps,
        )
    with pytest.raises(ValueError, match="event bounds"):
        project_top_layer_clip_segments(
            [_ev("bad_bool", "moving", "Moving", [1], False, True)],  # type: ignore[arg-type]
            fps,
        )


def test_cross_boundary_social_half_display_and_clip_projection_consistency(monkeypatch) -> None:
    fps = 30.0
    events = [
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 300),
        _ev(
            "s_app_cross",
            "approach",
            "Approach",
            [1, 4],
            100,
            200,
            actor_id=4,
            target_id=1,
            role_support_frame_intervals=[[100, 200]],
        ),
        _ev("i_st1", "stationary", "Static", [1], 0, 300),
        _ev("i_mov4", "moving", "Moving", [4], 0, 300),
    ]

    # 1. Clip projection matches per-mouse top-layer display: Approach [1,4] survives and masks Moving [4] on [100,200).
    projected, audit = project_top_layer_clip_segments(events, fps)
    assert [
        (ev["canonical_behavior"], tuple(ev["mouse_ids"]), ev["start_frame"], ev["end_frame"])
        for ev in projected
    ] == [
        ("huddle", (1, 2, 3), 0, 300),
        ("approach", (1, 4), 100, 200),
        ("moving", (4,), 0, 100),
        ("moving", (4,), 200, 300),
    ]
    assert audit["retained_cross_boundary_social"] == 1
    assert audit["suppressed_social_by_group"] == 0
    assert audit["suppressed_individual_by_upper"] == 1
    assert audit["trimmed_or_split_individual_by_upper"] == 1
    assert project_top_layer_clip_segments(projected, fps)[0] == projected

    # 2. Mainline full/clip.mp4 overlay half-displays Approach on V4 while V1 keeps Huddling.
    texts: list[str] = []
    arrows: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int, int]]] = []
    real_text = packages.cv2.putText
    real_arrow = packages.cv2.arrowedLine
    monkeypatch.setattr(
        packages.cv2,
        "putText",
        lambda img, val, *a, **kw: (texts.append(val), real_text(img, val, *a, **kw))[1],
    )
    monkeypatch.setattr(
        packages.cv2,
        "arrowedLine",
        lambda img, s, e, c, *a, **kw: (arrows.append((s, e, c)), real_arrow(img, s, e, c, *a, **kw))[1],
    )
    dets = _detections_for_tracks((1, 2, 3, 4))
    packages.draw_overlay(np.zeros((360, 640, 3), np.uint8), {"detections": dets}, events, 150)
    assert "V1 Huddling" in texts
    assert "V2 Huddling" in texts
    assert "V3 Huddling" in texts
    assert "V4 Approach" in texts
    assert not any("Static" in t or "Moving" in t for t in texts)
    assert any(t.startswith("Huddling [1,2,3]") for t in texts)
    assert any(t.startswith("Approach [1,4]") for t in texts)
    social_arrows = [(a, b) for a, b, color in arrows if color == (0, 165, 255)]
    assert social_arrows == []

    # 3. Generic overlay.py top-layer labels & sidebar agree identically.
    active = [ev for ev in events if ev["start_frame"] <= 150 < ev["end_frame"]]
    selected, layer = select_display_events(active)
    overlays = build_mouse_overlays(selected, layer, [1, 2, 3, 4])
    assert overlays[1].text == "ID 01｜群体：扎堆"
    assert overlays[4].text == "ID 04｜社交：主动接近"
    visible, _ = filter_top_layer_display_events(selected, [1, 2, 3, 4])
    assert {canonicalize_hierarchy_behavior(ev["behavior"]) for ev in visible} == {"huddle", "approach"}


def test_project_top_layer_partial_two_group_masking_and_mixed_group_social_suppression() -> None:
    fps = 30.0

    # 1. Two Group bouts overlap in the middle [100,150): Approach [1,4] loses [100,150) where BOTH 1 and 4 are covered.
    two_group_events = [
        _ev("g_hud1", "huddle", "Huddling", [1, 2, 3], 0, 150),
        _ev("g_hud2", "huddle", "Huddling", [4, 5, 6], 100, 250),
        _ev("s_app", "approach", "Approach", [1, 4], 50, 200, actor_id=1, target_id=4),
    ]
    proj_two, aud_two = project_top_layer_clip_segments(two_group_events, fps)
    assert [
        (ev["canonical_behavior"], tuple(ev["mouse_ids"]), ev["start_frame"], ev["end_frame"])
        for ev in proj_two
    ] == [
        ("huddle", (1, 2, 3), 0, 150),
        ("huddle", (4, 5, 6), 100, 250),
        ("approach", (1, 4), 50, 100),
        ("approach", (1, 4), 150, 200),
    ]
    assert aud_two["trimmed_or_split_social_by_group"] == 1
    assert aud_two["retained_cross_boundary_social"] == 2
    assert project_top_layer_clip_segments(proj_two, fps)[0] == proj_two

    # 2. Mixed cover: mouse 1 covered by higher Social (Attack [1,2]) AND mouse 3 covered by Group (Huddling [3,4,5]).
    # Neither participant displays Approach [1,3], so Approach [1,3] must be suppressed.
    mixed_cover_events = [
        _ev("g_hud3", "huddle", "Huddling", [3, 4, 5], 0, 200),
        _ev("s_atk12", "attack", "Attack", [1, 2], 0, 200, actor_id=1, target_id=2),
        _ev("s_app13", "approach", "Approach", [1, 3], 0, 200, actor_id=1, target_id=3),
    ]
    proj_mix, aud_mix = project_top_layer_clip_segments(mixed_cover_events, fps)
    assert [
        (ev["canonical_behavior"], tuple(ev["mouse_ids"]))
        for ev in proj_mix
    ] == [
        ("huddle", (3, 4, 5)),
        ("attack", (1, 2)),
    ]
    assert aud_mix["suppressed_intra_layer"] == 1
    assert aud_mix["suppressed_social_by_group"] == 0

    # 3. Shared mouse across two social priorities with uncovered third mouse: Approach [1,3] stays half-displayed on 3.
    shared_social_events = [
        _ev("s_atk12", "attack", "Attack", [1, 2], 0, 200, actor_id=1, target_id=2),
        _ev("s_app13", "approach", "Approach", [1, 3], 0, 200, actor_id=1, target_id=3),
        _ev("i_mov3", "moving", "Moving", [3], 0, 200),
    ]
    proj_shared, aud_shared = project_top_layer_clip_segments(shared_social_events, fps)
    assert [
        (ev["canonical_behavior"], tuple(ev["mouse_ids"]))
        for ev in proj_shared
    ] == [
        ("attack", (1, 2)),
        ("approach", (1, 3)),
    ]
    assert aud_shared["suppressed_individual_by_upper"] == 1


def test_parse_clip_behaviors_and_pipeline_clip_filter(tmp_path: Path, monkeypatch) -> None:
    from mouse_behavior.canonical_video_pipeline import _parse_clip_behaviors

    assert _parse_clip_behaviors(None) is None
    assert _parse_clip_behaviors("group_locomotion,isolation,chase") == {
        "group_locomotion",
        "isolation",
        "chasing",
    }
    assert _parse_clip_behaviors(["Group locomotion", "Chasing", "Isolation"]) == {
        "group_locomotion",
        "isolation",
        "chasing",
    }
    for bad in ("", "  , ", "nonexistent_behavior", True, [123]):
        with pytest.raises(ValueError):
            _parse_clip_behaviors(bad)  # type: ignore[arg-type]

    # Invalid clip_behaviors rejected before creating output directory
    bad_out = tmp_path / "bad_clip_beh_out"
    with pytest.raises(ValueError, match="unknown clip behavior"):
        run_pipeline(
            tmp_path / "absent.mp4",
            None,
            bad_out,
            tmp_path / "config.yaml",
            clip_behaviors="not_a_behavior",
        )
    assert not bad_out.exists()

    # Verify run_pipeline with clip_behaviors only exports the requested 3 behaviors' clips
    fps, frame_count = 10.0, 120
    video = tmp_path / "src_filter.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 96))
    assert writer.isOpened()
    for idx in range(frame_count):
        writer.write(np.full((96, 160, 3), (idx * 2, 60, 180), np.uint8))
    writer.release()

    prior_dir = tmp_path / "prior_run"
    prior_dir.mkdir()
    db_path = prior_dir / "tracks.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE frames(frame INTEGER PRIMARY KEY,payload TEXT)")
        for idx in range(frame_count):
            row = {"frame": idx, "source_frame": idx, "time": idx / fps, "source_fps": fps, "detections": []}
            conn.execute("INSERT INTO frames VALUES(?,?)", (idx, json.dumps(row)))
    binding = {
        "source_video": {
            "path": str(video),
            "sha256": packages._sha256(video),
            "fps": fps,
            "frame_count": frame_count,
            "width": 160,
            "height": 96,
        },
        "cache_status_sha256": "synthetic",
        "chunk_sha256": {},
    }
    scale = {"cm_per_pixel": 0.1}
    events = [
        _ev("g_hud", "huddle", "Huddling", [1, 2, 3], 0, 80),
        _ev("g_loco", "group_locomotion", "Group locomotion", [4, 5, 6], 0, 50),
        _ev("g_iso", "isolation", "Isolation", [7], 0, 110, target_mouse_id=7),
        _ev("s_chase", "chase", "Chasing", [8, 9], 10, 30, actor_id=8, target_id=9),
        _ev("i_mov", "moving", "Moving", [10], 0, 40),
    ]
    (prior_dir / "input_binding.json").write_text(json.dumps(binding), encoding="utf-8")
    (prior_dir / "scale_receipt.json").write_text(json.dumps(scale), encoding="utf-8")
    (prior_dir / "events.json").write_text(json.dumps(events), encoding="utf-8")
    prior_receipt = {
        "status": "complete",
        "mode": "infer",
        "payload_sha256": {
            name: packages._sha256(prior_dir / name)
            for name in ("events.json", "tracks.sqlite", "scale_receipt.json", "input_binding.json")
        },
    }
    (prior_dir / "run_receipt.json").write_text(json.dumps(prior_receipt), encoding="utf-8")

    monkeypatch.setattr("mouse_behavior.canonical_video_pipeline.verify_rule_execution_binding", lambda _b: None)
    captured_events: list[dict] = []

    def _fake_export(out_dir, video_path, store, clip_evs, bind, sc, **kw):
        captured_events.extend(clip_evs)
        return []

    monkeypatch.setattr("mouse_behavior.visualization.behavior_packages.export_packages", _fake_export)

    out_dir = tmp_path / "filtered_clips_out"
    receipt = run_pipeline(
        video,
        None,
        out_dir,
        tmp_path / "config.yaml",
        mode="clips",
        events_from=prior_dir,
        original_video=True,
        clip_behaviors="group_locomotion,isolation,chase",
    )
    assert receipt["clip_behaviors"] == ["chasing", "group_locomotion", "isolation"]
    assert receipt["clip_behavior_filter_suppressed"] == 2
    assert {ev["canonical_behavior"] for ev in captured_events} == {"group_locomotion", "isolation", "chase"}
