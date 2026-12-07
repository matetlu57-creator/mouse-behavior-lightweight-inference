"""Unit and integration tests for nTrack-SAM behavior clipping, RFID overlays, and export contracts."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from mouse_behavior.behavior.segment_clipping import select_behavior_segments
from mouse_behavior.behavior.segment_clipping_common import qualify_clip_duration
from mouse_behavior.behavior.segment_clipping_group import refine_isolation_segments
from mouse_behavior.canonical_video_pipeline import (
    TrackStore,
    config_seed_parameters,
    rule_execution_binding,
    whole_range_isolation_audit,
)
from mouse_behavior.config import load_config
from mouse_behavior.evaluation.segment_export import _sha256
from mouse_behavior.identity.ntrack_sam_adapter import (
    annotate_events_with_rfid,
    bind_ntrack_sam_identity_tracks,
)
from mouse_behavior.visualization import behavior_packages as packages

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_ntrack_sam_behavior_clipping as clipping_cli  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
TAG_IDS = ("900010000001001", "900010000002002", "900010000003003")


def _write_synthetic_video(path: Path, *, frame_count: int = 60, fps: float = 30.0, size: tuple[int, int] = (640, 360)) -> None:
    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(frame_count):
            frame = np.full((height, width, 3), (20 + (idx % 120), 40, 200 - (idx % 120)), np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _yolo_keypoints(cx: float, cy: float) -> list[list[float]]:
    # Exported pose order: nose, right_ear, left_ear, neck, left_hip, right_hip, tail.
    return [
        [cx + 35.0, cy, 0.95],
        [cx + 25.0, cy - 8.0, 0.92],
        [cx + 25.0, cy + 8.0, 0.91],
        [cx + 15.0, cy, 0.94],
        [cx - 10.0, cy + 9.0, 0.90],
        [cx - 10.0, cy - 9.0, 0.89],
        [cx - 35.0, cy, 0.93],
    ]


def _create_synthetic_session(
    session_dir: Path,
    *,
    frame_count: int = 60,
    fps: float = 30.0,
    tag_ids: tuple[str, ...] = TAG_IDS,
    with_manifest: bool = True,
) -> tuple[Path, Path, Path | None]:
    session_dir.mkdir(parents=True, exist_ok=True)
    video_path = session_dir / f"{session_dir.name}.mp4"
    _write_synthetic_video(video_path, frame_count=frame_count, fps=fps)
    video_sha = _sha256(video_path)

    tracks_payload = []
    xs = (100.0, 220.0, 480.0)
    ys = (180.0, 180.0, 180.0)
    for tag_id, base_x, base_y in zip(tag_ids, xs, ys):
        observations = []
        for frame_id in range(1, frame_count + 1):
            cx = base_x + 1.5 * (frame_id - 1) if tag_id != tag_ids[2] else base_x
            box = [cx - 45.0, base_y - 25.0, cx + 45.0, base_y + 25.0]
            is_sam2 = frame_id > frame_count // 2
            observations.append(
                {
                    "frame_id": frame_id,
                    "bbox_xyxy": box,
                    "keypoints": None if is_sam2 else _yolo_keypoints(cx, base_y),
                    "detection_confidence": 0.92,
                    "class_id": 0,
                    "box_source": "sam2_mice" if is_sam2 else "yolo",
                    "association_source": "sam2_propagation" if is_sam2 else "bytetrack",
                    "source_track_id": 100 + tag_ids.index(tag_id),
                }
            )
        tracks_payload.append({"tag_id": tag_id, "observations": observations})

    identity_tracks_path = session_dir / "identity_tracks.json"
    identity_tracks_path.write_text(
        json.dumps(
            {
                "schema_version": "mouse-data-pipeline.identity-tracks/1",
                "video": {
                    "path": str(video_path),
                    "sha256": video_sha,
                    "fps": fps,
                    "frame_count": frame_count,
                    "width": 640,
                    "height": 360,
                },
                "keypoint_names": [
                    "nose",
                    "right_ear",
                    "left_ear",
                    "neck",
                    "left_hip",
                    "right_hip",
                    "tail_base",
                ],
                "tracks": tracks_payload,
            }
        ),
        encoding="utf-8",
    )

    manifest_path: Path | None = None
    if with_manifest:
        manifest_path = session_dir / f"{session_dir.name}_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "cage_calibration": {"width_cm": 74.0, "height_cm": 74.0},
                    "effective_cage_calibration": {"cm_per_px": 0.11},
                }
            ),
            encoding="utf-8",
        )
    return video_path, identity_tracks_path, manifest_path


def test_draw_overlay_sam2_bbox_fallback_and_rfid_labels(monkeypatch):
    texts: list[str] = []
    arrows: list[tuple[tuple[int, int], tuple[int, int]]] = []
    real_text = packages.cv2.putText
    real_arrow = packages.cv2.arrowedLine

    def text_spy(image, value, *args, **kwargs):
        texts.append(value)
        return real_text(image, value, *args, **kwargs)

    def arrow_spy(image, start, end, *args, **kwargs):
        arrows.append((start, end))
        return real_arrow(image, start, end, *args, **kwargs)

    monkeypatch.setattr(packages.cv2, "putText", text_spy)
    monkeypatch.setattr(packages.cv2, "arrowedLine", arrow_spy)

    sam2_row = {
        "detections": [
            {"track_id": 1, "animal_id": "900010000001001", "box": [20.0, 40.0, 100.0, 100.0], "keypoints": []},
            {"track_id": 2, "animal_id": "900010000002002", "box": [200.0, 40.0, 280.0, 100.0], "keypoints": []},
        ]
    }
    chase_event = {
        "event_id": "chase_sam2_1",
        "behavior": "Chasing",
        "canonical_behavior": "chase",
        "mouse_ids": [1, 2],
        "actor_id": 1,
        "target_id": 2,
        "start_frame": 0,
        "end_frame": 30,
        "role_support_frame_intervals": [[0, 30]],
    }
    packages.draw_overlay(np.zeros((240, 360, 3), np.uint8), sam2_row, [chase_event], 5)

    assert "RFID-repaired IDs | yellow: neck->nose | magenta: tail->neck" in texts
    assert any("M1(1001)" in t for t in texts)
    assert any("M2(2002)" in t for t in texts)
    assert "Chasing M1(1001)" in texts
    assert "Chased M2(2002)" in texts
    assert ((60, 70), (240, 70)) in arrows

    # Without animal_id, visual-only labels and header remain unchanged.
    texts.clear()
    arrows.clear()
    visual_row = {
        "detections": [
            {"track_id": 1, "box": [20.0, 40.0, 100.0, 100.0], "keypoints": []},
            {"track_id": 2, "box": [200.0, 40.0, 280.0, 100.0], "keypoints": []},
        ]
    }
    packages.draw_overlay(np.zeros((240, 360, 3), np.uint8), visual_row, [chase_event], 5)
    assert "Visual IDs only | yellow: neck->nose | magenta: tail->neck" in texts
    assert any(t.startswith("V1") for t in texts)
    assert "Chasing V1" in texts and "Chased V2" in texts
    assert ((60, 70), (240, 70)) in arrows


def test_whole_range_isolation_audit_handles_sam2_empty_keypoints_via_bbox_fallback():
    class _MemStore:
        def __init__(self, rows):
            self._rows = rows

        def rows(self, start, end):
            return iter(self._rows[start:end])

    rows = [
        {
            "frame": i,
            "source_frame": i,
            "detections": [
                {"track_id": 1, "box": [10.0, 10.0, 50.0, 50.0], "keypoints": []},
                {"track_id": 2, "box": [410.0, 10.0, 450.0, 50.0], "keypoints": []},
            ],
        }
        for i in range(20)
    ]
    params = config_seed_parameters(load_config(DEFAULT_CONFIG))
    binding = {"source_video": {"fps": 10.0, "frame_count": 20}}
    scale = {"cm_per_pixel": 0.1}
    audit = whole_range_isolation_audit(_MemStore(rows), binding, scale, params)
    assert set(audit["tracks"]) == {"1", "2"}
    assert audit["tracks"]["1"]["minimum_cm"] == pytest.approx(40.0)
    assert audit["tracks"]["1"]["comparison_frames"] == 20


def test_synthetic_ntrack_sam_pipeline_to_export_and_manifests(tmp_path):
    session_dir = tmp_path / "session_20261110_000001_001"
    video_path, identity_tracks_path, manifest_path = _create_synthetic_session(
        session_dir, frame_count=60, fps=30.0
    )
    out_dir = tmp_path / "export_out"
    out_dir.mkdir()
    db_path = out_dir / "tracks.sqlite"
    binding, scale = bind_ntrack_sam_identity_tracks(
        video_path, identity_tracks_path, db_path, session_manifest=manifest_path
    )
    store = TrackStore(db_path)
    params = config_seed_parameters(load_config(DEFAULT_CONFIG))
    binding.update(rule_execution_binding(params, posture_mode="disabled"))
    binding["clipping_duration_policy"] = "calibrated_clip_v1"

    # Also verify whole_range_isolation_audit succeeds across mixed 7-kp + SAM2 frames.
    iso_audit = whole_range_isolation_audit(store, binding, scale, params)
    assert set(iso_audit["tracks"]) == {"1", "2", "3"}

    # Event spans across YOLO (frames 10..30) and SAM2 bbox-only (frames 30..46) frames (1.2 s > 0.7 s).
    raw_event = {
        "event_id": "chase_00000010_00000046",
        "behavior": "Chasing",
        "canonical_behavior": "chase",
        "mouse_ids": [1, 2],
        "actor_id": 1,
        "target_id": 2,
        "participants": [{"role": "initiator", "track_ids": [1]}, {"role": "target", "track_ids": [2]}],
        "roles": {"initiator_id": 1, "target_id": 2},
        "role_status": "known",
        "start_frame": 10,
        "end_frame": 46,
        "role_support_frame_intervals": [[10, 46]],
    }
    events = annotate_events_with_rfid([raw_event], binding)
    rows = packages.export_packages(
        out_dir / "clips",
        video_path,
        store,
        events,
        binding,
        scale,
        workers=1,
        clip_preset="ultrafast",
        clip_context_seconds=0.0,
        original_video=False,
        clip_codec="libx264",
        target_overlay=True,
    )
    packages.write_manifests(out_dir, rows)

    pkg_dir = Path(rows[0]["path"])
    assert {p.name for p in pkg_dir.iterdir()} == set(packages.PAYLOADS)
    cap = cv2.VideoCapture(str(pkg_dir / "clip.mp4"))
    try:
        decoded = 0
        while cap.read()[0]:
            decoded += 1
        assert decoded == 36
    finally:
        cap.release()

    ann = json.loads((pkg_dir / "annotation.json").read_text(encoding="utf-8"))
    assert ann["animal_ids"] == [TAG_IDS[0], TAG_IDS[1]]
    assert ann["actor_animal_id"] == TAG_IDS[0]
    assert ann["target_animal_id"] == TAG_IDS[1]
    assert ann["identity_semantics"] == "ntrack_sam_rfid_animal_id"

    meta = json.loads((pkg_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["tracks"]["identity_semantics"] == "ntrack_sam_rfid_animal_id"
    prov = meta["provenance"]
    assert prov["trajectory_source"] == "ntrack_sam_identity_tracks"
    assert prov["identity_tracks_sha256"] == binding["identity_tracks_sha256"]
    assert prov["session_manifest_sha256"] == binding["session_manifest_sha256"]
    assert prov["track_id_to_animal_id"] == binding["track_id_to_animal_id"]
    assert prov["cache_status_sha256"] == binding["cache_status_sha256"]
    assert prov["cache_chunk_sha256"] == binding["chunk_sha256"]

    tracks = json.loads((pkg_dir / "tracks.json").read_text(encoding="utf-8"))
    assert len(tracks) == 36
    # Clip frames 0..19 correspond to source frames 10..29 (YOLO); 20..35 -> source frames 30..45 (SAM2).
    assert len(tracks[0]["detections"][0]["keypoints"]) == 7
    assert tracks[-1]["detections"][0]["keypoints"] == []
    assert tracks[0]["detections"][0]["animal_id"] == TAG_IDS[0]

    manifest_json = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    clip_row = manifest_json["clips"][0]
    assert clip_row["animal_ids"] == [TAG_IDS[0], TAG_IDS[1]]
    assert clip_row["actor_animal_id"] == TAG_IDS[0]
    assert clip_row["target_animal_id"] == TAG_IDS[1]

    with (out_dir / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        csv_row = next(csv.DictReader(handle))
    assert json.loads(csv_row["animal_ids"]) == [TAG_IDS[0], TAG_IDS[1]]
    assert csv_row["actor_animal_id"] == TAG_IDS[0]
    assert csv_row["target_animal_id"] == TAG_IDS[1]


def test_discover_rfid_isolation_candidates_splits_near_frames_and_bounds_gaps():
    class _MemStore:
        def __init__(self, rows):
            self._rows = rows

        def rows(self, start, end):
            return iter(self._rows[start:end])

    fps = 10.0
    total = 360  # 36.0 s
    rows = []
    for f in range(total):
        if f < 20:
            # Near conspecific (5 cm <= 20 cm): would veto mouse 1 under whole-video veto.
            dets = [
                {"track_id": 1, "box": [10.0, 10.0, 30.0, 30.0], "keypoints": []},
                {"track_id": 2, "box": [60.0, 10.0, 80.0, 30.0], "keypoints": []},
            ]
        elif 100 <= f < 102:
            # 0.2 s unknown gap (<= params.isolation_max_gap_s == 0.2 s): bridges, zero duration credit.
            dets = [{"track_id": 2, "box": [410.0, 10.0, 430.0, 30.0], "keypoints": []}]
        elif 200 <= f < 210:
            # 1.0 s unknown gap (> params.isolation_max_gap_s == 0.2 s): splits bout;
            # left side [20, 200) has 17.8s observed (> 10s), right side [210, 360) has 15.0s (> 10s).
            dets = [{"track_id": 2, "box": [410.0, 10.0, 430.0, 30.0], "keypoints": []}]
        else:
            # Isolated (40 cm > 20 cm).
            dets = [
                {"track_id": 1, "box": [10.0, 10.0, 30.0, 30.0], "keypoints": []},
                {"track_id": 2, "box": [410.0, 10.0, 430.0, 30.0], "keypoints": []},
            ]
        rows.append({"frame": f, "source_frame": f, "detections": dets})

    store = _MemStore(rows)
    params = config_seed_parameters(load_config(DEFAULT_CONFIG))
    binding = {"source_video": {"fps": fps, "frame_count": total}}
    scale = {"cm_per_pixel": 0.1}

    raw_iso = clipping_cli.discover_rfid_isolation_candidates(store, binding, scale, params)
    mouse1_bouts = [ev for ev in raw_iso if ev["mouse_ids"] == [1]]
    assert [(ev["start_frame"], ev["end_frame"]) for ev in mouse1_bouts] == [(20, 200), (210, 360)]

    # Verify unknown gaps add ZERO duration credit: 99 isolated + 2 gap + 1 isolated = 100 obs frames = 10.0s (not > 10.0s).
    borderline_rows = []
    for f in range(102):
        if 50 <= f < 52:
            dets = [{"track_id": 2, "box": [410.0, 10.0, 430.0, 30.0], "keypoints": []}]
        else:
            dets = [
                {"track_id": 1, "box": [10.0, 10.0, 30.0, 30.0], "keypoints": []},
                {"track_id": 2, "box": [410.0, 10.0, 430.0, 30.0], "keypoints": []},
            ]
        borderline_rows.append({"frame": f, "source_frame": f, "detections": dets})
    borderline_iso = clipping_cli.discover_rfid_isolation_candidates(
        _MemStore(borderline_rows),
        {"source_video": {"fps": fps, "frame_count": 102}},
        scale,
        params,
    )
    assert [ev for ev in borderline_iso if ev["mouse_ids"] == [1]] == []

    refined = refine_isolation_segments(raw_iso, store, binding, scale=scale, parameters=params, min_isolated_fraction=0.85)
    selected, _ = select_behavior_segments(
        refined,
        store=store,
        binding=binding,
        max_per_behavior=None,
        require_closed_boundaries=False,
        require_endpoint_visibility=False,
        strict_non_overlapping_shared_mouse=True,
    )
    qualified = [ev for ev in selected if qualify_clip_duration(ev, fps, parameters=params)["ok"]]
    assert qualified
    for ev in qualified:
        dur_s = (ev["end_frame"] - ev["start_frame"]) / fps
        assert 10.0 < dur_s <= 20.0


def test_cli_batch_root_orders_by_size_and_writes_receipts(tmp_path):
    batch_root = tmp_path / "batch"
    small = batch_root / "session_small"
    large = batch_root / "session_large"
    _create_synthetic_session(large, frame_count=40, fps=20.0)
    _create_synthetic_session(small, frame_count=20, fps=20.0)

    discovered = clipping_cli.discover_batch_sessions(batch_root)
    assert [p.name for p in discovered] == ["session_small", "session_large"]

    out_root = tmp_path / "batch_out"
    rc = clipping_cli.main(
        [
            "--batch-root",
            str(batch_root),
            "--output-root",
            str(out_root),
            "--behaviors",
            "chase,attack",
            "--workers",
            "1",
            "--clip-workers",
            "1",
            "--mode",
            "clips",
        ]
    )
    assert rc == 0
    batch_summary = json.loads((out_root / "batch_summary.json").read_text(encoding="utf-8"))
    assert batch_summary["status"] == "complete"
    assert [s["session_name"] for s in batch_summary["sessions"]] == ["session_small", "session_large"]
    for name in ("session_small", "session_large"):
        receipt = json.loads((out_root / name / "run_receipt.json").read_text(encoding="utf-8"))
        assert receipt["status"] == "complete"
        assert set(receipt["payload_sha256"]) == {
            "input_binding.json",
            "scale_receipt.json",
            "events.json",
            "manifest.json",
            "manifest.csv",
            "tracks.sqlite",
        }


def test_cli_single_session_dir_writes_under_session_subdirectory(tmp_path):
    session_dir = tmp_path / "session_single_test"
    _create_synthetic_session(session_dir, frame_count=20, fps=20.0)
    out_root = tmp_path / "single_out"
    rc = clipping_cli.main(
        [
            "--session-dir",
            str(session_dir),
            "--output-root",
            str(out_root),
            "--behaviors",
            "chase,attack",
            "--workers",
            "1",
            "--clip-workers",
            "1",
            "--mode",
            "infer",
        ]
    )
    assert rc == 0
    receipt = json.loads((out_root / "session_single_test" / "run_receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "complete"
    assert receipt["session_name"] == "session_single_test"
    assert not (out_root / "run_receipt.json").exists()


def test_json_safe_converts_numpy_scalars_for_events_and_clip_export(tmp_path):
    session_dir = tmp_path / "session_numpy_safe"
    video_path, identity_tracks_path, manifest_path = _create_synthetic_session(
        session_dir, frame_count=60, fps=30.0
    )
    out_dir = tmp_path / "numpy_out"
    out_dir.mkdir()
    db_path = out_dir / "tracks.sqlite"
    binding, scale = bind_ntrack_sam_identity_tracks(
        video_path, identity_tracks_path, db_path, session_manifest=manifest_path
    )
    store = TrackStore(db_path)
    params = config_seed_parameters(load_config(DEFAULT_CONFIG))
    binding.update(rule_execution_binding(params, posture_mode="disabled"))
    binding["clipping_duration_policy"] = "calibrated_clip_v1"

    dirty_event = {
        "event_id": "chase_numpy_0010_0046",
        "behavior": "Chasing",
        "canonical_behavior": "chase",
        "mouse_ids": [np.int64(1), np.int64(2)],
        "actor_id": np.int64(1),
        "target_id": np.int64(2),
        "participants": [{"role": "initiator", "track_ids": [np.int64(1)]}],
        "roles": {"initiator_id": np.int64(1), "target_id": np.int64(2)},
        "role_status": "known",
        "start_frame": np.int64(10),
        "end_frame": np.int64(46),
        "role_support_frame_intervals": [(np.int64(10), np.int64(46))],
        "kinematic_ok": np.bool_(True),
        "chase_mean_follower_speed_cm_s": np.float64(34.5),
        "nested_arr": np.array([1, 2], dtype=np.int64),
    }

    safe_events = clipping_cli._json_safe(annotate_events_with_rfid([dirty_event], binding))
    clipping_cli._write_json(out_dir / "events.json", safe_events)
    loaded_events = json.loads((out_dir / "events.json").read_text(encoding="utf-8"))
    assert loaded_events[0]["start_frame"] == 10
    assert loaded_events[0]["kinematic_ok"] is True
    assert loaded_events[0]["chase_mean_follower_speed_cm_s"] == pytest.approx(34.5)
    assert loaded_events[0]["nested_arr"] == [1, 2]

    # Non-finite NumPy floats must still be rejected by strict allow_nan=False JSON serialization.
    with pytest.raises(ValueError):
        clipping_cli._write_json(out_dir / "bad.json", clipping_cli._json_safe({"bad": np.float64("nan")}))

    rows = packages.export_packages(
        out_dir / "clips",
        video_path,
        store,
        safe_events,
        clipping_cli._json_safe(binding),
        clipping_cli._json_safe(scale),
        workers=1,
        clip_preset="ultrafast",
        clip_context_seconds=0.0,
        original_video=False,
        clip_codec="libx264",
        target_overlay=True,
    )
    packages.write_manifests(out_dir, rows)
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "manifest.csv").is_file()


