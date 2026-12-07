from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from mouse_behavior.canonical_video_pipeline import TrackStore
from mouse_behavior.evaluation.exported_dataset_features import load_exported_features
from mouse_behavior.identity.ntrack_sam_adapter import (
    EXPECTED_SCHEMA_VERSION,
    EXPORTED_POSE_ORDER,
    IDENTITY_SEMANTICS,
    IDENTITY_SOURCE,
    TRAJECTORY_SOURCE,
    annotate_events_with_rfid,
    bind_ntrack_sam_identity_tracks,
    iter_identity_tracks_file,
    normalize_identity_observation,
)


def _write_synthetic_mp4(path: Path, *, frame_count: int = 10, width: int = 320, height: int = 240, fps: float = 30.0) -> str:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        for idx in range(frame_count):
            frame[:, :] = (idx * 17) % 255
            writer.write(frame)
    finally:
        writer.release()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pose_keypoints(cx: float, cy: float, *, body_len: float = 60.0) -> list[list[float]]:
    half = body_len / 2.0
    # Export order: kp0=nose, kp1=right_ear, kp2=left_ear, kp3=neck, kp4=left_hip, kp5=right_hip, kp6=tail
    return [
        [cx + half, cy, 0.95],          # kp0 nose
        [cx + half * 0.6, cy + 8, 0.91],  # kp1 right_ear (distinct y from left_ear)
        [cx + half * 0.6, cy - 8, 0.92],  # kp2 left_ear
        [cx + half * 0.2, cy, 0.94],    # kp3 neck
        [cx - half * 0.4, cy - 10, 0.90], # kp4 left_hip
        [cx - half * 0.4, cy + 10, 0.90], # kp5 right_hip
        [cx - half, cy, 0.93],          # kp6 tail_base
    ]


def _make_identity_tracks_doc(
    video_path: Path,
    video_sha256: str,
    *,
    frame_count: int = 10,
    width: int = 320,
    height: int = 240,
    fps: float = 30.0,
    frame_origin: int = 1,
    tracks: list[dict] | None = None,
) -> dict:
    return {
        "schema_version": EXPECTED_SCHEMA_VERSION,
        "video": {
            "path": str(video_path),
            "sha256": video_sha256,
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "frame_origin": frame_origin,
            "coordinate_system": "source_pixels",
        },
        "keypoint_names": ["nose", "right_ear", "left_ear", "neck", "left_hip", "right_hip", "tail_base"],
        "tracks": tracks if tracks is not None else [],
    }


def test_iter_identity_tracks_file_single_and_multiline_chunked(tmp_path: Path) -> None:
    doc = _make_identity_tracks_doc(
        tmp_path / "demo.mp4",
        "a" * 64,
        frame_count=4,
        tracks=[
            {
                "tag_id": "TAG_B",
                "observations": [
                    {
                        "frame_id": 1,
                        "bbox_xyxy": [10, 20, 50, 60],
                        "keypoints": _pose_keypoints(30, 40),
                        "detection_confidence": 0.88,
                        "box_source": "yolo",
                        "association_source": "direct",
                        "source_track_id": 7,
                    },
                    {
                        "frame_id": 2,
                        "bbox_xyxy": [12, 22, 52, 62],
                        "keypoints": None,
                        "detection_confidence": None,
                        "box_source": "sam2_mice",
                        "association_source": "sam2_mice",
                        "source_track_id": None,
                    },
                ],
            },
            {
                "tag_id": "TAG_A",
                "observations": [
                    {
                        "frame_id": 3,
                        "bbox_xyxy": [100, 100, 150, 150],
                        "keypoints": _pose_keypoints(125, 125),
                        "detection_confidence": 0.9,
                        "box_source": "yolo",
                        "association_source": "retrospective_unique_segment",
                        "source_track_id": 11,
                    }
                ],
            },
        ],
    )

    single_line = tmp_path / "single.json"
    multi_line = tmp_path / "multi.json"
    single_line.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    multi_line.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    for path in (single_line, multi_line):
        # Force tiny chunk_size so JSON tokens/numbers split across buffer boundaries.
        with iter_identity_tracks_file(path, chunk_size=64) as stream:
            assert stream.schema_version == EXPECTED_SCHEMA_VERSION
            assert stream.video["frame_count"] == 4
            assert stream.keypoint_names == doc["keypoint_names"]
            items = list(stream)
        assert [(tid, obs["frame_id"]) for tid, obs in items] == [
            ("TAG_B", 1),
            ("TAG_B", 2),
            ("TAG_A", 3),
        ]


def test_iter_identity_tracks_file_tracks_before_metadata(tmp_path: Path) -> None:
    doc = {
        "tracks": [
            {
                "observations": [
                    {"frame_id": 1, "bbox_xyxy": [1, 2, 11, 12], "keypoints": None},
                ],
                "tag_id": "TAG_Z",
            }
        ],
        "keypoint_names": None,
        "video": {"sha256": "b" * 64, "width": 320, "height": 240, "fps": 30.0, "frame_count": 1},
        "schema_version": EXPECTED_SCHEMA_VERSION,
    }
    path = tmp_path / "reordered.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with iter_identity_tracks_file(path, chunk_size=32) as stream:
        items = list(stream)
        assert stream.schema_version == EXPECTED_SCHEMA_VERSION
        assert stream.video == doc["video"]
    assert len(items) == 1
    assert items[0][0] == "TAG_Z"


def test_normalize_identity_observation_no_ear_swap_and_sam2_empty_kps() -> None:
    kps = _pose_keypoints(100, 100)
    yolo_obs = {
        "frame_id": 5,
        "bbox_xyxy": [60, 70, 140, 130],
        "keypoints": kps,
        "detection_confidence": 0.77,
        "box_source": "yolo",
        "association_source": "direct",
        "source_track_id": 4,
    }
    norm = normalize_identity_observation(yolo_obs, track_id=2, animal_id="E0040150A62A4BF7")
    assert norm["track_id"] == 2
    assert norm["animal_id"] == "E0040150A62A4BF7"
    assert norm["identity_source"] == IDENTITY_SOURCE
    assert norm["class_id"] == 0
    assert norm["box"] == [60.0, 70.0, 140.0, 130.0]
    # kp1 (right_ear) and kp2 (left_ear) MUST NOT be swapped.
    assert norm["keypoints"][1] == pytest.approx(kps[1])
    assert norm["keypoints"][2] == pytest.approx(kps[2])

    sam2_null = {
        "frame_id": 6,
        "bbox_xyxy": [65, 75, 145, 135],
        "keypoints": None,
        "detection_confidence": None,
        "box_source": "sam2_mice",
        "association_source": "sam2_mice",
        "source_track_id": None,
    }
    norm_sam2 = normalize_identity_observation(sam2_null, track_id=2, animal_id="E0040150A62A4BF7")
    assert norm_sam2["keypoints"] == []
    assert norm_sam2["detection_confidence"] is None
    assert norm_sam2["box_source"] == "sam2_mice"

    low_conf_kps = [[100.0, 100.0, 0.1] for _ in range(7)]
    sam2_low = {**sam2_null, "keypoints": low_conf_kps}
    assert normalize_identity_observation(sam2_low, track_id=2, animal_id="E0040150A62A4BF7")["keypoints"] == []

    with pytest.raises(ValueError, match="bbox_xyxy"):
        normalize_identity_observation({"bbox_xyxy": [50, 50, 40, 80]}, track_id=1, animal_id="A")


def test_bind_ntrack_sam_identity_tracks_and_exported_features_fallback(tmp_path: Path) -> None:
    video_path = tmp_path / "mini.mp4"
    video_sha = _write_synthetic_mp4(video_path, frame_count=6, width=320, height=240, fps=30.0)

    # TAG_B has frames 1..6; TAG_A has frames 1, 3, 4 (frame 1..5 in 1-based -> 0..4 in 0-based; frame 6 -> 5).
    # Frame index 1 (frame_id=2) has only TAG_B (sam2_mice bbox-only), frame index 5 (frame_id=6) has 0 for TAG_A.
    tracks = [
        {
            "tag_id": "E004_B",
            "observations": [
                {
                    "frame_id": 1,
                    "bbox_xyxy": [20, 20, 100, 80],
                    "keypoints": _pose_keypoints(60, 50, body_len=60.0),
                    "detection_confidence": 0.9,
                    "box_source": "yolo",
                    "association_source": "direct",
                    "source_track_id": 10,
                },
                {
                    "frame_id": 2,
                    "bbox_xyxy": [24, 22, 104, 82],
                    "keypoints": None,
                    "detection_confidence": None,
                    "box_source": "sam2_mice",
                    "association_source": "sam2_mice",
                    "source_track_id": None,
                },
                {
                    "frame_id": 4,
                    "bbox_xyxy": [28, 24, 108, 84],
                    "keypoints": _pose_keypoints(68, 54, body_len=60.0),
                    "detection_confidence": 0.85,
                    "box_source": "yolo",
                    "association_source": "retrospective_unique_segment",
                    "source_track_id": 12,
                },
            ],
        },
        {
            "tag_id": "E004_A",
            "observations": [
                {
                    "frame_id": 1,
                    "bbox_xyxy": [180, 120, 260, 180],
                    "keypoints": _pose_keypoints(220, 150, body_len=60.0),
                    "detection_confidence": 0.92,
                    "box_source": "yolo",
                    "association_source": "direct",
                    "source_track_id": 20,
                },
                {
                    "frame_id": 2,
                    "bbox_xyxy": [184, 120, 264, 180],
                    "keypoints": None,
                    "detection_confidence": None,
                    "box_source": "sam2_mice",
                    "association_source": "sam2_mice",
                    "source_track_id": None,
                },
                {
                    "frame_id": 6,
                    "bbox_xyxy": [190, 125, 270, 185],
                    "keypoints": _pose_keypoints(230, 155, body_len=60.0),
                    "detection_confidence": 0.88,
                    "box_source": "yolo",
                    "association_source": "direct",
                    "source_track_id": 21,
                },
            ],
        },
    ]
    tracks_path = tmp_path / "identity_tracks.json"
    tracks_path.write_text(
        json.dumps(
            _make_identity_tracks_doc(
                video_path, video_sha, frame_count=6, width=320, height=240, fps=30.0, frame_origin=1, tracks=tracks
            )
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "session_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "cage_calibration": "config/cage_calibration.yaml",
                "effective_cage_calibration": {"version": 1, "cage": {"width": 1000.0, "height": 1000.0}},
            }
        ),
        encoding="utf-8",
    )
    db_path = tmp_path / "tracks.sqlite"
    binding, scale = bind_ntrack_sam_identity_tracks(
        video_path,
        tracks_path,
        db_path,
        session_manifest=manifest_path,
        expected_source_sha256=video_sha,
    )

    assert binding["schema_version"] == "1.0"
    assert binding["trajectory_source"] == TRAJECTORY_SOURCE
    assert binding["identity_semantics"] == IDENTITY_SEMANTICS
    assert binding["source_pose_order"] == EXPORTED_POSE_ORDER
    assert binding["all_frames_continuous"] is True
    assert binding["track_truncation"] is False
    assert binding["animal_ids"] == ["E004_A", "E004_B"]
    assert binding["animal_id_to_track_id"] == {"E004_A": 1, "E004_B": 2}
    assert binding["track_id_to_animal_id"] == {"1": "E004_A", "2": "E004_B"}
    assert binding["visual_track_ids"] == [1, 2]
    assert binding["keypoint_present_observations"] == 4
    assert binding["bbox_only_observations"] == 2
    assert binding["box_source_counts"] == {"sam2_mice": 2, "yolo": 4}
    assert binding["association_source_counts"] == {
        "direct": 3,
        "retrospective_unique_segment": 1,
        "sam2_mice": 2,
    }
    assert binding["session_manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert binding["cache_status_sha256"] == binding["identity_tracks_sha256"]
    assert binding["maximum_simultaneous_detections"] == 2
    assert binding["detection_count_quantiles"]["1"] == 2.0

    assert scale["mode"] == "fixed_video_body_length"
    assert scale["reference_body_cm"] == pytest.approx(7.918)
    assert scale["reference_body_px"] == pytest.approx(60.0)
    assert scale["cm_per_pixel"] == pytest.approx(7.918 / 60.0)
    assert scale["cage_calibration_reference"]["effective_cage_calibration"]["version"] == 1

    store = TrackStore(db_path)
    rows = list(store.rows(0, 6))
    assert [r["frame"] for r in rows] == [0, 1, 2, 3, 4, 5]
    # Frame 2 (0-based) had no detections in input, still continuous with []
    assert rows[2]["detections"] == []
    # Frame 1 (0-based, from frame_id=2) has sam2_mice bbox-only observations with keypoints=[]
    assert [d["keypoints"] for d in rows[1]["detections"]] == [[], []]
    # Frame 0 (0-based, from frame_id=1) preserves right_ear (kp1) vs left_ear (kp2)
    det_a_f0 = rows[0]["detections"][0]
    assert det_a_f0["animal_id"] == "E004_A"
    assert det_a_f0["keypoints"][1] == pytest.approx(_pose_keypoints(220, 150, body_len=60.0)[1])
    assert det_a_f0["keypoints"][2] == pytest.approx(_pose_keypoints(220, 150, body_len=60.0)[2])

    exported_tracks = tmp_path / "tracks.json"
    store.write_tracks(exported_tracks, 0, 6)
    features = load_exported_features(
        exported_tracks,
        fps=30.0,
        max_tracks=2,
        scale_config={
            "mode": "fixed",
            "cm_per_pixel": scale["cm_per_pixel"],
            "assumed_mouse_body_length_cm": scale["reference_body_cm"],
        },
    )
    # Frame 1 (sam2_mice bbox-only) must have valid=True and bbox-center fallback coordinates.
    assert bool(features.valid[1, 0]) is True
    assert bool(features.valid[1, 1]) is True
    cm_per_px = scale["cm_per_pixel"]
    assert features.centers_cm[1, 0] == pytest.approx([224.0 * cm_per_px, 150.0 * cm_per_px], rel=1e-4)
    assert features.centers_cm[1, 1] == pytest.approx([64.0 * cm_per_px, 52.0 * cm_per_px], rel=1e-4)


def test_bind_rejects_duplicates_overwrite_and_sha_mismatch(tmp_path: Path) -> None:
    video_path = tmp_path / "mini.mp4"
    video_sha = _write_synthetic_mp4(video_path, frame_count=4, width=320, height=240, fps=30.0)

    dup_doc = _make_identity_tracks_doc(
        video_path,
        video_sha,
        frame_count=4,
        tracks=[
            {
                "tag_id": "TAG_1",
                "observations": [
                    {"frame_id": 1, "bbox_xyxy": [10, 10, 50, 50], "keypoints": _pose_keypoints(30, 30)},
                    {"frame_id": 1, "bbox_xyxy": [12, 12, 52, 52], "keypoints": None},
                ],
            }
        ],
    )
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(json.dumps(dup_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        bind_ntrack_sam_identity_tracks(video_path, dup_path, tmp_path / "dup.sqlite")
    assert not (tmp_path / "dup.sqlite").exists()

    bad_sha_doc = _make_identity_tracks_doc(
        video_path,
        "0" * 64,
        frame_count=4,
        tracks=[
            {
                "tag_id": "TAG_1",
                "observations": [
                    {"frame_id": 1, "bbox_xyxy": [10, 10, 50, 50], "keypoints": _pose_keypoints(30, 30)},
                ],
            }
        ],
    )
    bad_sha_path = tmp_path / "bad_sha.json"
    bad_sha_path.write_text(json.dumps(bad_sha_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        bind_ntrack_sam_identity_tracks(video_path, bad_sha_path, tmp_path / "bad_sha.sqlite")

    good_doc = _make_identity_tracks_doc(
        video_path,
        video_sha,
        frame_count=4,
        tracks=[
            {
                "tag_id": "TAG_1",
                "observations": [
                    {"frame_id": 1, "bbox_xyxy": [10, 10, 50, 50], "keypoints": _pose_keypoints(30, 30)},
                ],
            }
        ],
    )
    good_path = tmp_path / "good.json"
    good_path.write_text(json.dumps(good_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="expected_source_sha256"):
        bind_ntrack_sam_identity_tracks(
            video_path, good_path, tmp_path / "exp_bad.sqlite", expected_source_sha256="f" * 64
        )

    existing_db = tmp_path / "existing.sqlite"
    existing_db.write_text("occupied", encoding="utf-8")
    with pytest.raises(FileExistsError):
        bind_ntrack_sam_identity_tracks(video_path, good_path, existing_db)


def test_annotate_events_with_rfid() -> None:
    binding = {
        "identity_semantics": IDENTITY_SEMANTICS,
        "track_id_to_animal_id": {"1": "E004_A", "2": "E004_B", "3": "E004_C"},
    }
    events = [
        {
            "event_id": "chase_0001",
            "canonical_behavior": "chase",
            "mouse_ids": [1, 2],
            "actor_id": 2,
            "target_id": 1,
            "participants": [
                {"role_name": "Chasing", "role_key": "chasing", "track_ids": [2]},
                {"role_name": "Chased", "role_key": "chased", "track_ids": [1]},
            ],
            "roles": {
                "initiator_role": "Chasing",
                "target_role": "Chased",
                "initiator_id": 2,
                "target_id": 1,
            },
        },
        {
            "event_id": "huddle_0002",
            "canonical_behavior": "huddle",
            "mouse_ids": [1, 2, 3],
            "actor_id": -1,
            "target_id": -1,
            "participants": [],
            "roles": None,
        },
    ]

    annotated = annotate_events_with_rfid(events, binding)
    assert events[0].get("animal_ids") is None  # non-mutating
    assert annotated[0]["mouse_ids"] == [1, 2]
    assert annotated[0]["actor_id"] == 2
    assert annotated[0]["target_id"] == 1
    assert annotated[0]["animal_ids"] == ["E004_A", "E004_B"]
    assert annotated[0]["actor_animal_id"] == "E004_B"
    assert annotated[0]["target_animal_id"] == "E004_A"
    assert annotated[0]["identity_semantics"] == IDENTITY_SEMANTICS
    assert annotated[0]["participants"][0]["track_ids"] == [2]
    assert annotated[0]["participants"][0]["animal_ids"] == ["E004_B"]
    assert annotated[0]["participants"][1]["animal_ids"] == ["E004_A"]
    assert annotated[0]["roles"]["initiator_id"] == 2
    assert annotated[0]["roles"]["target_id"] == 1
    assert annotated[0]["roles"]["initiator_animal_id"] == "E004_B"
    assert annotated[0]["roles"]["target_animal_id"] == "E004_A"

    assert annotated[1]["animal_ids"] == ["E004_A", "E004_B", "E004_C"]
    assert annotated[1]["actor_animal_id"] is None
    assert annotated[1]["target_animal_id"] is None
    assert annotated[1]["roles"] is None


def test_consolidate_frame_detections_and_bind_sam2_suppression(tmp_path: Path) -> None:
    from mouse_behavior.identity.ntrack_sam_adapter import consolidate_frame_detections

    # Frame detections mirroring frame 2589:
    # - YOLO track 5 and overlapping drifted SAM2 tracks 1 & 8 (same physical mouse ghost) -> suppressed
    # - Unrelated SAM2 pair 2 & 6 colliding on the exact same spot -> keep 1 most continuous track (NOT drop both!)
    # - Adjacent huddling SAM2 mouse 9 touching YOLO track 5 (moderate bbox overlap ~35%, offset centers) -> KEPT!
    # - Unambiguous gap-fill SAM2 track 7 on its own spot -> kept
    sample_dets = [
        {"track_id": 1, "box_source": "sam2_mice", "box": [670.0, 309.0, 725.0, 442.0], "keypoints": []},
        {"track_id": 2, "box_source": "sam2_mice", "box": [400.0, 400.0, 460.0, 460.0], "keypoints": []},
        {"track_id": 5, "box_source": "yolo", "box": [678.0, 350.0, 736.0, 440.0], "keypoints": _pose_keypoints(707, 395, body_len=60.0)},
        {"track_id": 6, "box_source": "sam2_mice", "box": [402.0, 401.0, 461.0, 461.0], "keypoints": []},
        {"track_id": 7, "box_source": "sam2_mice", "box": [100.0, 100.0, 160.0, 160.0], "keypoints": []},
        {"track_id": 8, "box_source": "sam2_mice", "box": [670.0, 310.0, 725.0, 441.0], "keypoints": []},
        {"track_id": 9, "box_source": "sam2_mice", "box": [705.0, 355.0, 770.0, 445.0], "keypoints": []},
    ]
    # Track 6 was smoothly near (430, 430) in previous frame whereas Track 2 jumped from far away -> Track 6 wins!
    kept, stats = consolidate_frame_detections(
        sample_dets,
        prev_centers={2: (200.0, 200.0), 6: (430.0, 430.0)},
    )
    assert [d["track_id"] for d in kept] == [5, 6, 7, 9]
    assert stats["yolo_kept"] == 1
    assert stats["sam2_suppressed_by_yolo"] == 2
    assert stats["sam2_suppressed_by_sam2_collision"] == 1
    assert stats["sam2_kept_clean_fill"] == 3

    # Dual-gate contract: when upstream already cleaned SAM2 overlaps (`upstream_cleaned=True`),
    # downstream skips cross-ID bbox suppression (never double-drops good boxes) and only enforces same-ID exclusivity.
    upstream_cleaned_dets = [
        {"track_id": 5, "box_source": "yolo", "box": [678.0, 350.0, 736.0, 440.0], "keypoints": _pose_keypoints(707, 395, body_len=60.0)},
        {"track_id": 5, "box_source": "sam2_mice", "box": [678.0, 350.0, 736.0, 440.0], "keypoints": []},
        {"track_id": 9, "box_source": "sam2_mice", "box": [682.0, 352.0, 740.0, 442.0], "keypoints": []},
    ]
    kept_up, stats_up = consolidate_frame_detections(upstream_cleaned_dets, upstream_cleaned=True)
    assert [d["track_id"] for d in kept_up] == [5, 9]
    assert stats_up["sam2_suppressed_same_id"] == 1
    assert stats_up["sam2_suppressed_by_yolo"] == 0
    assert stats_up["sam2_kept_clean_fill"] == 1

    # End-to-end bind_ntrack_sam_identity_tracks persistence verification
    video_path = tmp_path / "mini_sam.mp4"
    video_sha = _write_synthetic_mp4(video_path, frame_count=3, width=800, height=600, fps=30.0)
    tracks = [
        {
            "tag_id": "E004_1",
            "observations": [
                {
                    "frame_id": 1,
                    "bbox_xyxy": [670, 309, 725, 442],
                    "keypoints": None,
                    "detection_confidence": None,
                    "box_source": "sam2_mice",
                    "association_source": "sam2_mice",
                    "source_track_id": None,
                },
                {
                    "frame_id": 2,
                    "bbox_xyxy": [100, 100, 160, 160],
                    "keypoints": _pose_keypoints(130, 130, body_len=60.0),
                    "detection_confidence": 0.9,
                    "box_source": "yolo",
                    "association_source": "direct",
                    "source_track_id": 1,
                },
            ],
        },
        {
            "tag_id": "E004_2",
            "observations": [
                {
                    "frame_id": 1,
                    "bbox_xyxy": [678, 350, 736, 440],
                    "keypoints": _pose_keypoints(707, 395, body_len=60.0),
                    "detection_confidence": 0.88,
                    "box_source": "yolo",
                    "association_source": "direct",
                    "source_track_id": 2,
                },
                {
                    "frame_id": 2,
                    "bbox_xyxy": [500, 300, 560, 360],
                    "keypoints": None,
                    "detection_confidence": None,
                    "box_source": "sam2_mice",
                    "association_source": "sam2_mice",
                    "source_track_id": None,
                },
            ],
        },
    ]
    tracks_path = tmp_path / "identity_tracks.json"
    tracks_path.write_text(
        json.dumps(
            _make_identity_tracks_doc(
                video_path, video_sha, frame_count=3, width=800, height=600, fps=30.0, frame_origin=1, tracks=tracks
            )
        ),
        encoding="utf-8",
    )
    db_path = tmp_path / "tracks.sqlite"
    binding, _ = bind_ntrack_sam_identity_tracks(video_path, tracks_path, db_path)

    assert binding["sam2_consolidation"]["enabled"] is True
    assert binding["sam2_consolidation"]["upstream_cleaned"] is False
    assert binding["sam2_consolidation"]["effective_mode"] == "strict_ghost_fallback"
    assert binding["sam2_consolidation"]["sam2_suppressed_by_yolo"] == 1
    assert binding["sam2_consolidation"]["sam2_kept_clean_fill"] == 1
    assert binding["box_source_counts"] == {"sam2_mice": 1, "yolo": 2}
    assert binding["raw_box_source_counts"] == {"sam2_mice": 2, "yolo": 2}

    store = TrackStore(db_path)
    rows = list(store.rows(0, 3))
    assert [d["animal_id"] for d in rows[0]["detections"]] == ["E004_2"]
    assert [d["animal_id"] for d in rows[1]["detections"]] == ["E004_1", "E004_2"]
    assert rows[2]["detections"] == []

    # Verify session_manifest {"sam2_overlap_cleaned": True} activates zero-conflict pass-through mode
    manifest_cleaned = tmp_path / "manifest_cleaned.json"
    manifest_cleaned.write_text(json.dumps({"sam2_overlap_cleaned": True}), encoding="utf-8")
    db_clean = tmp_path / "tracks_upstream_cleaned.sqlite"
    binding_clean, _ = bind_ntrack_sam_identity_tracks(
        video_path, tracks_path, db_clean, session_manifest=manifest_cleaned
    )
    assert binding_clean["sam2_consolidation"]["upstream_cleaned"] is True
    assert binding_clean["sam2_consolidation"]["effective_mode"] == "same_id_only_upstream_cleaned"
    assert binding_clean["sam2_consolidation"]["sam2_suppressed_by_yolo"] == 0
    assert binding_clean["sam2_consolidation"]["sam2_kept_clean_fill"] == 2
