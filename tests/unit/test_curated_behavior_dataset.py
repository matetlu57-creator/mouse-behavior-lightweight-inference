"""Tests for scripts/build_curated_behavior_dataset.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_curated_behavior_dataset import (  # noqa: E402
    build_curated_dataset,
    merge_curated_into_heuristic_dataset,
)
from mouse_behavior.visualization.mouse_clip_review_store import make_clip_uid  # noqa: E402


def _write_mp4(path: Path, frame_count: int = 20, width: int = 160, height: int = 120, fps: float = 30.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(frame_count):
            frame = np.full((height, width, 3), (i * 5) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _make_source_clip(
    source_dir: Path,
    session_name: str,
    behavior: str,
    event_id: str,
    start_f: int,
    end_f: int,
    mouse_ids: list[int],
    id_map: dict[str, str],
) -> dict:
    cdir = source_dir / session_name / "clips" / behavior / event_id
    cdir.mkdir(parents=True, exist_ok=True)
    fc = end_f - start_f
    _write_mp4(cdir / "clip.mp4", frame_count=fc)
    animal_ids = [id_map[str(m)] for m in mouse_ids]
    ann = {
        "behavior": behavior,
        "canonical_behavior": behavior.lower().replace(" ", "_"),
        "mouse_ids": mouse_ids,
        "animal_ids": animal_ids,
        "actor_id": -1,
        "target_id": -1,
        "event_id": event_id,
        "boundary": {
            "boundary_schema_version": "1.0",
            "coordinate_system": "source_video_half_open_frames",
            "source_event_half_open": {"start": start_f, "end": end_f},
            "playback_crop_half_open": {"start": start_f, "end": end_f},
            "event_offset_in_playback_half_open": {"start": 0, "end": fc},
            "event_frame_count": fc,
            "playback_frame_count": fc,
            "fps": 30.0,
        },
        "confidence": "heuristic_candidate",
        "requires_review": True,
    }
    meta = {"schema_version": "1.0", "clip": {"frame_count": fc, "fps": 30.0, "width": 160, "height": 120}}
    tracks = [{"frame": idx, "time": idx / 30.0, "detections": []} for idx in range(fc)]
    (cdir / "annotation.json").write_text(json.dumps(ann), encoding="utf-8")
    (cdir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (cdir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    return {
        "path": str(cdir),
        "event_id": event_id,
        "behavior": behavior,
        "mouse_ids": mouse_ids,
        "animal_ids": animal_ids,
        "start_frame": start_f,
        "end_frame": end_f,
        "frame_count": fc,
        "fps": 30.0,
        "sha256": {"clip.mp4": "x", "annotation.json": "x", "metadata.json": "x", "tracks.json": "x"},
        "verification": {"frame_count": fc, "fps": 30.0, "width": 160, "height": 120, "bytes": 100},
    }


def _make_collection(
    ws_dir: Path,
    export_id: str,
    clip_uid: str,
    behavior: str,
    event_id: str,
    start_off: int,
    end_off: int,
    mouse_ids: list[int],
    id_map: dict[str, str],
    created_at: str,
) -> dict:
    cdir = ws_dir / "collected_clips" / behavior / export_id
    cdir.mkdir(parents=True, exist_ok=True)
    fc = end_off - start_off
    _write_mp4(cdir / "clip.mp4", frame_count=fc)
    _write_mp4(cdir / "clip_overlay.mp4", frame_count=fc)
    animal_ids = [id_map[str(m)] for m in mouse_ids]
    ann = {
        "behavior": behavior,
        "mouse_ids": mouse_ids,
        "animal_ids": animal_ids,
        "participants": [],
        "confidence": "certain",
        "frame_range": {"start": 0, "end": fc - 1},
    }
    meta = {
        "schema_version": "1.0",
        "clip": {"frame_count": fc, "fps": 30.0, "width": 160, "height": 120},
        "provenance": {"variant": "frame_exact_crop"},
    }
    tracks = [{"frame": idx, "time": idx / 30.0, "detections": []} for idx in range(fc)]
    (cdir / "annotation.json").write_text(json.dumps(ann), encoding="utf-8")
    (cdir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (cdir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    return {
        "export_id": export_id,
        "clip_uid": clip_uid,
        "source_behavior": behavior,
        "source_clip_id": event_id,
        "behavior": behavior,
        "mouse_ids": mouse_ids,
        "start_frame": start_off,
        "end_frame": end_off,
        "clip_start_frame": start_off,
        "clip_end_frame": end_off,
        "frame_count": fc,
        "duration_s": round(fc / 30.0, 4),
        "fps": 30.0,
        "output_dir": str(cdir),
        "created_at": created_at,
        "verification": {"width": 160, "height": 120, "frame_count": fc},
    }


def test_build_curated_dataset_merges_pass_and_deduped_crops(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    ws_dir = tmp_path / "workspace"
    out_dir = tmp_path / "curated"
    sess = "session_1"
    id_map = {"1": "RFID_1", "2": "RFID_2", "3": "RFID_3"}

    (source_dir / sess).mkdir(parents=True)
    (source_dir / sess / "input_binding.json").write_text(
        json.dumps({"source_video": {"fps": 30.0, "width": 160, "height": 120}, "track_id_to_animal_id": id_map}),
        encoding="utf-8",
    )

    m_clips = [
        _make_source_clip(source_dir, sess, "Social clustering", "ev_pass_edit", 100, 120, [1, 2], id_map),
        _make_source_clip(source_dir, sess, "Dispersal", "ev_fail", 200, 220, [1, 3], id_map),
        _make_source_clip(source_dir, sess, "Dispersal", "ev_double_crop", 300, 340, [1, 2, 3], id_map),
        _make_source_clip(source_dir, sess, "Dispersal", "ev_both_pass_crop", 400, 440, [1, 2, 3], id_map),
        _make_source_clip(source_dir, sess, "Isolation", "ev_unreviewed", 500, 520, [2], id_map),
    ]
    (source_dir / sess / "manifest.json").write_text(json.dumps({"clips": m_clips}), encoding="utf-8")

    uid_pass = make_clip_uid("Social clustering", f"{sess}__ev_pass_edit")
    uid_fail = make_clip_uid("Dispersal", f"{sess}__ev_fail")
    uid_double = make_clip_uid("Dispersal", f"{sess}__ev_double_crop")
    uid_both = make_clip_uid("Dispersal", f"{sess}__ev_both_pass_crop")
    uid_unrev = make_clip_uid("Isolation", f"{sess}__ev_unreviewed")

    ws_dir.mkdir(parents=True)
    (ws_dir / "reviews.json").write_text(
        json.dumps(
            {
                "schema": "mouse_clip_reviews_v1",
                "reviews": {
                    uid_pass: {
                        "status": "pass",
                        "corrected_behavior": "Huddling",
                        "corrected_mouse_ids": [1, 2, 3],
                        "corrected_animal_ids": ["RFID_1", "RFID_2", "RFID_3"],
                        "tags": ["clean"],
                        "note": "edited id+beh",
                    },
                    uid_fail: {"status": "fail"},
                    uid_both: {"status": "pass", "corrected_mouse_ids": [1, 2, 3]},
                },
            }
        ),
        encoding="utf-8",
    )
    cols = [
        _make_collection(ws_dir, "old_crop", uid_double, "Dispersal", "ev_double_crop", 5, 30, [1, 2], id_map, "2026-12-06T10:00:00Z"),
        _make_collection(ws_dir, "new_crop", uid_double, "Dispersal", "ev_double_crop", 10, 35, [2, 3], id_map, "2026-12-06T11:00:00Z"),
        _make_collection(ws_dir, "both_crop", uid_both, "Dispersal", "ev_both_pass_crop", 0, 20, [1, 3], id_map, "2026-12-06T12:00:00Z"),
    ]
    (ws_dir / "collections_manifest.json").write_text(
        json.dumps({"schema": "mouse_clip_collections_v1", "collections": cols}),
        encoding="utf-8",
    )

    summary = build_curated_dataset(source_dir, ws_dir, out_dir)
    assert summary["curated_total_clips"] == 3
    assert summary["counts_by_curation_source"] == {"manual_crop_auto_pass": 2, "review_pass": 1}
    assert summary["counts_by_behavior"] == {"Dispersal": 2, "Huddling": 1}
    assert summary["review_id_modified_count"] == 1
    assert summary["crop_id_modified_count"] == 2
    assert summary["behavior_modified_count"] == 1
    assert summary["excluded_fail_count"] == 1
    assert summary["excluded_unreviewed_uids"] == [uid_unrev]
    assert len(summary["superseded_duplicate_crops"]) == 1
    assert len(summary["superseded_pass_by_crop"]) == 1

    # Verify strict 4-file layout (no clip_overlay.mp4), ID updates, and exact frame bounds.
    huddle_dir = out_dir / "clips" / "Huddling" / "ev_pass_edit"
    assert sorted(p.name for p in huddle_dir.iterdir()) == ["annotation.json", "clip.mp4", "metadata.json", "tracks.json"]
    h_ann = json.loads((huddle_dir / "annotation.json").read_text(encoding="utf-8"))
    assert h_ann["behavior"] == "Huddling"
    assert h_ann["mouse_ids"] == [1, 2, 3]
    assert h_ann["animal_ids"] == ["RFID_1", "RFID_2", "RFID_3"]
    assert h_ann["original_mouse_ids"] == [1, 2]
    assert h_ann["review_status"] == "pass"

    crop_dir = out_dir / "clips" / "Dispersal" / "ev_double_crop__f000010_000035"
    assert not (crop_dir / "clip_overlay.mp4").exists()
    c_ann = json.loads((crop_dir / "annotation.json").read_text(encoding="utf-8"))
    assert c_ann["mouse_ids"] == [2, 3]
    assert c_ann["animal_ids"] == ["RFID_2", "RFID_3"]
    assert c_ann["boundary"]["source_event_half_open"] == {"start": 310, "end": 335}
    assert c_ann["review_status"] == "pass"


def test_round2_single_root_export_and_merge_into_heuristic_dataset(tmp_path: Path) -> None:
    import pytest

    src_root = tmp_path / "r1_curated"
    ws_dir = tmp_path / "r2_ws"
    final_dir = tmp_path / "r2_final"
    heur_dir = tmp_path / "heuristic_ds"

    # Build single-root clips/ tree (no input_binding.json; animal_ids live in tracks.json / reviews.json)
    specs = [
        ("Dispersal", "disp_pass_edit", "session_X", 100, 120, [1, 2], [{"track_id": 1, "animal_id": "R1"}, {"track_id": 2, "animal_id": "R2"}, {"track_id": 3, "animal_id": "R3"}]),
        ("Isolation", "iso_pass", "session_X", 200, 220, [2], [{"track_id": 2, "animal_id": "R2"}]),
        ("Social clustering", "soc_pending", "session_X", 300, 320, [1, 3], [{"track_id": 1, "animal_id": "R1"}, {"track_id": 3, "animal_id": "R3"}]),
        ("Dispersal", "disp_fail", "session_X", 400, 420, [2, 3], [{"track_id": 2, "animal_id": "R2"}, {"track_id": 3, "animal_id": "R3"}]),
    ]
    for beh, eid, sess, sf, ef, mids, dets in specs:
        cdir = src_root / "clips" / beh / eid
        cdir.mkdir(parents=True, exist_ok=True)
        fc = ef - sf
        _write_mp4(cdir / "clip.mp4", frame_count=fc)
        (cdir / "annotation.json").write_text(
            json.dumps(
                {
                    "behavior": beh,
                    "mouse_ids": mids,
                    "animal_ids": [next(d["animal_id"] for d in dets if d["track_id"] == m) for m in mids],
                    "source_session": sess,
                    "actor_id": -1,
                    "target_id": -1,
                    "boundary": {
                        "source_event_half_open": {"start": sf, "end": ef},
                        "event_frame_count": fc,
                    },
                }
            ),
            encoding="utf-8",
        )
        (cdir / "metadata.json").write_text(
            json.dumps({"schema_version": "1.0", "clip": {"frame_count": fc, "fps": 30.0, "width": 160, "height": 120}}),
            encoding="utf-8",
        )
        (cdir / "tracks.json").write_text(
            json.dumps([{"frame": i, "time": i / 30.0, "detections": dets} for i in range(fc)]),
            encoding="utf-8",
        )

    ws_dir.mkdir(parents=True)
    uid_disp = make_clip_uid("Dispersal", "disp_pass_edit")
    uid_iso = make_clip_uid("Isolation", "iso_pass")
    uid_soc = make_clip_uid("Social clustering", "soc_pending")
    uid_fail = make_clip_uid("Dispersal", "disp_fail")
    (ws_dir / "reviews.json").write_text(
        json.dumps(
            {
                "schema": "mouse_clip_reviews_v1",
                "reviews": {
                    uid_disp: {"status": "pass", "corrected_mouse_ids": [1, 3], "corrected_animal_ids": None},
                    uid_iso: {"status": "pass"},
                    uid_soc: {"status": "pending", "corrected_mouse_ids": [1, 3]},
                    uid_fail: {"status": "fail"},
                },
            }
        ),
        encoding="utf-8",
    )

    summary = build_curated_dataset(src_root, ws_dir, final_dir)
    assert summary["curated_total_clips"] == 2
    assert summary["counts_by_behavior"] == {"Dispersal": 1, "Isolation": 1}
    assert summary["review_id_modified_count"] == 1
    assert summary["excluded_fail_count"] == 1
    assert summary["excluded_pending_only_uids"] == [uid_soc]

    # Verify animal_ids resolved via tracks.json fallback even when corrected_animal_ids was None
    disp_ann = json.loads((final_dir / "clips" / "Dispersal" / "disp_pass_edit" / "annotation.json").read_text(encoding="utf-8"))
    assert disp_ann["mouse_ids"] == [1, 3]
    assert disp_ann["animal_ids"] == ["R1", "R3"]

    # Create synthetic F:\启发式数据集 with 1 existing Approach clip and dataset_manifest.json
    existing_clip = heur_dir / "Approach" / "Approach_existing_001"
    existing_clip.mkdir(parents=True)
    _write_mp4(existing_clip / "clip.mp4", frame_count=5)
    (heur_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "schema": "mouse_behavior_cleaned_dataset_manifest_v2",
                "totals": {"source_clips": 1, "final_clips": 1, "final_non_empty_behaviors": 1},
                "per_behavior": {"Approach": {"source_total": 1, "final_count": 1}},
            }
        ),
        encoding="utf-8",
    )

    receipt = merge_curated_into_heuristic_dataset(final_dir, heur_dir, merge_label="test_merge")
    assert receipt["before_total_clips"] == 1
    assert receipt["added_clip_count"] == 2
    assert receipt["after_total_clips"] == 3
    assert receipt["after_counts_by_behavior"] == {"Approach": 1, "Dispersal": 1, "Isolation": 1}
    assert receipt["sha256_verified_files"] == 8
    assert (heur_dir / "dataset_manifest_before_merge_test_merge.json.bak").is_file()
    updated_manifest = json.loads((heur_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert updated_manifest["totals"]["final_clips"] == 3
    assert updated_manifest["totals"]["merged_added_clips"] == 2
    assert updated_manifest["per_behavior"]["Isolation"]["final_count"] == 1
    assert len(updated_manifest["merge_history"]) == 1

    # Refusing duplicate merge into same destination
    with pytest.raises(FileExistsError):
        merge_curated_into_heuristic_dataset(final_dir, heur_dir, merge_label="test_merge")


def test_build_curated_dataset_propagates_dual_labels_and_allows_authorized_overlap(tmp_path: Path) -> None:
    import pytest

    src_root = tmp_path / "src_dual_cur"
    ws_dir = tmp_path / "ws_dual_cur"
    out_dir = tmp_path / "out_dual_cur"
    dets = [{"track_id": 1, "animal_id": "A1"}, {"track_id": 2, "animal_id": "A2"}]
    for beh, eid, sf, ef in (
        ("Together", "tog_ev", 100, 140),
        ("Snout-head_contact", "hc_ev", 110, 130),
    ):
        cdir = src_root / "clips" / beh / eid
        cdir.mkdir(parents=True)
        fc = ef - sf
        _write_mp4(cdir / "clip.mp4", frame_count=fc)
        (cdir / "annotation.json").write_text(
            json.dumps(
                {
                    "behavior": beh,
                    "mouse_ids": [1, 2],
                    "animal_ids": ["A1", "A2"],
                    "source_session": "sess_d",
                    "boundary": {"source_event_half_open": {"start": sf, "end": ef}, "event_frame_count": fc},
                }
            ),
            encoding="utf-8",
        )
        (cdir / "metadata.json").write_text(
            json.dumps({"schema_version": "1.0", "clip": {"frame_count": fc, "fps": 30.0, "width": 160, "height": 120}}),
            encoding="utf-8",
        )
        (cdir / "tracks.json").write_text(
            json.dumps([{"frame": i, "time": i / 30.0, "detections": dets} for i in range(fc)]),
            encoding="utf-8",
        )
    ws_dir.mkdir(parents=True)
    uid_t = make_clip_uid("Together", "tog_ev")
    uid_h = make_clip_uid("Snout-head_contact", "hc_ev")
    (ws_dir / "reviews.json").write_text(
        json.dumps(
            {
                "schema": "mouse_clip_reviews_v1",
                "reviews": {
                    uid_t: {"status": "pass", "cooccurring_behaviors": ["Snout-head_contact"]},
                    uid_h: {"status": "pass", "cooccurring_behaviors": ["Together"]},
                },
            }
        ),
        encoding="utf-8",
    )
    summary = build_curated_dataset(src_root, ws_dir, out_dir)
    assert summary["curated_total_clips"] == 2
    assert summary["authorized_together_contact_overlaps"] == 1
    assert summary["counts_by_social_dual_state"] == {
        "nose_head_contact_with_together": 1,
        "together_with_nose_head_contact": 1,
    }
    tog_ann = json.loads((out_dir / "clips" / "Together" / "tog_ev" / "annotation.json").read_text(encoding="utf-8"))
    assert tog_ann["social_dual_state"] == "together_with_nose_head_contact"
    assert tog_ann["cooccurring_behaviors"] == ["Snout-head_contact"]

    # Unauthorized overlap: Snout-rear_contact overlapping Snout-head_contact on same pair raises
    bad_dir = src_root / "clips" / "Snout-rear_contact" / "tc_ev"
    bad_dir.mkdir(parents=True)
    _write_mp4(bad_dir / "clip.mp4", frame_count=20)
    (bad_dir / "annotation.json").write_text(
        json.dumps(
            {
                "behavior": "Snout-rear_contact",
                "mouse_ids": [1, 2],
                "animal_ids": ["A1", "A2"],
                "source_session": "sess_d",
                "boundary": {"source_event_half_open": {"start": 115, "end": 135}, "event_frame_count": 20},
            }
        ),
        encoding="utf-8",
    )
    (bad_dir / "metadata.json").write_text(
        json.dumps({"schema_version": "1.0", "clip": {"frame_count": 20, "fps": 30.0, "width": 160, "height": 120}}),
        encoding="utf-8",
    )
    (bad_dir / "tracks.json").write_text(
        json.dumps([{"frame": i, "time": i / 30.0, "detections": dets} for i in range(20)]),
        encoding="utf-8",
    )
    uid_tc = make_clip_uid("Snout-rear_contact", "tc_ev")
    rev_doc = json.loads((ws_dir / "reviews.json").read_text(encoding="utf-8"))
    rev_doc["reviews"][uid_tc] = {"status": "pass"}
    (ws_dir / "reviews.json").write_text(json.dumps(rev_doc), encoding="utf-8")
    with pytest.raises(AssertionError, match="curated temporal overlap"):
        build_curated_dataset(src_root, ws_dir, tmp_path / "out_bad_cur")
