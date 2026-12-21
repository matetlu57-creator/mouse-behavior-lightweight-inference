"""Unit and integration tests for self-contained Group v3.1 DL backend."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import warnings

import numpy as np
import pytest

from mouse_behavior.behavior import segment_clipping
from mouse_behavior.behavior.event_boundaries import EventBoundary
from mouse_behavior.behavior.segment_clipping import refine_behavior_segments
from mouse_behavior.behavior.segment_clipping_common import InMemoryTrackStore
from mouse_behavior.canonical_video_pipeline import (
    TrackStore,
    infer_video_events,
    rule_execution_binding,
    verify_rule_execution_binding,
)
from mouse_behavior.dl import DEFAULT_GROUP_V3_MODEL_DIR, DL_GROUP_V3_BACKEND
from mouse_behavior.dl.group_data_v3 import (
    build_group_clip_from_features,
    build_group_clip_from_rows,
)
from mouse_behavior.dl.group_v3_adapter import (
    infer_group_v3_candidates_from_features,
    infer_group_v3_from_store,
)
from mouse_behavior.evaluation.exported_dataset_config import config_seed_parameters
from mouse_behavior.evaluation.exported_dataset_features import load_exported_features
from mouse_behavior.evaluation.exported_dataset_prediction import predict_features


def _make_export_rows(frame_count: int = 30, fps: float = 10.0, track_ids: tuple[int, ...] = (1, 2, 3)) -> list[dict]:
    """Synthetic rows in export keypoint order: (nose, r_ear, l_ear, neck, l_hip, r_hip, tail)."""
    # Distinct coordinates so swapping left/right ears is unmistakably detectable.
    base_export_kp = np.array(
        [
            [40.0, 20.0],  # 0 nose
            [35.0, 28.0],  # 1 right_ear
            [35.0, 12.0],  # 2 left_ear
            [28.0, 20.0],  # 3 neck
            [16.0, 14.0],  # 4 left_hip
            [16.0, 26.0],  # 5 right_hip
            [8.0, 20.0],   # 6 tail
        ],
        dtype=np.float32,
    )
    rows: list[dict] = []
    for f in range(frame_count):
        dets = []
        for idx, tid in enumerate(track_ids):
            offset = np.array([idx * 15.0 + f * 0.1, idx * 8.0], dtype=np.float32)
            pts = base_export_kp + offset
            kps = [[float(pts[k, 0]), float(pts[k, 1]), 0.95] for k in range(7)]
            box = [
                float(pts[:, 0].min() - 2.0),
                float(pts[:, 1].min() - 2.0),
                float(pts[:, 0].max() + 2.0),
                float(pts[:, 1].max() + 2.0),
            ]
            dets.append(
                {
                    "track_id": int(tid),
                    "box": box,
                    "keypoints": kps,
                    "detection_confidence": 0.95,
                    "class_id": 0,
                }
            )
        rows.append(
            {
                "frame": f,
                "source_frame": f,
                "time": f / fps,
                "source_fps": fps,
                "detections": dets,
            }
        )
    return rows


def _make_dl_event(
    canonical: str,
    start: int,
    end: int,
    mouse_ids: list[int],
    fps: float = 10.0,
    confidence: float = 0.88,
) -> dict:
    return {
        "event_id": f"{canonical}_dlv3_{start:08d}_{end:08d}_test",
        "behavior": canonical,
        "canonical_behavior": canonical,
        "mouse_ids": sorted(mouse_ids),
        "start_frame": start,
        "end_frame": end,
        "frame_count": end - start,
        "start_time_s": start / fps,
        "end_time_s": end / fps,
        "duration_s": (end - start) / fps,
        "score": confidence,
        "confidence": confidence,
        "evidence_confidence": confidence,
        "detector_backend": DL_GROUP_V3_BACKEND,
        "canonical_support_frame_intervals": [[start, end]],
        "observed_all_participants_frame_intervals": [[start, end]],
        "observed_all_participants_frame_count": end - start,
        "inferred_or_partially_unobserved_frame_count": 0,
        "boundary": EventBoundary(start, end, start, end, fps).as_dict(),
    }


_TORCH_PROBE_CACHE: bool | None = None


def _has_working_torch_and_weights() -> bool:
    global _TORCH_PROBE_CACHE
    if not (DEFAULT_GROUP_V3_MODEL_DIR / "gbdt_v3.pkl").is_file():
        return False
    if importlib.util.find_spec("torch") is None:
        return False
    if _TORCH_PROBE_CACHE is None:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", "import torch"],
                capture_output=True,
                timeout=15,
            )
            _TORCH_PROBE_CACHE = proc.returncode == 0
        except Exception:
            _TORCH_PROBE_CACHE = False
    return _TORCH_PROBE_CACHE


def test_keypoint_reorder_parity_rows_vs_exported_features(tmp_path: Path) -> None:
    fps = 10.0
    rows = _make_export_rows(frame_count=25, fps=fps, track_ids=(10, 20, 30))
    tracks_json = tmp_path / "tracks.json"
    tracks_json.write_text(json.dumps(rows), encoding="utf-8")

    scale_cfg = {"mode": "fixed", "cm_per_pixel": 0.25, "assumed_mouse_body_length_cm": 7.918}
    features = load_exported_features(tracks_json, fps=fps, max_tracks=8, scale_config=scale_cfg)

    clip_from_rows = build_group_clip_from_rows(
        rows,
        frame_count=25,
        fps=fps,
        cm_per_pixel=0.25,
        reorder_export_keypoints=True,
    )
    clip_from_feat = build_group_clip_from_features(features)

    assert clip_from_rows is not None
    assert clip_from_feat is not None
    assert clip_from_rows.ids == clip_from_feat.ids == [10, 20, 30]
    np.testing.assert_array_equal(clip_from_rows.point_mask, clip_from_feat.point_mask)
    np.testing.assert_allclose(clip_from_rows.raw_xy, clip_from_feat.raw_xy, atol=1e-4)
    # Confirm internal index 1 is left_ear (y=12) and index 2 is right_ear (y=28) for mouse 10.
    assert clip_from_rows.raw_xy[0, 0, 1, 1] == pytest.approx(12.0)
    assert clip_from_rows.raw_xy[0, 0, 2, 1] == pytest.approx(28.0)


def test_build_group_clip_prefers_clip_local_frame_over_offset_source_frame() -> None:
    rows = _make_export_rows(frame_count=30, fps=10.0, track_ids=(1, 2, 3))
    for row in rows:
        row["source_frame"] = row["frame"] + 81
    clip_raw = build_group_clip_from_rows(
        rows,
        frame_count=30,
        fps=10.0,
        cm_per_pixel=0.25,
        frame_origin=0,
        reorder_export_keypoints=True,
    )
    assert clip_raw is not None
    assert clip_raw.observation_mask.all()
    assert clip_raw.point_mask.all()
    assert float(clip_raw.raw_xy[0, 0, 0, 0]) > 0.0


@pytest.mark.skipif(not _has_working_torch_and_weights(), reason="torch or Group v3.1 weights unavailable")
def test_pickle_redirect_loads_gbdt_and_bundle_cleanly() -> None:
    from mouse_behavior.dl.group_models_v3 import MonotonicPhysicsGBDTEnsemble, load_gbdt_v3_pickle
    from mouse_behavior.dl.group_video_v3 import GroupV3Bundle

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gbdt = load_gbdt_v3_pickle(DEFAULT_GROUP_V3_MODEL_DIR / "gbdt_v3.pkl")
    ver_warnings = [w for w in caught if "InconsistentVersionWarning" in type(w.message).__name__]
    assert not ver_warnings
    assert isinstance(gbdt, MonotonicPhysicsGBDTEnsemble)
    assert gbdt.__class__.__module__ == "mouse_behavior.dl.group_models_v3"

    bundle = GroupV3Bundle.load(DEFAULT_GROUP_V3_MODEL_DIR, device="cpu")
    assert len(bundle.hg_models) == 3
    assert len(bundle.ms_models) == 3
    assert bundle.fusion.thresholds.shape == (4,)


def test_adapter_half_open_bounds_support_and_no_id_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _make_export_rows(frame_count=100, fps=10.0, track_ids=(1, 2, 3))
    store = InMemoryTrackStore(rows)
    binding = {"source_video": {"fps": 10.0, "frame_count": 100, "width": 640, "height": 480}}
    scale = {"cm_per_pixel": 0.25}

    with pytest.raises(ValueError, match="use_id_recovery"):
        infer_group_v3_from_store(store, binding, scale, use_id_recovery=True)

    def fake_run(clip_raw, **_kwargs):
        return (
            [
                {
                    "behavior": "Huddling",
                    "mouse_ids": [3, 1, 2],
                    "start_frame": 10,
                    "end_frame": 69,  # inclusive -> half-open [10, 70) = 6.0s
                    "confidence": 0.91,
                    "metrics": {"duration_s": 6.0},
                }
            ],
            4,
        )

    monkeypatch.setattr("mouse_behavior.dl.group_v3_adapter._run_group_v3_on_clip", fake_run)
    events, audit = infer_group_v3_from_store(store, binding, scale, macro_window_s=180.0, macro_overlap_s=30.0)

    assert len(events) == 1
    ev = events[0]
    assert ev["canonical_behavior"] == "huddle"
    assert ev["mouse_ids"] == [1, 2, 3]
    assert ev["start_frame"] == 10
    assert ev["end_frame"] == 70
    assert ev["frame_count"] == 60
    assert ev["duration_s"] == pytest.approx(6.0)
    assert ev["detector_backend"] == DL_GROUP_V3_BACKEND
    assert ev["canonical_support_frame_intervals"] == [[10, 70]]
    assert ev["observed_all_participants_frame_count"] == 60
    assert audit["use_id_recovery"] is False
    assert audit["chunks_processed"] == 1


def test_macro_chunking_streams_local_ids_and_deduplicates_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    fps = 10.0
    total_frames = 2400  # 240 s -> chunks [0, 1800) and [1500, 2400)
    rows = _make_export_rows(frame_count=1700, fps=fps, track_ids=(1, 2, 3))
    # Add sparse tail [1700, 2400) with only 2 IDs for [2000, 2400) and 3 IDs for [1500, 1700)
    for f in range(1700, 2400):
        rows.append(
            {
                "frame": f,
                "source_frame": f,
                "time": f / fps,
                "source_fps": fps,
                "detections": [
                    {
                        "track_id": tid,
                        "box": [10.0, 10.0, 40.0, 40.0],
                        "keypoints": [[20.0, 20.0, 0.9]] * 7,
                        "detection_confidence": 0.9,
                    }
                    for tid in (1, 2)
                ],
            }
        )
    store = InMemoryTrackStore(rows)
    binding = {"source_video": {"fps": fps, "frame_count": total_frames, "width": 640, "height": 480}}
    seen_chunks: list[tuple[int, int, list[int]]] = []

    def fake_run(clip_raw, **_kwargs):
        seen_chunks.append((clip_raw.source_start_frame, clip_raw.frame_count, list(clip_raw.ids)))
        if clip_raw.source_start_frame == 0:
            # Interior event in overlap [1550, 1650) with slightly higher confidence
            return (
                [
                    {
                        "behavior": "Dispersal",
                        "mouse_ids": [1, 2, 3],
                        "start_frame": 1550,
                        "end_frame": 1649,
                        "confidence": 0.93,
                        "metrics": {"duration_s": 10.0},
                    }
                ],
                3,
            )
        # Duplicate overlapping event in second chunk [1500 + 55, 1500 + 149] -> [1555, 1650)
        return (
            [
                {
                    "behavior": "Dispersal",
                    "mouse_ids": [1, 2, 3],
                    "start_frame": 55,
                    "end_frame": 149,
                    "confidence": 0.80,
                    "metrics": {"duration_s": 9.5},
                }
            ],
            2,
        )

    monkeypatch.setattr("mouse_behavior.dl.group_v3_adapter._run_group_v3_on_clip", fake_run)
    events, audit = infer_group_v3_from_store(
        store, binding, {"cm_per_pixel": 0.25}, macro_window_s=180.0, macro_overlap_s=30.0
    )

    assert len(seen_chunks) == 2
    assert seen_chunks[0] == (0, 1800, [1, 2, 3])
    assert seen_chunks[1] == (1500, 900, [1, 2, 3])
    assert len(events) == 1
    assert events[0]["start_frame"] == 1550
    assert events[0]["end_frame"] == 1650
    assert events[0]["confidence"] == pytest.approx(0.93)
    assert audit["raw_event_count"] == 2
    assert audit["deduped_event_count"] == 1


def test_segment_clipping_bypasses_legacy_4_clippers_and_caps_over_max(monkeypatch: pytest.MonkeyPatch) -> None:
    fps = 10.0
    rows = _make_export_rows(frame_count=300, fps=fps, track_ids=(1, 2, 3))
    store = InMemoryTrackStore(rows)
    binding = {"source_video": {"fps": fps, "frame_count": 300, "width": 640, "height": 480}}
    called_legacy: list[str] = []

    for fn_name in (
        "refine_huddle_segments",
        "refine_social_clustering_segments",
        "refine_dispersal_segments",
        "refine_group_locomotion_segments",
    ):
        def _spy(events, *_args, _name=fn_name, **_kwargs):
            called_legacy.append(_name)
            return events if _name != "refine_huddle_segments" else (events, [])

        monkeypatch.setattr(segment_clipping, fn_name, _spy)

    dl_events = [
        _make_dl_event("huddle", 0, 180, [1, 2, 3], fps=fps),              # 18s -> cap 15.0s
        _make_dl_event("dispersal", 0, 120, [4, 5, 6], fps=fps),           # 12s -> cap 9.0s
        _make_dl_event("group_locomotion", 0, 110, [7, 8, 9], fps=fps),    # 11s -> cap 9.0s
        _make_dl_event("social_clustering", 0, 140, [10, 11, 12], fps=fps),  # no max cap
    ]
    refined, audit = refine_behavior_segments(
        dl_events,
        store,
        binding,
        scale={"cm_per_pixel": 0.25, "reference_body_cm": 7.918},
        enable_huddle_sliding=True,
        enable_fine_cropping=True,
        discover_id_switch_chasing=False,
    )

    assert called_legacy == []
    assert audit["dl_group_bypassed_clipper_count"] == 4
    assert audit["dl_group_duration_capped_count"] == 3

    by_beh = {ev["canonical_behavior"]: ev for ev in refined}
    assert set(by_beh) == {"huddle", "dispersal", "group_locomotion", "social_clustering"}
    assert by_beh["huddle"]["duration_s"] == pytest.approx(15.0)
    assert by_beh["huddle"]["duration_capped_to_max"] is True
    assert by_beh["dispersal"]["duration_s"] == pytest.approx(9.0)
    assert by_beh["dispersal"]["duration_capped_to_max"] is True
    assert by_beh["group_locomotion"]["duration_s"] == pytest.approx(9.0)
    assert by_beh["group_locomotion"]["duration_capped_to_max"] is True
    assert by_beh["social_clustering"]["duration_s"] == pytest.approx(14.0)
    assert by_beh["social_clustering"]["duration_capped_to_max"] is False


def test_infer_video_events_and_predict_features_replace_only_4_collective(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fps = 10.0
    count = 120
    rows = _make_export_rows(frame_count=count, fps=fps, track_ids=(1, 2, 3))
    db_path = tmp_path / "tracks.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE frames(frame INTEGER PRIMARY KEY, payload TEXT)")
        for row in rows:
            conn.execute("INSERT INTO frames VALUES(?, ?)", (row["frame"], json.dumps(row)))
    tracks_json = tmp_path / "tracks.json"
    tracks_json.write_text(json.dumps(rows), encoding="utf-8")

    params = config_seed_parameters({})
    scale = {"cm_per_pixel": 0.25, "reference_body_cm": 7.918}
    binding = {"source_video": {"fps": fps, "frame_count": count, "width": 640, "height": 480}}

    dl_ev_stub = _make_dl_event("huddle", 10, 70, [1, 2, 3], fps=fps, confidence=0.92)
    monkeypatch.setattr(
        "mouse_behavior.dl.group_v3_adapter._run_group_v3_on_clip",
        lambda *_a, **_kw: (
            [
                {
                    "behavior": "Huddling",
                    "mouse_ids": [1, 2, 3],
                    "start_frame": 10,
                    "end_frame": 69,
                    "confidence": 0.92,
                    "metrics": {"duration_s": 6.0},
                }
            ],
            1,
        ),
    )

    store = TrackStore(db_path)
    heur_events, _ = infer_video_events(
        store,
        binding,
        scale,
        params,
        enable_fine_cropping=False,
        enforce_hierarchical_arbitration=False,
        group_backend="heuristic",
    )
    dl_events, dl_audit = infer_video_events(
        store,
        binding,
        scale,
        params,
        enable_fine_cropping=False,
        enforce_hierarchical_arbitration=False,
        group_backend="dl_group_v3_1",
    )
    collective = {"huddle", "social_clustering", "group_locomotion", "dispersal"}
    heur_non_coll = [
        (e["canonical_behavior"], tuple(e["mouse_ids"]), e["start_frame"], e["end_frame"])
        for e in heur_events
        if e["canonical_behavior"] not in collective
    ]
    dl_non_coll = [
        (e["canonical_behavior"], tuple(e["mouse_ids"]), e["start_frame"], e["end_frame"])
        for e in dl_events
        if e["canonical_behavior"] not in collective
    ]
    assert sorted(dl_non_coll) == sorted(heur_non_coll)
    dl_coll = [e for e in dl_events if e["canonical_behavior"] in collective]
    assert len(dl_coll) == 1
    assert dl_coll[0]["detector_backend"] == DL_GROUP_V3_BACKEND
    assert dl_coll[0]["canonical_behavior"] == dl_ev_stub["canonical_behavior"]
    assert dl_audit["group_backend"] == DL_GROUP_V3_BACKEND

    # Verify predict_features & candidates API keep non-collective scores identical.
    features = load_exported_features(
        tracks_json,
        fps=fps,
        max_tracks=8,
        scale_config={"mode": "fixed", "cm_per_pixel": 0.25, "assumed_mouse_body_length_cm": 7.918},
    )
    pred_h = predict_features(features, params, group_backend="heuristic")
    pred_d = predict_features(features, params, group_backend="dl_group_v3_1")
    for tid in ("1", "2", "3"):
        assert pred_d["identity_scores"][tid]["isolation"] == pred_h["identity_scores"][tid]["isolation"]
        assert pred_d["identity_scores"][tid]["stationary"] == pred_h["identity_scores"][tid]["stationary"]
        assert pred_d["identity_scores"][tid]["moving"] == pred_h["identity_scores"][tid]["moving"]
        assert pred_d["identity_scores"][tid]["huddle"] == pytest.approx(6.0)
    assert pred_d["pair_scores"] == pred_h["pair_scores"]

    cands = infer_group_v3_candidates_from_features(features)
    assert len(cands) == 1
    assert cands[0].behavior == "huddle"
    assert cands[0].target_ids == (1, 2, 3)
    assert cands[0].frame_intervals == ((10, 70),)

    # Binding check preserves heuristic default schema and seals DL manifest when enabled.
    b_heur = rule_execution_binding(params, "disabled")
    assert "group_backend" not in b_heur
    verify_rule_execution_binding(b_heur)

    if (DEFAULT_GROUP_V3_MODEL_DIR / "gbdt_v3.pkl").is_file():
        b_dl = rule_execution_binding(params, "disabled", group_backend="dl_group_v3_1")
        assert b_dl["group_backend"] == "dl_group_v3_1"
        assert "gbdt_v3.pkl" in b_dl["group_model_manifest_sha256"]
        verify_rule_execution_binding(b_dl)
