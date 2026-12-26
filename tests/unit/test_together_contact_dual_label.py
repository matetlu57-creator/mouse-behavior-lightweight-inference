"""Unit and integration tests for concurrent Together <-> nose-contact dual labels."""
from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mouse_behavior.behavior.hierarchy_assembler import assemble_hierarchical_output
from mouse_behavior.behavior.hierarchy_schema import (
    are_social_behaviors_cooccurring_allowed,
    classify_social_dual_state,
    normalize_dual_labels,
)
from mouse_behavior.behavior.segment_clipping import project_top_layer_clip_segments
from mouse_behavior.behavior.segment_clipping_social_contact import (
    sync_together_contact_dual_labels,
)
from mouse_behavior.canonical_video_pipeline import infer_window_events
from mouse_behavior.evaluation import confirmed_rules as rules
from mouse_behavior.evaluation.exported_dataset_config import config_seed_parameters
from mouse_behavior.evaluation.exported_dataset_features import load_exported_features
from mouse_behavior.evaluation.social_heuristic_config import UNIFIED_SOCIAL_HEURISTIC_CONFIG
from mouse_behavior.visualization import behavior_packages as packages
from mouse_behavior.visualization.overlay import (
    build_mouse_overlays,
    event_summary,
    filter_top_layer_display_events,
)

FPS = 30.0
SCALE = {"cm_per_pixel": 0.1, "reference_body_cm": 7.918}
BODY = np.array(
    [[3.959, 0.0], [2.5, 0.8], [2.5, -0.8], [1.0, 0.0], [-2.0, 1.0], [-2.0, -1.0], [-3.959, 0.0]]
)


def _pair_rows(n: int, fn) -> list[dict]:
    rows = []
    for frame in range(n):
        dets = []
        for track, x, y, rot in fn(frame):
            c, s = np.cos(rot), np.sin(rot)
            rm = np.array([[c, -s], [s, c]])
            points = (BODY @ rm.T + np.array([x, y])) / SCALE["cm_per_pixel"]
            keypoints = np.column_stack((points, np.ones(7)))[[0, 2, 1, 3, 4, 5, 6]]
            low, high = points.min(axis=0), points.max(axis=0)
            dets.append(
                {
                    "track_id": track,
                    "keypoints": keypoints.tolist(),
                    "box": [*low, *high],
                    "detection_confidence": 1.0,
                }
            )
        rows.append({"frame": frame, "detections": dets})
    return rows


def _features(rows: list[dict], tmp_path: Path, name: str = "tracks.json"):
    path = tmp_path / name
    path.write_text(json.dumps(rows), encoding="utf-8")
    return load_exported_features(
        path,
        fps=FPS,
        scale_config={
            "mode": "fixed",
            "cm_per_pixel": SCALE["cm_per_pixel"],
            "assumed_mouse_body_length_cm": SCALE["reference_body_cm"],
        },
    )


def _detections_for_tracks(track_ids: tuple[int, ...]) -> list[dict]:
    rows = []
    for idx, tid in enumerate(track_ids):
        cx = 60 + idx * 120
        cy = 180
        pts = [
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
                "keypoints": pts,
                "box_confidence": 0.95,
            }
        )
    return rows


def test_hierarchy_schema_dual_label_helpers_all_states_and_strict_rejects() -> None:
    assert are_social_behaviors_cooccurring_allowed("Together", "Snout-head_contact") is True
    assert are_social_behaviors_cooccurring_allowed("nose_tail_contact", "together") is True
    assert are_social_behaviors_cooccurring_allowed("鼻头接触", "一起") is True
    assert are_social_behaviors_cooccurring_allowed("Snout-head_contact", "Snout-rear_contact") is False
    assert are_social_behaviors_cooccurring_allowed("Together", "Attack") is False
    assert are_social_behaviors_cooccurring_allowed("Together", "Approach") is False
    assert are_social_behaviors_cooccurring_allowed("Together", "Chasing") is False

    # Strict rejects disallowed co-occurring labels
    with pytest.raises(ValueError, match="disallowed"):
        normalize_dual_labels("Snout-head_contact", ["Snout-rear_contact"], strict=True)
    with pytest.raises(ValueError, match="disallowed"):
        normalize_dual_labels("Together", ["Attack"], strict=True)

    # All 7+1 states
    assert classify_social_dual_state("Together", [])["social_dual_state"] == "together_only"
    assert classify_social_dual_state("Together", ["Snout-head_contact"])["social_dual_state"] == "together_with_nose_head_contact"
    assert classify_social_dual_state("Together", ["Snout-rear_contact"])["social_dual_state"] == "together_with_nose_tail_contact"
    both = classify_social_dual_state("Together", ["Snout-rear_contact", "Snout-head_contact"])
    assert both is not None
    assert both["social_dual_state"] == "together_with_both_contacts"
    assert both["cooccurring_canonical_behaviors"] == ["nose_head_contact", "nose_tail_contact"]
    assert classify_social_dual_state("Snout-head_contact", [])["social_dual_state"] == "nose_head_contact_only"
    assert classify_social_dual_state("Snout-head_contact", ["Together"])["social_dual_state"] == "nose_head_contact_with_together"
    assert classify_social_dual_state("Snout-rear_contact", [])["social_dual_state"] == "nose_tail_contact_only"
    assert classify_social_dual_state("Snout-rear_contact", ["Together"])["social_dual_state"] == "nose_tail_contact_with_together"
    assert classify_social_dual_state("Attack", ["Together"]) is None


def test_unified_rules_concurrent_modes_and_mutual_exclusivity(tmp_path: Path) -> None:
    params = config_seed_parameters({})
    n = 60

    # (a) Pure calm Together (no tight contact)
    pure_f = _features(_pair_rows(n, lambda i: ((1, 0.0, 0.0, 0.0), (2, 0.0, 3.8, 0.0))), tmp_path, "pure.json")
    pure_m = rules.pair_rule_masks(pure_f, params, UNIFIED_SOCIAL_HEURISTIC_CONFIG)
    assert pure_m["together"][:, 0].sum() >= 45
    assert not pure_m["head_contact"][:, 0].any()
    assert not pure_m["tail_contact"][:, 0].any()

    # (b) Together + tight head_contact
    th_f = _features(_pair_rows(n, lambda i: ((1, 0.0, 0.0, 0.0), (2, 0.0, 1.5, 0.0))), tmp_path, "th.json")
    th_m = rules.pair_rule_masks(th_f, params, UNIFIED_SOCIAL_HEURISTIC_CONFIG)
    assert th_m["together"][:, 0].sum() >= 45
    assert th_m["head_contact"][:, 0].sum() >= 45
    assert not th_m["tail_contact"][:, 0].any()
    assert not (th_m["head_contact"] & th_m["tail_contact"]).any()

    # (c) Together + tight tail_contact (antiparallel side-by-side: nose-to-tail 1.5 cm, center dist 1.5 cm)
    tt_f = _features(_pair_rows(n, lambda i: ((1, 0.0, 0.0, 0.0), (2, 0.0, 1.5, np.pi))), tmp_path, "tt.json")
    tt_m = rules.pair_rule_masks(tt_f, params, UNIFIED_SOCIAL_HEURISTIC_CONFIG)
    assert tt_m["together"][:, 0].sum() >= 45
    assert tt_m["tail_contact"][:, 0].sum() >= 45
    assert not tt_m["head_contact"][:, 0].any()
    assert not (tt_m["head_contact"] & tt_m["tail_contact"]).any()

    # (d) Long Together containing separate head_contact (frames 0..44) and tail_contact (frames 90..134),
    # with a smooth 1.5 s turn in between so center speed stays well below attack/together thresholds.
    def _both_pose(i: int):
        if i < 45:
            return ((1, 0.0, 0.0, 0.0), (2, 0.0, 1.5, 0.0))
        if i < 90:
            rot = np.pi * (i - 44) / 45.0
            return ((1, 0.0, 0.0, 0.0), (2, 0.0, 1.5, rot))
        return ((1, 0.0, 0.0, 0.0), (2, 0.0, 1.5, np.pi))

    both_rows = _pair_rows(135, _both_pose)
    both_f = _features(both_rows, tmp_path, "both.json")
    both_m = rules.pair_rule_masks(both_f, params, UNIFIED_SOCIAL_HEURISTIC_CONFIG)
    assert both_m["together"][:, 0].sum() >= 70
    assert both_m["head_contact"][:, 0].any()
    assert both_m["tail_contact"][:, 0].any()
    assert not (both_m["head_contact"] & both_m["tail_contact"]).any()

    # (e) Standalone head_contact & tail_contact without Together (centers > 5.4 cm apart)
    sh_f = _features(_pair_rows(n, lambda i: ((1, 0.0, 0.0, 0.0), (2, 8.5, 0.0, np.pi))), tmp_path, "sh.json")
    sh_m = rules.pair_rule_masks(sh_f, params, UNIFIED_SOCIAL_HEURISTIC_CONFIG)
    assert sh_m["head_contact"][:, 0].sum() >= 45
    assert not sh_m["together"][:, 0].any()

    # (f) Opt-out keeps strict exclusivity
    excl_cfg = replace(UNIFIED_SOCIAL_HEURISTIC_CONFIG, allow_together_contact_cooccurrence=False)
    ex_m = rules.pair_rule_masks(th_f, params, excl_cfg)
    assert not (ex_m["together"] & ex_m["head_contact"]).any()


def test_hierarchy_assembler_links_concurrent_together_contact_and_flags_head_vs_tail() -> None:
    raw = [
        {"event_id": "s_tog", "canonical_behavior": "together", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 120},
        {"event_id": "s_hc", "canonical_behavior": "nose_head_contact", "mouse_ids": [1, 2], "start_frame": 10, "end_frame": 50, "actor_id": 1, "target_id": 2},
        {"event_id": "s_tc", "canonical_behavior": "nose_tail_contact", "mouse_ids": [1, 2], "start_frame": 70, "end_frame": 100, "actor_id": 2, "target_id": 1},
        # Overlapping standalone contact pair [3,4]: head_contact wins, tail_contact trimmed/dropped
        {"event_id": "s_hc2", "canonical_behavior": "nose_head_contact", "mouse_ids": [3, 4], "start_frame": 0, "end_frame": 60, "actor_id": 3, "target_id": 4},
        {"event_id": "s_tc2", "canonical_behavior": "nose_tail_contact", "mouse_ids": [3, 4], "start_frame": 15, "end_frame": 45, "actor_id": 4, "target_id": 3},
        # Attack preempts both Together and contact on [1,2] during [110, 120)
        {"event_id": "s_atk", "canonical_behavior": "attack", "mouse_ids": [1, 2], "start_frame": 110, "end_frame": 120, "actor_id": 1, "target_id": 2},
    ]
    out = assemble_hierarchical_output(raw, fps=FPS, total_frames=120)
    cons = out.containment_consistency_audit()
    assert cons["all_invariants_clean"] is True
    assert cons["social_authorized_together_contact_overlap_frames"] == 70
    assert out.arbitration_audit["social_authorized_together_contact_cooccurrences"] == 2
    assert len(out.cooccurring_social_links) == 2

    tog = next(e for e in out.social_events if e.canonical_behavior == "together" and e.mouse_ids == (1, 2))
    assert (tog.start_frame, tog.end_frame) == (0, 110)
    assert tog.social_dual_state == "together_with_both_contacts"
    assert set(tog.cooccurring_event_ids) == {"s_hc", "s_tc"}
    tog_d = tog.to_flat_event_dict()
    assert tog_d["cooccurring_head_contact_frame_intervals"] == [[10, 50]]
    assert tog_d["cooccurring_tail_contact_frame_intervals"] == [[70, 100]]

    hc = next(e for e in out.social_events if e.event_id == "s_hc")
    assert hc.social_dual_state == "nose_head_contact_with_together"
    assert hc.cooccurring_event_ids == (tog.event_id,)
    assert hc.to_flat_event_dict()["cooccurring_together_frame_intervals"] == [[10, 50]]

    # Pair [3,4]: head_contact and tail_contact remain strictly mutually exclusive
    pair34 = [e for e in out.social_events if e.mouse_ids == (3, 4)]
    assert [e.canonical_behavior for e in pair34] == ["nose_head_contact"]
    assert pair34[0].social_dual_state == "nose_head_contact_only"


def test_infer_window_events_emits_concurrent_together_and_head_contact() -> None:
    rows = _pair_rows(60, lambda i: ((1, 0.0, 0.0, 0.0), (2, 0.0, 1.5, 0.0)))
    events, _ = infer_window_events(rows, FPS, SCALE, config_seed_parameters({}))
    togs = [e for e in events if e["canonical_behavior"] == "together"]
    hcs = [e for e in events if e["canonical_behavior"] == "nose_head_contact"]
    assert togs and hcs
    assert togs[0]["social_dual_state"] == "together_with_nose_head_contact"
    assert togs[0]["cooccurring_head_contact_frame_intervals"]
    assert hcs[0]["social_dual_state"] == "nose_head_contact_with_together"
    assert hcs[0]["cooccurring_together_frame_intervals"]


def test_project_top_layer_preserves_together_contact_and_respects_group_priority() -> None:
    events = [
        {"event_id": "s_tog", "canonical_behavior": "together", "behavior": "Together", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 90, "observed_all_participants_frame_intervals": [[0, 90]], "observed_all_participants_frame_count": 90},
        {"event_id": "s_hc", "canonical_behavior": "nose_head_contact", "behavior": "Snout-head_contact", "mouse_ids": [1, 2], "start_frame": 20, "end_frame": 60, "actor_id": 1, "target_id": 2, "observed_all_participants_frame_intervals": [[20, 60]], "observed_all_participants_frame_count": 40},
        # Group huddle covers [3,4] completely -> suppresses both Together and contact
        {"event_id": "g_hud", "canonical_behavior": "huddle", "behavior": "Huddling", "mouse_ids": [3, 4, 5], "start_frame": 0, "end_frame": 180, "observed_all_participants_frame_intervals": [[0, 180]], "observed_all_participants_frame_count": 180},
        {"event_id": "s_tog2", "canonical_behavior": "together", "behavior": "Together", "mouse_ids": [3, 4], "start_frame": 0, "end_frame": 180, "observed_all_participants_frame_intervals": [[0, 180]], "observed_all_participants_frame_count": 180},
        {"event_id": "s_hc2", "canonical_behavior": "nose_head_contact", "behavior": "Snout-head_contact", "mouse_ids": [3, 4], "start_frame": 30, "end_frame": 90, "observed_all_participants_frame_intervals": [[30, 90]], "observed_all_participants_frame_count": 60},
    ]
    projected, _ = project_top_layer_clip_segments(events, FPS)
    pair12 = {(e["canonical_behavior"], e["start_frame"], e["end_frame"]) for e in projected if e["mouse_ids"] == [1, 2]}
    assert pair12 == {("together", 0, 90), ("nose_head_contact", 20, 60)}
    tog12 = next(e for e in projected if e["event_id"] == "s_tog")
    assert tog12["social_dual_state"] == "together_with_nose_head_contact"
    assert tog12["cooccurring_event_ids"] == ["s_hc"]
    assert not [e for e in projected if e["mouse_ids"] == [3, 4]]

    # Idempotency check
    projected2, audit2 = project_top_layer_clip_segments(projected, FPS)
    assert projected2 == projected
    assert audit2["suppressed_events"] == 0

    # Sync helper trims stale links when contact removed
    alone = sync_together_contact_dual_labels([dict(tog12)])
    assert alone[0]["social_dual_state"] == "together_only"
    assert alone[0]["cooccurring_event_ids"] == []


def test_overlays_and_packages_render_dual_labels_without_breaking_group_priority(tmp_path: Path, monkeypatch) -> None:
    events = [
        {"event_id": "s_tog", "canonical_behavior": "together", "behavior": "Together", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 100, "score": 0.9},
        {"event_id": "s_hc", "canonical_behavior": "nose_head_contact", "behavior": "Snout-head_contact", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 100, "actor_id": 1, "target_id": 2, "score": 0.8, "role_support_frame_intervals": [[0, 100]]},
    ]
    visible, _ = filter_top_layer_display_events(events, [1, 2])
    assert {e["canonical_behavior"] for e in visible} == {"together", "nose_head_contact"}
    overlays = build_mouse_overlays(visible, "social", [1, 2])
    assert overlays[1].text == "ID 01｜社交：鼻头接触+一起"
    assert overlays[2].text == "ID 02｜社交：鼻头接触+一起"
    assert "（+一起）" in event_summary({**events[1], "cooccurring_canonical_behaviors": ["together"]})

    # draw_overlay combines box label & keeps contact arrow visible
    texts: list[str] = []
    arrows: list[tuple] = []
    real_text = packages.cv2.putText
    real_arrow = packages.cv2.arrowedLine
    monkeypatch.setattr(packages.cv2, "putText", lambda img, val, *a, **kw: (texts.append(val), real_text(img, val, *a, **kw))[1])
    monkeypatch.setattr(packages.cv2, "arrowedLine", lambda img, s, e, c, *a, **kw: (arrows.append((s, e, c)), real_arrow(img, s, e, c, *a, **kw))[1])
    packages.draw_overlay(
        np.zeros((360, 480, 3), np.uint8),
        {"detections": _detections_for_tracks((1, 2))},
        events,
        50,
    )
    assert "V1 Snout-head_contact+Together" in texts
    assert any(c == (0, 165, 255) for _, _, c in arrows)

    # _annotation and write_manifests carry dual-label columns
    sync_together_contact_dual_labels(events)
    ann = packages._annotation(events[0], events, 100, FPS, crop_start=0)
    assert ann["social_dual_state"] == "together_with_nose_head_contact"
    assert ann["cooccurring_behaviors"] == ["Snout-head_contact"]
    assert ann["cooccurring_head_contact_frame_intervals"] == [[0, 100]]
    for fname in packages.PAYLOADS:
        (tmp_path / fname).write_bytes(b"test")
    pkg_row = packages._package_result(tmp_path, events[0], {"frame_count": 100}, {"fps": FPS, "frame_count": 100})
    assert pkg_row["social_dual_state"] == "together_with_nose_head_contact"
    packages.write_manifests(tmp_path, [pkg_row])
    with (tmp_path / "manifest.csv").open("r", encoding="utf-8-sig") as fh:
        header = next(csv.reader(fh))
    assert {"social_dual_state", "dual_labels", "cooccurring_behaviors", "cooccurring_event_ids"} <= set(header)
