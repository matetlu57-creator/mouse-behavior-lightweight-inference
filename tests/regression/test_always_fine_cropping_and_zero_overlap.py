"""Regression tests enforcing always-on fine-cropping and zero overlap for same behavior + target ID(s)."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from mouse_behavior.behavior.segment_clipping import (
    InMemoryTrackStore,
    find_same_behavior_target_overlaps,
    refine_behavior_segments,
    select_behavior_segments,
)
from mouse_behavior.canonical_video_pipeline import (
    infer_video_events,
    run_pipeline,
)
from mouse_behavior.visualization.behavior_packages import export_packages


def test_default_signatures_enable_fine_cropping_everywhere() -> None:
    """Fine-cropping must default to True across refine, infer, and run_pipeline entry points."""
    assert inspect.signature(refine_behavior_segments).parameters["enable_fine_cropping"].default is True
    assert inspect.signature(refine_behavior_segments).parameters["deduplicate_overlapping"].default is True
    assert inspect.signature(infer_video_events).parameters["enable_fine_cropping"].default is True
    assert inspect.signature(run_pipeline).parameters["enable_fine_cropping"].default is True
    assert inspect.signature(export_packages).parameters["reject_same_behavior_target_overlaps"].default is True


def test_refine_behavior_segments_deduplicates_same_behavior_overlaps_by_default() -> None:
    """Calling refine_behavior_segments directly must never emit overlapping same-behavior same-target clips."""
    fps = 30.0
    binding = {"source_video": {"fps": fps, "frame_count": 300}}
    overlapping = [
        {
            "event_id": "loco_a",
            "canonical_behavior": "locomotion",
            "behavior": "Locomotion",
            "mouse_ids": [7],
            "start_frame": 10,
            "end_frame": 70,
            "observed_all_participants_frame_count": 60,
            "canonical_support_frame_count": 60,
        },
        {
            "event_id": "loco_b_overlap",
            "canonical_behavior": "locomotion",
            "behavior": "Locomotion",
            "mouse_ids": [7],
            "start_frame": 40,
            "end_frame": 95,
            "observed_all_participants_frame_count": 30,
            "canonical_support_frame_count": 30,
        },
        {
            "event_id": "loco_c_disjoint",
            "canonical_behavior": "locomotion",
            "behavior": "Locomotion",
            "mouse_ids": [7],
            "start_frame": 95,
            "end_frame": 140,
            "observed_all_participants_frame_count": 45,
            "canonical_support_frame_count": 45,
        },
    ]

    refined, audit = refine_behavior_segments(
        overlapping,
        InMemoryTrackStore([]),
        binding,
        enable_huddle_sliding=False,
        enable_fine_cropping=False,
    )
    assert [ev["event_id"] for ev in refined] == ["loco_a", "loco_c_disjoint"]
    assert audit["rejected_duplicate_or_overlapping"] == 1
    assert find_same_behavior_target_overlaps(refined, shared_mouse=True) == []


def test_select_behavior_segments_blocks_reversed_pair_overlaps_even_when_shared_mouse_false() -> None:
    """Same target pair (1, 2) vs (2, 1) on a directed behavior must never overlap."""
    fps = 30.0
    binding = {"source_video": {"fps": fps, "frame_count": 200}}
    events = [
        {
            "event_id": "chase_1_2",
            "canonical_behavior": "chase",
            "behavior": "Chasing",
            "mouse_ids": [1, 2],
            "actor_id": 1,
            "target_id": 2,
            "start_frame": 10,
            "end_frame": 50,
            "observed_all_participants_frame_count": 40,
            "canonical_support_frame_count": 40,
        },
        {
            "event_id": "chase_2_1_overlap",
            "canonical_behavior": "chase",
            "behavior": "Chasing",
            "mouse_ids": [2, 1],
            "actor_id": 2,
            "target_id": 1,
            "start_frame": 25,
            "end_frame": 60,
            "observed_all_participants_frame_count": 20,
            "canonical_support_frame_count": 20,
        },
    ]
    selected, summary = select_behavior_segments(
        events,
        binding=binding,
        require_closed_boundaries=False,
        require_endpoint_visibility=False,
        strict_non_overlapping_same_ids=True,
        strict_non_overlapping_shared_mouse=False,
    )
    assert [ev["event_id"] for ev in selected] == ["chase_1_2"]
    assert summary["rejected_counts"]["duplicate_or_overlapping"] == 1
    assert find_same_behavior_target_overlaps(selected, shared_mouse=False) == []


def test_run_pipeline_requires_fine_cropping_for_clip_export_modes(tmp_path: Path) -> None:
    """mode='all' and mode='clips' must refuse enable_fine_cropping=False before creating output."""
    for mode in ("all", "clips"):
        out_dir = tmp_path / f"rejected_{mode}"
        with pytest.raises(ValueError, match="enable_fine_cropping=True is required"):
            run_pipeline(
                tmp_path / "absent.mp4",
                None,
                out_dir,
                tmp_path / "config.yaml",
                mode=mode,
                enable_fine_cropping=False,
            )
        assert not out_dir.exists()


def test_export_packages_rejects_same_behavior_same_target_overlaps_before_writing(tmp_path: Path) -> None:
    """export_packages must refuse overlapping events for the same behavior + same target mouse ID(s)."""
    target = tmp_path / "clips"
    overlapping = [
        {
            "event_id": "app_1",
            "canonical_behavior": "approach",
            "behavior": "Approach",
            "mouse_ids": [3, 4],
            "start_frame": 0,
            "end_frame": 40,
        },
        {
            "event_id": "app_2",
            "canonical_behavior": "approach",
            "behavior": "Approach",
            "mouse_ids": [4, 3],
            "start_frame": 20,
            "end_frame": 60,
        },
    ]
    with pytest.raises(ValueError, match="overlapping events for same behavior and target mouse IDs"):
        export_packages(
            target,
            tmp_path / "absent.mp4",
            None,
            overlapping,
            {"source_video": {"fps": 30.0, "frame_count": 100}},
            {},
        )
    assert not target.exists()


def test_run_pipeline_default_enables_fine_cropping_and_calibrated_policy(tmp_path: Path) -> None:
    """Default run_pipeline(mode='all') without extra flags must enable fine-cropping and zero overlaps."""
    from tests.regression.test_all_behaviors_unlimited_merge import _create_tracked_source

    video, cache, source_receipt = _create_tracked_source(tmp_path)
    config = Path(__file__).resolve().parents[2] / "configs/default.yaml"
    out = tmp_path / "default_clip_run"
    receipt = run_pipeline(
        video,
        cache,
        out,
        config,
        mode="all",
        source_receipt=source_receipt,
    )
    assert receipt["status"] == "complete"
    assert receipt["enable_fine_cropping"] is True
    assert receipt["inference_audit"]["enable_fine_cropping"] is True
    binding = json.loads((out / "input_binding.json").read_text(encoding="utf-8"))
    assert binding["clipping_duration_policy"] == "calibrated_clip_v1"
    events = json.loads((out / "events.json").read_text(encoding="utf-8"))
    assert find_same_behavior_target_overlaps(events, shared_mouse=True) == []
    assert (out / "hierarchical_events.json").is_file()
