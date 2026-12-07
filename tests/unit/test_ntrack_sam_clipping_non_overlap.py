"""Tests for strict global non-overlapping clip selection in nTrack-SAM runner."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_ntrack_sam_behavior_clipping import enforce_strict_non_overlapping_clips  # noqa: E402


def _ev(
    event_id: str,
    behavior: str,
    canonical: str,
    start: int,
    end: int,
    obs_count: int | None = None,
) -> dict:
    return {
        "event_id": event_id,
        "behavior": behavior,
        "canonical_behavior": canonical,
        "mouse_ids": [1, 2],
        "start_frame": start,
        "end_frame": end,
        "observed_all_participants_frame_count": (end - start) if obs_count is None else obs_count,
        "process_boundary_status": {"start_closed_in_context": True, "end_closed_in_context": True},
    }


def test_enforce_strict_non_overlapping_clips_prefers_specific_behaviors_and_eliminates_overlaps() -> None:
    events = [
        _ev("soc_1", "Social clustering", "social_clustering", 100, 300),
        _ev("chase_1", "Chasing", "chasing", 120, 180),
        _ev("attack_1", "Attack", "attack", 150, 210),
        _ev("huddle_1", "Huddling", "huddle", 200, 350),
        _ev("iso_1", "Isolation", "isolation", 350, 700),
        _ev("iso_2", "Isolation", "isolation", 699, 1000),
    ]

    retained, audit = enforce_strict_non_overlapping_clips(events, 30.0)
    # attack_1 [150, 210) wins over chase_1, soc_1, puddle/huddle_1; iso_1 [350, 700) cleanly touches no overlap -> iso_2 dropped by 1-frame overlap
    assert [ev["event_id"] for ev in retained] == ["attack_1", "iso_1"]
    assert audit["input_count"] == 6
    assert audit["retained_count"] == 2
    assert audit["dropped_overlap_count"] == 4
    for prev, curr in zip(retained, retained[1:]):
        assert prev["end_frame"] <= curr["start_frame"]
