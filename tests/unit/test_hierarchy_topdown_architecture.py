"""Unit tests for the top-down 3-layer hierarchy schema and arbitrator/assembler."""
from __future__ import annotations

from mouse_behavior.behavior.hierarchy_assembler import assemble_hierarchical_output
from mouse_behavior.behavior.hierarchy_schema import (
    ALL_HIERARCHY_CANONICAL_BEHAVIORS,
    LAYER_SOCIAL,
    SOCIAL_PRIORITY_ORDER,
    canonicalize_hierarchy_behavior,
    layer_display_sort_key,
)
from mouse_behavior.evaluation.social_heuristic_config import UNIFIED_SOCIAL_HEURISTIC_CONFIG


def test_hierarchy_schema_covers_all_15_behaviors_and_user_social_priority() -> None:
    assert len(ALL_HIERARCHY_CANONICAL_BEHAVIORS) == 15
    # Attack > Chasing > Contact > Approach > Together
    assert SOCIAL_PRIORITY_ORDER == (
        "attack",
        "chase",
        "nose_head_contact",
        "nose_tail_contact",
        "approach",
        "together",
    )
    assert UNIFIED_SOCIAL_HEURISTIC_CONFIG.priority_order == (
        "attack",
        "chasing",
        "head_contact",
        "tail_contact",
        "approach",
        "together",
    )
    assert canonicalize_hierarchy_behavior("Moving") == "moving"
    assert canonicalize_hierarchy_behavior("Locomotion") == "moving"
    assert canonicalize_hierarchy_behavior("Static") == "stationary"
    assert canonicalize_hierarchy_behavior("Snout-head_contact") == "nose_head_contact"
    assert canonicalize_hierarchy_behavior("Snout-rear_contact") == "nose_tail_contact"
    # Group always sorts before Social, which always sorts before Individual
    assert layer_display_sort_key("huddle") < layer_display_sort_key("attack")
    assert layer_display_sort_key("together") < layer_display_sort_key("grooming")
    assert layer_display_sort_key("attack") < layer_display_sort_key("chase") < layer_display_sort_key("together")


def test_topdown_containment_huddling_contains_together_and_static_and_isolation_coexists() -> None:
    """Reproduces the exact user example: Huddling([1,2,3]) contains Together([1,2]) and Static([1],[2],[3]),
    while non-member mouse 9 independently holds Isolation([9]) + Static([9])."""
    raw = [
        {"event_id": "g_hud", "canonical_behavior": "huddle", "mouse_ids": [1, 2, 3], "start_frame": 0, "end_frame": 300},
        {"event_id": "g_iso", "canonical_behavior": "isolation", "mouse_ids": [9], "start_frame": 0, "end_frame": 300},
        {"event_id": "s_tog", "canonical_behavior": "together", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 300},
        {"event_id": "s_app", "canonical_behavior": "approach", "mouse_ids": [4, 5], "start_frame": 50, "end_frame": 110, "actor_id": 4, "target_id": 5},
        {"event_id": "i_st1", "canonical_behavior": "stationary", "mouse_ids": [1], "start_frame": 0, "end_frame": 300},
        {"event_id": "i_st2", "canonical_behavior": "stationary", "mouse_ids": [2], "start_frame": 0, "end_frame": 300},
        {"event_id": "i_st3", "canonical_behavior": "stationary", "mouse_ids": [3], "start_frame": 0, "end_frame": 300},
        {"event_id": "i_gr3", "canonical_behavior": "grooming", "mouse_ids": [3], "start_frame": 120, "end_frame": 210},
        {"event_id": "i_st9", "canonical_behavior": "stationary", "mouse_ids": [9], "start_frame": 0, "end_frame": 300},
        {"event_id": "i_loc4", "canonical_behavior": "moving", "mouse_ids": [4], "start_frame": 0, "end_frame": 150},
    ]
    out = assemble_hierarchical_output(raw, fps=30.0, total_frames=300)
    assert len(out.group_events) == 2
    assert len(out.social_events) == 2
    # Together([1,2]) is preserved inside Huddling with within_group scope and parent link
    tog = next(e for e in out.social_events if e.canonical_behavior == "together")
    assert tog.group_scope == "within_group"
    assert tog.parent_group_event_ids == ("g_hud",)
    assert set(tog.child_event_ids) == {"i_st1", "i_st2"}
    # Approach([4,5]) outside any group is preserved cleanly
    app = next(e for e in out.social_events if e.canonical_behavior == "approach")
    assert app.group_scope == "outside_group"
    assert app.parent_group_event_ids == ()
    # Grooming on mouse 3 takes frames [120,210) while retaining base_motion_state="stationary"
    gr3 = next(e for e in out.individual_events if e.canonical_behavior == "grooming")
    assert gr3.base_motion_state == "stationary"
    assert gr3.parent_group_event_ids == ("g_hud",)
    # Isolation([9]) contains Static([9])
    iso = next(e for e in out.group_events if e.canonical_behavior == "isolation")
    assert iso.child_event_ids == ("i_st9",)
    # All consistency invariants are strictly clean
    cons = out.containment_consistency_audit()
    assert cons["all_invariants_clean"] is True


def test_strict_single_group_per_frame_and_social_priority_order() -> None:
    raw = [
        # Overlapping group subsets sharing mouse 1 & 2 -> higher priority / larger coherent group wins
        {"event_id": "g_hud", "canonical_behavior": "huddle", "mouse_ids": [1, 2, 3], "start_frame": 100, "end_frame": 300},
        {"event_id": "g_clu", "canonical_behavior": "social_clustering", "mouse_ids": [1, 2, 3], "start_frame": 0, "end_frame": 200},
        {"event_id": "g_disp_big", "canonical_behavior": "dispersal", "mouse_ids": [4, 5, 6, 7], "start_frame": 0, "end_frame": 180, "score": 6.0},
        {"event_id": "g_disp_sub", "canonical_behavior": "dispersal", "mouse_ids": [4, 5, 6], "start_frame": 0, "end_frame": 180, "score": 6.0},
        # Isolation overlapping a collective group on mouse 1 -> Isolation trimmed out on [100,300)
        {"event_id": "g_iso1", "canonical_behavior": "isolation", "mouse_ids": [1], "start_frame": 150, "end_frame": 250},
        # Social conflict on same pair [1, 2] over [10, 60): Attack > Chasing > HeadContact > Approach > Together
        {"event_id": "s_tog", "canonical_behavior": "together", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 100},
        {"event_id": "s_app", "canonical_behavior": "approach", "mouse_ids": [1, 2], "start_frame": 10, "end_frame": 80},
        {"event_id": "s_hc", "canonical_behavior": "nose_head_contact", "mouse_ids": [1, 2], "start_frame": 20, "end_frame": 60},
        {"event_id": "s_ch", "canonical_behavior": "chase", "mouse_ids": [1, 2], "start_frame": 30, "end_frame": 50},
        {"event_id": "s_atk", "canonical_behavior": "attack", "mouse_ids": [1, 2], "start_frame": 35, "end_frame": 45},
    ]
    out = assemble_hierarchical_output(raw, fps=30.0, total_frames=300)
    cons = out.containment_consistency_audit()
    assert cons["all_invariants_clean"] is True
    # Clustering trimmed strictly to [0, 100) before Huddling starts at 100
    clu = [e for e in out.group_events if e.canonical_behavior == "social_clustering"]
    assert len(clu) == 1 and (clu[0].start_frame, clu[0].end_frame) == (0, 100)
    # Dispersal overlapping subset dropped, maximal 4-mouse dispersal retained
    disps = [e for e in out.group_events if e.canonical_behavior == "dispersal"]
    assert len(disps) == 1 and disps[0].mouse_ids == (4, 5, 6, 7)
    # Isolation inside huddle dropped completely
    assert not any(e.canonical_behavior == "isolation" for e in out.group_events)
    # Social layer keeps Attack on [35,45), Chasing on [30,35) & [45,50), etc. with zero overlap
    atk = [e for e in out.social_events if e.canonical_behavior == "attack"]
    assert len(atk) == 1 and (atk[0].start_frame, atk[0].end_frame) == (35, 45)
    # Layer blind Top-1 has zero ASCII bias: Attack beats Together on exact score tie
    tie_out = assemble_hierarchical_output(
        [
            {"event_id": "s1", "canonical_behavior": "together", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 30, "score": 1.0},
            {"event_id": "s2", "canonical_behavior": "attack", "mouse_ids": [3, 4], "start_frame": 0, "end_frame": 30, "score": 1.0},
        ],
        fps=30.0,
    )
    top_social = tie_out.select_layer_blind_top1(LAYER_SOCIAL)
    assert top_social.canonical_behavior == "attack"
    assert top_social.mouse_ids == (3, 4)


def test_isolation_blocks_close_social_events_on_same_frames() -> None:
    raw = [
        {"event_id": "g_iso", "canonical_behavior": "isolation", "mouse_ids": [7], "start_frame": 0, "end_frame": 350},
        {"event_id": "s_hc", "canonical_behavior": "nose_head_contact", "mouse_ids": [7, 8], "start_frame": 100, "end_frame": 140},
    ]
    out = assemble_hierarchical_output(raw, fps=30.0, total_frames=350)
    assert len(out.social_events) == 0
    assert out.arbitration_audit["social_blocked_by_isolation"] == 1
    assert out.containment_consistency_audit()["all_invariants_clean"] is True


def test_two_mouse_dispersal_fragment_dropped_and_does_not_suppress_collective_group() -> None:
    raw = [
        {"event_id": "g_disp_2", "canonical_behavior": "dispersal", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 240, "score": 10.0},
        {"event_id": "g_disp_4", "canonical_behavior": "dispersal", "mouse_ids": [1, 2, 3, 4], "start_frame": 0, "end_frame": 240, "score": 9.0},
    ]
    out = assemble_hierarchical_output(raw, fps=30.0, total_frames=240)
    assert out.arbitration_audit["group_under_min_members_dropped"] == 1
    assert len(out.group_events) == 1
    assert out.group_events[0].mouse_ids == (1, 2, 3, 4)
    assert out.containment_consistency_audit()["all_invariants_clean"] is True
