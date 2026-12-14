"""Unit tests for the top-down 3-layer hierarchy schema and arbitrator/assembler."""
from __future__ import annotations

from mouse_behavior.behavior.hierarchy_assembler import assemble_hierarchical_output
from mouse_behavior.behavior.hierarchy_schema import (
    ALL_HIERARCHY_CANONICAL_BEHAVIORS,
    LAYER_GROUP,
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


def test_cohesion_and_ambiguity_outweigh_size_in_group_tie() -> None:
    events = [
        {"canonical_behavior": "group_locomotion", "mouse_ids": [1, 2, 3, 4],
         "core_mouse_ids": [1, 2, 3], "peripheral_mouse_ids": [4],
         "start_frame": 0, "end_frame": 60, "cohesion": .5, "confidence": .79},
        {"canonical_behavior": "group_locomotion", "mouse_ids": [1, 2, 3],
         "start_frame": 0, "end_frame": 60, "cohesion": .95, "confidence": .82},
    ]
    out = assemble_hierarchical_output(events, fps=30)
    event, = out.group_events
    assert out.select_layer_blind_top1(LAYER_GROUP).mouse_ids == (1, 2, 3)
    assert event.core_mouse_ids == (1, 2, 3)
    assert event.confidence == .82 and event.duration_s == 2.
    other, = event.ambiguous_alternatives
    assert other.mouse_ids == (1, 2, 3, 4)
    relaxed = assemble_hierarchical_output(events, fps=30, enforce_single_group_per_frame=False)
    expanded = next(event for event in relaxed.group_events if len(event.mouse_ids) == 4)
    assert expanded.to_flat_event_dict()["peripheral_mouse_ids"] == [4]


def test_confidence_and_roles_are_additive_and_independent_of_duration() -> None:
    events = [
        {"canonical_behavior": "approach", "mouse_ids": [3, 1],
         "actor_id": 3, "target_id": 1, "start_frame": 0, "end_frame": 20,
         "confidence": "heuristic_candidate",
         "observed_all_participants_frame_intervals": [[0, 10]]},
        {"canonical_behavior": "approach", "mouse_ids": [9, 2],
         "actor_id": 3, "target_id": 2, "start_frame": 0, "end_frame": 40,
         "confidence": .5},
        {"canonical_behavior": "together", "mouse_ids": [5, 6],
         "actor_id": 5, "target_id": 6, "start_frame": 0, "end_frame": 60,
         "confidence": float("nan")},
    ]
    out = assemble_hierarchical_output(events, fps=20)
    measured, missing, undirected = out.to_dict()["layers"][LAYER_SOCIAL]
    assert measured["confidence"] == missing["confidence"] == .5
    assert measured["duration_s"] == 1. and missing["duration_s"] == 2.
    assert (measured["actor_id"], measured["target_id"], measured["role_status"]) == (
        3, 1, "measured_directed_role",
    )
    assert missing["actor_id"] == missing["target_id"] == -1 and missing["role_status"] == "unknown"
    assert undirected["confidence"] == 0. and undirected["role_status"] == "undirected_not_applicable"
    flat = out.flatten_to_events_json()[0]
    assert flat["confidence"] == "heuristic_candidate" and flat["evidence_confidence"] == .5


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


def test_entity_timelines_physical_confidence_ambiguity_and_eval_window() -> None:
    """Verify Quote 1 fixes: per-entity timelines, physical margin confidence decoupled
    from duration_s, individual Static-vs-Rearing ambiguous_alternatives, and eval_window."""
    import numpy as np
    from mouse_behavior.evaluation.exported_dataset_config import config_seed_parameters
    from mouse_behavior.evaluation.exported_dataset_prediction import predict_features
    from tests.regression import test_heuristics_v16_audit as audit

    # 1) Entity timelines projection
    raw = [
        {"canonical_behavior": "huddle", "mouse_ids": [1, 2, 3], "start_frame": 0, "end_frame": 160, "cohesion": 1.0},
        {"canonical_behavior": "together", "mouse_ids": [1, 2], "start_frame": 0, "end_frame": 90, "confidence": 0.85},
        {"canonical_behavior": "stationary", "mouse_ids": [1], "start_frame": 0, "end_frame": 90, "confidence": 0.90},
        {"canonical_behavior": "moving", "mouse_ids": [1], "start_frame": 90, "end_frame": 160, "confidence": 0.75},
    ]
    doc = assemble_hierarchical_output(raw, fps=30.0, total_frames=160).to_dict()
    timelines = doc["entity_timelines"]
    assert [ev["canonical_behavior"] for ev in timelines["individual"]["1"]] == ["stationary", "moving"]
    assert [ev["canonical_behavior"] for ev in timelines["social"]["1_2"]] == ["together"]
    assert [ev["canonical_behavior"] for ev in timelines["group"]["1_2_3"]] == ["huddle"]
    assert [ev["canonical_behavior"] for ev in timelines["group_by_mouse"]["1"]] == ["huddle"]

    # 2) Physical margin confidence (strong fast moving > borderline slow moving) & eval_window crop
    f = audit.features(156, 2, reference_body_cm=7.918)
    t = np.arange(156) / f.fps
    # Mouse 0 moves fast (18 cm/s); Mouse 1 moves barely over 4 cm/s threshold (4.8 cm/s)
    f.centers_cm[:, 0, 0] = 18.0 * t
    f.centers_cm[:, 1, 0] = 4.8 * t
    f.centers_cm[:, 1, 1] = 20.0
    audit.sync(f)
    audit.resync_kinematics(f)
    pred = predict_features(
        f,
        config_seed_parameters({}),
        enable_posture_screen=True,
        eval_window=(60, 96),
    )
    h_doc = pred["hierarchical_output"]
    assert h_doc["total_frames"] == 36
    ind_t0 = h_doc["entity_timelines"]["individual"][str(int(f.track_ids[0]))][0]
    ind_t1 = h_doc["entity_timelines"]["individual"][str(int(f.track_ids[1]))][0]
    assert ind_t0["start_frame"] == 0 and ind_t0["end_frame"] == 36
    assert ind_t0["confidence"] > ind_t1["confidence"] + 0.15
    assert any(a["canonical_behavior"] == "stationary" for a in ind_t1["ambiguous_alternatives"])


def test_group_layer_top1_prefers_dynamic_collective_events_over_passive_isolation() -> None:
    """Verify Option 1B: >=3-mouse dynamic collective events beat passive corner isolation
    when score >= 0.40 * max_isolation_score, while isolation still beats passive huddle
    when iso > huddle and still wins when dynamic collective events are too brief (< 0.40x)."""
    from mouse_behavior.evaluation.blind_top1 import Candidate, select_layer_top1

    # 1) Dispersal (10.76s) beats passive corner Isolation (10.83s) even without exact score win
    out_disp = assemble_hierarchical_output(
        [
            {"event_id": "g_iso", "canonical_behavior": "isolation", "mouse_ids": [6], "start_frame": 0, "end_frame": 325, "score": 10.83},
            {"event_id": "g_disp", "canonical_behavior": "dispersal", "mouse_ids": [10, 11, 12], "start_frame": 0, "end_frame": 323, "score": 10.76, "cohesion": 1.0, "core_mouse_ids": [10, 11, 12]},
        ],
        fps=30.0,
        total_frames=325,
    )
    assert out_disp.select_layer_blind_top1(LAYER_GROUP).canonical_behavior == "dispersal"
    cands_disp = (
        Candidate("isolation", (6,), 10.83),
        Candidate("dispersal", (10, 11, 12), 10.76, cohesion=1.0, core_mouse_ids=(10, 11, 12)),
    )
    assert select_layer_top1(cands_disp, LAYER_GROUP).behavior == "dispersal"

    # 2) Social clustering & Group locomotion (>=3 mice, >=0.40x) also beat passive Isolation
    for beh in ("social_clustering", "group_locomotion"):
        out_dyn = assemble_hierarchical_output(
            [
                {"event_id": "g_iso", "canonical_behavior": "isolation", "mouse_ids": [6], "start_frame": 0, "end_frame": 360, "score": 12.0},
                {"event_id": "g_dyn", "canonical_behavior": beh, "mouse_ids": [1, 2, 3], "start_frame": 0, "end_frame": 165, "score": 5.5, "cohesion": 0.9, "core_mouse_ids": [1, 2, 3]},
            ],
            fps=30.0,
            total_frames=360,
        )
        assert out_dyn.select_layer_blind_top1(LAYER_GROUP).canonical_behavior == beh
        assert select_layer_top1(
            (Candidate("isolation", (6,), 12.0), Candidate(beh, (1, 2, 3), 5.5, cohesion=0.9, core_mouse_ids=(1, 2, 3))),
            LAYER_GROUP,
        ).behavior == beh

    # 3) Passive Huddling does NOT unconditionally beat longer Isolation
    out_hud = assemble_hierarchical_output(
        [
            {"event_id": "g_iso", "canonical_behavior": "isolation", "mouse_ids": [1], "start_frame": 0, "end_frame": 450, "score": 15.0},
            {"event_id": "g_hud", "canonical_behavior": "huddle", "mouse_ids": [2, 3, 4], "start_frame": 0, "end_frame": 270, "score": 9.0, "cohesion": 1.0, "core_mouse_ids": [2, 3, 4]},
        ],
        fps=30.0,
        total_frames=450,
    )
    assert out_hud.select_layer_blind_top1(LAYER_GROUP).canonical_behavior == "isolation"

    # 4) Brief (< 0.40x) dynamic event does NOT steal a long Isolation clip
    out_long_iso = assemble_hierarchical_output(
        [
            {"event_id": "g_iso", "canonical_behavior": "isolation", "mouse_ids": [1], "start_frame": 0, "end_frame": 1050, "score": 35.0},
            {"event_id": "g_disp", "canonical_behavior": "dispersal", "mouse_ids": [2, 3, 4], "start_frame": 0, "end_frame": 240, "score": 8.0, "cohesion": 1.0, "core_mouse_ids": [2, 3, 4]},
        ],
        fps=30.0,
        total_frames=1050,
    )
    assert out_long_iso.select_layer_blind_top1(LAYER_GROUP).canonical_behavior == "isolation"
