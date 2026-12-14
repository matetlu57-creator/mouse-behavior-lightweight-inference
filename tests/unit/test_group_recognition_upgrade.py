"""Deterministic unit tests for Stage 1 group behavior recognition upgrades."""
from __future__ import annotations

import numpy as np

from tests.regression import test_heuristics_v16_audit as audit
from mouse_behavior.evaluation import group_event_rules as group
from mouse_behavior.evaluation.blind_top1 import select_layer_top1
from mouse_behavior.evaluation.exported_dataset_models import HeuristicParameters


def _sync_features(f):
    f.centers_cm[~f.valid] = np.nan
    audit.sync(f)
    audit.resync_kinematics(f)
    return f


def _sc_near(f, neighbor_cm: float = 10.0) -> np.ndarray:
    return np.isfinite(f.pair_distance_cm) & (f.pair_distance_cm <= neighbor_cm)


def _frames_to_mask(frames, n_frames: int) -> np.ndarray:
    out = np.zeros(n_frames, dtype=bool)
    for start, stop in frames:
        out[start:stop] = True
    return out


def test_proposals_do_not_chain_participants_across_unrelated_windows():
    f = audit.features(90, 5)
    near = np.zeros_like(f.pair_distance_cm, dtype=bool)
    for index, core in enumerate(((0, 1, 2), (1, 2, 3), (2, 3, 4))):
        edges = np.isin(f.pair_i, core) & np.isin(f.pair_j, core)
        near[index * 30:(index + 1) * 30, edges] = True
    groups = group._proposal_sets(f, near, f.velocity_cm_s, f.speed_cm_s, audit.confirmed_params(), ())
    assert {(0, 1, 2), (1, 2, 3), (2, 3, 4)}.issubset(groups)
    assert (0, 1, 2, 3, 4) not in groups


def test_group_locomotion_rejects_brief_escort_and_recovers_staggered_occlusion():
    f = audit.features(180, 4)
    f.centers_cm[:, :, 0] = np.arange(180)[:, None] * 0.25
    f.centers_cm[:, :, 1] = [0., 2., 4., 6.]
    f.centers_cm[:145, 3, 0] = f.centers_cm[145, 3, 0]
    _sync_features(f)
    p = audit.confirmed_params()
    ids = tuple(map(int, f.track_ids))
    emitted = group.group_rule_candidates(f, p, (), behaviors=("group_locomotion",))
    assert any(candidate.target_ids == ids[:3] for candidate in emitted)
    assert not any(candidate.target_ids == ids for candidate in emitted)

    f.centers_cm[:, 3, 0] = f.centers_cm[:, 0, 0]
    for start in range(12, 168, 12):
        f.valid[start:start + 12, (start // 12) % 4] = False
    _sync_features(f)
    emitted = group.group_rule_candidates(f, p, (), behaviors=("group_locomotion",))
    full = next(candidate for candidate in emitted if candidate.target_ids == ids)
    assert full.core_mouse_ids == ids
    assert full.cohesion is not None and 0.0 < full.cohesion <= 1.0
    assert select_layer_top1(emitted, "group").target_ids == ids


def test_clustering_accumulates_measured_stability_across_brief_interior_occlusion():
    f = audit.features(79, 3)
    f.centers_cm[:, 0] = 0.
    f.centers_cm[:, 1] = [12., 0.]
    f.centers_cm[:60, 2, 0] = np.linspace(40., 23., 60)
    f.centers_cm[60:, 2, 0] = 9.
    f.centers_cm[:, 2, 1] = 0.
    f.valid[68:71, 2] = False
    _sync_features(f)
    near = _sc_near(f)
    near[:, 0] = True  # The two visible recipients remain connected by measured snout geometry.
    config = group.DEFAULT_GROUP_HEURISTIC_CONFIG
    process = group._clustering_process(
        f, (0, 1, 2), near, f.velocity_cm_s, f.speed_cm_s, config,
        neighbor_cm=10., max_gap_s=5.,
    )
    emitted = _frames_to_mask(process.frames, 79)
    assert emitted[60:68].all() and emitted[71:].all()
    assert not emitted[68:71].any()


def test_preexisting_cluster_plus_outsider_vetoed_after_half_second():
    """Already-clustered >=3 mice plus an arriving outsider (onset >= 0.5s) is vetoed."""
    f = audit.features(160, 4)
    f.centers_cm[:, 0] = [0.0, 0.0]
    f.centers_cm[:, 1] = [2.0, 0.0]
    f.centers_cm[:, 2] = [0.0, 2.0]
    f.centers_cm[:45, 3] = [26.0, 0.0]
    f.centers_cm[45:96, 3, 0] = np.linspace(26.0, 3.0, 51)
    f.centers_cm[45:96, 3, 1] = 1.0
    f.centers_cm[96:, 3] = [3.0, 1.0]
    _sync_features(f)

    p = HeuristicParameters(confirmed_rules_v1=1.0)
    cands = group.group_rule_candidates(f, p, (), behaviors=("social_clustering",))
    assert not cands, f"Pre-existing cluster + outsider should be vetoed, got {cands}"


def test_half_second_guard_preserves_frame_zero_clustering():
    """Clips starting at frame 0 (< max(10, 0.5*fps)) are not rejected by history veto."""
    f = audit.features(150, 4)
    f.centers_cm[:, 0] = [0.0, 0.0]
    f.centers_cm[:, 1] = [2.0, 0.0]
    f.centers_cm[:, 2] = [0.0, 2.0]
    f.centers_cm[:51, 3, 0] = np.linspace(24.0, 3.0, 51)
    f.centers_cm[:51, 3, 1] = 1.0
    f.centers_cm[51:, 3] = [3.0, 1.0]
    _sync_features(f)

    p = HeuristicParameters(confirmed_rules_v1=1.0)
    cands = group.group_rule_candidates(f, p, (), behaviors=("social_clustering",))
    expected_ids = tuple(int(t) for t in f.track_ids)
    assert any(c.behavior == "social_clustering" and c.target_ids == expected_ids for c in cands)


def test_occlusion_tolerant_convergence_and_negative_guards():
    """Recover bounded pile occlusion while strictly blocking teleports, rigid translation, and all-unknown gaps."""
    # 1. k=4 mutual convergence with occluded 4th track inside the final pile.
    f_occ = audit.features(150, 4)
    initial = np.array([[-20.0, 0.0], [20.0, 0.0], [0.0, -20.0], [0.0, 20.0]])
    final = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, -2.0], [0.0, 2.0]])
    frac = np.minimum(np.arange(150) / 70.0, 1.0)
    f_occ.centers_cm[:] = initial + frac[:, None, None] * (final - initial)
    # Hide mouse 3 inside the settled pile so no contiguous all-observed run reaches 0.5s.
    f_occ.valid[72:125, 3] = False
    _sync_features(f_occ)
    proc_occ = group._clustering_process(
        f_occ, (0, 1, 2, 3), _sc_near(f_occ), f_occ.velocity_cm_s, f_occ.speed_cm_s,
        group.DEFAULT_GROUP_HEURISTIC_CONFIG, neighbor_cm=10.0, max_gap_s=5.0,
    )
    assert proc_occ.evidence > 0.0
    obs_mask = _frames_to_mask(proc_occ.frames, len(f_occ.valid))
    assert not obs_mask[72:125].any(), "Missing track frames must never be credited"

    # 2. Teleport guard must still block unobserved jumps.
    f_tp = audit.features(150, 3)
    f_tp.centers_cm[:, 1] = [0.0, 0.0]
    f_tp.centers_cm[:, 2] = [0.0, 2.0]
    f_tp.centers_cm[:50, 0] = [22.0, 0.0]
    f_tp.centers_cm[50:, 0] = [3.0, 0.0]
    f_tp.valid[49:51, 0] = False
    _sync_features(f_tp)
    assert not group._clustering_process(
        f_tp, (0, 1, 2), _sc_near(f_tp), f_tp.velocity_cm_s, f_tp.speed_cm_s,
        group.DEFAULT_GROUP_HEURISTIC_CONFIG, neighbor_cm=10.0, max_gap_s=5.0,
    ).frames

    # 3. Rigid translation of existing pile must remain rejected.
    f_tr = audit.features(150, 3)
    f_tr.centers_cm[:] = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    f_tr.centers_cm[:, :, 0] += np.arange(150)[:, None] * 2.0
    _sync_features(f_tr)
    assert not group._clustering_process(
        f_tr, (0, 1, 2), _sc_near(f_tr), f_tr.velocity_cm_s, f_tr.speed_cm_s,
        group.DEFAULT_GROUP_HEURISTIC_CONFIG, neighbor_cm=10.0, max_gap_s=5.0,
    ).frames

    # 4. All-unknown gap splitting short dense segments must remain rejected.
    f_gap = audit.features(150, 3)
    f_gap.centers_cm[:, 1] = [0.0, 0.0]
    f_gap.centers_cm[:, 2] = [0.0, 2.0]
    f_gap.centers_cm[:, 0] = [3.0, 0.0]
    f_gap.centers_cm[:55, 0] = [22.0, 0.0]
    f_gap.valid[60:63, :] = False
    f_gap.centers_cm[75:, 0] = [22.0, 0.0]
    _sync_features(f_gap)
    assert not group._clustering_process(
        f_gap, (0, 1, 2), _sc_near(f_gap), f_gap.velocity_cm_s, f_gap.speed_cm_s,
        group.DEFAULT_GROUP_HEURISTIC_CONFIG, neighbor_cm=10.0, max_gap_s=5.0,
    ).frames


def test_parallel_group_locomotion_not_mislabeled_as_social_clustering():
    """Cohesive parallel group travel without sharp radial collapse suppresses Social clustering."""
    f = audit.features(150, 3)
    t = np.arange(150, dtype=float)
    y = t * 0.8  # 24 cm/s forward travel (~120 cm net)
    f.centers_cm[:, 0, 0] = np.linspace(-10.5, -2.5, 150)
    f.centers_cm[:, 1, 0] = 0.0
    f.centers_cm[:, 2, 0] = np.linspace(10.5, 2.5, 150)
    f.centers_cm[:, :, 1] = y[:, None]
    _sync_features(f)

    proc = group._clustering_process(
        f, (0, 1, 2), _sc_near(f), f.velocity_cm_s, f.speed_cm_s,
        group.DEFAULT_GROUP_HEURISTIC_CONFIG, neighbor_cm=10.0, max_gap_s=5.0,
    )
    assert proc.evidence == 0.0

    p = HeuristicParameters(confirmed_rules_v1=1.0)
    cands = group.group_rule_candidates(
        f, p, (), behaviors=("social_clustering", "group_locomotion")
    )
    assert not any(c.behavior == "social_clustering" for c in cands)
    expected_ids = tuple(int(t) for t in f.track_ids)
    assert any(c.behavior == "group_locomotion" and c.target_ids == expected_ids for c in cands)


def test_synchronous_process_splits_stationary_pauses_into_separate_bouts():
    """Stationary pauses > 1.5s inside long sequences must split Group locomotion into separate bouts."""
    f = audit.features(360, 3)
    x = np.zeros(360, dtype=float)
    x[:110] = np.linspace(0.0, 55.0, 110)
    x[110:210] = 55.0  # 3.33s stationary pause (> 1.5s)
    x[210:320] = np.linspace(55.0, 110.0, 110)
    x[320:] = 110.0

    f.centers_cm[:, 0, 0] = x
    f.centers_cm[:, 0, 1] = 0.0
    f.centers_cm[:, 1, 0] = x
    f.centers_cm[:, 1, 1] = 3.0
    f.centers_cm[:, 2, 0] = x
    f.centers_cm[:, 2, 1] = 6.0
    _sync_features(f)

    p = HeuristicParameters(
        confirmed_rules_v1=1.0,
        collective_active_speed_cm_s=group.DEFAULT_GROUP_HEURISTIC_CONFIG.locomotion_active_speed_cm_s,
        group_locomotion_min_direction_similarity=group.DEFAULT_GROUP_HEURISTIC_CONFIG.locomotion_min_direction_similarity,
        group_locomotion_max_distance_cm=group.DEFAULT_GROUP_HEURISTIC_CONFIG.locomotion_max_pair_distance_cm,
    )
    proc = group._synchronous_process(
        f, (0, 1, 2), f.velocity_cm_s, f.speed_cm_s, p, group.DEFAULT_GROUP_HEURISTIC_CONFIG
    )
    assert len(proc.frames) == 2, f"Expected 2 split locomotion bouts, got {proc.frames}"
    assert proc.frames[0][1] <= 115
    assert proc.frames[1][0] >= 205
    assert proc.evidence < 8.0


def test_synchronous_process_and_candidates_emit_pure_python_int_bounds_for_json_merge():
    """Frame and support intervals must use pure Python int bounds so merge_events/json.dumps succeeds."""
    import json
    from mouse_behavior.canonical_video_pipeline import merge_events

    f = audit.features(150, 3)
    x = np.linspace(0.0, 75.0, 150)
    f.centers_cm[:, 0, 0] = x
    f.centers_cm[:, 0, 1] = 0.0
    f.centers_cm[:, 1, 0] = x
    f.centers_cm[:, 1, 1] = 3.0
    f.centers_cm[:, 2, 0] = x
    f.centers_cm[:, 2, 1] = 6.0
    _sync_features(f)

    p = HeuristicParameters(
        confirmed_rules_v1=1.0,
        collective_active_speed_cm_s=group.DEFAULT_GROUP_HEURISTIC_CONFIG.locomotion_active_speed_cm_s,
        group_locomotion_min_direction_similarity=group.DEFAULT_GROUP_HEURISTIC_CONFIG.locomotion_min_direction_similarity,
        group_locomotion_max_distance_cm=group.DEFAULT_GROUP_HEURISTIC_CONFIG.locomotion_max_pair_distance_cm,
    )
    proc = group._synchronous_process(
        f, (0, 1, 2), f.velocity_cm_s, f.speed_cm_s, p, group.DEFAULT_GROUP_HEURISTIC_CONFIG
    )
    assert proc.frames
    assert type(proc.evidence) is float
    for interval in proc.frames:
        assert type(interval[0]) is int and type(interval[1]) is int
    for interval in proc.support_frames or ():
        assert type(interval[0]) is int and type(interval[1]) is int

    cands = group.group_rule_candidates(
        f, HeuristicParameters(confirmed_rules_v1=1.0), (), behaviors=("group_locomotion", "social_clustering")
    )
    gl_cands = [c for c in cands if c.behavior == "group_locomotion"]
    assert gl_cands
    events = []
    for cand in gl_cands:
        for tid in cand.target_ids:
            assert type(tid) is int
        for s, e in cand.frame_intervals or ():
            assert type(s) is int and type(e) is int
            events.append({
                "canonical_behavior": cand.behavior,
                "mouse_ids": list(cand.target_ids),
                "start_frame": s,
                "end_frame": e,
                "observed_all_participants_frame_intervals": [[s, e]],
                "canonical_support_frame_intervals": [
                    [a, b] for a, b in (cand.support_frame_intervals or ())
                ],
                "inference_parent_contexts": [
                    json.dumps({"start_frame": s, "end_frame": e}, sort_keys=True)
                ],
            })
        for a, b in cand.support_frame_intervals or ():
            assert type(a) is int and type(b) is int

    merged = merge_events(events)
    assert len(merged) == 1
    serialized = json.dumps(merged, sort_keys=True)
    assert '"group_locomotion"' in serialized


def test_connected_chain_social_clustering_preserves_full_group_over_subtriangle():
    """A 4-mouse connected pile (including degree-1 edge/chain members) must achieve
    full connected-pile cohesion (1.0) and core_members count (4) so its 3-mouse
    sub-triangle never steals Top-1 or erases the full connected cluster."""
    f = audit.features(90, 4)
    # 3 recipients in a connected L/chain (0-1-2) and actor 3 approaching and joining mouse 2
    f.centers_cm[:, 0] = [0.0, 0.0]
    f.centers_cm[:, 1] = [7.5, 0.0]
    f.centers_cm[:, 2] = [15.0, 0.0]
    f.centers_cm[:45, 3, 0] = np.linspace(38.0, 22.5, 45)
    f.centers_cm[45:, 3, 0] = 22.0
    f.centers_cm[:, 3, 1] = 0.0
    _sync_features(f)
    near = _sc_near(f)
    config = group.DEFAULT_GROUP_HEURISTIC_CONFIG
    proc4 = group._clustering_process(
        f, (0, 1, 2, 3), near, f.velocity_cm_s, f.speed_cm_s, config,
        neighbor_cm=10.0, max_gap_s=5.0,
    )
    assert proc4.evidence > 0.0
    assert proc4.cohesion == 1.0
    assert proc4.core_members == (0, 1, 2, 3)


def test_group_locomotion_neighbor_gate_lagged_corridor_and_dispersal_remainer():
    """Verify Quote 2 Group 1, 2, 4, 5 fixes:
    - 45 cm distant co-directional outlier rejected while 0.5 s phase-lagged corridor follower
      is recovered with peripheral_mouse_ids separation;
    - 5.5 cm near-field direct joiner qualifies for Social clustering while 14 cm chain outlier does not;
    - Dispersal blocks >1.5 s late passersby and retains t=0 stationary pile remainer in peripheral_mouse_ids.
    """
    from mouse_behavior.evaluation.group_event_dispersal import _departure_origins

    # 1) Group locomotion: 3 leaders + 1 across-arena 75 cm outlier (200x113 cm arena) vs 0.5 s lagged follower
    f_far = audit.features(150, 4)
    t = np.arange(150) / f_far.fps
    for s_idx in range(3):
        f_far.centers_cm[:, s_idx, 0] = 15.0 * t
        f_far.centers_cm[:, s_idx, 1] = 2.0 * s_idx
    f_far.centers_cm[:, 3, 0] = 15.0 * t
    f_far.centers_cm[:, 3, 1] = 60.0  # 56 cm from nearest flock member (> 52 cm neighbor hop); 45 cm loses Top-1 by cohesion
    _sync_features(f_far)
    p = audit.confirmed_params()
    ids_far = tuple(map(int, f_far.track_ids))
    cands_far = group.group_rule_candidates(f_far, p, (), behaviors=("group_locomotion",))
    assert any(c.target_ids == ids_far[:3] for c in cands_far)
    assert not any(c.target_ids == ids_far for c in cands_far), "Across-arena distant outlier must not join Group locomotion"
    # Even at 42 cm (< 52 cm), cohesion ranking must select the tight 3-mouse core over the loose 4-mouse superset
    f_far.centers_cm[:, 3, 1] = 42.0
    _sync_features(f_far)
    cands_mid = group.group_rule_candidates(f_far, p, (), behaviors=("group_locomotion",))
    assert select_layer_top1(cands_mid, "group").target_ids == ids_far[:3]

    # Phase-lagged corridor follower (0.5 s = 15-frame start lag along the same y=2 cm corridor)
    f_lag = audit.features(150, 4)
    for s_idx in range(3):
        f_lag.centers_cm[:, s_idx, 0] = 12.0 * t + 3.0
        f_lag.centers_cm[:, s_idx, 1] = 2.0 * s_idx
    lag_t = np.maximum(0.0, t - 0.50)
    f_lag.centers_cm[:, 3, 0] = 12.0 * lag_t
    f_lag.centers_cm[:, 3, 1] = 2.0
    _sync_features(f_lag)
    ids_lag = tuple(map(int, f_lag.track_ids))
    cands_lag = group.group_rule_candidates(f_lag, p, (), behaviors=("group_locomotion",))
    full_lag = next((c for c in cands_lag if c.target_ids == ids_lag), None)
    assert full_lag is not None, "0.5 s phase-lagged corridor follower must be recovered"

    # 2) Social clustering: 14.0 cm chain-attached bystander (> 11.5 cm = 1.15 * 10 cm) is rejected
    f_sc = audit.features(90, 4)
    f_sc.centers_cm[:, 0] = [0.0, 0.0]
    f_sc.centers_cm[:, 1] = [6.0, 0.0]
    f_sc.centers_cm[:30, 2, 0] = np.linspace(24.0, 11.0, 30)  # > 10 cm convergence into pile
    f_sc.centers_cm[30:, 2, 0] = 11.0
    f_sc.centers_cm[:, 3] = [25.0, 0.0]  # 14 cm from mouse 2 (> 11.5 cm tightened chain limit)
    _sync_features(f_sc)
    near_sc = _sc_near(f_sc)
    proc_sc_3 = group._clustering_process(
        f_sc, (0, 1, 2), near_sc, f_sc.velocity_cm_s, f_sc.speed_cm_s,
        group.DEFAULT_GROUP_HEURISTIC_CONFIG, neighbor_cm=10.0, max_gap_s=5.0,
    )
    proc_sc_4 = group._clustering_process(
        f_sc, (0, 1, 2, 3), near_sc, f_sc.velocity_cm_s, f_sc.speed_cm_s,
        group.DEFAULT_GROUP_HEURISTIC_CONFIG, neighbor_cm=10.0, max_gap_s=5.0,
    )
    assert proc_sc_3.evidence > 0.0
    assert proc_sc_4.evidence == 0.0, "14 cm distant bystander must not chain into Social clustering"

    # 3) Dispersal: late passerby at frame 90 (> 45-frame max_late_frames) is blocked,
    #    while a partially occluded (<60% visible, e.g. 40% visible) departing origin member
    #    is recovered as peripheral_mouse_ids alongside core_mouse_ids
    f_dp = audit.features(210, 5)
    for s_idx in range(4):
        f_dp.centers_cm[:, s_idx] = [float(s_idx) * 1.5, 0.0]
    ramp = np.maximum(0.0, (np.arange(210) - 15) / f_dp.fps)
    f_dp.centers_cm[:, 0, 0] -= 6.0 * ramp
    f_dp.centers_cm[:, 1, 1] += 6.0 * ramp
    f_dp.centers_cm[:, 2, 0] = 3.0 + 6.0 * ramp
    f_dp.centers_cm[:, 3, 1] -= 3.5 * ramp  # displaces > 0.18*L, occluded for 55% of frames
    f_dp.valid[25:145, 3] = False  # ~43% visible (< 60% strict floor, >= 30% peripheral floor)
    f_dp.valid[:90, 4] = False
    f_dp.centers_cm[90:, 4] = [1.0, 0.5]
    _sync_features(f_dp)
    joins, _ = _departure_origins(f_dp.centers_cm, f_dp.valid, 0, radius_cm=10.0, max_late_frames=45)
    assert joins[4] == len(f_dp.valid), "Passerby appearing at 3.0 s must not chain into origin pile"
    dp_cands = group.group_rule_candidates(f_dp, p, (), behaviors=("dispersal",))
    ids_dp = tuple(map(int, f_dp.track_ids))
    assert not any(ids_dp[4] in c.target_ids for c in dp_cands)
    occ_cand = next((c for c in dp_cands if c.target_ids == ids_dp[:4]), None)
    assert occ_cand is not None, "Partially occluded (<60% visible) departing origin member must be recovered"
    assert occ_cand.core_mouse_ids == ids_dp[:3]

    # 4) Un-occluded bottom-of-pile stationary remainer (larger ID=103 under mover 100 for 2.2s)
    #    joins full_group (100..103) and beats 3-mouse subset (100..102), while 6-frame ghost & distant mouse stay out.
    from mouse_behavior.behavior.hierarchy_assembler import assemble_hierarchical_output
    from mouse_behavior.behavior.hierarchy_schema import LAYER_GROUP
    from mouse_behavior.evaluation.blind_top1 import select_top1

    f_rem = audit.features(240, 6)
    ramp_r = np.maximum(0.0, (np.arange(240) - 20) / f_rem.fps)
    f_rem.centers_cm[:, 0] = [-1.5, 0.0]
    f_rem.centers_cm[:, 1] = [1.5, 0.0]
    f_rem.centers_cm[:, 2] = [0.0, 2.0]
    f_rem.centers_cm[:, 3] = [-1.4, 0.1]  # stationary remainer right under mouse 0 (0.14 cm)
    f_rem.centers_cm[:, 4] = [0.0, 0.5]
    f_rem.centers_cm[:, 5] = [45.0, 45.0]  # distant bystander
    f_rem.centers_cm[:, 0, 0] -= 6.5 * ramp_r
    f_rem.centers_cm[:, 1, 0] += 6.5 * ramp_r
    f_rem.centers_cm[:, 2, 1] += 6.5 * ramp_r
    f_rem.valid[:66, 3] = False  # un-occluded at 2.2s (> 1.5s max_late_origin) when mouse 0 moves off
    f_rem.valid[:, 4] = False
    f_rem.valid[10:16, 4] = True  # brief 6-frame ghost fragment
    _sync_features(f_rem)
    ids_r = tuple(map(int, f_rem.track_ids))
    cands_rem = group.group_rule_candidates(f_rem, p, (), behaviors=("dispersal",))
    sets_rem = {c.target_ids for c in cands_rem}
    assert ids_r[:4] in sets_rem, f"Un-occluded stationary remainer {ids_r[3]} must join full_group, got {sets_rem}"
    assert not any(ids_r[4] in s or ids_r[5] in s for s in sets_rem)
    full_rem = next(c for c in cands_rem if c.target_ids == ids_r[:4])
    assert full_rem.core_mouse_ids == ids_r[:3]
    assert select_layer_top1(cands_rem, LAYER_GROUP).target_ids == ids_r[:4]
    assert select_top1(cands_rem).target_ids == ids_r[:4]

    raw_hier = [
        {
            "canonical_behavior": c.behavior,
            "mouse_ids": list(c.target_ids),
            "start_frame": int(c.frame_intervals[0][0]),
            "end_frame": int(c.frame_intervals[-1][1]),
            "score": float(c.evidence),
            "cohesion": c.cohesion,
            "core_mouse_ids": list(c.core_mouse_ids or ()),
        }
        for c in cands_rem
        if c.frame_intervals
    ]
    hout = assemble_hierarchical_output(raw_hier, fps=f_rem.fps, total_frames=240)
    assert len(hout.group_events) == 1
    assert hout.group_events[0].mouse_ids == ids_r[:4]
    assert hout.group_events[0].core_mouse_ids == ids_r[:3]
    assert hout.group_events[0].peripheral_mouse_ids == (ids_r[3],)
    assert hout.select_layer_blind_top1(LAYER_GROUP).mouse_ids == ids_r[:4]
