"""Regression tests ensuring heuristic recognition enforces duration gates across all 15 behaviors."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mouse_behavior.behavior import hierarchical_core as hc
from mouse_behavior.behavior.ethogram import (
    _extended_individual_and_group_events,
    _min_duration_frames,
)
from mouse_behavior.behavior.individual_rules import (
    DEFAULT_INDIVIDUAL_CONFIG,
    individual_rule_masks,
)
from mouse_behavior.evaluation import confirmed_rules as cr
from mouse_behavior.evaluation import group_event_dispersal as ged
from mouse_behavior.evaluation import group_event_rules as ger
from mouse_behavior.evaluation.exported_dataset_collective import (
    _dispersal_scores,
    _group_episode_scores,
)
from mouse_behavior.evaluation.exported_dataset_config import config_seed_parameters
from mouse_behavior.evaluation.exported_dataset_models import HeuristicParameters
from mouse_behavior.evaluation.exported_dataset_prediction import predict_features
from mouse_behavior.evaluation.exported_dataset_temporal import _qualifying_score
from mouse_behavior.evaluation.social_heuristic_config import DEFAULT_SOCIAL_HEURISTIC_CONFIG
from tests.regression import test_heuristics_v16_audit as audit


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def test_qualifying_score_strict_vs_inclusive() -> None:
    assert _qualifying_score(10.0, 10.0, 30.0, strict=False) == pytest.approx(10.0)
    assert _qualifying_score(10.0, 10.0, 30.0, strict=True) == 0.0
    assert _qualifying_score(301 / 30.0, 10.0, 30.0, strict=True) == pytest.approx(301 / 30.0)


@pytest.mark.parametrize("confirmed_v1", [0.0, 1.0])
@pytest.mark.parametrize("frames,expected", [(299, False), (300, False), (301, True)])
def test_predict_features_isolation_strictly_over_ten_seconds(
    confirmed_v1: float, frames: int, expected: bool
) -> None:
    f = audit.features(frames, 2, fps=30.0, reference_body_cm=7.918)
    audit.set_centers(f, [[0.0, 0.0], [30.0, 0.0]])
    audit.sync(f)
    params = replace(
        HeuristicParameters(),
        confirmed_rules_v1=confirmed_v1,
        isolation_min_duration_s=2.0,  # floor must still enforce > 10.0 s
    )
    output = predict_features(f, params)
    assert (output["identity_scores"]["100"]["isolation"] > 0.0) is expected
    assert (output["scores"]["isolation"] > 0.0) is expected


def test_isolation_candidates_strictly_over_ten_seconds() -> None:
    for frames, expected in ((300, False), (301, True)):
        f = audit.features(frames, 2, fps=30.0, reference_body_cm=7.918)
        audit.set_centers(f, [[0.0, 0.0], [30.0, 0.0]])
        audit.sync(f)
        params = replace(HeuristicParameters(), isolation_min_duration_s=2.0)
        cands = ger.isolation_candidates(f, params)
        assert bool(cands) is expected


def test_approach_strictly_over_min_duration_inside_longer_clip() -> None:
    fps = 30.0
    total = 60
    # Build a 60-frame clip with constant closing motion where retained_mask isolates
    # an exact 9-frame (0.300 s, must fail >0.3s) vs 10-frame (0.333 s, must pass) bout.
    for bout_frames, expected in ((9, False), (10, True)):
        f = audit.features(total, 2, fps=fps, reference_body_cm=7.918)
        f.centers_cm[:, 0, 0] = np.arange(total) * 0.5
        f.centers_cm[:, 1, 0] = 24.0
        start = 20  # d_start = 14.0 cm (>= 12 cm); d_end = 9.5..10.0 cm, snout gap ~1.6..2.1 cm
        audit.sync(f)
        audit.resync_kinematics(f)
        shape = np.array(
            [[3.959, 0.0], [2.5, 0.8], [2.5, -0.8], [1.0, 0.0], [-2.0, 1.0], [-2.0, -1.0], [-3.959, 0.0]]
        )
        f.collective_keypoints_cm = f.centers_cm[:, :, None, :] + shape
        retained = np.zeros(total, dtype=bool)
        retained[start : start + bout_frames] = True
        mask = cr._open_approach_mask(
            f,
            0,
            config_seed_parameters({}),
            DEFAULT_SOCIAL_HEURISTIC_CONFIG,
            retained_mask=retained,
        )
        assert bool(mask.any()) is expected


def test_single_bout_mask_strict_boundary() -> None:
    mask = np.zeros(20, dtype=bool)
    mask[2:11] = True  # exact 9 frames = 0.300 s at 30 fps
    assert cr._single_bout_mask(mask, 30.0, 0.3, strict=False).any()
    assert not cr._single_bout_mask(mask, 30.0, 0.3, strict=True).any()
    mask[11] = True  # 10 frames = 0.333 s > 0.3 s
    assert cr._single_bout_mask(mask, 30.0, 0.3, strict=True).any()


def test_legacy_group_episode_and_dispersal_strict_boundaries() -> None:
    fps = 30.0
    pair_i = np.array([0, 0, 1])
    pair_j = np.array([1, 2, 2])
    exact_3s = np.ones((90, 3), dtype=bool)
    over_3s = np.ones((91, 3), dtype=bool)
    assert not _group_episode_scores(
        exact_3s, pair_i, pair_j, [1, 2, 3], fps=fps, minimum_seconds=3.0, strict_duration=True
    )
    assert _group_episode_scores(
        over_3s, pair_i, pair_j, [1, 2, 3], fps=fps, minimum_seconds=3.0, strict_duration=True
    )

    # Legacy _dispersal_scores must reject exact 5.0 s (150 frames at 30 fps).
    f = audit.features(150, 3, fps=fps)
    t = np.linspace(0.0, 1.0, 150)
    f.centers_cm[:, 0, 0] = 0.0
    f.centers_cm[:, 1, 0] = 2.0 + 15.0 * t
    f.centers_cm[:, 2, 0] = -2.0 - 15.0 * t
    audit.sync(f)
    moving = np.ones((150, 3), dtype=bool)
    assert not _dispersal_scores(f, HeuristicParameters(dispersal_min_duration_s=5.0), moving)


def test_dispersal_process_respects_stricter_parameter_minimum() -> None:
    fps = 10.0
    frames = 65  # 6.5 s total; passes default 5.0 s but must fail 7.0 s
    centers = np.zeros((frames, 3, 2), dtype=float)
    centers[0] = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]
    for idx in range(1, frames):
        shift = 0.25 * idx
        centers[idx, 0] = [-shift, 0.0]
        centers[idx, 1] = [1.0 + shift, 0.0]
        centers[idx, 2] = [0.5, 1.0 + shift]
    distances = np.full((frames, 3), 1.0, dtype=float)
    visible = np.ones(frames, dtype=bool)
    compact = np.zeros(frames, dtype=bool)
    compact[0] = True
    member_valid = np.ones((frames, 3), dtype=bool)

    strict_params = replace(HeuristicParameters(), dispersal_min_duration_s=7.0)
    for extend in (False, True):
        phase, _, _ = ged._dispersal_process(
            distances,
            visible,
            compact,
            strict_params,
            fps,
            centers_cm=centers,
            member_valid=member_valid,
            extend_actual_motion=extend,
        )
        assert not phase.any()


def test_individual_rules_stationary_fragments_after_posture_subtraction_requalify() -> None:
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)

    # Mouse sits still for 4 s, with strong seated grooming in the middle [20:100)
    # leaving only 20-frame (0.67 s < 1.0 s) stationary fragments at the ends.
    tail = np.column_stack((np.full(frames, 1.5), np.full(frames, 10.0)))
    neck = np.column_stack((np.full(frames, 4.8), np.full(frames, 10.0)))
    nose = np.column_stack((np.full(frames, 6.2), np.full(frames, 10.0)))
    wash = 0.85 * np.sin(2.0 * np.pi * 4.5 * (t / fps))
    nose[20:100, 0] += wash[20:100]

    axis = neck - tail
    unit = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    perp = np.stack((-unit[:, 1], unit[:, 0]), axis=1)
    hip = tail + 0.25 * axis
    ear = 0.45 * neck + 0.55 * nose
    kp = np.zeros((frames, 1, 7, 2), dtype=float)
    kp[:, 0, 0] = nose
    kp[:, 0, 1] = ear + 0.35 * perp
    kp[:, 0, 2] = ear - 0.35 * perp
    kp[:, 0, 3] = neck
    kp[:, 0, 4] = hip + 0.5 * perp
    kp[:, 0, 5] = hip - 0.5 * perp
    kp[:, 0, 6] = tail
    centers = (0.5 * (neck + hip))[:, None, :]
    valid = np.ones((frames, 1), dtype=bool)

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(
        centers, valid, fps, keypoints_cm=kp, reference_body_cm=ref, config=cfg
    )
    assert res.masks["grooming"][:, 0].any()
    for start, end in _runs(res.masks["stationary"][:, 0]):
        assert (end - start) / fps + 1e-9 >= cfg.static_min_duration_s
    for start, end in _runs(res.masks["locomotion"][:, 0]):
        assert (end - start) / fps + 1e-9 >= cfg.locomotion_min_duration_s
    for start, end in _runs(res.masks["grooming"][:, 0]):
        assert (end - start) / fps + 1e-9 >= cfg.grooming_min_duration_s
    for start, end in _runs(res.masks["rearing"][:, 0]):
        assert (end - start) / fps + 1e-9 >= cfg.rearing_min_duration_s


def test_ethogram_min_duration_frames_never_rounds_down() -> None:
    # At 25.04 fps, 10.0 * 25.04 = 250.4; round() would give 250 (9.984 s < 10.0 s).
    assert _min_duration_frames(10.0, 25.04, strict=True) == 251
    assert 251 / 25.04 > 10.0
    assert _min_duration_frames(5.0, 25.04, strict=False) == 126
    assert 126 / 25.04 >= 5.0
    assert _min_duration_frames(10.0, 30.0, strict=True) == 301
    assert _min_duration_frames(5.0, 30.0, strict=False) == 150


@pytest.mark.parametrize(
    "frames,fps,cfg_min_s,expected",
    [
        (100, 10.0, 10.0, False),  # exact 10.0 s must fail strict > 10.0 s
        (100, 10.0, 2.0, False),   # caller override < 10.0 s must still enforce > 10.0 s
        (101, 10.0, 10.0, True),   # 10.1 s > 10.0 s passes
        (250, 25.04, 10.0, False), # 250 / 25.04 = 9.984 s must not pass via round()
        (251, 25.04, 10.0, True),  # 251 / 25.04 = 10.024 s passes
    ],
)
def test_ethogram_isolation_enforces_strict_ten_second_floor(
    frames: int, fps: float, cfg_min_s: float, expected: bool
) -> None:
    mice = 4
    centers = np.zeros((frames, mice, 2), dtype=float)
    # 3 mice form a tight main cluster, mouse 3 is 40 cm away.
    centers[:, 0] = [0.0, 0.0]
    centers[:, 1] = [1.0, 0.0]
    centers[:, 2] = [0.5, 1.0]
    centers[:, 3] = [40.0, 0.0]
    kin = {
        "valid": np.ones((frames, mice), dtype=bool),
        "behavior_speed": np.zeros((frames, mice), dtype=float),
        "pose_quality": np.ones((frames, mice), dtype=float),
        "centers_cm": centers,
        "body_cm": np.full((frames, mice), 8.0, dtype=float),
        "reference_body_cm": 8.0,
    }
    events = _extended_individual_and_group_events(
        kin,
        pair_metrics={},
        pair_i=np.empty(0, dtype=int),
        pair_j=np.empty(0, dtype=int),
        source_video=Path("synthetic.mp4"),
        source_fps=fps,
        sample_stride=1,
        config={
            "extended_behavior": {
                "group": {
                    "huddle_distance_cm": 5.0,
                    "isolation_distance_cm": 20.0,
                    "isolation_min_duration_seconds": cfg_min_s,
                    "isolation_min_cluster_size": 3,
                    "isolation_min_main_cluster_fraction": 0.60,
                    "isolation_fill_gap_seconds": 0.0,
                }
            }
        },
    )
    iso = [ev for ev in events if ev["behavior"] == "isolation"]
    assert bool(iso) is expected
    if iso:
        assert iso[0]["core_duration_s"] > 10.0


def test_hierarchical_core_strict_duration_gates() -> None:
    collective_cfg = hc.CollectiveThresholds(
        isolation_min_duration_s=2.0,  # floor must still enforce > 10.0 s
        isolation_min_distance_cm=20.0,
    )
    assert hc.detect_isolation(hc.IsolationWindowStats(1, 10.0, 25.0), collective_cfg) is None
    assert hc.detect_isolation(hc.IsolationWindowStats(1, 10.01, 25.0), collective_cfg) is not None

    # Dispersal (> 5.0 s) and Group locomotion (> 3.0 s)
    disp_base = dict(
        members=(1, 2, 3),
        median_neighbor_distance_cm=10.0,
        median_neighbor_width_ratio=2.0,
        nnd_slope_cm_s=0.5,
        group_radius_slope_cm_s=0.5,
        moving_fraction=0.8,
        inward_motion_fraction=0.1,
        high_motion_fraction=0.5,
        direction_coherence=0.3,
        spacing_cv=0.8,
        previous_collective_label=hc.CollectiveLabel.HUDDLING.value,
    )
    assert hc.CollectiveLabel.DISPERSAL.value not in {
        c.label
        for c in hc.collective_candidates_from_group(
            hc.GroupWindowStats(duration_s=5.0, **disp_base), hc.CollectiveThresholds()
        )
    }
    assert hc.CollectiveLabel.DISPERSAL.value in {
        c.label
        for c in hc.collective_candidates_from_group(
            hc.GroupWindowStats(duration_s=5.01, **disp_base), hc.CollectiveThresholds()
        )
    }

    gl_base = dict(
        members=(1, 2, 3),
        median_neighbor_distance_cm=10.0,
        median_neighbor_width_ratio=2.0,
        nnd_slope_cm_s=0.0,
        group_radius_slope_cm_s=0.0,
        moving_fraction=0.8,
        inward_motion_fraction=0.1,
        high_motion_fraction=0.8,
        direction_coherence=0.9,
        spacing_cv=0.2,
    )
    assert hc.CollectiveLabel.GROUP_LOCOMOTION.value not in {
        c.label
        for c in hc.collective_candidates_from_group(
            hc.GroupWindowStats(duration_s=3.0, **gl_base), hc.CollectiveThresholds()
        )
    }
    assert hc.CollectiveLabel.GROUP_LOCOMOTION.value in {
        c.label
        for c in hc.collective_candidates_from_group(
            hc.GroupWindowStats(duration_s=3.01, **gl_base), hc.CollectiveThresholds()
        )
    }

    # Grooming (>= 0.3 s), Rearing (>= 0.5 s), Attack (>= 0.15 s), Approach (> min)
    motion_cfg = hc.MotionThresholds()
    assert (
        hc.detect_individual_motion(
            hc.MotionWindowStats(1, 0.29, 0.1, 0.1, 0.0, 0.0, 0.1, grooming_evidence=True),
            motion_cfg,
        ).label
        == hc.MotionLabel.UNKNOWN.value
    )
    assert (
        hc.detect_individual_motion(
            hc.MotionWindowStats(1, 0.30, 0.1, 0.1, 0.0, 0.0, 0.1, grooming_evidence=True),
            motion_cfg,
        ).label
        == hc.MotionLabel.GROOMING.value
    )
    assert (
        hc.detect_individual_motion(
            hc.MotionWindowStats(1, 0.49, 0.1, 0.1, 0.0, 0.0, 0.1, rearing_evidence=True),
            motion_cfg,
        ).label
        == hc.MotionLabel.UNKNOWN.value
    )
    assert (
        hc.detect_individual_motion(
            hc.MotionWindowStats(1, 0.50, 0.1, 0.1, 0.0, 0.0, 0.1, rearing_evidence=True),
            motion_cfg,
        ).label
        == hc.MotionLabel.REARING.value
    )

    attack_base = dict(
        actor=1,
        target=2,
        body_contact=True,
        rapid_closing=0.9,
        pounce_or_bite=0.9,
        entanglement=0.9,
        local_motion_energy=0.9,
        occlusion_or_observation_loss=0.9,
        recovery_escape=0.9,
    )
    assert hc.detect_attack(hc.ConflictWindowStats(duration_s=0.14, **attack_base)) is None
    assert hc.detect_attack(hc.ConflictWindowStats(duration_s=0.15, **attack_base)) is not None

    pair_base = dict(
        actor=1,
        target=2,
        center_distance_cm=4.0,
        distance_slope_cm_s=-4.0,
        heading_similarity=0.8,
        actor_toward_target_cos=0.9,
        target_escape_cos=0.0,
        actor_speed_cm_s=10.0,
        target_speed_cm_s=0.2,
        actor_motion=hc.MotionLabel.LOCOMOTION.value,
        target_motion=hc.MotionLabel.STATIC.value,
        pair_contact=False,
    )
    social_cfg = hc.SocialThresholds(approach_min_duration_s=0.3)
    assert hc.SocialLabel.APPROACH.value not in {
        c.label
        for c in hc.social_candidates_from_pair(
            hc.PairWindowStats(duration_s=0.3, **pair_base), social_cfg
        )
    }
    assert hc.SocialLabel.APPROACH.value in {
        c.label
        for c in hc.social_candidates_from_pair(
            hc.PairWindowStats(duration_s=0.31, **pair_base), social_cfg
        )
    }


def test_social_clustering_respects_explicit_min_duration_and_legacy_stability_floor() -> None:
    # Build a 90-frame (3.0 s @ 30 fps) converging formation that qualifies at 0.5 s
    # heuristic stability, and verify an explicit 3.0 s clip-duration gate rejects <= 3.0 s
    # while a > 3.0 s formation passes.
    def _formation(frames: int):
        f = audit.features(frames, 3, fps=30.0, reference_body_cm=7.918)
        f.centers_cm[:, 0] = [3.0, 0.0]
        f.centers_cm[:5, 0] = [22.0, 0.0]
        arrival = min(45, frames - 20)
        f.centers_cm[4 : arrival + 1, 0, 0] = np.linspace(22.0, 3.0, arrival - 3)
        f.centers_cm[:, 1] = [0.0, 0.0]
        f.centers_cm[:, 2] = [0.0, 2.0]
        audit.sync(f)
        audit.resync_kinematics(f)
        return f

    short_f = _formation(90)  # 3.0 s total, ~2.87 s formation evidence
    long_f = _formation(150)  # 5.0 s total, ~4.87 s formation evidence
    base_params = config_seed_parameters({})
    assert ger.group_rule_candidates(short_f, base_params, (), behaviors=("social_clustering",))

    clip_gated = replace(base_params, clustering_min_duration_s=3.0)
    assert not ger.group_rule_candidates(short_f, clip_gated, (), behaviors=("social_clustering",))
    assert predict_features(short_f, clip_gated)["scores"]["social_clustering"] == 0.0
    assert ger.group_rule_candidates(long_f, clip_gated, (), behaviors=("social_clustering",))
    assert predict_features(long_f, clip_gated)["scores"]["social_clustering"] > 0.0

    # Legacy mode (confirmed_rules_v1=0, clustering_min_duration_s=0.0) must still
    # reject sub-0.5 s (<15 frames @ 30 fps) social_clustering episodes.
    tiny = audit.features(10, 3, fps=30.0, reference_body_cm=7.918)
    tiny.centers_cm[:, 0, 0] = np.linspace(20.0, 5.0, 10)
    tiny.centers_cm[:, 1] = [0.0, 0.0]
    tiny.centers_cm[:, 2] = [0.0, 2.0]
    audit.sync(tiny)
    audit.resync_kinematics(tiny)
    legacy = replace(HeuristicParameters(), confirmed_rules_v1=0.0, clustering_min_duration_s=0.0)
    assert predict_features(tiny, legacy)["scores"]["social_clustering"] == 0.0

