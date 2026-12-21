"""Regression tests for posture screen precision, grooming recovery, and rearing detection."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from mouse_behavior.behavior.individual_rules import (
    DEFAULT_INDIVIDUAL_CONFIG,
    IndividualHeuristicConfig,
    _box_morphology_and_wall,
    _context_range,
    _step_speed,
    individual_rule_masks,
)


def test_wall_implies_calibrated_geometry_and_short_boxes_have_no_baseline() -> None:
    boxes = np.broadcast_to([10., 10., 16., 13.], (30, 1, 4)).copy()
    boxes[15:, :, 2] = 14.
    _, _, rho, wall = _box_morphology_and_wall(boxes, min_baseline_frames=60)
    assert np.isnan(rho).all()
    assert np.isnan(wall).all()
    _, _, _, wall = _box_morphology_and_wall(boxes, arena_bounds_cm=(0., 0., 50., 50.))
    np.testing.assert_allclose(wall, 10.)


def test_short_context_does_not_broadcast_distant_change() -> None:
    values = np.r_[np.zeros(23), 5.][:, None]
    distance = _context_range(values, 60)
    assert distance[0, 0] == 0
    assert distance[-1, 0] == 5


def test_switching_pose_sources_contributes_no_step_speed() -> None:
    values = np.zeros((5, 1, 2))
    values[2:, 0, 0] = 5.0
    regime = np.array([[1], [1], [2], [2], [2]])
    speed = _step_speed(values, 30., 1, 0., regime=regime)
    assert np.isnan(speed[2, 0])
    np.testing.assert_allclose(speed[[1, 3, 4], 0], 0.)


def _make_mouse_trajectory(
    frames: int,
    *,
    fps: float = 30.0,
    ref: float = 7.918,
    tail_xy: np.ndarray,
    neck_xy: np.ndarray,
    nose_xy: np.ndarray,
    boxes: np.ndarray | None = None,
    hip_half_w: float = 0.5,
    ear_half_w: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct (centers, valid, keypoints, boxes) for a single mouse."""
    valid = np.ones((frames, 1), dtype=bool)
    keypoints = np.zeros((frames, 1, 7, 2), dtype=float)
    axis = neck_xy - tail_xy
    norms = np.linalg.norm(axis, axis=1, keepdims=True)
    unit = np.divide(axis, norms, out=np.broadcast_to([1.0, 0.0], axis.shape).copy(), where=norms > 1e-6)
    perp = np.stack((-unit[:, 1], unit[:, 0]), axis=1)

    hip_center = tail_xy + 0.25 * axis
    ear_center = 0.45 * neck_xy + 0.55 * nose_xy
    keypoints[:, 0, 0] = nose_xy
    keypoints[:, 0, 1] = ear_center + ear_half_w * perp
    keypoints[:, 0, 2] = ear_center - ear_half_w * perp
    keypoints[:, 0, 3] = neck_xy
    keypoints[:, 0, 4] = hip_center + hip_half_w * perp
    keypoints[:, 0, 5] = hip_center - hip_half_w * perp
    keypoints[:, 0, 6] = tail_xy

    centers = 0.5 * (neck_xy + hip_center)[:, None, :]
    if boxes is None:
        all_xy = keypoints[:, 0, :, :]
        pad = 0.05 * ref
        x0 = np.min(all_xy[:, :, 0], axis=1) - pad
        y0 = np.min(all_xy[:, :, 1], axis=1) - pad
        x1 = np.max(all_xy[:, :, 0], axis=1) + pad
        y1 = np.max(all_xy[:, :, 1], axis=1) + pad
        boxes = np.stack((x0, y0, x1, y1), axis=1)[:, None, :]
    return centers, valid, keypoints, boxes


def test_rigid_lateral_scan_is_distinguished_from_slower_compact_wash() -> None:
    frames, fps = 120, 30.
    t = np.arange(frames) / fps
    tail = np.broadcast_to([10., 10.], (frames, 2))
    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    neck = tail + [6.0, 0.]
    scan = tail + np.column_stack((8.65 + 0.42 * np.sin(10 * np.pi * t),
                                  0.62 * np.sin(8 * np.pi * t)))
    c, v, k, b = _make_mouse_trajectory(frames, tail_xy=tail, neck_xy=neck, nose_xy=scan)
    scanned = individual_rule_masks(c, v, fps, keypoints_cm=k, boxes_cm=b, config=cfg)
    assert scanned.diagnostics["rigid_head_scan"].any()
    assert not scanned.masks["grooming"].any()

    neck = tail + [3.5, 0.]
    wash = tail + np.column_stack((5.0 + 1.05 * np.sin(3.6 * np.pi * t), np.zeros(frames)))
    c, v, k, b = _make_mouse_trajectory(frames, tail_xy=tail, neck_xy=neck, nose_xy=wash)
    washed = individual_rule_masks(c, v, fps, keypoints_cm=k, boxes_cm=b, config=cfg)
    assert washed.masks["grooming"].sum() >= round(cfg.grooming_min_duration_s * fps)
    assert not washed.diagnostics["rigid_head_scan"].any()


def test_default_opt_in_and_signature_contracts() -> None:
    import inspect

    assert DEFAULT_INDIVIDUAL_CONFIG.enable_posture_screen is False
    assert IndividualHeuristicConfig(3.0).motion_speed_threshold_cm_s == 3.0
    params = inspect.signature(individual_rule_masks).parameters
    assert "boxes_cm" in params


def test_wall_adjacent_static_jitter_does_not_false_trigger_rearing_or_grooming() -> None:
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)

    # Mouse resting near arena wall (x=0 boundary) with realistic ~4px (~0.48 cm)
    # head/neck jitter (~3.3 cm/s < grooming sustained nose threshold)
    tail = np.column_stack((np.full(frames, 1.0), 10.0 + 0.04 * np.sin(0.25 * t)))
    neck = np.column_stack((np.full(frames, 5.2) + 0.40 * np.sin(0.25 * t), 10.0 + 0.06 * np.cos(0.30 * t)))
    nose = np.column_stack((np.full(frames, 7.6) + 0.40 * np.sin(0.28 * t), 10.0 + 0.08 * np.sin(0.35 * t)))

    centers, valid, kp, boxes = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose,
    )
    # Add second mouse spanning wider arena envelope so wall margin stays realistic
    c2 = np.broadcast_to([40.0, 40.0], (frames, 1, 2)).copy()
    v2 = np.ones((frames, 1), dtype=bool)
    k2 = np.broadcast_to(kp[:, 0:1], (frames, 1, 7, 2)).copy() + 30.0
    b2 = np.broadcast_to([35.0, 35.0, 45.0, 45.0], (frames, 1, 4)).copy()

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(
        np.concatenate((centers, c2), axis=1),
        np.concatenate((valid, v2), axis=1),
        fps,
        keypoints_cm=np.concatenate((kp, k2), axis=1),
        boxes_cm=np.concatenate((boxes, b2), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert not res.masks["rearing"][:, 0].any(), "Wall-adjacent static jitter must not trigger Rearing"
    assert not res.masks["grooming"][:, 0].any(), "Sub-threshold static jitter must not trigger Grooming"
    assert res.masks["stationary"][:, 0].mean() >= 0.85

    # Stretched mouse lying flat along the wall with minor neck oscillation
    tail_flat = np.column_stack((np.full(frames, 1.0), np.full(frames, 10.0)))
    neck_flat = np.column_stack((np.full(frames, 6.8) + 0.45 * np.sin(0.2 * t), np.full(frames, 10.0)))
    nose_flat = np.column_stack((np.full(frames, 9.6) + 0.35 * np.sin(0.2 * t), np.full(frames, 10.0)))
    c_f, v_f, k_f, _ = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail_flat, neck_xy=neck_flat, nose_xy=nose_flat,
    )
    b_f = np.broadcast_to([0.4, 8.8, 10.4, 11.2], (frames, 1, 4)).copy()
    res_flat = individual_rule_masks(
        np.concatenate((c_f, c2), axis=1),
        np.concatenate((v_f, v2), axis=1),
        fps,
        keypoints_cm=np.concatenate((k_f, k2), axis=1),
        boxes_cm=np.concatenate((b_f, b2), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert not res_flat.masks["rearing"][:, 0].any(), "Stretched wall-lying mouse must not trigger Rearing"


def test_seated_grooming_not_killed_by_rearing_veto() -> None:
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)

    # Seated grooming with slight posterior sway (~0.18*ref), lateral turn (~0.09*ref),
    # crouched projection (~0.62*ref) near wall, and fast 5 Hz axial nose/head oscillations.
    sway = 0.65 * np.sin(0.15 * t)
    wash = 0.72 * np.sin(2.0 * np.pi * 4.5 * (t / fps))
    lat_turn = 0.35 * np.sin(0.35 * t)

    tail = np.column_stack((np.full(frames, 1.5), 10.0 + sway))
    neck = np.column_stack((np.full(frames, 4.8), 10.0 + sway + 0.35 * lat_turn))
    nose = np.column_stack((np.full(frames, 6.2) + wash, 10.0 + sway + lat_turn))

    centers, valid, kp, _ = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose,
    )
    # Compact grooming detection box (mild pulsation ~0.11*ref)
    boxes = np.column_stack((
        np.full(frames, 1.0),
        9.0 + 0.4 * np.sin(0.25 * t),
        np.full(frames, 7.2) + 0.35 * np.sin(0.25 * t),
        11.2 + 0.4 * np.sin(0.25 * t),
    ))[:, None, :]

    c2 = np.broadcast_to([40.0, 40.0], (frames, 1, 2)).copy()
    v2 = np.ones((frames, 1), dtype=bool)
    k2 = np.broadcast_to(kp[:, 0:1], (frames, 1, 7, 2)).copy() + 30.0
    b2 = np.broadcast_to([35.0, 35.0, 45.0, 45.0], (frames, 1, 4)).copy()

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(
        np.concatenate((centers, c2), axis=1),
        np.concatenate((valid, v2), axis=1),
        fps,
        keypoints_cm=np.concatenate((kp, k2), axis=1),
        boxes_cm=np.concatenate((boxes, b2), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert res.masks["grooming"][:, 0].mean() >= 0.70, (
        f"Seated grooming with mild sway should be detected, got {res.masks['grooming'][:, 0].mean():.2f}"
    )
    assert not res.masks["rearing"][:, 0].any(), "Seated grooming must not be misclassified as Rearing"

    # Keypoint-only (boxes_cm=None) stretched-seat grooming should also qualify without rearing veto
    res_nobox = individual_rule_masks(centers, valid, fps, keypoints_cm=kp, boxes_cm=None, reference_body_cm=ref, config=cfg)
    assert res_nobox.masks["grooming"][:, 0].mean() >= 0.70


def test_wall_and_open_field_rearing_stably_detected() -> None:
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)

    # 1) Wall-supported upright rear: large vertical rise/drop cycle, box shrinks cleanly
    lift = 0.5 * (1.0 - np.cos(2.0 * np.pi * (t / frames)))  # smooth 0 -> 1 -> 0
    tail = np.column_stack((np.full(frames, 1.5), np.full(frames, 10.0)))
    neck = np.column_stack((5.8 - 2.6 * lift, np.full(frames, 10.0)))
    nose = np.column_stack((8.8 - 4.4 * lift, np.full(frames, 10.0)))

    c_w, v_w, k_w, b_w = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose,
    )
    c2 = np.broadcast_to([40.0, 40.0], (frames, 1, 2)).copy()
    v2 = np.ones((frames, 1), dtype=bool)
    k2 = np.broadcast_to(k_w[:, 0:1], (frames, 1, 7, 2)).copy() + 30.0
    b2 = np.broadcast_to([35.0, 35.0, 45.0, 45.0], (frames, 1, 4)).copy()

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res_wall = individual_rule_masks(
        np.concatenate((c_w, c2), axis=1),
        np.concatenate((v_w, v2), axis=1),
        fps,
        keypoints_cm=np.concatenate((k_w, k2), axis=1),
        boxes_cm=np.concatenate((b_w, b2), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert res_wall.masks["rearing"][:, 0].mean() >= 0.60, (
        f"Wall rearing coverage too low: {res_wall.masks['rearing'][:, 0].mean():.2f}"
    )
    assert not res_wall.masks["grooming"][:, 0].any()

    # 2) Open-field rearing (far from walls) reaching >= 45% nose-tail shortening (<= 0.55*ref)
    tail_o = np.column_stack((np.full(frames, 20.0), np.full(frames, 20.0)))
    neck_o = np.column_stack((24.8 - 2.3 * lift, np.full(frames, 20.0)))
    nose_o = np.column_stack((28.0 - 4.5 * lift, np.full(frames, 20.0)))
    c_o, v_o, k_o, b_o = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail_o, neck_xy=neck_o, nose_xy=nose_o,
    )
    # Envelope walls at x=0 and x=45 so mouse at x=20..30 is strictly open-field (d_wall > 1.5*ref)
    b_far_lo = np.broadcast_to([0.0, 0.0, 3.0, 3.0], (frames, 1, 4)).copy()
    b_far_hi = np.broadcast_to([42.0, 42.0, 45.0, 45.0], (frames, 1, 4)).copy()
    c_lo = np.broadcast_to([1.5, 1.5], (frames, 1, 2)).copy()
    c_hi = np.broadcast_to([43.5, 43.5], (frames, 1, 2)).copy()
    k_lo = np.zeros((frames, 1, 7, 2), dtype=float)
    k_hi = np.full((frames, 1, 7, 2), 43.5, dtype=float)

    res_open = individual_rule_masks(
        np.concatenate((c_o, c_lo, c_hi), axis=1),
        np.concatenate((v_o, v2, v2), axis=1),
        fps,
        keypoints_cm=np.concatenate((k_o, k_lo, k_hi), axis=1),
        boxes_cm=np.concatenate((b_o, b_far_lo, b_far_hi), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert res_open.masks["rearing"][:, 0].mean() >= 0.50, (
        f"Open-field rearing coverage too low: {res_open.masks['rearing'][:, 0].mean():.2f}"
    )
    assert not res_open.masks["grooming"][:, 0].any()


def test_rearing_requires_45pct_nose_tail_shortening_and_preserves_grooming_and_static() -> None:
    """Scale-free upright perspective rearing replaces the legacy 0.55 hard cliff:
    - Oblique perspective rearing (nt/L ~ 0.65, head_to_torso >= 0.25) is detected;
    - Upward head-tilt wall rearing (hn/L <= 0.18, hn/nh <= 0.45, elongated back) is detected;
    - Stretched flat wall-lying static mouse (nt/L ~ 1.05, nh/L ~ 0.50, box_ar ~ 1.6) stays Static;
    - Deep curled dorsal grooming retains grooming veto (never leaks into Rearing)."""
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)
    lift = 0.5 * (1.0 - np.cos(2.0 * np.pi * (t / frames)))
    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    assert cfg.rearing_max_short_projection_body_ratio == 0.95
    assert cfg.rearing_min_short_projection_s == 0.0

    # 1) Oblique/perspective wall rear (~32% shortening, projection 7.8 -> 5.3 cm = 0.67*ref,
    #    dynamic neck-posterior compression & elevated head-to-torso perspective ratio)
    tail_s = np.column_stack((np.full(frames, 1.5), np.full(frames, 10.0)))
    neck_s = np.column_stack((5.8 - 1.3 * lift, np.full(frames, 10.0)))
    nose_s = np.column_stack((9.3 - 2.5 * lift, np.full(frames, 10.0)))
    c_s, v_s, k_s, b_s = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail_s, neck_xy=neck_s, nose_xy=nose_s,
    )
    c2 = np.broadcast_to([40.0, 40.0], (frames, 1, 2)).copy()
    v2 = np.ones((frames, 1), dtype=bool)
    k2 = np.broadcast_to(k_s[:, 0:1], (frames, 1, 7, 2)).copy() + 30.0
    b2 = np.broadcast_to([35.0, 35.0, 45.0, 45.0], (frames, 1, 4)).copy()
    res_oblique = individual_rule_masks(
        np.concatenate((c_s, c2), axis=1),
        np.concatenate((v_s, v2), axis=1),
        fps,
        keypoints_cm=np.concatenate((k_s, k2), axis=1),
        boxes_cm=np.concatenate((b_s, b2), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert res_oblique.masks["rearing"][:, 0].any(), (
        "Oblique perspective rearing with torso foreshortening must be detected"
    )
    assert not res_oblique.masks["grooming"][:, 0].any()

    # 2) Upward head-tilt wall rear (nose projects onto ears/neck: hn/L <= 0.18, hn/nh <= 0.45,
    #    elongated back nt/L ~ 0.85 -> 0.50, dynamic neck shift)
    tail_t = np.column_stack((np.full(frames, 1.5), np.full(frames, 10.0)))
    neck_t = np.column_stack((6.0 - 1.5 * lift, np.full(frames, 10.0)))
    nose_t = np.column_stack((neck_t[:, 0] + 2.2 - 1.3 * lift, np.full(frames, 10.0)))
    c_t, v_t, k_t, b_t = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail_t, neck_xy=neck_t, nose_xy=nose_t,
    )
    res_tilt = individual_rule_masks(
        np.concatenate((c_t, c2), axis=1),
        np.concatenate((v_t, v2), axis=1),
        fps,
        keypoints_cm=np.concatenate((k_t, k2), axis=1),
        boxes_cm=np.concatenate((b_t, b2), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert res_tilt.diagnostics["rearing_tilt_recovery"][:, 0].any()
    assert res_tilt.masks["rearing"][:, 0].any()
    assert not res_tilt.masks["grooming"][:, 0].any()

    # 3) Stretched flat wall-lying mouse (nt/L ~ 1.05, nh/L ~ 0.50, box_ar ~ 1.65) stays Static
    #    even with gentle snout oscillation (must not leak into Grooming or Rearing)
    wash_flat = 0.35 * np.sin(2.0 * np.pi * 4.5 * (t / fps))
    tail_f = np.column_stack((np.full(frames, 1.5), np.full(frames, 10.0)))
    neck_f = np.column_stack((np.full(frames, 6.8), np.full(frames, 10.0)))
    nose_f = np.column_stack((np.full(frames, 9.8) + wash_flat, np.full(frames, 10.0)))
    c_f, v_f, k_f, _ = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail_f, neck_xy=neck_f, nose_xy=nose_f,
    )
    b_f = np.broadcast_to([0.9, 7.3, 10.4, 12.7], (frames, 1, 4)).copy()
    res_flat = individual_rule_masks(
        c_f, v_f, fps, keypoints_cm=k_f, boxes_cm=b_f, reference_body_cm=ref, config=cfg,
    )
    assert not res_flat.masks["grooming"][:, 0].any(), "Stretched floor-resting mouse must not trigger Grooming"
    assert not res_flat.masks["rearing"][:, 0].any(), "Stretched floor-resting mouse must not trigger Rearing"
    assert res_flat.masks["stationary"][:, 0].mean() >= 0.85

    # 4) Compact face-washing Grooming reaching <= 0.55 * ref must remain Grooming, never Rearing
    wash = 0.65 * np.sin(2.0 * np.pi * 4.5 * (t / fps))
    tail_g = np.column_stack((np.full(frames, 10.0), np.full(frames, 10.0)))
    neck_g = np.column_stack((np.full(frames, 12.6), np.full(frames, 10.0)))
    nose_g = np.column_stack((np.full(frames, 13.8) + wash, np.full(frames, 10.0)))
    c_g, v_g, k_g, b_g = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail_g, neck_xy=neck_g, nose_xy=nose_g,
    )
    res_groom = individual_rule_masks(
        c_g, v_g, fps, keypoints_cm=k_g, boxes_cm=b_g, reference_body_cm=ref, config=cfg,
    )
    assert res_groom.diagnostics["rearing_short_projection"][:, 0].any()
    assert res_groom.masks["grooming"][:, 0].mean() >= 0.70
    assert not res_groom.masks["rearing"][:, 0].any()

    # 5) Curled dorsal grooming (nose curled behind neck near posterior) must never leak into Rearing
    tail_d = np.column_stack((np.full(frames, 10.0), np.full(frames, 10.0)))
    neck_d = np.column_stack((np.full(frames, 13.2), np.full(frames, 10.0)))
    nose_d = np.column_stack((11.8 + 0.5 * np.sin(2.0 * np.pi * 3.0 * (t / fps)), np.full(frames, 10.6)))
    c_d, v_d, k_d, b_d = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail_d, neck_xy=neck_d, nose_xy=nose_d,
    )
    res_dorsal = individual_rule_masks(
        c_d, v_d, fps, keypoints_cm=k_d, boxes_cm=b_d, reference_body_cm=ref, config=cfg,
    )
    assert not res_dorsal.masks["rearing"][:, 0].any(), "Curled dorsal grooming must never leak into Rearing"


def test_unobserved_frames_never_claimed_without_bounded_bridge() -> None:
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)
    wash = 0.72 * np.sin(2.0 * np.pi * 4.5 * (t / fps))
    tail = np.column_stack((np.full(frames, 10.0), np.full(frames, 10.0)))
    neck = np.column_stack((np.full(frames, 13.5), np.full(frames, 10.0)))
    nose = np.column_stack((np.full(frames, 15.0) + wash, np.full(frames, 10.0)))
    centers, valid, kp, boxes = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose,
    )
    # Create an extended unobserved dropout (> both grooming_bridge_max_s=0.5s and static_detection_gap_max_s=1.0s)
    valid[30:70, 0] = False
    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(
        centers, valid, fps, keypoints_cm=kp, boxes_cm=boxes, reference_body_cm=ref, config=cfg,
    )
    for mask in res.masks.values():
        assert not mask[30:70, 0].any(), "Long unobserved gap must not be fabricated by posture rules"


def test_flat_resting_mouse_near_wall_head_turn_stays_static() -> None:
    """A mouse resting near the wall with mild head/neck sweep (~1.7 cm) but flat un-shrunk
    detection box (rho_box > 0.85, box_pulsation < 0.15 * ref) must stay Static, not Rearing."""
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)
    sweep = 0.5 * (1.0 - np.cos(2.0 * np.pi * (t / 60.0)))  # gentle slow head nod/turn

    tail = np.column_stack((np.full(frames, 1.0), np.full(frames, 10.0)))
    neck = np.column_stack((5.0 - 1.3 * sweep, np.full(frames, 10.0)))
    nose = np.column_stack((7.2 - 1.7 * sweep, np.full(frames, 10.0)))
    centers, valid, kp, _ = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose,
    )
    # Flat resting bounding box: width varies by only 0.4 cm (< 0.15 * 7.918 = 1.19 cm) and rho_box >= 0.94
    boxes = np.column_stack((
        np.full(frames, 0.5),
        np.full(frames, 8.8),
        np.full(frames, 7.6) - 0.4 * sweep,
        np.full(frames, 11.2),
    ))[:, None, :]

    c2 = np.broadcast_to([40.0, 40.0], (frames, 1, 2)).copy()
    v2 = np.ones((frames, 1), dtype=bool)
    k2 = np.broadcast_to(kp[:, 0:1], (frames, 1, 7, 2)).copy() + 30.0
    b2 = np.broadcast_to([35.0, 35.0, 45.0, 45.0], (frames, 1, 4)).copy()

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(
        np.concatenate((centers, c2), axis=1),
        np.concatenate((valid, v2), axis=1),
        fps,
        keypoints_cm=np.concatenate((kp, k2), axis=1),
        boxes_cm=np.concatenate((boxes, b2), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert not res.masks["rearing"][:, 0].any(), "Flat resting wall head-turn must not false-trigger Rearing"
    assert res.masks["stationary"][:, 0].mean() >= 0.85


def test_sparse_bridged_head_probing_does_not_fabricate_grooming() -> None:
    """Occasional static head-probing twitches separated by ~0.4 s gaps must not chain
    via 0.5 s gap bridging into a long Grooming bout when raw density is below 40%."""
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)
    wash = np.zeros(frames, dtype=float)
    # Sparse 6-frame head-probing bursts every 16 frames (<= 0.5 s bridge gaps),
    # yielding a bridged 36-frame bout with only ~19.4% raw_grooming density (< 0.40).
    for s_idx, e_idx in ((15, 21), (31, 37), (47, 53), (63, 69), (79, 85)):
        sl = slice(s_idx, e_idx)
        wash[sl] = 1.05 * np.sin(2.0 * np.pi * 5.0 * (t[sl] / fps))
    tail = np.column_stack((np.full(frames, 10.0), np.full(frames, 10.0)))
    neck = np.column_stack((np.full(frames, 13.5), np.full(frames, 10.0)))
    nose = np.column_stack((np.full(frames, 15.0) + wash, np.full(frames, 10.0)))
    centers, valid, kp, boxes = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose,
    )
    # Confirm without the density guard the sparse bridged bursts WOULD fabricate Grooming
    cfg_no_dens = replace(
        DEFAULT_INDIVIDUAL_CONFIG,
        enable_posture_screen=True,
        grooming_min_raw_evidence_fraction=0.0,
        static_minor_posture_veto_max_fraction=0.0,
    )
    res_no_dens = individual_rule_masks(
        centers, valid, fps, keypoints_cm=kp, boxes_cm=boxes, reference_body_cm=ref, config=cfg_no_dens,
    )
    assert res_no_dens.masks["grooming"][:, 0].any(), "Control fixture must trigger bridged grooming without density guard"
    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(
        centers, valid, fps, keypoints_cm=kp, boxes_cm=boxes, reference_body_cm=ref, config=cfg,
    )
    assert not res.masks["grooming"][:, 0].any(), "Sparse bridged twitches (<40% density) must not trigger Grooming"
    assert res.masks["stationary"][:, 0].mean() >= 0.85


def test_short_static_bout_survives_minor_posture_blip_while_long_clip_keeps_both() -> None:
    """A brief <=35% / <=0.55 s posture blip inside a short >=1.0 s Static bout must not
    wipe stationary below 1.0 s, whereas a longer clip with >=1.0 s surviving Static keeps both."""
    fps = 30.0
    ref = 7.918
    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)

    # Short 1.50 s (45-frame) stationary clip with a brief ~0.40 s (12-frame) grooming burst in the middle
    # leaving ~0.50 s before and ~0.60 s after (both < 1.0 s).
    n_short = 45
    t_s = np.arange(n_short, dtype=float)
    wash_s = np.zeros(n_short, dtype=float)
    wash_s[15:28] = 0.75 * np.sin(2.0 * np.pi * 6.0 * (t_s[15:28] / fps))
    c_s, v_s, k_s, b_s = _make_mouse_trajectory(
        n_short,
        fps=fps,
        ref=ref,
        tail_xy=np.column_stack((np.full(n_short, 10.0), np.full(n_short, 10.0))),
        neck_xy=np.column_stack((np.full(n_short, 13.5), np.full(n_short, 10.0))),
        nose_xy=np.column_stack((np.full(n_short, 15.0) + wash_s, np.full(n_short, 10.0))),
    )
    cfg_no_veto = replace(
        cfg,
        static_minor_posture_veto_max_fraction=0.0,
        grooming_protect_min_sustained_nose_speed_body_ratio=99.0,
    )
    res_no_veto = individual_rule_masks(
        c_s, v_s, fps, keypoints_cm=k_s, boxes_cm=b_s, reference_body_cm=ref, config=cfg_no_veto,
    )
    assert res_no_veto.masks["grooming"][:, 0].any(), "Control fixture must trigger brief grooming without short-static veto"
    assert not res_no_veto.masks["stationary"][:, 0].any(), "Control fixture must show 1.0s cliff wipeout without veto"
    # With high-energy grooming protection disabled, moderate minor blip is vetoed so Static survives
    cfg_veto_only = replace(cfg, grooming_protect_min_sustained_nose_speed_body_ratio=99.0)
    res_short = individual_rule_masks(
        c_s, v_s, fps, keypoints_cm=k_s, boxes_cm=b_s, reference_body_cm=ref, config=cfg_veto_only,
    )
    assert res_short.masks["stationary"][:, 0].sum() >= 30, "Dominant short Static bout must survive >= 1.0 s"
    assert not (res_short.masks["stationary"][:, 0] & res_short.masks["grooming"][:, 0]).any()
    # With default high-confidence grooming protection enabled, the dense rapid wash survives veto
    res_protected = individual_rule_masks(
        c_s, v_s, fps, keypoints_cm=k_s, boxes_cm=b_s, reference_body_cm=ref, config=cfg,
    )
    assert res_protected.masks["grooming"][:, 0].any(), "High-confidence dense rapid grooming must survive minor-posture veto"

    # Long 3.5 s (105-frame) clip with sustained 1.0 s grooming at frames [60, 90) and 2.0 s Static before it
    n_long = 105
    t_l = np.arange(n_long, dtype=float)
    wash_l = np.zeros(n_long, dtype=float)
    wash_l[60:95] = 0.75 * np.sin(2.0 * np.pi * 5.0 * (t_l[60:95] / fps))
    c_l, v_l, k_l, b_l = _make_mouse_trajectory(
        n_long,
        fps=fps,
        ref=ref,
        tail_xy=np.column_stack((np.full(n_long, 10.0), np.full(n_long, 10.0))),
        neck_xy=np.column_stack((np.full(n_long, 13.5), np.full(n_long, 10.0))),
        nose_xy=np.column_stack((np.full(n_long, 15.0) + wash_l, np.full(n_long, 10.0))),
    )
    res_long = individual_rule_masks(
        c_l, v_l, fps, keypoints_cm=k_l, boxes_cm=b_l, reference_body_cm=ref, config=cfg,
    )
    assert res_long.masks["stationary"][:, 0].sum() >= 30, "Long clip must preserve Static prefix"
    assert res_long.masks["grooming"][:, 0].sum() >= 15, "Long clip must preserve sustained Grooming"
    assert not (res_long.masks["stationary"][:, 0] & res_long.masks["grooming"][:, 0]).any()


def test_short_clip_box_baseline_preserves_flat_static_and_upright_rearing() -> None:
    """On clips shorter than 2 * rear_frames (120 frames), rho_box must stay finite
    using max(track_P85, reference_body_cm) so flat Static mice keep flat_static_box
    while sustained short-clip upright Rearing still measures box shrinkage."""
    fps = 30.0
    n_short = 60  # 2.0 s < 120 frames
    ref = 7.918
    t = np.arange(n_short, dtype=float)
    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)

    # 1) Flat resting mouse with gentle head sweep on a 60-frame clip (box major ~ 8.4 cm > ref)
    sweep = 0.5 * (1.0 - np.cos(2.0 * np.pi * (t / 45.0)))
    tail = np.column_stack((np.full(n_short, 1.0), np.full(n_short, 10.0)))
    neck = np.column_stack((5.0 - 1.3 * sweep, np.full(n_short, 10.0)))
    nose = np.column_stack((7.2 - 1.7 * sweep, np.full(n_short, 10.0)))
    c_f, v_f, k_f, _ = _make_mouse_trajectory(n_short, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose)
    b_f = np.column_stack((
        np.full(n_short, 0.2),
        np.full(n_short, 8.8),
        np.full(n_short, 8.6) - 0.3 * sweep,
        np.full(n_short, 11.2),
    ))[:, None, :]
    res_flat = individual_rule_masks(c_f, v_f, fps, keypoints_cm=k_f, boxes_cm=b_f, reference_body_cm=ref, config=cfg)
    assert np.isfinite(res_flat.diagnostics["rho_box"]).all()
    assert not res_flat.masks["rearing"][:, 0].any(), "Short-clip flat Static mouse must not lose flat_static_box"
    assert res_flat.masks["stationary"][:, 0].mean() >= 0.85

    # 2) Already-upright short-clip Rearing mouse (foreshortened box major ~ 4.8 cm < 0.78 * ref)
    lift = 0.5 * (1.0 - np.cos(2.0 * np.pi * (t / n_short)))
    tail_r = np.column_stack((np.full(n_short, 10.0), np.full(n_short, 10.0)))
    neck_r = np.column_stack((12.4 - 0.8 * lift, np.full(n_short, 10.0)))
    nose_r = np.column_stack((14.6 - 1.6 * lift, np.full(n_short, 10.0)))
    c_r, v_r, k_r, _ = _make_mouse_trajectory(n_short, fps=fps, ref=ref, tail_xy=tail_r, neck_xy=neck_r, nose_xy=nose_r)
    b_r = np.column_stack((
        np.full(n_short, 9.6),
        np.full(n_short, 8.8),
        np.full(n_short, 14.6) - 0.8 * lift,
        np.full(n_short, 11.2),
    ))[:, None, :]
    res_rear = individual_rule_masks(c_r, v_r, fps, keypoints_cm=k_r, boxes_cm=b_r, reference_body_cm=ref, config=cfg)
    assert float(np.nanmin(res_rear.diagnostics["rho_box"])) <= 0.78
    assert res_rear.masks["rearing"][:, 0].any()


def test_short_clip_local_window_curled_static_and_rigid_head_turn_guards() -> None:
    """Verify Quote 2 Posture 2, 3a, and 5 fixes:
    - <=2.0s short-clip end-of-clip twitch does not broadcast global range to stationary prefix;
    - curled static mouse (short static box, no box pulsation, projection ~0.82*L) stretching head stays Static;
    - rigid rotational lateral head turn (constant head-neck radius, high nose-ear codirection) does not trigger Grooming.
    """
    fps = 30.0
    ref = 7.918
    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)

    # 1) 38-frame (1.27 s) curled static clip (major ~5.6 cm) with a brief head stretch in the last 4 frames
    n_clip = 38
    tail = np.column_stack((np.full(n_clip, 10.0), np.full(n_clip, 10.0)))
    neck = np.column_stack((np.full(n_clip, 14.0), np.full(n_clip, 10.0)))
    nose_x = np.full(n_clip, 16.5)
    nose_x[34:] = np.linspace(16.7, 17.9, 4)
    nose = np.column_stack((nose_x, np.full(n_clip, 10.0)))
    c_c, v_c, k_c, _ = _make_mouse_trajectory(n_clip, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose)
    b_c = np.column_stack((
        np.full(n_clip, 9.7),
        np.full(n_clip, 8.7),
        np.full(n_clip, 15.3),
        np.full(n_clip, 11.3),
    ))[:, None, :]
    res_curled = individual_rule_masks(c_c, v_c, fps, keypoints_cm=k_c, boxes_cm=b_c, reference_body_cm=ref, config=cfg)
    assert res_curled.diagnostics["projection_change_cm"][0, 0] == 0.0
    assert not res_curled.masks["rearing"][:30, 0].any()
    assert res_curled.masks["stationary"][:30, 0].sum() >= 28

    # 2) Rigid lateral head scan around neck pivot (constant |nose-neck| = 2.6 cm, projection ~0.94*ref)
    n_rot = 90
    t_r = np.arange(n_rot, dtype=float)
    theta = 0.28 * np.sin(2.0 * np.pi * 2.5 * (t_r / fps))
    tail_s = np.column_stack((np.full(n_rot, 10.0), np.full(n_rot, 10.0)))
    neck_s = np.column_stack((np.full(n_rot, 15.0), np.full(n_rot, 10.0)))
    nose_s = np.column_stack((15.0 + 2.55 * np.cos(theta), 10.0 + 2.55 * np.sin(theta)))
    c_s, v_s, k_s, _ = _make_mouse_trajectory(n_rot, fps=fps, ref=ref, tail_xy=tail_s, neck_xy=neck_s, nose_xy=nose_s)
    # Ears rotate rigidly with the head around neck
    k_s[:, 0, 1, 0] = 15.0 + 1.2 * np.cos(theta + 0.35)
    k_s[:, 0, 1, 1] = 10.0 + 1.2 * np.sin(theta + 0.35)
    k_s[:, 0, 2, 0] = 15.0 + 1.2 * np.cos(theta - 0.35)
    k_s[:, 0, 2, 1] = 10.0 + 1.2 * np.sin(theta - 0.35)
    b_s = np.column_stack((
        np.full(n_rot, 9.6),
        np.full(n_rot, 8.6),
        np.full(n_rot, 17.8),
        np.full(n_rot, 11.4),
    ))[:, None, :]
    res_rot = individual_rule_masks(c_s, v_s, fps, keypoints_cm=k_s, boxes_cm=b_s, reference_body_cm=ref, config=cfg)
    assert res_rot.diagnostics["rigid_head_scan"][:, 0].any()
    assert not res_rot.masks["grooming"][:, 0].any()


def test_same_id_180_flip_invalidates_adjacent_speeds_and_blocks_false_grooming() -> None:
    fps = 30.0
    frames = 90
    ref = 7.918
    tail = np.column_stack((np.full(frames, 10.0), np.full(frames, 10.0)))
    neck = np.column_stack((np.full(frames, 14.0), np.full(frames, 10.0)))
    nose = np.column_stack((np.full(frames, 16.5), np.full(frames, 10.0)))
    c, v, k, b = _make_mouse_trajectory(frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose)
    # Inject a transient 2-frame same-ID 180-degree nose-tail flip on frames 40..41.
    orig_nose = k[40:42, 0, 0].copy()
    orig_tail = k[40:42, 0, 6].copy()
    k[40:42, 0, 0] = orig_tail
    k[40:42, 0, 6] = orig_nose
    k_snapshot = k.copy()

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(c, v, fps, keypoints_cm=k, boxes_cm=b, reference_body_cm=ref, config=cfg)
    np.testing.assert_array_equal(k, k_snapshot)
    assert res.diagnostics["keypoint_flip_invalid"][40:42, 0].all()
    assert not res.diagnostics["keypoint_flip_invalid"][:40, 0].any()
    assert not res.diagnostics["keypoint_flip_invalid"][42:, 0].any()
    assert res.diagnostics["posture_unjudgeable"][40:42, 0].all()
    assert np.isnan(res.diagnostics["head_relative_speed_cm_s"][40:43, 0]).all()
    assert np.isnan(res.diagnostics["grooming_step_nose_speed_cm_s"][41, 0])
    assert not res.masks["grooming"][:, 0].any()
    assert not res.masks["rearing"][:, 0].any()

    # With 1-frame step window, both entry (39->40) and exit (41->42) speeds are NaN, never 0.0.
    cfg_1f = replace(cfg, grooming_step_window_s=1.0 / fps)
    res_1f = individual_rule_masks(c, v, fps, keypoints_cm=k, boxes_cm=b, reference_body_cm=ref, config=cfg_1f)
    assert np.isnan(res_1f.diagnostics["grooming_step_nose_speed_cm_s"][40:43, 0]).all()


def test_smooth_in_place_turn_not_flagged_as_flip_and_stays_non_rearing() -> None:
    fps = 30.0
    frames = 90
    ref = 7.918
    angles = np.zeros(frames, dtype=float)
    angles[25:55] = np.linspace(0.0, np.pi, 30)
    angles[55:] = np.pi
    fwd = np.column_stack((np.cos(angles), np.sin(angles)))
    center = np.array([20.0, 20.0])
    tail = center[None, :] - 3.8 * fwd
    neck = center[None, :] + 1.2 * fwd
    nose = center[None, :] + 3.8 * fwd
    c, v, k, b = _make_mouse_trajectory(frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose)

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(c, v, fps, keypoints_cm=k, boxes_cm=b, reference_body_cm=ref, config=cfg)
    assert not res.diagnostics["keypoint_flip_invalid"][:, 0].any()
    assert res.diagnostics["in_place_turn"][:, 0].any()
    assert not res.masks["rearing"][:, 0].any()
    assert not res.masks["grooming"][:, 0].any()


def test_neighbor_crosstalk_and_oob_keypoints_masked_without_velocity_spike() -> None:
    fps = 30.0
    frames = 90
    ref = 7.918
    tail0 = np.column_stack((np.full(frames, 10.0), np.full(frames, 10.0)))
    neck0 = np.column_stack((np.full(frames, 14.0), np.full(frames, 10.0)))
    nose0 = np.column_stack((np.full(frames, 16.5), np.full(frames, 10.0)))
    c0, v0, k0, b0 = _make_mouse_trajectory(frames, fps=fps, ref=ref, tail_xy=tail0, neck_xy=neck0, nose_xy=nose0)

    tail1 = np.column_stack((np.full(frames, 22.0), np.full(frames, 10.0)))
    neck1 = np.column_stack((np.full(frames, 26.0), np.full(frames, 10.0)))
    nose1 = np.column_stack((np.full(frames, 28.5), np.full(frames, 10.0)))
    c1, v1, k1, b1 = _make_mouse_trajectory(frames, fps=fps, ref=ref, tail_xy=tail1, neck_xy=neck1, nose_xy=nose1)

    # Frame 30: mouse 0 nose jumps into neighbor mouse 1 box center; frame 60: jumps far OOB.
    k0[30, 0, 0] = [25.5, 10.0]
    k0[60, 0, 0] = [10.0, 25.0]

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True, grooming_step_window_s=1.0 / fps)
    res = individual_rule_masks(
        np.concatenate((c0, c1), axis=1),
        np.concatenate((v0, v1), axis=1),
        fps,
        keypoints_cm=np.concatenate((k0, k1), axis=1),
        boxes_cm=np.concatenate((b0, b1), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert res.diagnostics["keypoint_crosstalk_invalid"][30, 0, 0]
    assert res.diagnostics["keypoint_oob_invalid"][60, 0, 0]
    assert np.isnan(res.diagnostics["grooming_step_nose_speed_cm_s"][[30, 31, 60, 61], 0]).all()
    assert not res.masks["grooming"][:, 0].any()
    assert not res.masks["rearing"][:, 0].any()


def test_wall_edge_oblique_rearing_detected_without_nose_tail_shortening_cliff() -> None:
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)
    lift = 0.5 * (1.0 - np.cos(2.0 * np.pi * (t / frames)))
    # Oblique wall-edge rear: nose-to-tail projection stays > 0.98 * ref (8.0 cm = 1.01 * ref)
    # while torso (neck-to-tail) compresses and box shrinks/pulsates with elevated head-to-torso ratio.
    tail = np.column_stack((np.full(frames, 1.5), np.full(frames, 10.0)))
    neck = np.column_stack((5.8 - 1.5 * lift, np.full(frames, 10.0)))
    nose = np.column_stack((np.full(frames, 9.5), np.full(frames, 10.0)))
    c, v, k, _ = _make_mouse_trajectory(frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose)
    boxes = np.column_stack((
        np.full(frames, 1.0),
        np.full(frames, 8.8),
        9.9 - 2.7 * lift,
        np.full(frames, 11.2),
    ))[:, None, :]

    c2 = np.broadcast_to([40.0, 40.0], (frames, 1, 2)).copy()
    v2 = np.ones((frames, 1), dtype=bool)
    k2 = np.broadcast_to(k[:, 0:1], (frames, 1, 7, 2)).copy() + 30.0
    b2 = np.broadcast_to([35.0, 35.0, 45.0, 45.0], (frames, 1, 4)).copy()

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(
        np.concatenate((c, c2), axis=1),
        np.concatenate((v, v2), axis=1),
        fps,
        keypoints_cm=np.concatenate((k, k2), axis=1),
        boxes_cm=np.concatenate((boxes, b2), axis=1),
        reference_body_cm=ref,
        config=cfg,
    )
    assert float(np.nanmin(res.diagnostics["projection_body_ratio"][:, 0])) > 0.98
    assert res.masks["rearing"][:, 0].any()
    assert not res.masks["grooming"][:, 0].any()


def test_static_lateral_head_turn_shortening_projection_stays_static() -> None:
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)
    theta = 1.45 * 0.5 * (1.0 - np.cos(2.0 * np.pi * (t / 60.0)))
    tail = np.column_stack((np.full(frames, 10.0), np.full(frames, 10.0)))
    neck = np.column_stack((np.full(frames, 14.5), np.full(frames, 10.0)))
    nose = np.column_stack((14.5 + 3.0 * np.cos(theta), 10.0 + 3.0 * np.sin(theta)))
    c, v, k, _ = _make_mouse_trajectory(frames, fps=fps, ref=ref, tail_xy=tail, neck_xy=neck, nose_xy=nose)
    boxes = np.broadcast_to([9.5, 8.6, 18.0, 11.4], (frames, 1, 4)).copy()

    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)
    res = individual_rule_masks(c, v, fps, keypoints_cm=k, boxes_cm=boxes, reference_body_cm=ref, config=cfg)
    assert float(np.nanmin(res.diagnostics["projection_body_ratio"][:, 0])) < 0.80
    assert res.diagnostics["head_turn_only"][:, 0].any()
    assert not res.masks["rearing"][:, 0].any()
    assert res.masks["stationary"][:, 0].mean() >= 0.85


def test_rearing_head_probing_stays_rearing_and_seated_grooming_not_stolen() -> None:
    fps = 30.0
    frames = 120
    ref = 7.918
    t = np.arange(frames, dtype=float)
    cfg = replace(DEFAULT_INDIVIDUAL_CONFIG, enable_posture_screen=True)

    # (a) Upright wall-rearing mouse with rapid head bobbing must stay Rearing, not Grooming.
    lift = 0.5 * (1.0 - np.cos(2.0 * np.pi * (t / frames)))
    bob = 0.55 * np.sin(2.0 * np.pi * 5.0 * (t / fps))
    tail_r = np.column_stack((np.full(frames, 1.5), np.full(frames, 10.0)))
    neck_r = np.column_stack((5.8 - 2.6 * lift, np.full(frames, 10.0)))
    nose_r = np.column_stack((8.8 - 4.4 * lift + bob, np.full(frames, 10.0)))
    c_r, v_r, k_r, b_r = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail_r, neck_xy=neck_r, nose_xy=nose_r,
    )
    res_r = individual_rule_masks(c_r, v_r, fps, keypoints_cm=k_r, boxes_cm=b_r, reference_body_cm=ref, config=cfg)
    assert res_r.masks["rearing"][:, 0].mean() >= 0.50
    assert not res_r.masks["grooming"][:, 0].any()

    # (b) Compact crouched seated grooming with rho_box ~ 0.80 must stay Grooming.
    wash = 0.65 * np.sin(2.0 * np.pi * 4.5 * (t / fps))
    tail_g = np.column_stack((np.full(frames, 10.0), np.full(frames, 10.0)))
    neck_g = np.column_stack((np.full(frames, 12.6), np.full(frames, 10.0)))
    nose_g = np.column_stack((np.full(frames, 13.8) + wash, np.full(frames, 10.0)))
    c_g, v_g, k_g, b_g = _make_mouse_trajectory(
        frames, fps=fps, ref=ref, tail_xy=tail_g, neck_xy=neck_g, nose_xy=nose_g,
    )
    # Provide slightly wider initial frames so P85 box major yields rho_box ~ 0.80 during crouched grooming.
    b_g[:24, 0] = [9.2, 8.8, 16.0, 11.2]
    b_g[24:, 0] = [9.5, 8.8, 14.9, 11.2]
    res_g = individual_rule_masks(c_g, v_g, fps, keypoints_cm=k_g, boxes_cm=b_g, reference_body_cm=ref, config=cfg)
    assert res_g.masks["grooming"][24:, 0].mean() >= 0.60
    assert not res_g.masks["rearing"][24:, 0].any()
