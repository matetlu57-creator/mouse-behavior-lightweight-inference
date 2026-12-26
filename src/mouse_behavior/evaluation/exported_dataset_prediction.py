"""Per-track, pair, and behavior prediction from exported features."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from mouse_behavior.behavior.hierarchy_assembler import assemble_hierarchical_output
from mouse_behavior.behavior.individual_rules import (
    DEFAULT_INDIVIDUAL_CONFIG,
    SUSPENDED_POSTURE_BEHAVIORS,
    individual_rule_masks,
)
from mouse_behavior.evaluation.event_frames import mask_intervals
from mouse_behavior.evaluation.exported_dataset_collective import (
    _directional_walker_in_group,
    _dispersal_scores,
    _finite_quantile,
    _group_episode_scores,
    _group_formation_geometry_support,
    _recent_contact_mask,
    _replace_collective_group_scores_with_features,
    _rolling_drop,
    _windowed_body_speed,
)
from mouse_behavior.evaluation.exported_dataset_models import (
    CANONICAL_BEHAVIORS,
    ExportedFeatures,
    GROUP_BEHAVIORS,
    HeuristicParameters,
    INDIVIDUAL_BEHAVIORS,
)
from mouse_behavior.evaluation.group_heuristic_config import (
    DEFAULT_GROUP_HEURISTIC_CONFIG,
)
from mouse_behavior.evaluation.social_heuristic_config import (
    DEFAULT_SOCIAL_HEURISTIC_CONFIG,
    SocialHeuristicConfig,
)
from mouse_behavior.evaluation.exported_dataset_temporal import (
    _durations_by_column,
    _isolation_cumulative_durations,
    _pair_key,
    _prioritize_attack_over_approach,
    _qualifying_score,
)


def _social_event_role(
    roles: dict[str, np.ndarray], name: str, edge: int, start: int, stop: int,
) -> dict[str, Any]:
    prefix = {"chase": "chasing", "nose_head_contact": "head_contact",
              "nose_tail_contact": "tail_contact"}.get(name, name)
    actor = roles.get(prefix + "_actor")
    target = roles.get(prefix + "_target")
    if actor is None or target is None:
        return {}
    actors = actor[start:stop, edge]
    targets = target[start:stop, edge]
    measured = (actors >= 0) & (targets >= 0)
    pairs = {(int(a), int(b)) for a, b in zip(actors[measured], targets[measured])}
    ambiguous = roles[prefix + "_ambiguous"][start:stop, edge]
    if len(pairs) > 1 or ambiguous.any():
        return {"role_status": "ambiguous"}
    if not pairs:
        return {"role_status": "unknown"}
    aid, tid = next(iter(pairs))
    return {
        "actor_id": aid,
        "target_id": tid,
        "role_status": "event_direction_with_measured_support",
        "role_support_frame_intervals": [(a + start, b + start) for a, b in mask_intervals(measured)],
    }


def _clip_intervals_to_window(
    intervals: Any,
    win_start: int,
    win_end: int,
) -> tuple[tuple[int, int], ...]:
    if not intervals:
        return ()
    out: list[tuple[int, int]] = []
    for a, b in intervals:
        lo = max(int(a), win_start) - win_start
        hi = min(int(b), win_end) - win_start
        if lo < hi:
            out.append((lo, hi))
    return tuple(out)


def _individual_confidence_and_ambiguity(
    behavior: str,
    slot: int,
    track_id: int,
    start: int,
    end: int,
    *,
    valid: np.ndarray,
    diagnostics: dict[str, np.ndarray],
    reference_body_cm: float,
    motion_thresh_cm_s: float,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute [0, 1] physical feature-margin confidence decoupled from duration_s,
    plus same-mouse competing posture/motion ambiguous_alternatives."""
    if end <= start:
        return 0.0, []
    obs_frac = float(valid[start:end, slot].mean())
    ref = max(float(reference_body_cm), 1e-6)
    m_thresh = max(float(motion_thresh_cm_s), 1e-6)
    spd = diagnostics.get("body_speed_cm_s")
    spd_slice = spd[start:end, slot] if spd is not None else np.zeros(end - start)
    finite_spd = spd_slice[np.isfinite(spd_slice)]
    mean_spd = float(np.mean(finite_spd)) if finite_spd.size else 0.0

    raw_rear = diagnostics.get("raw_rearing")
    raw_groom = diagnostics.get("raw_grooming")
    rear_frac = float(raw_rear[start:end, slot].mean()) if raw_rear is not None else 0.0
    groom_frac = float(raw_groom[start:end, slot].mean()) if raw_groom is not None else 0.0
    proj_chg = diagnostics.get("projection_change_cm")
    p_slice = proj_chg[start:end, slot] if proj_chg is not None else np.zeros(end - start)
    finite_p = p_slice[np.isfinite(p_slice)]
    max_p_chg = float(np.max(finite_p)) if finite_p.size else 0.0

    alts: list[dict[str, Any]] = []
    if behavior == "stationary":
        spd_margin = float(np.clip(1.0 - mean_spd / m_thresh, 0.0, 1.0))
        posture_clean = float(np.clip(1.0 - max(rear_frac, groom_frac), 0.0, 1.0))
        margin = 0.65 * spd_margin + 0.35 * posture_clean
        conf = obs_frac * (0.35 + 0.65 * margin)
        if rear_frac >= 0.12 or (max_p_chg >= 0.12 * ref and rear_frac > 0.0):
            alt_c = obs_frac * min(0.85, 0.35 + 0.60 * max(rear_frac, min(1.0, max_p_chg / (0.25 * ref))))
            alts.append({"canonical_behavior": "rearing", "mouse_ids": [track_id], "confidence": round(alt_c, 6)})
        if groom_frac >= 0.12:
            alt_c = obs_frac * min(0.85, 0.35 + 0.60 * groom_frac)
            alts.append({"canonical_behavior": "grooming", "mouse_ids": [track_id], "confidence": round(alt_c, 6)})
    elif behavior == "moving":
        spd_margin = float(np.clip((mean_spd - m_thresh) / (2.0 * m_thresh), 0.0, 1.0))
        conf = obs_frac * (0.40 + 0.60 * spd_margin)
        if spd_margin <= 0.15:
            alts.append({"canonical_behavior": "stationary", "mouse_ids": [track_id], "confidence": round(obs_frac * 0.42, 6)})
    elif behavior == "grooming":
        nose_spd = diagnostics.get("grooming_sustained_nose_speed_cm_s")
        ns = nose_spd[start:end, slot] if nose_spd is not None else np.zeros(end - start)
        fns = ns[np.isfinite(ns)]
        mean_ns = float(np.mean(fns)) if fns.size else 0.0
        ns_gate = 0.50 * ref
        ns_margin = float(np.clip((mean_ns - ns_gate) / max(ns_gate, 1e-6), 0.0, 1.0))
        back_m = diagnostics.get("grooming_back")
        if back_m is not None and bool(back_m[start:end, slot].any()):
            ns_margin = max(ns_margin, 0.65)
        margin = 0.55 * ns_margin + 0.45 * float(np.clip(groom_frac, 0.0, 1.0))
        conf = obs_frac * (0.35 + 0.65 * margin)
        if margin <= 0.45 and mean_spd <= m_thresh:
            alts.append({"canonical_behavior": "stationary", "mouse_ids": [track_id], "confidence": round(obs_frac * (0.68 - 0.35 * margin), 6)})
        if rear_frac >= 0.18:
            alts.append({"canonical_behavior": "rearing", "mouse_ids": [track_id], "confidence": round(obs_frac * (0.35 + 0.55 * rear_frac), 6)})
    else:  # rearing
        p_gate = 0.13 * ref
        p_margin = float(np.clip((max_p_chg - p_gate) / max(0.20 * ref, 1e-6), 0.0, 1.0))
        rho = diagnostics.get("rho_box")
        r_slice = rho[start:end, slot] if rho is not None else np.full(end - start, np.nan)
        fr = r_slice[np.isfinite(r_slice)]
        shrink_m = float(np.clip((0.85 - float(np.min(fr))) / 0.25, 0.0, 1.0)) if fr.size else 0.45
        margin = 0.45 * p_margin + 0.30 * shrink_m + 0.25 * float(np.clip(rear_frac, 0.0, 1.0))
        conf = obs_frac * (0.35 + 0.65 * margin)
        if margin <= 0.48 and mean_spd <= m_thresh:
            alts.append({"canonical_behavior": "stationary", "mouse_ids": [track_id], "confidence": round(obs_frac * (0.72 - 0.40 * margin), 6)})
        if groom_frac >= 0.18:
            alts.append({"canonical_behavior": "grooming", "mouse_ids": [track_id], "confidence": round(obs_frac * (0.35 + 0.55 * groom_frac), 6)})
    return float(np.clip(conf, 0.0, 1.0)), alts


def _social_confidence_and_ambiguity(
    behavior: str,
    pair_index: int,
    pair_ids: list[int],
    start: int,
    end: int,
    *,
    features: ExportedFeatures,
    pair_members_observed: np.ndarray,
    social_config: SocialHeuristicConfig,
    pair_vals: dict[str, float],
) -> tuple[float, list[dict[str, Any]]]:
    if end <= start:
        return 0.0, []
    obs_frac = float(pair_members_observed[start:end, pair_index].mean())
    li = int(features.pair_i[pair_index])
    ri = int(features.pair_j[pair_index])
    d_slice = features.pair_distance_cm[start:end, pair_index]
    fd = d_slice[np.isfinite(d_slice)]
    mean_d = float(np.mean(fd)) if fd.size else 10.0
    sp_max = np.maximum(features.speed_cm_s[start:end, li], features.speed_cm_s[start:end, ri])
    fsp = sp_max[np.isfinite(sp_max)]
    peak_sp = float(np.percentile(fsp, 85)) if fsp.size else 0.0

    if behavior == "attack":
        sp_gate = max(float(social_config.vel_attack_min_cm_s), 1e-6)
        margin = float(np.clip((peak_sp - 0.7 * sp_gate) / (1.5 * sp_gate), 0.0, 1.0))
    elif behavior == "chase":
        sp_gate = max(float(social_config.vel_chasing_min_cm_s), 1e-6)
        margin = float(np.clip((peak_sp - 0.7 * sp_gate) / (1.3 * sp_gate), 0.0, 1.0))
    elif behavior in ("nose_head_contact", "head_contact"):
        nh = features.pair_nose_head_cm[start:end, pair_index]
        fnh = nh[np.isfinite(nh)]
        c_gate = max(float(social_config.dist_nose_head_contact_max_cm), 1e-6)
        min_nh = float(np.percentile(fnh, 25)) if fnh.size else c_gate
        margin = float(np.clip(1.0 - min_nh / c_gate, 0.0, 1.0))
    elif behavior in ("nose_tail_contact", "tail_contact"):
        nt = features.pair_nose_tail_cm[start:end, pair_index]
        fnt = nt[np.isfinite(nt)]
        c_gate = max(float(social_config.dist_nose_tail_contact_max_cm), 1e-6)
        min_nt = float(np.percentile(fnt, 25)) if fnt.size else c_gate
        margin = float(np.clip(1.0 - min_nt / c_gate, 0.0, 1.0))
    elif behavior == "approach":
        drop = (float(fd[0] - np.min(fd)) if fd.size >= 2 else 0.0)
        margin = float(np.clip(drop / 8.0, 0.0, 1.0))
    else:  # together
        t_gate = max(float(social_config.dist_together_max_cm), 1e-6)
        margin = float(np.clip(1.0 - mean_d / (1.25 * t_gate), 0.0, 1.0))

    conf = float(np.clip(obs_frac * (0.40 + 0.60 * margin), 0.0, 1.0))
    alts: list[dict[str, Any]] = []
    for other_beh, other_score in pair_vals.items():
        if other_beh == behavior or float(other_score) <= 0.0:
            continue
        alt_c = float(np.clip(conf - 0.08, 0.25, 0.88))
        alts.append({"canonical_behavior": other_beh, "mouse_ids": list(pair_ids), "confidence": round(alt_c, 6)})
    return conf, alts


def predict_features(
    features: ExportedFeatures,
    parameters: HeuristicParameters,
    *,
    temporal_only: bool = False,
    social_config: SocialHeuristicConfig = DEFAULT_SOCIAL_HEURISTIC_CONFIG,
    enable_posture_screen: bool = False,
    eval_window: tuple[int, int] | None = None,
    arena_bounds_cm: tuple[float, float, float, float] | None = None,
    group_backend: str = "heuristic",
    group_model_dir: str | None = None,
    group_device: str = "auto",
    group_use_id_recovery: bool = False,
) -> dict[str, Any]:
    """Infer behavior evidence for every visible ID without consulting annotations.

    Identity scores are used for single-mouse and group-membership behaviors.
    Pair scores are keyed by the exact unordered visual-ID pair.  Keeping those
    scores separate prevents a behavior performed by unrelated mice elsewhere
    in the clip from being credited to the annotated target IDs later.
    """

    fps = features.fps
    valid = features.valid
    motion_valid = features.motion_valid if features.motion_valid is not None else valid
    speed = features.speed_cm_s
    group_speed = _windowed_body_speed(features, parameters.group_motion_window_s)
    pair_distance = features.pair_distance_cm
    pair_valid = np.isfinite(pair_distance)
    track_ids = [int(value) for value in features.track_ids.tolist()]
    identity_scores: dict[str, dict[str, float]] = {
        str(track_id): {behavior: 0.0 for behavior in (*INDIVIDUAL_BEHAVIORS, *GROUP_BEHAVIORS)}
        for track_id in track_ids
    }
    pair_scores: dict[str, dict[str, float]] = {}
    # [SUSPENDED-STEP3 2026-10-04] dual-label credit removed: Together now allows contact without interaction
    # pair_compatible_labels: dict[str, list[str]] = {}
    group_events: list[dict[str, Any]] = []
    core_mode = parameters.group_core_candidate_mode > 0.0

    individual_config = replace(
        DEFAULT_INDIVIDUAL_CONFIG,
        motion_speed_threshold_cm_s=parameters.individual_motion_speed_threshold_cm_s,
        static_min_duration_s=parameters.stationary_min_duration_s,
        moving_min_duration_s=parameters.moving_min_duration_s,
        static_max_radius_cm=parameters.stationary_max_center_radius_cm,
        static_transient_max_s=parameters.stationary_transient_max_duration_s,
        static_transient_max_displacement_cm=parameters.stationary_transient_max_displacement_cm,
        moving_pause_max_s=parameters.moving_stop_gap_s,
        enable_posture_screen=enable_posture_screen,
    )
    individual = individual_rule_masks(
        features.centers_cm, valid, fps,
        keypoints_cm=features.collective_keypoints_cm,
        boxes_cm=features.collective_boxes_cm if enable_posture_screen else None,
        reference_body_cm=features.reference_body_cm,
        config=individual_config,
        arena_bounds_cm=arena_bounds_cm,
    )
    win_s = 0
    win_e = int(len(valid))
    if eval_window is not None:
        win_s, win_e = int(eval_window[0]), int(eval_window[1])
        if not (0 <= win_s < win_e <= len(valid)):
            raise ValueError(f"eval_window {(win_s, win_e)} out of bounds for {len(valid)} frames")
    use_eval_crop = (win_s != 0) or (win_e != len(valid))
    moving = individual.masks['moving']
    for behavior, mask in individual.masks.items():
        if behavior in SUSPENDED_POSTURE_BEHAVIORS and not enable_posture_screen:
            continue
        scored_mask = mask[win_s:win_e] if use_eval_crop else mask
        durations = _durations_by_column(scored_mask, fps)
        minimum = getattr(individual_config, {
            'stationary': 'static_min_duration_s',
            'moving': 'moving_min_duration_s',
            'grooming': 'grooming_min_duration_s',
            'rearing': 'rearing_min_duration_s',
        }[behavior])
        for slot, track_id in enumerate(track_ids):
            identity_scores[str(track_id)][behavior] = _qualifying_score(durations[slot], minimum, fps)

    # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：Together 速度门删除，pair_*_speed 不再使用。
    # pair_left_speed = speed[:, features.pair_i]
    # pair_right_speed = speed[:, features.pair_j]
    pair_members_observed = valid[:, features.pair_i] & valid[:, features.pair_j]
    # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：宽度比例 cutoff 由中心/鼻-鼻边规则取代。
    # huddle_distance = _huddle_pair_distance_cm(features, parameters)
    # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：Together 掩码移至 attack/chasing 之后（需要 interaction 证据）。
    # qualifying_together = _qualified_bout_mask(
        # together, max(1, int(np.ceil(parameters.together_min_duration_s * fps)))
    # )

    # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：Approach 度量 = 接近鼠鼻头到被接近鼠最近关键点；起点≥5 cm、
    # 终点>2 cm（接触截断）、actor 速度>3 cm/s、closing≥2 cm/s。
    # [STEP6 2026-10-05] Approach: 旧 center-distance 掩码（已废弃，按要求保留注释）：
    # distance_drop = np.zeros_like(pair_distance, dtype=float)
    # for pair in range(pair_distance.shape[1]):
    #     distance_drop[:, pair] = _rolling_drop(pair_distance[:, pair], window)
    # approach = pair_valid & (pair_distance < parameters.approach_terminal_distance_cm)
    # approach &= distance_drop >= parameters.approach_min_distance_drop_cm
    # approach &= features.pair_closing_speed_cm_s >= parameters.approach_min_closing_speed_cm_s
    # approach_durations = _durations_by_column(approach, fps)
    nn_ltr = features.pair_nose_nearest_left_to_right_cm
    nn_rtl = features.pair_nose_nearest_right_to_left_cm
    if nn_ltr is None or nn_rtl is None:
        nn_ltr = nn_rtl = pair_distance
    nn_ltr = np.where(np.isfinite(nn_ltr), nn_ltr, np.inf)
    nn_rtl = np.where(np.isfinite(nn_rtl), nn_rtl, np.inf)
    nose_nearest = np.minimum(nn_ltr, nn_rtl)
    actor_is_left = nn_ltr <= nn_rtl
    approach_actor_speed = np.where(
        actor_is_left, speed[:, features.pair_i], speed[:, features.pair_j]
    )
    window = max(int(round(parameters.approach_window_s * fps)), 1)
    window_seconds = window / max(fps, 1e-6)
    nose_drop = np.zeros_like(nose_nearest, dtype=float)
    for pair in range(nose_nearest.shape[1]):
        column = np.where(np.isfinite(nose_nearest[:, pair]), nose_nearest[:, pair], np.inf)
        nose_drop[:, pair] = _rolling_drop(column, window)
    approach = pair_valid & np.isfinite(nose_nearest)
    # [STEP6 2026-10-05] Approach: 接触截断阈值按规范用 approach_terminal_distance_cm（默认 2.0；yaml 键 approach_min_end_distance_cm 同义）。
    approach &= nose_nearest > parameters.approach_terminal_distance_cm
    approach &= approach_actor_speed > parameters.approach_min_actor_speed_cm_s
    approach &= nose_drop / max(window_seconds, 1e-6) >= parameters.approach_min_closing_speed_cm_s
    approach_durations = np.zeros(pair_distance.shape[1], dtype=float)
    qualifying_approach = np.zeros_like(approach) if temporal_only else None
    for pair in range(pair_distance.shape[1]):
        column = approach[:, pair]
        padded = np.r_[False, column, False].astype(np.int8)
        changes = np.diff(padded)
        best = 0.0
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            if nose_nearest[start, pair] >= parameters.approach_min_start_distance_cm:
                best = max(best, (end - start) / max(fps, 1e-6))
                if qualifying_approach is not None:
                    qualifying_approach[start:end, pair] = True
        approach_durations[pair] = best

    contact = pair_valid & (
        (features.pair_nose_head_cm < parameters.contact_distance_cm)
        | (features.pair_nose_tail_cm < parameters.contact_distance_cm)
    )
    # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：轻度攻击=攻击下限：速度门 OR 鼻加速度门。
    attack_intensity = (
        np.maximum(speed[:, features.pair_i], speed[:, features.pair_j])
        >= parameters.attack_min_speed_cm_s
    )
    if features.nose_acceleration_cm_s2 is not None:
        attack_intensity = attack_intensity | (
            np.maximum(
                features.nose_acceleration_cm_s2[:, features.pair_i],
                features.nose_acceleration_cm_s2[:, features.pair_j],
            )
            >= parameters.attack_mild_nose_accel_cm_s2
        )
    attack = contact & attack_intensity & (
        motion_valid[:, features.pair_i] | motion_valid[:, features.pair_j]
    )
    attack_durations = _durations_by_column(attack, fps)
    head_contact = pair_valid & (features.pair_nose_head_cm < parameters.contact_distance_cm)
    tail_contact = pair_valid & (features.pair_nose_tail_cm < parameters.contact_distance_cm)
    # qualified_head_contact = head_contact
    # qualified_tail_contact = tail_contact
    nose_head_cumulative = np.sum(head_contact, axis=0, dtype=np.int64) / max(fps, 1e-6)
    nose_tail_cumulative = np.sum(tail_contact, axis=0, dtype=np.int64) / max(fps, 1e-6)
    for directed, name in (
        (
            (
                features.pair_nose_head_left_to_right_cm,
                features.pair_nose_head_right_to_left_cm,
            ),
            "head",
        ),
        (
            (
                features.pair_nose_tail_left_to_right_cm,
                features.pair_nose_tail_right_to_left_cm,
            ),
            "tail",
        ),
    ):
        if directed[0] is None or directed[1] is None:
            continue
        left_contact = pair_valid & (directed[0] < parameters.contact_distance_cm)
        right_contact = pair_valid & (directed[1] < parameters.contact_distance_cm)
        left_seconds = np.sum(left_contact, axis=0) / fps
        right_seconds = np.sum(right_contact, axis=0) / fps
        qualifying = (
            left_contact
            & (left_seconds[None, :] + 1e-12 >= parameters.contact_min_cumulative_seconds)
        ) | (
            right_contact
            & (right_seconds[None, :] + 1e-12 >= parameters.contact_min_cumulative_seconds)
        )
        if name == "head":
            nose_head_cumulative = np.maximum(left_seconds, right_seconds)
            # qualified_head_contact = qualifying
        else:
            nose_tail_cumulative = np.maximum(left_seconds, right_seconds)
            # qualified_tail_contact = qualifying
    no_contact_frames = max(1, int(np.ceil(parameters.pair_no_contact_seconds * fps)))
    chased = (
        pair_valid
        & (pair_distance >= parameters.contact_distance_cm)
        & (pair_distance <= parameters.chase_max_distance_cm)
        & (features.pair_direction_similarity >= parameters.chase_min_direction_similarity)
        & (speed[:, features.pair_i] >= parameters.chase_min_speed_cm_s)
        & (speed[:, features.pair_j] >= parameters.chase_min_speed_cm_s)
    )
    # walking_pair = walking[:, features.pair_i] & walking[:, features.pair_j]
    # [SUSPENDED-STEP3 2026-10-04] Following/Avoiding 暂停（用户决策），保留待恢复
    # aligned_follow = (
    #     pair_valid
    #     & (pair_distance >= parameters.following_min_distance_cm)
    #     & (pair_distance <= parameters.following_max_distance_cm)
    #     & (features.pair_direction_similarity >= parameters.following_min_direction_similarity)
    #     & walking_pair
    # )
    contact_or_dropout = contact | ~pair_valid
    no_contact = np.zeros_like(pair_valid)
    for pair in range(pair_distance.shape[1]):
        clean = ~contact_or_dropout[:, pair]
        padded = np.r_[False, clean, False].astype(np.int8)
        changes = np.diff(padded)
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        for start, end in zip(starts, ends):
            if end - start >= no_contact_frames:
                no_contact[start:end, pair] = True
    # Brief nose touches are intentionally not elevated to separate contact
    # events; Chasing requires at least one clean 0.5 s interval.
    # [SUSPENDED-STEP3 2026-10-04] Following/Avoiding 暂停（用户决策），保留待恢复
    # following = aligned_follow & no_contact
    # [STEP6 2026-10-05] Chasing: chasing = chased & no_contact 保持（逐帧零接触即全程零接触）。
    chasing = chased & no_contact
    # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：仅桥接真 dropout（间隔帧全部 pair 不可见）且 ≤ chase_fill_gap_s。
    chase_bridge = max(1, int(round(parameters.chase_fill_gap_s * fps)))
    for pair in range(chasing.shape[1]):
        column = chasing[:, pair].copy()
        dropout = ~pair_valid[:, pair]
        padded = np.r_[False, column, False].astype(np.int8)
        changes = np.diff(padded)
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        for left_end, right_start in zip(ends[:-1], starts[1:]):
            if right_start - left_end <= chase_bridge and dropout[left_end:right_start].all():
                column[left_end:right_start] = True
        chasing[:, pair] = column
    chasing_durations = _durations_by_column(chasing, fps)
    # following_durations = _durations_by_column(following, fps)
    # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：Together = [3,6] cm 带、≥1 s、无速度门；接触帧容忍、互动帧排除。
    # [STEP6 2026-10-05] Together: 帧掩码 = pair_valid & 双鼠可见 & (center ≤ together_max_distance_cm)
    # & ((center ≥ together_min_distance_cm) | ~interaction)；interaction = attack帧 | chasing帧——
    # [3,6] cm 带无条件 Together，<3 cm 接触区仅在非互动帧计入（接触允许、互动不允许）；速度门全部删除。
    interaction = attack | chasing
    # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：用户规则"不能有互动"→ interaction 帧硬排除；接触帧(d<2)容忍。
    together = (
        pair_valid
        & pair_members_observed
        & (pair_distance <= parameters.together_max_distance_cm)
        & (
            (pair_distance >= parameters.together_min_distance_cm)
            | (pair_distance < parameters.contact_distance_cm)
        )
        & ~interaction
    )
    together_durations = _durations_by_column(together, fps)
    directed_roles: dict[str, np.ndarray] = {}
    if parameters.confirmed_rules_v1 > 0:
        from .confirmed_rules import pair_rule_masks
        role_options = {} if temporal_only else {
            "roles": directed_roles, "include_all_directed_roles": True,
        }
        masks = pair_rule_masks(features, parameters, social_config, **role_options)
        approach, attack = masks["approach"], masks["attack"]
        chasing, together = masks["chasing"], masks["together"]
        head_contact, tail_contact = masks["head_contact"], masks["tail_contact"]
        qualifying_approach = approach
        approach_durations = _durations_by_column(approach, fps)
        attack_durations = _durations_by_column(attack, fps)
        chasing_durations = (
            np.count_nonzero(chasing, axis=0).astype(float) / max(fps, 1e-9)
            if parameters.confirmed_rules_v1 > 0
            else _durations_by_column(chasing, fps)
        )
        together_durations = _durations_by_column(together, fps)
        nose_head_cumulative = masks["head_contact_seconds"]
        nose_tail_cumulative = masks["tail_contact_seconds"]
    if temporal_only:
        # Initial screening needs boundaries, not clip-wide ranking. These
        # masks reuse the predictor's exact geometry and preserve visual IDs.
        # Return before score recovery/boosts so nonbehavior lead-ins cannot
        # borrow a contact or attack label from a later frame.
        return {
            "track_ids": track_ids,
            "pair_ids": [tuple(sorted((track_ids[int(i)], track_ids[int(j)])))
                         for i, j in zip(features.pair_i, features.pair_j)],
            "individual_masks": individual.masks,
            "individual_diagnostics": individual.diagnostics,
            "pair_masks": {"approach": qualifying_approach, "approach_raw": approach,
                           "attack": attack, "chasing": (chasing if parameters.confirmed_rules_v1 > 0
                                                          else chasing & ~contact & pair_valid),
                           "together": together, "contact": contact,
                           "nose_head_contact": head_contact, "nose_tail_contact": tail_contact},
        }
    # Avoiding is a response after a prior close approach followed by sustained
    # opening distance and a fast change in the pair's relative motion.
    # opening = pair_valid & (
        # features.pair_closing_speed_cm_s <= -parameters.approach_min_closing_speed_cm_s
    # )
    # opening &= -distance_drop >= parameters.avoiding_min_distance_increase_cm
    # avoid_scores = np.zeros(pair_distance.shape[1], dtype=float)
    for pair_index, (left_slot, right_slot) in enumerate(zip(features.pair_i, features.pair_j)):
        key = _pair_key(track_ids[int(left_slot)], track_ids[int(right_slot)])
        attack_score = _qualifying_score(
            attack_durations[pair_index],
            (social_config.attack_min_duration_s
             if parameters.confirmed_rules_v1 > 0
             else parameters.pair_min_duration_s),
            fps,
        )
        if attack_score <= 0.0 and parameters.confirmed_rules_v1 <= 0:
            contact_frames = np.flatnonzero(attack[:, pair_index])
            endpoint = pair_valid[:, pair_index] & (
                pair_distance[:, pair_index] <= parameters.attack_endpoint_distance_cm
            )
            endpoint_frames = np.flatnonzero(endpoint)
            if contact_frames.size and endpoint_frames.size:
                last_contact = int(contact_frames[-1])
                # Recovery is valid only if this exact visual-ID pair was
                # genuinely unobserved and the first re-observation is nearby.
                # A continuously visible non-contact interval cannot be used
                # to manufacture an attack from an old contact sample.
                later_endpoint = endpoint_frames[endpoint_frames > last_contact]
                if later_endpoint.size:
                    first_reacquired = int(later_endpoint[0])
                    missing_frames = first_reacquired - last_contact - 1
                    gap_seconds = missing_frames / max(fps, 1e-6)
                    missing_pair = not np.all(
                        pair_valid[last_contact + 1 : first_reacquired, pair_index]
                    )
                    if (
                        missing_frames > 0
                        and missing_pair
                        and gap_seconds <= parameters.attack_reacquisition_max_gap_s
                        and pair_distance[first_reacquired, pair_index]
                        <= parameters.attack_endpoint_distance_cm
                    ):
                        attack_score = max(
                            attack_score,
                            (first_reacquired - int(contact_frames[0]) + 1) / max(fps, 1e-6),
                        )
        values = {
            "approach": _qualifying_score(
                approach_durations[pair_index],
                (social_config.approach_min_duration_s
                 if parameters.confirmed_rules_v1 > 0
                 else parameters.pair_min_duration_s),
                fps,
                strict=(parameters.confirmed_rules_v1 > 0),
            ),
            "attack": attack_score,
            "nose_head_contact": _qualifying_score(
                nose_head_cumulative[pair_index], parameters.contact_min_cumulative_seconds, fps
            ),
            "nose_tail_contact": _qualifying_score(
                nose_tail_cumulative[pair_index], parameters.contact_min_cumulative_seconds, fps
            ),
            "together": _qualifying_score(
                together_durations[pair_index],
                (social_config.together_min_duration_s
                 if parameters.confirmed_rules_v1 > 0
                 else parameters.together_min_duration_s),
                fps,
            ),
            "chase": _qualifying_score(
                chasing_durations[pair_index],
                (social_config.chasing_min_duration_s
                 if parameters.confirmed_rules_v1 > 0
                 else parameters.chase_min_duration_s),
                fps,
            ),
            # [SUSPENDED-STEP3 2026-10-04] Following/Avoiding 暂停（用户决策），保留待恢复
            # "following": _qualifying_score(
            #     following_durations[pair_index], parameters.following_min_duration_s, fps
            # ),
        }
        # [STEP6 2026-10-05] Together: recovery 块 mean_speed 条件删除（启用门不再要求 together_mean_max_speed_cm_s），距离条件保留。
        if (
            values["together"] <= 0.0
            and parameters.confirmed_rules_v1 <= 0
            and values["nose_head_contact"] <= 0.0
            and values["nose_tail_contact"] <= 0.0
            and parameters.together_initial_max_distance_cm > 0.0
            and parameters.together_median_max_distance_cm > 0.0
        ):
            # A low-motion pair may pause and move briefly, splitting the
            # framewise Together bout. Summarize only a pair observed near the
            # clip start so an arriving Approach is not promoted to Together.
            observed = pair_valid[:, pair_index] & pair_members_observed[:, pair_index]
            distances = pair_distance[observed, pair_index]
            if (
                len(distances) > 0
                and len(distances) / fps >= parameters.together_min_observed_seconds
                and np.flatnonzero(observed)[0] <= max(1, int(0.3 * len(observed)))
            ):
                beginning = max(1, int(np.ceil(0.2 * len(distances))))
                # [STEP6 2026-10-05] Together: recovery 块 mean_speed 条件删除，距离条件保留。
                # speeds = np.column_stack(
                #     (
                #         np.where(motion_valid[:, left_slot], speed[:, left_slot], np.nan),
                #         np.where(motion_valid[:, right_slot], speed[:, right_slot], np.nan),
                #     )
                # )[observed]
                # mean_speed = _safe_mean(speeds)
                if (
                    np.median(distances[:beginning])
                    <= parameters.together_initial_max_distance_cm
                    and np.median(distances) <= parameters.together_median_max_distance_cm
                    and (
                        parameters.together_max_distance_std_cm <= 0.0
                        or np.std(distances) <= parameters.together_max_distance_std_cm
                    )
                ):
                    values["together"] = min(len(distances) / fps, 1.5)
        if (
            parameters.attack_contact_score_multiplier > 1.0
            and parameters.confirmed_rules_v1 <= 0
            and features.nose_speed_cm_s is not None
            and features.nose_acceleration_cm_s2 is not None
        ):
            directed_contact = (
                features.pair_nose_head_left_to_right_cm,
                features.pair_nose_head_right_to_left_cm,
                features.pair_nose_tail_left_to_right_cm,
                features.pair_nose_tail_right_to_left_cm,
            )
            if all(value is not None for value in directed_contact):
                head_ltr, head_rtl, tail_ltr, tail_rtl = directed_contact
                contacting_sides = (
                    (
                        int(left_slot),
                        pair_valid[:, pair_index]
                        & (
                            (head_ltr[:, pair_index] < parameters.contact_distance_cm)
                            | (tail_ltr[:, pair_index] < parameters.contact_distance_cm)
                        ),
                    ),
                    (
                        int(right_slot),
                        pair_valid[:, pair_index]
                        & (
                            (head_rtl[:, pair_index] < parameters.contact_distance_cm)
                            | (tail_rtl[:, pair_index] < parameters.contact_distance_cm)
                        ),
                    ),
                )
            else:
                # Older feature caches lack direction-specific contact points;
                # retain their pair-level fallback for backward compatibility.
                contacting_sides = (
                    (int(left_slot), contact[:, pair_index]),
                    (int(right_slot), contact[:, pair_index]),
                )

            for contacting_slot, side_contact in contacting_sides:
                if not np.any(side_contact):
                    continue
                after_side_contact = _recent_contact_mask(
                    side_contact,
                    int(np.ceil(parameters.attack_contact_post_window_s * fps)),
                )
                if (
                    _finite_quantile(
                        features.nose_speed_cm_s[after_side_contact, contacting_slot], 0.9
                    )
                    >= parameters.attack_contact_nose_min_speed_cm_s
                    and _finite_quantile(
                        features.nose_acceleration_cm_s2[
                            after_side_contact, contacting_slot
                        ],
                        0.9,
                    )
                    >= parameters.attack_contact_nose_min_acceleration_cm_s2
                    and _finite_quantile(speed[after_side_contact, contacting_slot], 0.9)
                    >= parameters.attack_contact_body_min_speed_cm_s
                ):
                    # Attack may contain only brief contact, unlike standalone
                    # nose-contact labels which require 0.5 s cumulative contact.
                    # Use the contacting mouse's raw contact frames, then demand
                    # strong post-contact nose-point kinematics.
                    contact_seconds = np.count_nonzero(side_contact) / max(fps, 1e-6)
                    contact_score = max(contact_seconds, 1.0 / max(fps, 1e-6))
                    values["attack"] = max(
                        values["attack"],
                        contact_score * parameters.attack_contact_score_multiplier,
                    )
        # [SUSPENDED-STEP3 2026-10-04] Following/Avoiding 暂停（用户决策），保留待恢复
        # near_before = np.flatnonzero(
        #     pair_valid[: max(0, len(pair_distance) - 1), pair_index]
        #     & (
        #         pair_distance[: max(0, len(pair_distance) - 1), pair_index]
        #         <= parameters.approach_terminal_distance_cm
        #     )
        # )
        # if near_before.size:
        #     first_near = int(near_before[0])
        #     fast_escape = (
        #         np.maximum(speed[:, left_slot], speed[:, right_slot])
        #         >= parameters.walking_min_speed_cm_s
        #     )
        #     subsequent_opening = opening[first_near:, pair_index] & fast_escape[first_near:]
        #     avoid_duration = _longest_run(subsequent_opening) / max(fps, 1e-6)
        #     avoid_scores[pair_index] = _qualifying_score(
        #         avoid_duration, parameters.avoiding_min_duration_s, fps
        #     )
        # values["avoidance"] = float(avoid_scores[pair_index])
        _prioritize_attack_over_approach(values, parameters.attack_vs_approach_multiplier)
        # [SUSPENDED-STEP3 2026-10-04] dual-label credit removed: Together now allows contact without interaction
        # for contact_name, contact_mask in (
        #     ("nose_head_contact", qualified_head_contact),
        #     ("nose_tail_contact", qualified_tail_contact),
        # ):
        #     overlap_s = (
        #         np.count_nonzero(contact_mask[:, pair_index] & qualifying_together[:, pair_index])
        #         / max(fps, 1e-6)
        #     )
        #     if (
        #         values["together"] > 0.0
        #         and values[contact_name] > 0.0
        #         and overlap_s + 1e-12 >= parameters.contact_min_cumulative_seconds
        #     ):
        #         pair_compatible_labels.setdefault(key, ["together"]).append(contact_name)
        # if len(pair_compatible_labels.get(key, ())) > 2:
        #     pair_compatible_labels.pop(key)
        if any(score > 0.0 for score in values.values()):
            pair_scores[key] = values

    valid_count = valid.sum(axis=1)
    # [STEP6 2026-10-05] Huddling: 边规则 = (pair_nose_distance_cm ≤ huddle_nose_distance_cm) | (center ≤ huddle_distance_cm)；删除全部速度门；nose 字段缺失时退化为仅中心距离。
    nose_pair = features.pair_nose_distance_cm
    if nose_pair is None:
        nose_pair = np.full_like(pair_distance, np.inf)
    nose_pair = np.where(np.isfinite(nose_pair), nose_pair, np.inf)
    huddle_pairs = (
        pair_valid
        & pair_members_observed
        & (
            (pair_distance <= parameters.huddle_distance_cm)
            | (nose_pair <= parameters.huddle_nose_distance_cm)
        )
    )
    huddle_groups = _group_episode_scores(
        huddle_pairs,
        features.pair_i,
        features.pair_j,
        track_ids,
        fps=fps,
        minimum_seconds=parameters.huddle_min_duration_s,
        max_gap_seconds=parameters.huddle_max_gap_s,
        min_member_support_fraction=parameters.huddle_min_member_support_fraction,
        emit_core_candidates=core_mode,
        event_behavior="huddle",
        event_output=group_events if core_mode else None,
    )
    # Huddling is a resting state, not a moving formation followed by a pause.
    # Inspect spatial connectivity independently of the speed-gated huddle mask
    # so motion at the start of the close-group episode cannot be averaged away.
    track_slot = {track_id: slot for slot, track_id in enumerate(track_ids)}
    for key in tuple(huddle_groups):
        member_slots = tuple(track_slot[int(value)] for value in key.split(","))
        internal_edges = np.isin(features.pair_i, member_slots) & np.isin(
            features.pair_j, member_slots
        )
        # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：Huddling  onset 速度门删除（用户决策：扎堆不要求速度条件）。
        episodes = [
            event for event in group_events
            if event["behavior"] == "huddle"
            and ",".join(map(str, event["member_ids"])) == key
        ] if core_mode else []
        qualifying = episodes
        accepted = bool(episodes) if core_mode else True
        if not accepted:
            huddle_groups.pop(key)
        elif core_mode:
            huddle_groups[key] = max(float(event["score"]) for event in qualifying)
            group_events[:] = [
                event for event in group_events
                if event["behavior"] != "huddle"
                or ",".join(map(str, event["member_ids"])) != key
                or event in qualifying
            ]
    if core_mode:
        group_events[:] = [
            event for event in group_events
            if event["behavior"] != "huddle"
            or ",".join(map(str, event["member_ids"])) in huddle_groups
        ]

    isolation_distance = (np.isfinite(features.nearest_distance_cm)
                          & (features.nearest_distance_cm > parameters.isolation_distance_cm))
    isolated = valid & (valid_count >= 2)[:, None] & isolation_distance
    if parameters.confirmed_rules_v1 > 0:
        # Isolation describes the target's spatial relation for the annotated
        # event. Unknown frames do not count either way, but one observed
        # nearest-neighbour distance below the fitted minimum contradicts Isolation
        # for that target in this clip. Individual actions do not change it.
        comparison_observed = (
            valid
            & (valid_count >= 2)[:, None]
            & np.isfinite(features.nearest_distance_cm)
        )
        observed_near = comparison_observed & ~isolation_distance
        target_contradicted = observed_near.any(axis=0)
        isolated[:, target_contradicted] = False
    isolation_unknown = ~valid | (valid_count < 2)[:, None]
    isolation_durations = _isolation_cumulative_durations(
        isolated, isolation_unknown, fps, parameters.isolation_max_gap_s
    )

    cluster_window = max(int(round(parameters.clustering_window_s * fps)), 1)
    cluster_pairs = pair_valid & (pair_distance < parameters.clustering_max_distance_cm)
    # # [STEP6 2026-10-05] 社交/群体参数按文档 v4 + 用户覆盖落地：到达扎堆状态即结束 clustering（逐对以 huddle run 起点截断）。
    huddle_min_frames = max(1, int(round(parameters.huddle_min_duration_s * fps)))
    for pair in range(cluster_pairs.shape[1]):
        hcol = huddle_pairs[:, pair]
        if not np.any(hcol):
            continue
        padded = np.r_[False, hcol, False].astype(np.int8)
        changes = np.diff(padded)
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            if end - start >= huddle_min_frames:
                cluster_pairs[start:, pair] = False
                break
    cluster_drop = np.zeros_like(features.nearest_distance_cm, dtype=float)
    for slot in range(cluster_drop.shape[1]):
        cluster_drop[:, slot] = _rolling_drop(
            np.asarray(features.nearest_distance_cm[:, slot], dtype=float), cluster_window
        )
    initial_neighbor_distance = np.full_like(features.nearest_distance_cm, np.inf)
    if cluster_window < len(features.nearest_distance_cm):
        initial_neighbor_distance[cluster_window:] = features.nearest_distance_cm[:-cluster_window]
    formation_evidence = (
        np.isfinite(initial_neighbor_distance)
        & (initial_neighbor_distance <= parameters.clustering_initial_max_distance_cm)
        & (cluster_drop >= parameters.clustering_min_nearest_neighbor_drop_cm)
        & np.isfinite(group_speed)
        & (group_speed >= parameters.clustering_min_mean_speed_cm_s)
    )
    min_clustering_seconds = max(
        parameters.clustering_min_duration_s,
        DEFAULT_GROUP_HEURISTIC_CONFIG.clustering_final_stability_s,
    )
    strict_clustering = parameters.clustering_min_duration_s > 0.0
    cluster_groups = _group_episode_scores(
        cluster_pairs,
        features.pair_i,
        features.pair_j,
        track_ids,
        fps=fps,
        minimum_seconds=min_clustering_seconds,
        strict_duration=strict_clustering,
        nearest_drop_cm=cluster_drop,
        min_nearest_drop_cm=parameters.clustering_min_nearest_neighbor_drop_cm,
        max_gap_seconds=parameters.clustering_max_gap_s,
        score_multiplier=parameters.clustering_formation_score_bonus,
        formation_evidence=formation_evidence,
        min_formation_member_fraction=parameters.clustering_min_moving_member_fraction,
        motion_speed_cm_s=group_speed,
        minimum_motion_speed_cm_s=parameters.clustering_min_mean_speed_cm_s,
        minimum_moving_member_fraction=parameters.clustering_min_moving_member_fraction,
        min_member_support_fraction=parameters.clustering_min_member_support_fraction,
        emit_core_candidates=core_mode,
        event_behavior="social_clustering",
        event_output=group_events if core_mode else None,
    )
    # Collective travel requires an observed, connected walking triple with
    # aligned directions. Brief within-walk stops use the existing gap policy.
    traveling_pairs = (
        pair_valid
        & (pair_distance < parameters.group_locomotion_max_distance_cm)
        & (features.pair_direction_similarity >= parameters.group_locomotion_min_direction_similarity)
        & moving[:, features.pair_i]
        & moving[:, features.pair_j]
    )
    locomotion_groups = _group_episode_scores(
        traveling_pairs,
        features.pair_i,
        features.pair_j,
        track_ids,
        fps=fps,
        minimum_seconds=parameters.group_locomotion_min_duration_s,
        strict_duration=True,
        max_gap_seconds=parameters.moving_stop_gap_s,
        min_member_support_fraction=parameters.group_locomotion_min_moving_fraction,
    )
    dispersal_groups = _dispersal_scores(features, parameters, moving)
    if parameters.clustering_motion_max_distance_cm > 0.0:
        # Formation may precede the exported clip. A sustained, spatially
        # connected group with net movement is still a clustering candidate;
        # resting Huddles are rejected by the displacement gate. Membership
        # comes only from observed visual IDs, never from inferred identity.
        moving_events: list[dict[str, Any]] = []
        moving_groups = _group_episode_scores(
            pair_valid & (pair_distance < parameters.clustering_motion_max_distance_cm),
            features.pair_i,
            features.pair_j,
            track_ids,
            fps=fps,
            minimum_seconds=min_clustering_seconds,
            strict_duration=strict_clustering,
            max_gap_seconds=parameters.clustering_max_gap_s,
            min_member_support_fraction=0.5,
            emit_core_candidates=core_mode,
            event_behavior="social_clustering" if core_mode else None,
            event_output=moving_events if core_mode else None,
        )
        for key, episode_score in moving_groups.items():
            member_ids = tuple(int(value) for value in key.split(","))
            member_slots = {track_slot[track_id] for track_id in member_ids}
            member_displacements = []
            for track_id in member_ids:
                slot = track_slot[track_id]
                points = features.centers_cm[valid[:, slot], slot]
                if len(points) < 2:
                    break
                member_displacements.append(float(np.linalg.norm(points[-1] - points[0])))
            internal_edges = np.isin(features.pair_i, list(member_slots)) & np.isin(
                features.pair_j, list(member_slots)
            )
            internal_distances = pair_distance[:, internal_edges]
            observed_distances = internal_distances[np.isfinite(internal_distances)]
            loose_group = bool(
                observed_distances.size
                and np.median(observed_distances)
                >= parameters.clustering_motion_loose_pair_distance_cm
            )
            if (
                len(member_displacements) >= 3
                and np.mean(member_displacements)
                >= parameters.clustering_motion_min_displacement_cm
                and (
                    sum(
                        displacement >= parameters.clustering_motion_min_displacement_cm
                        for displacement in member_displacements
                    )
                    >= 2
                    or loose_group
                )
            ):
                cluster_groups[key] = max(cluster_groups.get(key, 0.0), episode_score * 1.25)
                if core_mode:
                    for event in moving_events:
                        if ",".join(map(str, event["member_ids"])) == key:
                            group_events.append(
                                {**event, "score": float(event["score"]) * 1.25}
                            )

    if core_mode and parameters.clustering_formation_rescue_min_geometry_support > 0.0:
        for event in tuple(group_events):
            if event["behavior"] != "huddle":
                continue
            member_ids = tuple(event["member_ids"])
            key = ",".join(map(str, member_ids))
            # Geometry may disambiguate a genuine formation candidate, but it
            # must never manufacture a new ID set from an Huddling candidate.
            if key not in cluster_groups:
                continue
            if (
                parameters.clustering_min_duration_s > 0.0
                and (int(event["end_frame"]) + 1) / fps < parameters.clustering_min_duration_s
            ):
                continue
            geometry_support = _group_formation_geometry_support(
                features, member_ids, start_frame=0, end_frame=int(event["end_frame"])
            )
            if geometry_support < parameters.clustering_formation_rescue_min_geometry_support:
                continue
            if not _directional_walker_in_group(features, member_ids, parameters):
                continue
            score = max(
                cluster_groups.get(key, 0.0),
                float(event["score"]) * (1.0 + geometry_support),
            )
            cluster_groups[key] = score
            group_events.append(
                {
                    "behavior": "social_clustering",
                    "member_ids": member_ids,
                    "start_frame": 0,
                    "end_frame": int(event["end_frame"]),
                    "score": score,
                    "formation_geometry_support": geometry_support,
                }
            )

    if parameters.clustering_directional_walk_min_seconds > 0.0:
        for key in tuple(cluster_groups):
            member_ids = tuple(int(value) for value in key.split(","))
            qualifying_events = [
                event for event in group_events
                if event["behavior"] == "social_clustering"
                and event["member_ids"] == member_ids
            ]
            if core_mode and qualifying_events:
                directional = any(
                    _directional_walker_in_group(
                        features,
                        member_ids,
                        parameters,
                        start_frame=event["start_frame"],
                        end_frame=event["end_frame"],
                    )
                    for event in qualifying_events
                )
            else:
                directional = _directional_walker_in_group(features, member_ids, parameters)
            if not directional:
                cluster_groups.pop(key)
    # [STEP6 2026-10-05] Social clustering: episode 截断后处理——同成员集合的 huddle episode 开始时，
    # clustering episode 的结束帧截到 huddle 开始帧，并按帧跨度等比缩减分数；huddle 开始不晚于
    # clustering 起点时该 clustering episode 整体被 huddle 取代而移除。与上方逐对边掩码预截断互补；
    # 仅 core 模式产出带帧区间的事件，非 core 模式的分数已由预截断约束。
    if core_mode:
        huddle_onset_by_members: dict[tuple[int, ...], int] = {}
        for event in group_events:
            if event.get("behavior") != "huddle":
                continue
            member_key = tuple(int(value) for value in event.get("member_ids", ()))
            onset = int(event.get("start_frame", 0))
            previous_onset = huddle_onset_by_members.get(member_key)
            if previous_onset is None or onset < previous_onset:
                huddle_onset_by_members[member_key] = onset
        kept_events: list[dict[str, Any]] = []
        truncated_cluster_scores: dict[str, float] = {}
        for event in group_events:
            if event.get("behavior") != "social_clustering":
                kept_events.append(event)
                continue
            member_key = tuple(int(value) for value in event.get("member_ids", ()))
            event_key = ",".join(map(str, member_key))
            onset = huddle_onset_by_members.get(member_key)
            start_frame = int(event.get("start_frame", 0))
            end_frame = int(event.get("end_frame", start_frame))
            if onset is not None and onset <= end_frame:
                if onset <= start_frame:
                    continue
                original_span = max(end_frame - start_frame + 1, 1)
                truncated_span = max(onset - start_frame + 1, 1)
                truncated_s = truncated_span / max(fps, 1e-6)
                if (
                    (strict_clustering and truncated_s <= min_clustering_seconds + 1e-12)
                    or (not strict_clustering and truncated_s + 1e-12 < min_clustering_seconds)
                ):
                    continue
                event = {
                    **event,
                    "end_frame": onset,
                    "score": float(event.get("score", 0.0)) * truncated_span / original_span,
                }
            kept_events.append(event)
            if event_key in cluster_groups:
                truncated_cluster_scores[event_key] = max(
                    truncated_cluster_scores.get(event_key, 0.0),
                    float(event.get("score", 0.0)),
                )
        group_events[:] = kept_events
        for event_key in tuple(cluster_groups):
            if event_key in truncated_cluster_scores:
                cluster_groups[event_key] = truncated_cluster_scores[event_key]
            else:
                cluster_groups.pop(event_key)
    if core_mode:
        group_events[:] = [
            event for event in group_events
            if event["behavior"] != "social_clustering"
            or ",".join(map(str, event["member_ids"])) in cluster_groups
        ]

    # Keep the legacy group membership snapshot for Isolation's historical
    # suppression rule. The feature refactor changes only Huddling and Social
    # clustering evidence and cannot alter any other behavior's rule path.
    legacy_collective_member_ids = {
        int(track_id)
        for key in (*huddle_groups, *cluster_groups)
        for track_id in key.split(",")
    }
    collective_debug: list[dict[str, Any]] = []
    collective_track_quality: list[dict[str, Any]] = []
    if parameters.collective_feature_rules_enabled > 0.0:
        group_events[:] = [
            event
            for event in group_events
            if event.get("behavior") not in {"huddle", "social_clustering"}
        ]
        huddle_groups, cluster_groups, collective_debug, collective_track_quality = (
            _replace_collective_group_scores_with_features(
                features,
                parameters,
                huddle_groups=huddle_groups,
                cluster_groups=cluster_groups,
                group_events=group_events,
            )
        )

    if group_backend not in ("heuristic", "dl_group_v3_1"):
        raise ValueError(f"group_backend must be 'heuristic' or 'dl_group_v3_1', got {group_backend!r}")
    if group_use_id_recovery:
        raise ValueError(
            "group_use_id_recovery=True is disabled: missing identities must not be inferred from position/pose/motion"
        )
    if group_backend == "dl_group_v3_1":
        from mouse_behavior.dl.group_v3_adapter import infer_group_v3_events_from_features

        dl_events = infer_group_v3_events_from_features(
            features,
            model_dir=group_model_dir,
            device=group_device,
            enforce_rules=True,
            use_id_recovery=group_use_id_recovery,
        )
        grouped: dict[str, dict[str, float]] = {
            name: {} for name in ("huddle", "social_clustering", "group_locomotion", "dispersal")
        }
        group_events = []
        for dl_ev in dl_events:
            beh = str(dl_ev["canonical_behavior"])
            mids = [int(m) for m in dl_ev["mouse_ids"]]
            key = ",".join(map(str, mids))
            dur_s = float(dl_ev["duration_s"])
            conf = float(dl_ev["confidence"])
            grouped[beh][key] = max(grouped[beh].get(key, 0.0), dur_s)
            group_events.append(
                {
                    "behavior": beh,
                    "member_ids": mids,
                    "score": dur_s,
                    "evidence_seconds": dur_s,
                    "confidence": conf,
                    "cohesion": conf,
                    "detector_backend": str(dl_ev["detector_backend"]),
                    "temporal_support": "clip_local_half_open_event_frame_intervals",
                    "frame_intervals": ((int(dl_ev["start_frame"]), int(dl_ev["end_frame"])),),
                    "support_frame_intervals": ((int(dl_ev["start_frame"]), int(dl_ev["end_frame"])),),
                    "dl_group_v3_metrics": dict(dl_ev.get("dl_group_v3_metrics") or {}),
                }
            )
        huddle_groups = grouped["huddle"]
        cluster_groups = grouped["social_clustering"]
        locomotion_groups = grouped["group_locomotion"]
        dispersal_groups = grouped["dispersal"]
        for values in identity_scores.values():
            for name in grouped:
                values[name] = 0.0
    elif parameters.confirmed_rules_v1 > 0:
        # The public current profile must execute the same group rules as the
        # direct audit/scorer. Historical legacy masks above cannot override it.
        from .group_event_rules import group_rule_candidates
        current = group_rule_candidates(features, parameters, ())
        grouped = {name: {} for name in ("huddle", "social_clustering", "group_locomotion", "dispersal")}
        group_events = []
        for candidate in current:
            key = ",".join(map(str, candidate.target_ids))
            grouped[candidate.behavior][key] = max(
                grouped[candidate.behavior].get(key, 0.0), float(candidate.evidence))
            event = {"behavior": candidate.behavior,
                     "member_ids": list(candidate.target_ids),
                     "score": float(candidate.evidence),
                     "evidence_seconds": float(candidate.evidence),
                     "temporal_support": "clip_local_half_open_event_frame_intervals",
                     "frame_intervals": candidate.frame_intervals,
                     "support_frame_intervals": candidate.support_frame_intervals}
            if candidate.cohesion is not None:
                event["cohesion"] = candidate.cohesion
            if candidate.core_mouse_ids is not None:
                event["core_mouse_ids"] = list(candidate.core_mouse_ids)
            group_events.append(event)
        huddle_groups = grouped["huddle"]
        cluster_groups = grouped["social_clustering"]
        locomotion_groups = grouped["group_locomotion"]
        dispersal_groups = grouped["dispersal"]
        for values in identity_scores.values():
            for name in grouped:
                values[name] = 0.0

    # The new movement-phase group rules may occur before/after a sustained
    # isolation interval in one clip. They must not erase the Isolation score.
    for slot, track_id in enumerate(track_ids):
        values = identity_scores[str(track_id)]
        minimum_isolation_seconds = max(parameters.isolation_min_duration_s, 10.0)
        values["isolation"] = _qualifying_score(
            isolation_durations[slot], minimum_isolation_seconds, fps, strict=True
        )
        if parameters.confirmed_rules_v1 <= 0 and track_id in legacy_collective_member_ids:
            values["isolation"] = 0.0
    group_scores: dict[str, dict[str, float]] = {}
    for slot, track_id in enumerate(track_ids):
        isolation_score = identity_scores[str(track_id)]["isolation"]
        if isolation_score > 0.0:
            group_scores[str(track_id)] = {"isolation": isolation_score}
            iso_ivs = mask_intervals(isolated[:, slot])
            if not iso_ivs:
                iso_ivs = ((0, len(valid)),)
            group_events.append(
                {
                    "behavior": "isolation",
                    "member_ids": [int(track_id)],
                    "score": float(isolation_score),
                    "evidence_seconds": float(isolation_score),
                    "temporal_support": "clip_local_half_open_event_frame_intervals",
                    "frame_intervals": iso_ivs,
                }
            )
    for behavior, episodes in (
        ("huddle", huddle_groups),
        ("social_clustering", cluster_groups),
        ("group_locomotion", locomotion_groups),
        ("dispersal", dispersal_groups),
    ):
        for key, score in episodes.items():
            group_scores.setdefault(key, {})[behavior] = score
            for track_id in key.split(","):
                values = identity_scores[track_id]
                values[behavior] = max(values[behavior], score)

    # Assemble top-down 3-layer hierarchical output from blind full-ID evidence
    # (Group -> Social -> Individual, strict single-group per frame, Attack>Chase>Contact>Approach>Together).
    if use_eval_crop:
        cropped_group_events = []
        for gev in group_events:
            raw_ivs = gev.get("frame_intervals")
            clipped_ivs = _clip_intervals_to_window(raw_ivs, win_s, win_e) if raw_ivs else ((0, win_e - win_s),)
            if not clipped_ivs:
                continue
            clipped_frames = sum(b - a for a, b in clipped_ivs)
            new_score = float(clipped_frames / max(fps, 1e-9))
            ngev = dict(gev)
            ngev["frame_intervals"] = clipped_ivs
            if gev.get("support_frame_intervals") is not None:
                ngev["support_frame_intervals"] = _clip_intervals_to_window(gev["support_frame_intervals"], win_s, win_e)
            ngev["score"] = new_score
            ngev["evidence_seconds"] = new_score
            cropped_group_events.append(ngev)
        group_events = cropped_group_events
        group_scores = {}
        for values in identity_scores.values():
            for name in ("huddle", "social_clustering", "group_locomotion", "dispersal", "isolation"):
                values[name] = 0.0
        for gev in group_events:
            g_beh_c = str(gev["behavior"])
            g_key_c = ",".join(map(str, gev["member_ids"]))
            sc_c = float(gev["score"])
            group_scores.setdefault(g_key_c, {})[g_beh_c] = max(group_scores.get(g_key_c, {}).get(g_beh_c, 0.0), sc_c)
            for tid_c in gev["member_ids"]:
                identity_scores[str(tid_c)][g_beh_c] = max(identity_scores[str(tid_c)][g_beh_c], sc_c)

    hier_raw_events: list[dict[str, Any]] = []
    n_frames_total = int(win_e - win_s)
    track_slot = {tid: slot for slot, tid in enumerate(track_ids)}
    for g_idx, gev in enumerate(group_events):
        g_beh = str(gev.get("behavior", ""))
        g_mids = [int(m) for m in gev.get("member_ids", ())]
        g_score = float(gev.get("score", 0.0))
        if not g_mids or g_score <= 0.0:
            continue
        ivs = gev.get("frame_intervals")
        group_fields = {
            name: gev[name]
            for name in ("cohesion", "core_mouse_ids", "detector_backend", "dl_group_v3_metrics")
            if name in gev
        }
        g_support = gev.get("support_frame_intervals")
        valid_win = valid[win_s:win_e] if use_eval_crop else valid
        observed_group = valid_win[:, [track_slot[tid] for tid in g_mids]].all(axis=1)
        if g_support is not None and g_beh != "social_clustering":
            observed_support = np.zeros_like(observed_group)
            for low, high in g_support:
                observed_support[low:high] = True
            observed_group &= observed_support
        g_coh = float(gev["cohesion"]) if gev.get("cohesion") is not None else 0.75
        if ivs:
            total_span = max(1, sum(max(0, int(e) - int(s)) for s, e in ivs))
            for iv_i, (iv_s, iv_e) in enumerate(ivs):
                iv_s_i, iv_e_i = int(iv_s), int(iv_e)
                if iv_e_i <= iv_s_i:
                    continue
                obs_g_frac = float(observed_group[iv_s_i:iv_e_i].mean())
                g_conf = (
                    float(gev["confidence"])
                    if gev.get("detector_backend") == "dl_group_v3_1" and "confidence" in gev
                    else float(np.clip(obs_g_frac * (0.40 + 0.60 * g_coh), 0.0, 1.0))
                )
                hier_raw_events.append(
                    {
                        "event_id": f"grp_{g_beh}_{'_'.join(map(str, g_mids))}_{iv_s_i}_{iv_e_i}_{g_idx}_{iv_i}",
                        "canonical_behavior": g_beh,
                        "mouse_ids": g_mids,
                        "start_frame": iv_s_i,
                        "end_frame": iv_e_i,
                        "score": g_score * ((iv_e_i - iv_s_i) / total_span),
                        "confidence": g_conf,
                        **group_fields,
                    }
                )
        elif n_frames_total > 0:
            hier_raw_events.append(
                {
                    "event_id": f"grp_{g_beh}_{'_'.join(map(str, g_mids))}_0_{n_frames_total}_{g_idx}",
                    "canonical_behavior": g_beh,
                    "mouse_ids": g_mids,
                    "start_frame": 0,
                    "end_frame": n_frames_total,
                    "score": g_score,
                    "confidence": (
                        float(gev["confidence"])
                        if gev.get("detector_backend") == "dl_group_v3_1" and "confidence" in gev
                        else float(np.clip(0.40 + 0.60 * g_coh, 0.0, 1.0))
                    ),
                    **group_fields,
                }
            )

    social_mask_by_beh = {
        "attack": attack,
        "chase": chasing if parameters.confirmed_rules_v1 > 0 else (chasing & ~contact & pair_valid),
        "nose_head_contact": head_contact,
        "nose_tail_contact": tail_contact,
        "approach": qualifying_approach,
        "together": together,
    }
    if use_eval_crop:
        for pair_index, (left_slot, right_slot) in enumerate(zip(features.pair_i, features.pair_j)):
            p_ids = sorted((int(track_ids[int(left_slot)]), int(track_ids[int(right_slot)])))
            pkey = _pair_key(p_ids[0], p_ids[1])
            new_pvals: dict[str, float] = {}
            for s_beh, s_mat in social_mask_by_beh.items():
                if s_mat is None:
                    continue
                cnt = int(np.count_nonzero(s_mat[win_s:win_e, pair_index]))
                if cnt > 0:
                    new_pvals[s_beh] = float(cnt / max(fps, 1e-9))
            if new_pvals:
                pair_scores[pkey] = new_pvals
            else:
                pair_scores.pop(pkey, None)

    for pair_index, (left_slot, right_slot) in enumerate(zip(features.pair_i, features.pair_j)):
        p_ids = sorted((int(track_ids[int(left_slot)]), int(track_ids[int(right_slot)])))
        pkey = _pair_key(p_ids[0], p_ids[1])
        p_vals = pair_scores.get(pkey, {})
        for s_beh, s_mat in social_mask_by_beh.items():
            s_score = float(p_vals.get(s_beh, 0.0))
            if s_score <= 0.0:
                continue
            mat_col = s_mat[win_s:win_e, pair_index] if (s_mat is not None and use_eval_crop) else (s_mat[:, pair_index] if s_mat is not None else None)
            ivs = mask_intervals(mat_col) if mat_col is not None else ()
            if ivs:
                total_span = max(1, sum(max(0, int(e) - int(s)) for s, e in ivs))
                for iv_i, (iv_s, iv_e) in enumerate(ivs):
                    abs_s, abs_e = int(iv_s) + win_s, int(iv_e) + win_s
                    s_conf, s_alts = _social_confidence_and_ambiguity(
                        s_beh,
                        pair_index,
                        p_ids,
                        abs_s,
                        abs_e,
                        features=features,
                        pair_members_observed=pair_members_observed,
                        social_config=social_config,
                        pair_vals=p_vals,
                    )
                    role_info = _social_event_role(directed_roles, s_beh, pair_index, abs_s, abs_e)
                    if use_eval_crop and "role_support_frame_intervals" in role_info:
                        role_info["role_support_frame_intervals"] = [
                            (a - win_s, b - win_s) for a, b in role_info["role_support_frame_intervals"]
                        ]
                    hier_raw_events.append(
                        {
                            "event_id": f"soc_{s_beh}_{p_ids[0]}_{p_ids[1]}_{iv_s}_{iv_e}_{iv_i}",
                            "canonical_behavior": s_beh,
                            "mouse_ids": p_ids,
                            "start_frame": int(iv_s),
                            "end_frame": int(iv_e),
                            "score": s_score * ((int(iv_e) - int(iv_s)) / total_span),
                            "confidence": s_conf,
                            "ambiguous_alternatives": s_alts,
                            **role_info,
                        }
                    )
            elif n_frames_total > 0:
                hier_raw_events.append(
                    {
                        "event_id": f"soc_{s_beh}_{p_ids[0]}_{p_ids[1]}_0_{n_frames_total}",
                        "canonical_behavior": s_beh,
                        "mouse_ids": p_ids,
                        "start_frame": 0,
                        "end_frame": n_frames_total,
                        "score": s_score,
                    }
                )

    ind_behaviors = (
        ("grooming", "rearing", "moving", "stationary")
        if enable_posture_screen
        else ("moving", "stationary")
    )
    for slot, track_id in enumerate(track_ids):
        tid_int = int(track_id)
        id_vals = identity_scores.get(str(tid_int), {})
        for i_beh in ind_behaviors:
            i_score = float(id_vals.get(i_beh, 0.0))
            if i_score <= 0.0:
                continue
            imask = individual.masks.get(i_beh)
            icol = imask[win_s:win_e, slot] if (imask is not None and use_eval_crop) else (imask[:, slot] if imask is not None else None)
            ivs = mask_intervals(icol) if icol is not None else ()
            if ivs:
                total_span = max(1, sum(max(0, int(e) - int(s)) for s, e in ivs))
                for iv_i, (iv_s, iv_e) in enumerate(ivs):
                    abs_s, abs_e = int(iv_s) + win_s, int(iv_e) + win_s
                    i_conf, i_alts = _individual_confidence_and_ambiguity(
                        i_beh,
                        slot,
                        tid_int,
                        abs_s,
                        abs_e,
                        valid=valid,
                        diagnostics=individual.diagnostics,
                        reference_body_cm=features.reference_body_cm,
                        motion_thresh_cm_s=individual_config.motion_speed_threshold_cm_s,
                    )
                    hier_raw_events.append(
                        {
                            "event_id": f"ind_{i_beh}_{tid_int}_{iv_s}_{iv_e}_{iv_i}",
                            "canonical_behavior": i_beh,
                            "mouse_ids": [tid_int],
                            "start_frame": int(iv_s),
                            "end_frame": int(iv_e),
                            "score": i_score * ((int(iv_e) - int(iv_s)) / total_span),
                            "confidence": i_conf,
                            "ambiguous_alternatives": i_alts,
                        }
                    )
            elif n_frames_total > 0:
                hier_raw_events.append(
                    {
                        "event_id": f"ind_{i_beh}_{tid_int}_0_{n_frames_total}",
                        "canonical_behavior": i_beh,
                        "mouse_ids": [tid_int],
                        "start_frame": 0,
                        "end_frame": n_frames_total,
                        "score": i_score,
                    }
                )

    hierarchical_output = assemble_hierarchical_output(
        hier_raw_events,
        fps=fps,
        total_frames=n_frames_total,
        enforce_single_group_per_frame=True,
        enforce_social_exclusivity=True,
        enforce_isolation_consistency=True,
        allow_together_contact_cooccurrence=bool(social_config.allow_together_contact_cooccurrence),
    )

    # Retain taxonomy slots when posture is disabled; explicit calibrated runs
    # carry their posture evidence through the same blind candidate selection.
    scores: dict[str, float] = {
        behavior: 0.0 for behavior in CANONICAL_BEHAVIORS
    }
    for values in identity_scores.values():
        for behavior, score in values.items():
            scores[behavior] = max(scores[behavior], float(score))
    for values in pair_scores.values():
        for behavior, score in values.items():
            scores[behavior] = max(scores[behavior], float(score))
    detected = sorted(behavior for behavior, score in scores.items() if score > 0.0)

    return {
        "suspended_posture_behaviors": [] if enable_posture_screen else sorted(SUSPENDED_POSTURE_BEHAVIORS),
        "detected": detected,
        "scores": {key: float(value) for key, value in scores.items()},
        "track_ids": track_ids,
        "identity_scores": identity_scores,
        "pair_scores": pair_scores,
        # [SUSPENDED-STEP3 2026-10-04] dual-label credit removed: Together now allows contact without interaction
        # "pair_compatible_labels": pair_compatible_labels,
        "group_scores": group_scores,
        "group_events": group_events,
        "hierarchical_output": hierarchical_output.to_dict(),
        "collective_feature_debug": collective_debug,
        "collective_track_quality": collective_track_quality,
        "track_selection_truncated": features.track_selection_truncated,
        "selected_track_count": features.selected_track_count,
    }
