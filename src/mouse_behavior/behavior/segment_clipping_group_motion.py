"""Collective motion, huddling, and isolation behavior segment clipping."""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np

from mouse_behavior.behavior.duration_policy import resolve_duration_policy
from mouse_behavior.behavior.segment_clipping_common import (
    MAX_DURATION_S_BY_BEHAVIOR,
    _clip_multi_track_series,
    _detection_map,
    _extract_center_px,
    _observed_run_velocity_cm_s,
    _observed_support_intervals,
    _resolve_fps,
    _resolve_parameters,
    _resolve_scale_cm_per_px,
    normalize_behavior_key,
    qualify_clip_duration,
    update_segment_bounds,
)
from mouse_behavior.evaluation.exported_dataset_models import HeuristicParameters
from mouse_behavior.evaluation.group_heuristic_config import DEFAULT_GROUP_HEURISTIC_CONFIG

__all__ = [
    "refine_group_locomotion_segments",
    "refine_huddle_segments",
    "refine_isolation_segments",
]


def refine_huddle_segments(
    events: Sequence[Mapping[str, Any]],
    store: Any,
    binding: Mapping[str, Any],
    scale: Mapping[str, Any],
    *,
    max_duration_s: float | None = 15.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Refine huddle candidates with sliding stable-state qualification and observed touching endpoints."""
    from mouse_behavior.visualization.behavior_packages import huddle_output_events

    return huddle_output_events(
        [dict(e) for e in events],
        store,
        dict(binding),
        dict(scale),
        max_duration_s=max_duration_s,
    )


def refine_group_locomotion_segments(
    events: Sequence[Mapping[str, Any]],
    store: Any,
    binding: Mapping[str, Any] | None = None,
    *,
    scale: Mapping[str, Any] | None = None,
    parameters: HeuristicParameters | None = None,
    min_duration_s: float = 3.0,
    max_duration_s: float | None = MAX_DURATION_S_BY_BEHAVIOR["group_locomotion"],
    min_support_frames: int | None = None,
    min_participation_ratio: float = 0.40,
    max_end_radius_px: float = 145.0,
    min_speed_px_s: float = 12.0,
    min_sync_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    """Fine-crop group locomotion segments using synchronous-motion bout extraction."""
    from mouse_behavior.evaluation.screening_signals import runs

    fps = _resolve_fps(binding)
    params = _resolve_parameters(binding, parameters)
    cfg = DEFAULT_GROUP_HEURISTIC_CONFIG
    eff_min_duration_s = (
        float(params.group_locomotion_min_duration_s)
        if min_duration_s == 3.0
        else float(min_duration_s)
    )
    if max_duration_s is not None:
        if isinstance(max_duration_s, bool) or not math.isfinite(float(max_duration_s)) or float(max_duration_s) <= 0:
            raise ValueError("max_duration_s must be None or a finite positive number")
    eff_max_duration_s = float(max_duration_s) if max_duration_s is not None else None
    max_frames = (
        max(1, int(math.floor(eff_max_duration_s * fps + 1e-9)))
        if eff_max_duration_s is not None
        else None
    )
    eff_min_support_frames = (
        int(min_support_frames)
        if min_support_frames is not None
        else max(1, int(round(0.75 * fps)))
    )
    max_pause_frames = max(1, int(math.floor(1.5 * fps + 1e-9)))
    snap_frames = int(round(2.0 * fps))

    refined: list[dict[str, Any]] = []
    for event in events:
        if (
            normalize_behavior_key(str(event.get("canonical_behavior") or event.get("behavior") or ""))
            != "group_locomotion"
        ):
            refined.append(copy.deepcopy(dict(event)))
            continue
        start = int(event["start_frame"])
        end = int(event["end_frame"])
        mids = list(dict.fromkeys(int(m) for m in event.get("mouse_ids", ())))
        k = len(mids)
        if k < 3 or end <= start:
            continue

        rows = list(store.rows(start, end))
        if not rows:
            continue

        scale_cm_per_px = _resolve_scale_cm_per_px(rows, mids, binding, scale=scale)
        centers_cm, observed = _clip_multi_track_series(rows, start, end, mids, scale_cm_per_px)
        span = end - start
        if span < 5 or int(observed.all(axis=1).sum()) < 2:
            continue

        _, velocity, speed = _observed_run_velocity_cm_s(centers_cm, observed, fps, motion_window_s=0.3)

        eff_max_end_radius_cm = (
            max_end_radius_px * scale_cm_per_px
            if max_end_radius_px != 145.0
            else max(145.0 * scale_cm_per_px, 14.5)
        )
        eff_min_speed_cm_s = (
            min_speed_px_s * scale_cm_per_px
            if min_speed_px_s != 12.0
            else max(12.0 * scale_cm_per_px, 1.2)
        )
        active_speed_cm_s = float(cfg.locomotion_active_speed_cm_s)
        max_pair_d = float(cfg.locomotion_max_pair_distance_cm)
        neighbor_limit = min(max_pair_d, float(cfg.locomotion_max_neighbor_distance_cm))
        dir_thresh = min(
            float(params.group_locomotion_min_direction_similarity),
            float(cfg.locomotion_min_direction_similarity),
        )

        all_obs = observed.all(axis=1)
        obs_cnt = observed.sum(axis=1)
        moving = observed & np.isfinite(speed) & (speed >= active_speed_cm_s)
        moving_cnt = moving.sum(axis=1)

        contradicted = np.zeros(span, dtype=bool)
        spatial_ok = obs_cnt >= 3
        dir_cos = np.full(span, np.nan, dtype=float)
        centroids_cm = np.full((span, 2), np.nan, dtype=float)
        rads_cm = np.full(span, np.nan, dtype=float)

        for idx in range(span):
            obs_cols = np.flatnonzero(observed[idx])
            if len(obs_cols) >= 2:
                pts = centers_cm[idx, obs_cols]
                c_mean = pts.mean(axis=0)
                centroids_cm[idx] = c_mean
                rads_cm[idx] = float(np.linalg.norm(pts - c_mean, axis=1).mean())
                pair_d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
                if float(pair_d.max()) >= max_pair_d:
                    contradicted[idx] = True
                    spatial_ok[idx] = False
                elif len(obs_cols) >= 3:
                    # Connected-flock check within neighbor_limit (~20 cm) blocks 45 cm distant outliers
                    adj_f = pair_d <= neighbor_limit + 1e-9
                    np.fill_diagonal(adj_f, False)
                    visited_f = {0}
                    stack_f = [0]
                    while stack_f:
                        cur_f = stack_f.pop()
                        for nb_f in np.flatnonzero(adj_f[cur_f]):
                            nb_i = int(nb_f)
                            if nb_i not in visited_f:
                                visited_f.add(nb_i)
                                stack_f.append(nb_i)
                    if len(visited_f) < len(obs_cols):
                        spatial_ok[idx] = False
            mov_cols = np.flatnonzero(moving[idx] & (speed[idx] > 1e-6))
            if len(mov_cols) >= 3:
                units = velocity[idx, mov_cols] / speed[idx, mov_cols, None]
                cos_vals = [
                    float(np.dot(units[a], units[b]))
                    for a, b in combinations(range(len(mov_cols)), 2)
                ]
                if cos_vals:
                    dir_cos[idx] = float(np.mean(cos_vals))

        lagged_sync_ok = (k >= 4) & (moving_cnt >= k - 1)
        sync_mask = (
            (moving_cnt >= 3)
            & (((moving == observed).all(axis=1)) | lagged_sync_ok)
            & spatial_ok
            & np.isfinite(dir_cos)
            & (dir_cos >= dir_thresh)
        )
        if not sync_mask.any():
            continue

        # Extract moving bouts bridged across non-contradicted brief pauses <= 1.5s
        bout_mask = moving.any(axis=1) & ~contradicted
        for gap_lo, gap_hi in runs(~bout_mask):
            if (
                0 < gap_lo
                and gap_hi < span
                and (gap_hi - gap_lo) <= max_pause_frames
                and bout_mask[gap_lo - 1]
                and bout_mask[gap_hi]
                and not contradicted[gap_lo:gap_hi].any()
            ):
                bout_mask[gap_lo:gap_hi] = True

        for rel_s, rel_e in runs(bout_mask):
            if not sync_mask[rel_s:rel_e].any():
                continue

            # Allow head/tail dropout snap ONLY when margin frames are partially unobserved
            # and non-contradictory (never snapping across stationary stretches).
            if (
                rel_s > 0
                and rel_s <= snap_frames
                and not all_obs[:rel_s].any()
                and not contradicted[:rel_s].any()
                and moving[:rel_s].any()
            ):
                true_s = start
            else:
                true_s = start + rel_s

            if (
                rel_e < span
                and (span - rel_e) <= snap_frames
                and not all_obs[rel_e:].any()
                and not contradicted[rel_e:].any()
                and moving[rel_e:].any()
            ):
                true_e = end
            else:
                true_e = start + rel_e

            b_s = true_s - start
            b_e = true_e - start

            def _evaluate_gloco_subbout(sub_b_s: int, sub_b_e: int) -> dict[str, Any] | None:
                sub_true_s = start + sub_b_s
                sub_true_e = start + sub_b_e
                dur_s = (sub_true_e - sub_true_s) / fps
                if dur_s <= eff_min_duration_s + 1e-9:
                    return None
                if eff_max_duration_s is not None and dur_s > eff_max_duration_s + 1e-9:
                    return None

                bout_sync = sync_mask[sub_b_s:sub_b_e]
                sync_count = int(bout_sync.sum())
                if sync_count < eff_min_support_frames:
                    return None
                if (sync_count / max(1, sub_true_e - sub_true_s)) + 1e-9 < min_sync_ratio:
                    return None
                valid_dir = np.isfinite(dir_cos[sub_b_s:sub_b_e])
                if not valid_dir.any():
                    return None
                if float(np.mean(dir_cos[sub_b_s:sub_b_e][valid_dir])) + 1e-9 < min(0.20, dir_thresh):
                    return None

                bout_rads = rads_cm[sub_b_s:sub_b_e]
                bout_rads_valid = bout_rads[np.isfinite(bout_rads)]
                if not len(bout_rads_valid):
                    return None
                end_rad_cm = float(np.mean(bout_rads_valid[-min(15, len(bout_rads_valid)) :]))
                if end_rad_cm > eff_max_end_radius_cm:
                    return None

                bout_c = centroids_cm[sub_b_s:sub_b_e]
                c_valid = bout_c[np.isfinite(bout_c).all(axis=1)]
                if len(c_valid) < 2:
                    return None
                c_path_cm = float(np.linalg.norm(np.diff(c_valid, axis=0), axis=1).sum())
                if (c_path_cm / max(dur_s, 1e-6)) < eff_min_speed_cm_s:
                    return None

                mouse_paths: list[float] = []
                disps_cm: list[np.ndarray] = []
                for col in range(k):
                    obs_idx = np.flatnonzero(observed[sub_b_s:sub_b_e, col])
                    if len(obs_idx) < 2:
                        mouse_paths.append(0.0)
                        continue
                    pts_m = centers_cm[sub_b_s:sub_b_e, col][obs_idx]
                    mouse_paths.append(float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum()))
                    disps_cm.append(pts_m[-1] - pts_m[0])
                if not mouse_paths or max(mouse_paths) <= 0.0:
                    return None
                if len(disps_cm) != k:
                    return None
                max_m_path = max(mouse_paths)
                core_cols = [col for col in range(k) if (mouse_paths[col] / max_m_path) >= min_participation_ratio]
                lag_cols = [col for col in range(k) if col not in core_cols]
                if lag_cols:
                    max_idle_lag = int(round(0.85 * fps))
                    if k < 4 or len(core_cols) < 3:
                        return None
                    leader_pts = np.concatenate(
                        [
                            centers_cm[sub_b_s:sub_b_e, col][observed[sub_b_s:sub_b_e, col]]
                            for col in core_cols
                            if observed[sub_b_s:sub_b_e, col].any()
                        ],
                        axis=0,
                    )
                    for col in lag_cols:
                        idle_f = int((observed[sub_b_s:sub_b_e, col] & ~moving[sub_b_s:sub_b_e, col]).sum())
                        if (mouse_paths[col] / max_m_path) < 0.25 or idle_f > max_idle_lag or len(leader_pts) == 0:
                            return None
                        f_pts = centers_cm[sub_b_s:sub_b_e, col][observed[sub_b_s:sub_b_e, col]]
                        t_dists = np.min(np.linalg.norm(f_pts[:, None, :] - leader_pts[None, :, :], axis=2), axis=1)
                        if float(np.median(t_dists)) > 8.0 or float(np.percentile(t_dists, 85)) > 12.0:
                            return None
                norms = [float(np.linalg.norm(d)) for d in disps_cm]
                if min(norms) <= 1e-6:
                    return None
                min_net_req = float(cfg.locomotion_min_net_displacement_cm) * 0.7 * min(
                    1.0, eff_min_duration_s / 3.0
                )
                for col, nm in enumerate(norms):
                    req_c = min_net_req if col in core_cols else 0.45 * min_net_req
                    if nm + 1e-9 < req_c:
                        return None
                units = [d / max(n, 1e-9) for d, n in zip(disps_cm, norms)]
                pair_cos = [
                    float(np.dot(units[a], units[b]))
                    for a, b in combinations(range(k), 2)
                ]
                if not pair_cos or float(np.mean(pair_cos)) < dir_thresh - 0.1:
                    return None

                cropped = update_segment_bounds(event, sub_true_s, sub_true_e, fps, suffix="gloco_crop")
                cropped["core_mouse_ids"] = sorted(int(mids[col]) for col in core_cols)
                cropped["peripheral_mouse_ids"] = sorted(int(mids[col]) for col in lag_cols)
                supp_intervals = _observed_support_intervals(bout_sync, sub_true_s)
                cropped["canonical_support_frame_intervals"] = supp_intervals
                cropped["canonical_support_frame_count"] = sync_count
                if qualify_clip_duration(
                    cropped,
                    fps,
                    parameters=params,
                    enforce_max_duration=(eff_max_duration_s is not None),
                )["ok"]:
                    return cropped
                return None

            if max_frames is None or (b_e - b_s) <= max_frames:
                cand_ev = _evaluate_gloco_subbout(b_s, b_e)
                if cand_ev is not None:
                    refined.append(cand_ev)
            else:
                cur = b_s
                while cur < b_e:
                    cs = cur
                    if cs > b_s:
                        rem_obs = np.flatnonzero(all_obs[cs:b_e])
                        if not len(rem_obs):
                            break
                        cs = cs + int(rem_obs[0])
                    if (b_e - cs) <= max_frames:
                        if cs > b_s:
                            tail_obs = np.flatnonzero(all_obs[cs:b_e])
                            if not len(tail_obs):
                                break
                            ce_tail = cs + int(tail_obs[-1]) + 1
                        else:
                            ce_tail = b_e
                        cand_ev = _evaluate_gloco_subbout(cs, ce_tail)
                        if cand_ev is not None:
                            refined.append(cand_ev)
                        break
                    cap_e = cs + max_frames
                    win_obs = np.flatnonzero(all_obs[cs:cap_e])
                    if not len(win_obs):
                        cur = cap_e
                        continue
                    ce = cs + int(win_obs[-1]) + 1
                    cand_ev = _evaluate_gloco_subbout(cs, ce) if ce > cs else None
                    if cand_ev is not None:
                        refined.append(cand_ev)
                        cur = ce
                    else:
                        nxt_sync = np.flatnonzero(sync_mask[cs + 1 : b_e])
                        if not len(nxt_sync):
                            break
                        cur = cs + 1 + int(nxt_sync[0])
    return refined


def refine_isolation_segments(
    events: Sequence[Mapping[str, Any]],
    store: Any,
    binding: Mapping[str, Any] | None = None,
    *,
    scale: Mapping[str, Any] | None = None,
    parameters: HeuristicParameters | None = None,
    min_duration_s: float = 10.0,
    max_duration_s: float | None = MAX_DURATION_S_BY_BEHAVIOR["isolation"],
    isolation_distance_cm: float = 20.0,
    min_isolated_fraction: float = 0.85,
) -> list[dict[str, Any]]:
    """Fine-crop and validate isolation segments for single mice separated from conspecifics."""
    fps = _resolve_fps(binding)
    params = _resolve_parameters(binding, parameters)
    if max_duration_s is not None:
        if isinstance(max_duration_s, bool) or not math.isfinite(float(max_duration_s)) or float(max_duration_s) <= 0:
            raise ValueError("max_duration_s must be None or a finite positive number")
    eff_max_duration_s = float(max_duration_s) if max_duration_s is not None else None
    max_frames = (
        max(1, int(math.floor(eff_max_duration_s * fps + 1e-9)))
        if eff_max_duration_s is not None
        else None
    )
    refined: list[dict[str, Any]] = []

    if isinstance(min_duration_s, bool) or not math.isfinite(float(min_duration_s)) or float(min_duration_s) <= 0:
        raise ValueError("min_duration_s must be a finite positive number")
    policy_req_dur = float(resolve_duration_policy("isolation", parameters=params).required_s)
    req_dur = max(policy_req_dur, float(min_duration_s))
    req_dist_cm = getattr(params, "isolation_distance_cm", isolation_distance_cm)

    for event in events:
        if normalize_behavior_key(str(event.get("canonical_behavior") or event.get("behavior") or "")) != "isolation":
            refined.append(copy.deepcopy(dict(event)))
            continue
        start = int(event["start_frame"])
        end = int(event["end_frame"])
        mids = [int(m) for m in event.get("mouse_ids", ())]
        if len(mids) == 0 or end <= start:
            continue
        if len(mids) > 1 and "target_mouse_id" not in event:
            continue
        target_id = int(event.get("target_mouse_id", mids[0]))

        rows = list(store.rows(start, end))
        if not rows:
            continue

        scale_cm_per_px = _resolve_scale_cm_per_px(rows, mids, binding, scale=scale)
        iso_dist_px = req_dist_cm / scale_cm_per_px

        obs_isolated_frames: list[int] = []
        obs_all_frames: list[int] = []
        seen_frames: set[int] = set()
        for idx, row in enumerate(rows):
            fn = int(row.get("frame", row.get("source_frame", start + idx)))
            if not (start <= fn < end) or fn in seen_frames:
                continue
            seen_frames.add(fn)
            det_map = _detection_map(row)
            if target_id not in det_map:
                continue
            obs_all_frames.append(fn)
            c_target = _extract_center_px(det_map[target_id])
            if c_target is None:
                continue
            other_dists = []
            for oid, odet in det_map.items():
                if oid == target_id:
                    continue
                c_other = _extract_center_px(odet)
                if c_other is not None:
                    other_dists.append(float(np.linalg.norm(c_target - c_other)))
            if other_dists and min(other_dists) >= iso_dist_px * 0.75:
                obs_isolated_frames.append(fn)

        obs_all_frames.sort()
        obs_isolated_frames.sort()

        if not obs_all_frames:
            continue

        if len(obs_isolated_frames) / max(len(obs_all_frames), 1) < min_isolated_fraction:
            continue

        snap_frames = int(round(2.0 * fps))
        true_s = start if (obs_all_frames[0] - start) <= snap_frames else obs_all_frames[0]
        if end - (obs_all_frames[-1] + 1) <= snap_frames:
            true_e = end
        else:
            true_e = obs_all_frames[-1] + 1

        sub_intervals: list[tuple[int, int]] = []
        if max_frames is None or (true_e - true_s) <= max_frames:
            sub_intervals.append((true_s, true_e))
        else:
            cur = true_s
            while cur < true_e:
                if cur == true_s:
                    cs = true_s
                else:
                    rem = [f for f in obs_all_frames if cur <= f < true_e]
                    if not rem:
                        break
                    cs = rem[0]
                if (true_e - cs) <= max_frames:
                    if cs > true_s:
                        rem_tail = [f for f in obs_all_frames if cs <= f < true_e]
                        if rem_tail:
                            sub_intervals.append((cs, rem_tail[-1] + 1))
                    else:
                        sub_intervals.append((cs, true_e))
                    break
                cap_e = cs + max_frames
                within = [f for f in obs_all_frames if cs <= f < cap_e]
                if not within:
                    cur = cap_e
                    continue
                ce = within[-1] + 1
                sub_intervals.append((cs, ce))
                cur = ce

        for sub_s, sub_e in sub_intervals:
            sub_obs_all = [f for f in obs_all_frames if sub_s <= f < sub_e]
            sub_obs_iso = [f for f in obs_isolated_frames if sub_s <= f < sub_e]
            if not sub_obs_all or not sub_obs_iso:
                continue
            if len(sub_obs_iso) / max(len(sub_obs_all), 1) < min_isolated_fraction:
                continue

            dur_s = (sub_e - sub_s) / fps
            if dur_s <= req_dur + 1e-9:
                continue
            if eff_max_duration_s is not None and dur_s > eff_max_duration_s + 1e-9:
                continue

            cropped = update_segment_bounds(event, sub_s, sub_e, fps, suffix="isolation_crop")

            supp_intervals: list[list[int]] = []
            curr_s = sub_obs_iso[0]
            prev = curr_s
            for fn in sub_obs_iso[1:]:
                if fn == prev + 1:
                    prev = fn
                else:
                    supp_intervals.append([curr_s, prev + 1])
                    curr_s = fn
                    prev = fn
            supp_intervals.append([curr_s, prev + 1])

            cropped["canonical_support_frame_intervals"] = supp_intervals
            cropped["canonical_support_frame_count"] = sum(e - s for s, e in supp_intervals)

            if qualify_clip_duration(
                cropped,
                fps,
                parameters=params,
                enforce_max_duration=(eff_max_duration_s is not None),
            )["ok"]:
                refined.append(cropped)

    return refined
