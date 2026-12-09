"""Dispersal behavior segment clipping and origin-member recovery."""
from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mouse_behavior.behavior.segment_clipping_common import (
    MAX_DURATION_S_BY_BEHAVIOR,
    _detection_map,
    _extract_center_px,
    _resolve_fps,
    _resolve_parameters,
    _resolve_scale_cm_per_px,
    normalize_behavior_key,
    qualify_clip_duration,
    update_segment_bounds,
)
from mouse_behavior.evaluation.exported_dataset_models import HeuristicParameters

__all__ = [
    "refine_dispersal_segments",
]


def _recover_dispersal_origin_members(
    search_rows: Sequence[Mapping[str, Any]],
    in_rows: Sequence[Mapping[str, Any]],
    raw_mids: list[int],
    cluster_radius_px: float,
) -> list[int]:
    """Recover full >=3 compact origin group around onset when raw dispersal lists 2 departing IDs."""
    raw_set = set(raw_mids)
    in_counts: Counter[int] = Counter()
    for row in in_rows:
        for tid in _detection_map(row):
            in_counts[int(tid)] += 1

    best_origin_frame: int | None = None
    best_anchor: np.ndarray | None = None
    best_rad = float("inf")
    for row in search_rows:
        fn = int(row.get("frame", row.get("source_frame", 0)))
        dmap = _detection_map(row)
        pts = []
        for m in raw_mids:
            if m in dmap:
                c = _extract_center_px(dmap[m])
                if c is not None:
                    pts.append(c)
        if len(pts) == len(raw_mids):
            arr = np.asarray(pts, dtype=float)
            anchor = arr.mean(axis=0)
            rad = float(np.linalg.norm(arr - anchor, axis=1).mean())
            if rad <= cluster_radius_px and (best_origin_frame is None or rad < best_rad):
                best_origin_frame = fn
                best_anchor = anchor
                best_rad = rad

    if best_origin_frame is None or best_anchor is None:
        return raw_mids

    recovered = set(raw_set)
    seen_outside_at_origin: set[int] = set()
    first_seen_after: dict[int, tuple[int, np.ndarray]] = {}
    for row in search_rows:
        fn = int(row.get("frame", row.get("source_frame", 0)))
        dmap = _detection_map(row)
        if fn == best_origin_frame:
            for tid, det in dmap.items():
                if tid in raw_set or in_counts[tid] < 2:
                    continue
                c = _extract_center_px(det)
                if c is None:
                    continue
                if float(np.linalg.norm(c - best_anchor)) <= cluster_radius_px:
                    recovered.add(int(tid))
                else:
                    seen_outside_at_origin.add(int(tid))
        elif fn > best_origin_frame:
            for tid, det in dmap.items():
                if (
                    tid in raw_set
                    or tid in recovered
                    or tid in seen_outside_at_origin
                    or tid in first_seen_after
                    or in_counts[tid] < 2
                ):
                    continue
                c = _extract_center_px(det)
                if c is not None:
                    first_seen_after[int(tid)] = (fn, c)
    for tid, (_, pos) in first_seen_after.items():
        if float(np.linalg.norm(pos - best_anchor)) <= cluster_radius_px:
            recovered.add(tid)
    return sorted(recovered)


def _extract_box_px(det: Mapping[str, Any]) -> np.ndarray | None:
    raw = det.get("box", det.get("bbox"))
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) == 4:
        arr = np.asarray(raw, dtype=float)
        if np.isfinite(arr).all() and arr[2] > arr[0] and arr[3] > arr[1]:
            return arr
    return None


def _box_gap_px(box_a: np.ndarray | None, box_b: np.ndarray | None) -> float:
    if box_a is None or box_b is None:
        return float("inf")
    dx = max(0.0, float(box_a[0] - box_b[2]), float(box_b[0] - box_a[2]))
    dy = max(0.0, float(box_a[1] - box_b[3]), float(box_b[1] - box_a[3]))
    return float(math.hypot(dx, dy))


def _pts_boxes_connected(
    pts: np.ndarray,
    boxes: Sequence[np.ndarray | None],
    radius_px: float,
    box_gap_px: float,
) -> bool:
    """True when all observed points form one connected component under center or body-box proximity."""
    from mouse_behavior.evaluation.group_event_geometry import _components

    n = len(pts)
    if n < 2:
        return False
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    adj = dists <= float(radius_px) + 1e-9
    for i in range(n):
        bi = boxes[i]
        if bi is None:
            continue
        for j in range(i + 1, n):
            bj = boxes[j]
            if bj is not None and _box_gap_px(bi, bj) <= float(box_gap_px) + 1e-9:
                adj[i, j] = adj[j, i] = True
    np.fill_diagonal(adj, False)
    return len(_components(adj, np.ones(n, dtype=bool))) == 1


def _filter_dispersal_origin_members(
    origin_rows: Sequence[Mapping[str, Any]],
    fallback_rows: Sequence[Mapping[str, Any]],
    mids: list[int],
    cluster_radius_px: float,
    join_window_frames: int,
) -> tuple[list[int], list[int]]:
    """Prune physically disconnected non-cluster outlier mice from a dispersal candidate.

    Finds the largest connected pile region among ``mids`` near dispersal onset
    (under center distance <= ``cluster_radius_px`` or tight body-box proximity),
    preserving compact clumps, L-piles, and elongated chains ("string-of-pearls")
    without imposing a circular centroid cap, while removing truly disconnected
    distant mice (e.g. a bottom-left corner mouse when the pile is top-right).
    """
    if len(mids) < 3:
        return list(mids), []

    from mouse_behavior.evaluation.group_event_geometry import _components

    box_gap_limit_px = 0.10 * float(cluster_radius_px)

    def _find_core(
        scan_rows: Sequence[Mapping[str, Any]],
    ) -> tuple[int | None, np.ndarray | None, list[int], dict[int, np.ndarray], dict[int, np.ndarray | None]]:
        best_frame: int | None = None
        best_anchor: np.ndarray | None = None
        best_core: list[int] = []
        best_pts_map: dict[int, np.ndarray] = {}
        best_boxes_map: dict[int, np.ndarray | None] = {}
        best_key: tuple[int, float, int] | None = None
        for row in scan_rows:
            fn = int(row.get("frame", row.get("source_frame", 0)))
            dmap = _detection_map(row)
            obs_ids: list[int] = []
            obs_pts: list[np.ndarray] = []
            obs_boxes: list[np.ndarray | None] = []
            for m in mids:
                if m in dmap:
                    c = _extract_center_px(dmap[m])
                    if c is not None:
                        obs_ids.append(int(m))
                        obs_pts.append(c)
                        obs_boxes.append(_extract_box_px(dmap[m]))
            if len(obs_ids) < 2:
                continue
            pts = np.asarray(obs_pts, dtype=float)
            dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            adj = dists <= float(cluster_radius_px) + 1e-9
            for i in range(len(obs_ids)):
                bi = obs_boxes[i]
                if bi is None:
                    continue
                for j in range(i + 1, len(obs_ids)):
                    bj = obs_boxes[j]
                    if bj is not None and _box_gap_px(bi, bj) <= box_gap_limit_px + 1e-9:
                        adj[i, j] = adj[j, i] = True
            np.fill_diagonal(adj, False)
            for comp in _components(adj, np.ones(len(obs_ids), dtype=bool)):
                if len(comp) < 2:
                    continue
                comp_idx = list(comp)
                anchor = np.median(pts[comp_idx], axis=0)
                mean_pair = float(dists[np.ix_(comp_idx, comp_idx)].mean())
                key = (int(len(comp_idx)), -mean_pair, -fn)
                if best_key is None or key > best_key:
                    best_key = key
                    best_frame = fn
                    best_anchor = anchor
                    best_core = [obs_ids[int(k)] for k in comp_idx]
                    best_pts_map = {obs_ids[int(k)]: pts[int(k)] for k in comp_idx}
                    best_boxes_map = {obs_ids[int(k)]: obs_boxes[int(k)] for k in comp_idx}
        return best_frame, best_anchor, best_core, best_pts_map, best_boxes_map

    core_frame, core_anchor, core_ids, kept_pts, kept_boxes = _find_core(origin_rows)
    active_rows = origin_rows
    if core_frame is None or core_anchor is None:
        core_frame, core_anchor, core_ids, kept_pts, kept_boxes = _find_core(fallback_rows)
        active_rows = fallback_rows
    if core_frame is None or core_anchor is None:
        return list(mids), []

    kept: set[int] = set(core_ids)
    # Check remaining mids within ±join_window_frames of core_frame using connected-region attachment.
    visible_at_core: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    nearest_in_window: dict[int, tuple[int, np.ndarray, np.ndarray | None]] = {}
    for row in active_rows:
        fn = int(row.get("frame", row.get("source_frame", 0)))
        dt = abs(fn - core_frame)
        if dt > join_window_frames:
            continue
        dmap = _detection_map(row)
        for m in mids:
            if m in kept or m not in dmap:
                continue
            c = _extract_center_px(dmap[m])
            if c is None:
                continue
            bx = _extract_box_px(dmap[m])
            if fn == core_frame:
                visible_at_core[m] = (c, bx)
            elif m not in nearest_in_window or dt < nearest_in_window[m][0]:
                nearest_in_window[m] = (dt, c, bx)

    candidates: list[tuple[int, int, np.ndarray, np.ndarray | None]] = []
    for m in mids:
        if m in kept:
            continue
        if m in visible_at_core:
            candidates.append((0, m, visible_at_core[m][0], visible_at_core[m][1]))
        elif m in nearest_in_window:
            candidates.append((nearest_in_window[m][0], m, nearest_in_window[m][1], nearest_in_window[m][2]))
    candidates.sort(key=lambda item: (item[0], float(np.linalg.norm(item[2] - core_anchor))))

    changed = True
    while changed:
        changed = False
        for _, m, pt, bx in candidates:
            if m in kept:
                continue
            pile_arr = np.asarray(list(kept_pts.values()), dtype=float)
            d_pile = float(np.min(np.linalg.norm(pile_arr - pt, axis=1)))
            attached = d_pile <= float(cluster_radius_px) + 1e-9
            if not attached and bx is not None:
                attached = any(
                    kb is not None and _box_gap_px(bx, kb) <= box_gap_limit_px + 1e-9
                    for kb in kept_boxes.values()
                )
            if attached:
                kept.add(m)
                kept_pts[m] = pt
                kept_boxes[m] = bx
                changed = True

    retained = [m for m in mids if m in kept]
    pruned = [m for m in mids if m not in kept]
    return retained, pruned


def refine_dispersal_segments(
    events: Sequence[Mapping[str, Any]],
    store: Any,
    binding: Mapping[str, Any] | None = None,
    *,
    scale: Mapping[str, Any] | None = None,
    parameters: HeuristicParameters | None = None,
    min_duration_s: float = 5.0,
    max_duration_s: float | None = MAX_DURATION_S_BY_BEHAVIOR["dispersal"],
    cluster_radius_px: float | None = None,
    min_radius_gain_px: float | None = None,
    min_net_gain_px: float | None = None,
) -> list[dict[str, Any]]:
    """Fine-crop dispersal segments from compact/motion onset through sustained separation."""
    fps = _resolve_fps(binding)
    params = _resolve_parameters(binding, parameters)
    eff_min_duration_s = (
        float(params.dispersal_min_duration_s) if min_duration_s == 5.0 else float(min_duration_s)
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
    binding_scale = (
        binding.get("scale")
        if isinstance(binding, Mapping) and isinstance(binding.get("scale"), Mapping)
        else {}
    )
    binding_video = (
        binding.get("source_video")
        if isinstance(binding, Mapping) and isinstance(binding.get("source_video"), Mapping)
        else {}
    )
    has_explicit_scale = any(
        isinstance(m, Mapping)
        and ("cm_per_pixel" in m or "px_per_cm" in m or "scale_px_per_cm" in m)
        for m in (scale, binding_scale, binding_video, binding)
    )
    lookback_frames = int(round(4.0 * fps))
    early_cutoff_frames = int(round(1.5 * fps))
    snap_gap_frames = int(round(2.0 * fps))
    reconv_min_frames = max(3, int(round(0.5 * fps)))
    quiet_tail_limit_frames = int(round(6.0 * fps))
    settle_hold_frames = int(round(2.0 * fps))

    refined: list[dict[str, Any]] = []
    for event in events:
        if (
            normalize_behavior_key(str(event.get("canonical_behavior") or event.get("behavior") or ""))
            != "dispersal"
        ):
            refined.append(copy.deepcopy(dict(event)))
            continue
        start = int(event["start_frame"])
        end = int(event["end_frame"])
        raw_mids = list(dict.fromkeys(int(m) for m in event.get("mouse_ids", ())))
        if len(raw_mids) < 2 or end <= start:
            continue
        rows = list(store.rows(start, end))
        if not rows:
            continue

        cm_per_px = _resolve_scale_cm_per_px(rows, raw_mids, binding, scale=scale)
        scale_factor = (0.10 / max(cm_per_px, 1e-6)) if has_explicit_scale else 1.0
        eff_cluster_radius_px = (
            float(cluster_radius_px)
            if cluster_radius_px is not None
            else 120.0 * max(1.0, scale_factor)
        )
        eff_min_radius_gain_px = (
            float(min_radius_gain_px)
            if min_radius_gain_px is not None
            else 35.0 * scale_factor
        )
        eff_min_net_gain_px = (
            float(min_net_gain_px) if min_net_gain_px is not None else 25.0 * scale_factor
        )

        lb_start = max(0, start - lookback_frames)
        pre_rows = list(store.rows(lb_start, start)) if lb_start < start else []

        departing_subset: list[int] | None = None
        pruned_outliers: list[int] = []
        mids = list(raw_mids)
        origin_search_rows = pre_rows + [
            r for r in rows if int(r.get("frame", r.get("source_frame", 0))) <= start + early_cutoff_frames
        ]
        if not origin_search_rows:
            origin_search_rows = pre_rows + rows
        if len(mids) < 3:
            recovered_mids = _recover_dispersal_origin_members(
                origin_search_rows,
                rows,
                raw_mids,
                eff_cluster_radius_px,
            )
            if len(recovered_mids) < 3 and len(origin_search_rows) < len(pre_rows) + len(rows):
                recovered_mids = _recover_dispersal_origin_members(
                    pre_rows + rows,
                    rows,
                    raw_mids,
                    eff_cluster_radius_px,
                )
            if len(recovered_mids) < 3:
                continue
            departing_subset = list(raw_mids)
            mids = recovered_mids
        else:
            filtered_mids, pruned_outliers = _filter_dispersal_origin_members(
                origin_search_rows,
                pre_rows + rows,
                mids,
                eff_cluster_radius_px,
                join_window_frames=early_cutoff_frames,
            )
            if len(filtered_mids) < 3:
                continue
            mids = filtered_mids

        obs_counts: dict[int, int] = {m: 0 for m in mids}
        in_counts: dict[int, int] = {m: 0 for m in mids}
        box_gap_limit_px = 0.10 * eff_cluster_radius_px
        pre_rads: list[tuple[int, int, float, bool]] = []
        for row in pre_rows:
            fn = int(row.get("frame", row.get("source_frame", 0)))
            det_map = _detection_map(row)
            centers = []
            boxes = []
            for m in mids:
                if m in det_map:
                    c = _extract_center_px(det_map[m])
                    if c is not None:
                        obs_counts[m] += 1
                        centers.append(c)
                        boxes.append(_extract_box_px(det_map[m]))
            if len(centers) >= 2:
                pts = np.asarray(centers, dtype=float)
                rad = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).mean())
                conn = _pts_boxes_connected(pts, boxes, eff_cluster_radius_px, box_gap_limit_px)
                pre_rads.append((fn, len(centers), rad, conn))

        rads: list[tuple[int, int, float, np.ndarray | None, bool]] = []
        dep_rads: list[float] = []
        for row in rows:
            fn = int(row.get("frame", row.get("source_frame", 0)))
            det_map = _detection_map(row)
            centers = []
            boxes = []
            dep_centers = []
            for m in mids:
                if m in det_map:
                    c = _extract_center_px(det_map[m])
                    if c is not None:
                        obs_counts[m] += 1
                        in_counts[m] += 1
                        centers.append(c)
                        boxes.append(_extract_box_px(det_map[m]))
                        if departing_subset is not None and m in departing_subset:
                            dep_centers.append(c)
            if len(centers) >= 2:
                pts = np.asarray(centers, dtype=float)
                rad = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).mean())
                conn = _pts_boxes_connected(pts, boxes, eff_cluster_radius_px, box_gap_limit_px)
                rads.append((fn, len(centers), rad, pts.mean(axis=0), conn))
            if departing_subset is not None and len(dep_centers) >= 2:
                dpts = np.asarray(dep_centers, dtype=float)
                dep_rads.append(float(np.linalg.norm(dpts - dpts.mean(axis=0), axis=1).mean()))

        if len(rads) < 10 or sum(1 for cnt in in_counts.values() if cnt >= 2) < 3:
            continue
        if any(obs_counts[m] < 1 for m in mids):
            continue

        frames_arr = np.array([r[0] for r in rads], dtype=int)
        nobs_arr = np.array([r[1] for r in rads], dtype=int)
        vals_arr = np.array([r[2] for r in rads], dtype=float)
        conn_arr = np.array([r[4] for r in rads], dtype=bool)
        first_obs_frame = int(frames_arr[0])

        early_all_compact = [
            i
            for i in range(len(rads))
            if int(frames_arr[i]) <= start + early_cutoff_frames
            and int(nobs_arr[i]) == len(mids)
            and (float(vals_arr[i]) <= eff_cluster_radius_px or bool(conn_arr[i]))
        ]
        early_any_compact = [
            i
            for i in range(len(rads))
            if int(frames_arr[i]) <= start + early_cutoff_frames
            and (float(vals_arr[i]) <= eff_cluster_radius_px or bool(conn_arr[i]))
        ]
        if early_all_compact or early_any_compact:
            cand_compact = early_all_compact if early_all_compact else early_any_compact
            new_s = start if (first_obs_frame - start) <= snap_gap_frames else first_obs_frame
            if early_all_compact:
                all_compact = [
                    i
                    for i in range(len(rads))
                    if int(nobs_arr[i]) == len(mids)
                    and (float(vals_arr[i]) <= eff_cluster_radius_px or bool(conn_arr[i]))
                ]
                origin_rad = float(
                    min(vals_arr[i] for i in all_compact[: max(1, len(early_all_compact) + 30)])
                )
            else:
                origin_rad = float(min(vals_arr[i] for i in cand_compact))
        else:
            pre_all_compact = [
                r[2]
                for r in pre_rads
                if r[1] == len(mids) and (r[2] <= eff_cluster_radius_px or r[3])
            ]
            pre_any_compact = [
                r[2] for r in pre_rads if (r[2] <= eff_cluster_radius_px or r[3])
            ]
            if pre_all_compact or pre_any_compact:
                origin_rad = float(min(pre_all_compact if pre_all_compact else pre_any_compact))
                new_s = start if (first_obs_frame - start) <= snap_gap_frames else first_obs_frame
            else:
                all_compact = [
                    i
                    for i in range(len(rads))
                    if int(nobs_arr[i]) == len(mids)
                    and (float(vals_arr[i]) <= eff_cluster_radius_px or bool(conn_arr[i]))
                ]
                any_compact = [
                    i
                    for i in range(len(rads))
                    if (float(vals_arr[i]) <= eff_cluster_radius_px or bool(conn_arr[i]))
                ]
                chosen = all_compact if all_compact else any_compact
                if not chosen:
                    continue
                new_s = int(frames_arr[chosen[0]])
                origin_rad = float(vals_arr[chosen[0]])

        after_indices = [i for i in range(len(rads)) if int(frames_arr[i]) >= new_s]
        if not after_indices:
            continue
        peak_i = max(after_indices, key=lambda idx: vals_arr[idx])
        peak_rad = float(vals_arr[peak_i])
        dep_gain_ok = (
            departing_subset is not None
            and len(dep_rads) >= 2
            and (max(dep_rads) - min(dep_rads)) >= eff_min_radius_gain_px
            and (peak_rad - origin_rad) >= min(eff_min_radius_gain_px, 2.0 / max(cm_per_px, 1e-6))
        )
        if (peak_rad - origin_rad) < eff_min_radius_gain_px and not dep_gain_ok:
            continue

        tail_cut_i: int | None = None
        low_streak: list[int] = []
        for idx in range(peak_i + 1, len(rads)):
            if (float(vals_arr[idx]) - origin_rad) < eff_min_net_gain_px:
                low_streak.append(idx)
                if len(low_streak) >= reconv_min_frames:
                    tail_cut_i = low_streak[0]
                    break
            else:
                low_streak.clear()

        if tail_cut_i is not None:
            exp_before = [
                idx
                for idx in range(peak_i, tail_cut_i)
                if (float(vals_arr[idx]) - origin_rad) >= eff_min_net_gain_px
            ]
            if not exp_before:
                continue
            new_e = int(frames_arr[exp_before[-1]]) + 1
        else:
            exp_indices = [
                idx
                for idx in after_indices
                if (float(vals_arr[idx]) - origin_rad) >= eff_min_net_gain_px
            ]
            if not exp_indices:
                continue
            last_exp_f = int(frames_arr[exp_indices[-1]])
            new_e = (
                end
                if (end - (last_exp_f + 1)) <= snap_gap_frames
                else (last_exp_f + 1)
            )

        # Trim prolonged post-departure quiet tail when exceeding 6.0s after peak or exceeding max_duration_s
        post_peak_indices = [
            idx for idx in range(peak_i, len(rads)) if int(frames_arr[idx]) < new_e
        ]
        if len(post_peak_indices) > 2:
            post_tail_frames = int(frames_arr[post_peak_indices[-1]]) - int(frames_arr[peak_i])
            if post_tail_frames > quiet_tail_limit_frames or (
                max_frames is not None and (new_e - new_s) > max_frames
            ):
                rad_diffs = np.abs(np.diff(vals_arr[post_peak_indices]))
                quiet_thresh_px = 1.5 * scale_factor
                last_active_idx = peak_i
                for pos_k, d_rad in enumerate(rad_diffs):
                    if d_rad >= quiet_thresh_px:
                        last_active_idx = post_peak_indices[pos_k + 1]
                active_end_f = int(frames_arr[last_active_idx]) + settle_hold_frames + 1
                if (new_e - active_end_f) > int(round(fps)) and (active_end_f - new_s) / fps > eff_min_duration_s:
                    cands_e = [
                        idx
                        for idx in post_peak_indices
                        if int(frames_arr[idx]) < active_end_f
                        and (float(vals_arr[idx]) - origin_rad) >= eff_min_net_gain_px
                        and int(nobs_arr[idx]) == len(mids)
                    ]
                    if cands_e:
                        new_e = int(frames_arr[cands_e[-1]]) + 1

        # Trim excess compact pre-departure idle prefix & enforce max_duration_s (15.0s)
        if max_frames is not None and (new_e - new_s) > max_frames:
            rise_thresh = origin_rad + max(10.0 * scale_factor, 0.20 * eff_min_radius_gain_px)
            rise_candidates = [
                idx
                for idx in after_indices
                if idx <= peak_i and float(vals_arr[idx]) >= rise_thresh
            ]
            if rise_candidates:
                onset_idx = rise_candidates[0]
                prefix_keep = int(round(1.5 * fps))
                cand_s = max(new_s, int(frames_arr[onset_idx]) - prefix_keep)
                if (new_e - cand_s) / fps > eff_min_duration_s and cand_s > new_s:
                    obs_s = [
                        idx for idx in after_indices
                        if int(frames_arr[idx]) >= cand_s and int(nobs_arr[idx]) == len(mids)
                    ]
                    if obs_s:
                        new_s = int(frames_arr[obs_s[0]])
            if (new_e - new_s) > max_frames:
                cap_e = new_s + max_frames
                within_cap = [
                    idx
                    for idx in range(len(rads))
                    if new_s <= int(frames_arr[idx]) < cap_e
                    and int(nobs_arr[idx]) == len(mids)
                    and (float(vals_arr[idx]) - origin_rad) >= eff_min_net_gain_px
                ]
                if not within_cap:
                    within_cap = [
                        idx
                        for idx in range(len(rads))
                        if new_s <= int(frames_arr[idx]) < cap_e
                        and (float(vals_arr[idx]) - origin_rad) >= eff_min_net_gain_px
                    ]
                if not within_cap:
                    continue
                new_e = int(frames_arr[within_cap[-1]]) + 1
                sub_vals = [
                    float(vals_arr[idx])
                    for idx in range(len(rads))
                    if new_s <= int(frames_arr[idx]) < new_e
                ]
                if not sub_vals or (max(sub_vals) - origin_rad) < eff_min_radius_gain_px:
                    if not dep_gain_ok:
                        continue

        dur_s = (new_e - new_s) / fps
        if dur_s <= eff_min_duration_s + 1e-9:
            continue
        if eff_max_duration_s is not None and dur_s > eff_max_duration_s + 1e-9:
            continue

        cropped = update_segment_bounds(event, new_s, new_e, fps, suffix="dispersal_crop")
        if departing_subset is not None:
            cropped["departing_mouse_ids"] = departing_subset
            cropped["mouse_ids"] = list(mids)
        elif pruned_outliers:
            cropped["mouse_ids"] = list(mids)
            cropped["pruned_distant_mouse_ids"] = pruned_outliers
        if qualify_clip_duration(
            cropped,
            fps,
            parameters=params,
            enforce_max_duration=(eff_max_duration_s is not None),
        )["ok"]:
            refined.append(cropped)
    return refined
