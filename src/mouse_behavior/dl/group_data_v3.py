"""NumPy-only 10 Hz data preparation for Group v3.1 collective behavior models.

Ported from Group v3.1 reference source with self-contained builders for
``TrackStore`` / export-order rows and already-reordered ``ExportedFeatures``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from mouse_behavior.evaluation.exported_dataset_models import ExportedFeatures

KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "base_of_neck",
    "left_hip",
    "right_hip",
    "base_of_tail",
)

# TrackStore / exported tracks.json order is:
# (nose, right_ear, left_ear, base_of_neck, left_hip, right_hip, base_of_tail).
EXPORT_TO_INTERNAL_KP_PERMUTATION: tuple[int, ...] = (0, 2, 1, 3, 4, 5, 6)

DATASET_BEHAVIOR_NAMES: tuple[str, ...] = (
    "none",
    "Social clustering",
    "Huddling",
    "Group locomotion",
    "Dispersal",
)

LEGACY_TO_DATASET_NAME: dict[str, str] = {
    "none": "none",
    "aggregation": "Social clustering",
    "huddle": "Huddling",
    "synchrony": "Group locomotion",
    "dispersion": "Dispersal",
}

DATASET_TO_CANONICAL_BEHAVIOR: dict[str, str] = {
    "Social clustering": "social_clustering",
    "Huddling": "huddle",
    "Group locomotion": "group_locomotion",
    "Dispersal": "dispersal",
}

CANONICAL_TO_DATASET_BEHAVIOR: dict[str, str] = {
    v: k for k, v in DATASET_TO_CANONICAL_BEHAVIOR.items()
}

DATASET_BEHAVIOR_ZH: dict[str, str] = {
    "none": "无群体目标行为",
    "Social clustering": "社会聚集",
    "Huddling": "扎堆",
    "Group locomotion": "群体同步运动",
    "Dispersal": "群体分散",
}

MIN_DURATION_RULES_SEC: dict[str, float] = {
    "aggregation": 3.0,
    "huddle": 5.0,
    "synchrony": 3.0,
    "dispersion": 5.0,
}

DISPERSION_MIN_SEPARATION_CM = 5.0
TORSO_CM_REF = 4.75
TARGET_HZ = 10.0
MAX_WINDOW_STEPS = 160  # 16.0 s at 10 Hz


@dataclass
class GroupClipRaw:
    clip_id: str
    session_id: str
    width: int
    height: int
    fps: float
    frame_count: int
    torso_px: float
    cm_per_pixel: float
    ids: list[int]
    timestamps: np.ndarray        # [T_raw] float64 seconds from clip start
    raw_xy: np.ndarray            # [N, T_raw, 7, 2] float32 pixels
    confidence: np.ndarray        # [N, T_raw, 7] float32
    point_mask: np.ndarray        # [N, T_raw, 7] bool
    observation_mask: np.ndarray  # [N, T_raw] bool
    boxes: np.ndarray             # [N, T_raw, 4] float32 pixels
    box_valid: np.ndarray         # [N, T_raw] bool
    source_video: str = ""
    source_start_frame: int = 0


@dataclass
class Resampled10HzClip:
    clip_id: str
    session_id: str
    ids: list[int]
    fps_raw: float
    frame_count_raw: int
    torso_px: float
    cm_per_pixel: float
    duration_s: float
    timestamps_10hz: np.ndarray   # [T] float32
    center_xy: np.ndarray         # [N, T, 2] float32 (BL units)
    velocity_xy: np.ndarray       # [N, T, 2] float32 (BL/s)
    heading_xy: np.ndarray        # [N, T, 2] float32 unit vector
    torso_ratio: np.ndarray       # [N, T] float32 (torso / L_torso)
    mean_conf: np.ndarray         # [N, T] float32
    valid_mask: np.ndarray        # [N, T] bool
    kps_xy: np.ndarray            # [N, T, 7, 2] float32 (BL units)
    kps_mask: np.ndarray          # [N, T, 7] bool
    raw_frame_bounds: np.ndarray  # [T, 2] int32 [start_raw, end_raw_excl]


def _estimate_torso_px(
    raw_xy: np.ndarray,
    point_mask: np.ndarray,
    width: int,
    height: int,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[float, float]:
    """Return (torso_px, cm_per_pixel) using explicit scale or self-calibration."""
    if metadata is not None:
        ds = metadata.get("distance_scale")
        if isinstance(ds, Mapping) and ds.get("cm_per_pixel") is not None:
            cm_px = float(ds["cm_per_pixel"])
            if math.isfinite(cm_px) and cm_px > 0.0:
                return TORSO_CM_REF / cm_px, cm_px

    # neck=3, tail=6
    neck_tail_valid = point_mask[..., 3] & point_mask[..., 6]
    if int(neck_tail_valid.sum()) >= 5:
        diffs = raw_xy[..., 3, :] - raw_xy[..., 6, :]
        dists = np.linalg.norm(diffs, axis=-1)[neck_tail_valid]
        max_dim = float(max(width, height))
        dists = dists[(dists > 8.0) & (dists < 0.45 * max_dim)]
        if len(dists) >= 5:
            torso_px = float(np.median(dists))
            return torso_px, TORSO_CM_REF / torso_px

    # fallback: nose(0) to tail(6)
    nose_tail_valid = point_mask[..., 0] & point_mask[..., 6]
    if int(nose_tail_valid.sum()) >= 5:
        diffs = raw_xy[..., 0, :] - raw_xy[..., 6, :]
        dists = np.linalg.norm(diffs, axis=-1)[nose_tail_valid]
        max_dim = float(max(width, height))
        dists = dists[(dists > 12.0) & (dists < 0.65 * max_dim)]
        if len(dists) >= 5:
            torso_px = 0.678 * float(np.median(dists))
            return torso_px, TORSO_CM_REF / torso_px

    torso_px = 0.025 * float(max(width, height))
    return torso_px, TORSO_CM_REF / torso_px


def build_group_clip_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    frame_count: int,
    fps: float,
    width: int = 0,
    height: int = 0,
    cm_per_pixel: float | None = None,
    frame_origin: int = 0,
    reorder_export_keypoints: bool = True,
    confidence_threshold: float = 0.2,
    clip_id: str = "chunk",
    session_id: str = "video",
) -> GroupClipRaw | None:
    """Build a ``GroupClipRaw`` strictly from track rows observed inside this window.

    Returns ``None`` when fewer than 3 distinct track IDs are observed or when
    ``frame_count <= 0``.
    """
    if frame_count <= 0 or not math.isfinite(float(fps)) or float(fps) <= 0.0:
        return None
    fps_val = float(fps)
    row_map: dict[int, Mapping[str, Any]] = {}
    id_set: set[int] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        raw_fn = row.get("frame")
        if raw_fn is None:
            raw_fn = row.get("source_frame")
        if raw_fn is None:
            continue
        frame = int(raw_fn) - int(frame_origin)
        if not (0 <= frame < frame_count):
            continue
        row_map[frame] = row
        for det in row.get("detections") or ():
            if isinstance(det, Mapping) and det.get("track_id") is not None:
                id_set.add(int(det["track_id"]))

    ids = sorted(id_set)
    if len(ids) < 3 or not row_map:
        return None

    has_explicit_dims = int(width) > 0 and int(height) > 0
    max_x = 0.0
    max_y = 0.0
    id_index = {tid: i for i, tid in enumerate(ids)}
    n_mice = len(ids)
    perm = list(EXPORT_TO_INTERNAL_KP_PERMUTATION) if reorder_export_keypoints else list(range(7))

    raw_xy = np.zeros((n_mice, frame_count, 7, 2), dtype=np.float32)
    confidence = np.zeros((n_mice, frame_count, 7), dtype=np.float32)
    point_mask = np.zeros((n_mice, frame_count, 7), dtype=bool)
    observation_mask = np.zeros((n_mice, frame_count), dtype=bool)
    boxes = np.zeros((n_mice, frame_count, 4), dtype=np.float32)
    box_valid = np.zeros((n_mice, frame_count), dtype=bool)
    timestamps = np.arange(frame_count, dtype=np.float64) / max(fps_val, 1e-3)
    time_origin: float | None = None

    for frame in sorted(row_map):
        row = row_map[frame]
        if row.get("time") is not None:
            t_raw = float(row["time"])
            if math.isfinite(t_raw):
                if time_origin is None:
                    time_origin = t_raw - (frame / fps_val)
                timestamps[frame] = t_raw - time_origin
        for det in row.get("detections") or ():
            if not isinstance(det, Mapping) or det.get("track_id") is None:
                continue
            idx = id_index[int(det["track_id"])]
            box = det.get("box")
            has_valid_box = False
            if box is not None and len(box) == 4:
                b_arr = np.asarray(box, dtype=np.float32)
                if np.isfinite(b_arr).all() and b_arr[2] > b_arr[0] and b_arr[3] > b_arr[1]:
                    boxes[idx, frame] = b_arr
                    box_valid[idx, frame] = True
                    has_valid_box = True
                    if not has_explicit_dims:
                        max_x = max(max_x, float(b_arr[2]))
                        max_y = max(max_y, float(b_arr[3]))

            raw_kp = det.get("keypoints") or ()
            has_valid_kp = False
            if len(raw_kp) == 7:
                cleaned_kp = [
                    [np.nan, np.nan, 0.0]
                    if (
                        pt is None
                        or len(pt) < 3
                        or pt[0] is None
                        or pt[1] is None
                        or pt[2] is None
                    )
                    else [float(pt[0]), float(pt[1]), float(pt[2])]
                    for pt in raw_kp
                ]
                kp = np.asarray(cleaned_kp, dtype=np.float32)[perm]
                valid = np.isfinite(kp).all(axis=-1)
                valid &= (kp[:, 2] >= confidence_threshold) & (kp[:, 2] <= 1.0)
                if has_explicit_dims:
                    valid &= (kp[:, 0] >= -5.0) & (kp[:, 0] <= float(width) + 5.0)
                    valid &= (kp[:, 1] >= -5.0) & (kp[:, 1] <= float(height) + 5.0)
                elif valid.any():
                    max_x = max(max_x, float(np.max(kp[valid, 0])))
                    max_y = max(max_y, float(np.max(kp[valid, 1])))
                raw_xy[idx, frame] = np.where(valid[:, None], kp[:, :2], 0.0)
                confidence[idx, frame] = np.where(valid, kp[:, 2], 0.0)
                point_mask[idx, frame] = valid
                has_valid_kp = bool(valid.any())
            if has_valid_kp or has_valid_box:
                observation_mask[idx, frame] = True

    if frame_count >= 2:
        timestamps = timestamps - timestamps[0]
        if not (np.diff(timestamps) > 0).all():
            timestamps = np.arange(frame_count, dtype=np.float64) / max(fps_val, 1e-3)
    else:
        timestamps = np.zeros(1, dtype=np.float64)

    eff_w = int(width) if has_explicit_dims else (int(math.ceil(max_x)) if max_x > 1.0 else 1280)
    eff_h = int(height) if has_explicit_dims else (int(math.ceil(max_y)) if max_y > 1.0 else 1024)
    meta: dict[str, Any] | None = None
    if cm_per_pixel is not None and math.isfinite(float(cm_per_pixel)) and float(cm_per_pixel) > 0.0:
        meta = {"distance_scale": {"cm_per_pixel": float(cm_per_pixel)}}
    torso_px, resolved_cm_px = _estimate_torso_px(raw_xy, point_mask, eff_w, eff_h, meta)

    return GroupClipRaw(
        clip_id=clip_id,
        session_id=session_id,
        width=eff_w,
        height=eff_h,
        fps=fps_val,
        frame_count=int(frame_count),
        torso_px=torso_px,
        cm_per_pixel=resolved_cm_px,
        ids=ids,
        timestamps=timestamps,
        raw_xy=raw_xy,
        confidence=confidence,
        point_mask=point_mask,
        observation_mask=observation_mask,
        boxes=boxes,
        box_valid=box_valid,
        source_video=session_id,
        source_start_frame=int(frame_origin),
    )


def build_group_clip_from_features(
    features: ExportedFeatures,
    *,
    clip_id: str = "features",
    session_id: str = "clip",
) -> GroupClipRaw | None:
    """Convert ``ExportedFeatures`` to ``GroupClipRaw`` without re-swapping ears.

    ``features.collective_keypoints_cm`` is already ordered as
    ``(nose, left_ear, right_ear, base_of_neck, left_hip, right_hip, base_of_tail)``
    by ``load_exported_features``.
    """
    kp_cm = features.collective_keypoints_cm
    if kp_cm is None:
        return None
    ids = [int(v) for v in np.asarray(features.track_ids).tolist()]
    if len(ids) < 3:
        return None
    frame_count = int(kp_cm.shape[0])
    n_mice = int(kp_cm.shape[1])
    if frame_count <= 0 or n_mice != len(ids):
        return None
    cm_px = float(features.cm_per_pixel)
    if not math.isfinite(cm_px) or cm_px <= 0.0:
        return None

    # Transpose [T, N, 7, 2] -> [N, T, 7, 2] and convert cm back to pixels.
    kp_px = np.transpose(np.asarray(kp_cm, dtype=np.float32), (1, 0, 2, 3)) / cm_px
    point_mask = np.isfinite(kp_px).all(axis=-1)
    raw_xy = np.where(point_mask[..., None], kp_px, 0.0).astype(np.float32)

    det_conf = getattr(features, "detection_confidence", None)
    if det_conf is not None:
        conf_tn = np.asarray(det_conf, dtype=np.float32)
        conf_nt = np.transpose(conf_tn, (1, 0))
        conf_nt = np.where(np.isfinite(conf_nt), np.clip(conf_nt, 0.25, 1.0), 0.85)
    else:
        conf_nt = np.full((n_mice, frame_count), 0.85, dtype=np.float32)
    confidence = np.where(point_mask, conf_nt[..., None], 0.0).astype(np.float32)

    boxes_cm = getattr(features, "collective_boxes_cm", None)
    if boxes_cm is not None:
        b_px = np.transpose(np.asarray(boxes_cm, dtype=np.float32), (1, 0, 2)) / cm_px
        box_valid = (
            np.isfinite(b_px).all(axis=-1)
            & (b_px[..., 2] > b_px[..., 0])
            & (b_px[..., 3] > b_px[..., 1])
        )
        boxes = np.where(box_valid[..., None], b_px, 0.0).astype(np.float32)
    else:
        boxes = np.zeros((n_mice, frame_count, 4), dtype=np.float32)
        box_valid = np.zeros((n_mice, frame_count), dtype=bool)

    observation_mask = point_mask.any(axis=-1) | box_valid
    if not observation_mask.any():
        return None

    fps_val = float(features.fps)
    timestamps = np.arange(frame_count, dtype=np.float64) / max(fps_val, 1e-3)
    max_x = float(np.max(raw_xy[..., 0][point_mask])) if point_mask.any() else 0.0
    max_y = float(np.max(raw_xy[..., 1][point_mask])) if point_mask.any() else 0.0
    if box_valid.any():
        max_x = max(max_x, float(np.max(boxes[..., 2][box_valid])))
        max_y = max(max_y, float(np.max(boxes[..., 3][box_valid])))
    width = int(math.ceil(max_x)) if max_x > 1.0 else 1280
    height = int(math.ceil(max_y)) if max_y > 1.0 else 1024

    torso_px, resolved_cm_px = _estimate_torso_px(
        raw_xy,
        point_mask,
        width,
        height,
        metadata={"distance_scale": {"cm_per_pixel": cm_px}},
    )
    return GroupClipRaw(
        clip_id=clip_id,
        session_id=session_id,
        width=width,
        height=height,
        fps=fps_val,
        frame_count=frame_count,
        torso_px=torso_px,
        cm_per_pixel=resolved_cm_px,
        ids=ids,
        timestamps=timestamps,
        raw_xy=raw_xy,
        confidence=confidence,
        point_mask=point_mask,
        observation_mask=observation_mask,
        boxes=boxes,
        box_valid=box_valid,
        source_video=session_id,
        source_start_frame=0,
    )


def _compute_centers_and_velocities_raw(
    clip: GroupClipRaw,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute raw-rate centers (BL), velocity (BL/s), heading, torso ratio, and valid mask."""
    n_mice, t_raw, _ = clip.point_mask.shape
    scale = max(clip.torso_px, 1e-3)
    xy_bl = clip.raw_xy / scale
    pm = clip.point_mask

    has_neck_tail = pm[..., 3] & pm[..., 6]
    torso_pm = pm[..., [3, 4, 5, 6]]
    has_torso = torso_pm.any(axis=-1)

    bit_weights = (1 << np.arange(7, dtype=np.int32)).reshape(1, 1, 7)

    nt_mid = 0.5 * (xy_bl[..., 3, :] + xy_bl[..., 6, :])
    t_cnt = np.maximum(torso_pm.sum(axis=-1, keepdims=True), 1)
    t_mean = (xy_bl[..., [3, 4, 5, 6], :] * torso_pm[..., None]).sum(axis=2) / t_cnt
    a_cnt = np.maximum(pm.sum(axis=-1, keepdims=True), 1)
    a_mean = (xy_bl * pm[..., None]).sum(axis=2) / a_cnt
    has_any_kp = pm.any(axis=-1)
    box_only = (~has_any_kp) & clip.box_valid
    box_center = 0.5 * (clip.boxes[..., :2] + clip.boxes[..., 2:]) / scale

    center = np.where(has_neck_tail[..., None], nt_mid, np.where(has_torso[..., None], t_mean, a_mean))
    center = np.where(box_only[..., None], box_center, center)
    valid = has_any_kp | box_only
    center = np.where(valid[..., None], center, 0.0)

    sig_all = (pm.astype(np.int32) * bit_weights).sum(axis=-1)
    sig_torso = (
        torso_pm.astype(np.int32) * (1 << np.array([3, 4, 5, 6], dtype=np.int32)).reshape(1, 1, 4)
    ).sum(axis=-1)
    support_sig = np.where(has_neck_tail, (1 << 3) | (1 << 6), np.where(has_torso, sig_torso, sig_all))
    support_sig = np.where(box_only, -1, support_sig)

    v_nt = xy_bl[..., 3, :] - xy_bl[..., 6, :]
    v_no = xy_bl[..., 0, :] - xy_bl[..., 6, :]
    has_no = pm[..., 0] & pm[..., 6]
    head_vec = np.where(has_neck_tail[..., None], v_nt, np.where(has_no[..., None], v_no, 0.0))
    norms = np.linalg.norm(head_vec, axis=-1, keepdims=True)
    heading_xy = np.where(norms > 1e-4, head_vec / np.maximum(norms, 1e-6), 0.0).astype(np.float32)

    torso_dist = np.linalg.norm(v_nt, axis=-1)
    torso_ratio = np.where(has_neck_tail, torso_dist, 1.0).astype(np.float32)

    smooth_c = center.copy()
    if t_raw >= 3:
        weights = (-2, -1, 0, 1, 2)
        kernels = (0.1, 0.2, 0.4, 0.2, 0.1)
        num = np.zeros_like(center)
        den = np.zeros((n_mice, t_raw, 1), dtype=np.float32)
        for off, w in zip(weights, kernels):
            if off == 0:
                m = valid
                num += np.where(m[..., None], center * w, 0.0)
                den += np.where(m[..., None], w, 0.0)
            elif off < 0:
                k = -off
                m = valid[:, k:] & valid[:, :-k] & (support_sig[:, k:] == support_sig[:, :-k])
                num[:, k:] += np.where(m[..., None], center[:, :-k] * w, 0.0)
                den[:, k:] += np.where(m[..., None], w, 0.0)
            else:
                k = off
                m = valid[:, :-k] & valid[:, k:] & (support_sig[:, :-k] == support_sig[:, k:])
                num[:, :-k] += np.where(m[..., None], center[:, k:] * w, 0.0)
                den[:, :-k] += np.where(m[..., None], w, 0.0)
        smooth_c = np.where(den > 0, num / np.maximum(den, 1e-6), center)

    vel = np.zeros_like(center)
    ts = clip.timestamps
    if t_raw >= 2:
        dt_b = np.maximum(ts[1:] - ts[:-1], 1e-4).astype(np.float32)
        m_b = valid[:, 1:] & valid[:, :-1] & (support_sig[:, 1:] == support_sig[:, :-1]) & (dt_b[None, :] <= 0.35)
        vel[:, 1:] = np.where(m_b[..., None], (smooth_c[:, 1:] - smooth_c[:, :-1]) / dt_b[None, :, None], 0.0)
        if t_raw >= 3:
            dt_c = np.maximum(ts[2:] - ts[:-2], 1e-4).astype(np.float32)
            m_c = valid[:, 2:] & valid[:, :-2] & (support_sig[:, 2:] == support_sig[:, :-2]) & (dt_c[None, :] <= 0.5)
            vel_c = (smooth_c[:, 2:] - smooth_c[:, :-2]) / dt_c[None, :, None]
            vel[:, 1:-1] = np.where(m_c[..., None], vel_c, vel[:, 1:-1])

    speed = np.linalg.norm(vel, axis=-1, keepdims=True)
    vel = np.where(speed > 25.0, vel * (25.0 / np.maximum(speed, 1e-6)), vel).astype(np.float32)
    vel_norm = np.linalg.norm(vel, axis=-1, keepdims=True)
    no_head = np.linalg.norm(heading_xy, axis=-1, keepdims=True) < 1e-4
    heading_xy = np.where(
        no_head & box_only[..., None] & (vel_norm > 0.35),
        vel / np.maximum(vel_norm, 1e-6),
        heading_xy,
    ).astype(np.float32)
    return smooth_c, vel, heading_xy, torso_ratio, valid


def resample_tracks_10hz(clip: GroupClipRaw, target_hz: float = TARGET_HZ) -> Resampled10HzClip:
    """Resample raw trajectories into uniform 10 Hz bins in Body-Length (BL) units."""
    smooth_c, vel, heading_xy, torso_ratio, valid = _compute_centers_and_velocities_raw(clip)
    scale = max(clip.torso_px, 1e-3)
    kps_bl = (clip.raw_xy / scale).astype(np.float32)

    dt_raw_med = float(np.median(np.diff(clip.timestamps))) if len(clip.timestamps) >= 2 else 1.0 / max(clip.fps, 1.0)
    total_dur = float(clip.timestamps[-1] + dt_raw_med) if len(clip.timestamps) >= 1 else 1.0 / target_hz
    t_steps = max(1, int(round(total_dur * target_hz)))

    n_mice = len(clip.ids)
    center_10 = np.zeros((n_mice, t_steps, 2), dtype=np.float32)
    vel_10 = np.zeros((n_mice, t_steps, 2), dtype=np.float32)
    head_10 = np.zeros((n_mice, t_steps, 2), dtype=np.float32)
    torso_10 = np.ones((n_mice, t_steps), dtype=np.float32)
    conf_10 = np.zeros((n_mice, t_steps), dtype=np.float32)
    valid_10 = np.zeros((n_mice, t_steps), dtype=bool)
    kps_10 = np.zeros((n_mice, t_steps, 7, 2), dtype=np.float32)
    kpm_10 = np.zeros((n_mice, t_steps, 7), dtype=bool)
    raw_bounds = np.zeros((t_steps, 2), dtype=np.int32)

    bin_idx = np.clip((clip.timestamps * target_hz).astype(np.int32), 0, t_steps - 1)
    kp_has_any = clip.point_mask.any(axis=-1)
    mean_conf_raw = np.where(
        kp_has_any,
        (clip.confidence * clip.point_mask).sum(axis=-1) / np.maximum(clip.point_mask.sum(axis=-1), 1),
        np.where(clip.box_valid, 0.5, 0.0),
    ).astype(np.float32)

    for b in range(t_steps):
        frames = np.flatnonzero(bin_idx == b)
        if len(frames) == 0:
            approx = min(clip.frame_count - 1, max(0, int(round((b / target_hz) * clip.fps))))
            raw_bounds[b] = [approx, min(clip.frame_count, approx + 1)]
            continue
        raw_bounds[b] = [int(frames[0]), int(frames[-1]) + 1]
        v_b = valid[:, frames]
        cnt = v_b.sum(axis=1)
        has_obs = cnt > 0
        valid_10[:, b] = has_obs
        denom = np.maximum(cnt, 1)[:, None].astype(np.float32)
        center_10[:, b] = (smooth_c[:, frames] * v_b[..., None]).sum(axis=1) / denom
        vel_10[:, b] = (vel[:, frames] * v_b[..., None]).sum(axis=1) / denom
        h_sum = (heading_xy[:, frames] * v_b[..., None]).sum(axis=1)
        h_norm = np.linalg.norm(h_sum, axis=-1, keepdims=True)
        head_10[:, b] = np.where(h_norm > 1e-4, h_sum / np.maximum(h_norm, 1e-6), 0.0)
        torso_10[:, b] = np.where(has_obs, (torso_ratio[:, frames] * v_b).sum(axis=1) / denom[:, 0], 1.0)
        conf_10[:, b] = np.where(has_obs, (mean_conf_raw[:, frames] * v_b).sum(axis=1) / denom[:, 0], 0.0)

        kp_m_b = clip.point_mask[:, frames]
        kp_cnt = kp_m_b.sum(axis=1)
        kpm_10[:, b] = kp_cnt > 0
        kps_10[:, b] = (kps_bl[:, frames] * kp_m_b[..., None]).sum(axis=1) / np.maximum(kp_cnt, 1)[..., None]

    timestamps_10 = (np.arange(t_steps, dtype=np.float32) + 0.5) / float(target_hz)
    return Resampled10HzClip(
        clip_id=clip.clip_id,
        session_id=clip.session_id,
        ids=clip.ids,
        fps_raw=clip.fps,
        frame_count_raw=clip.frame_count,
        torso_px=clip.torso_px,
        cm_per_pixel=clip.cm_per_pixel,
        duration_s=total_dur,
        timestamps_10hz=timestamps_10,
        center_xy=center_10,
        velocity_xy=vel_10,
        heading_xy=head_10,
        torso_ratio=torso_10,
        mean_conf=conf_10,
        valid_mask=valid_10,
        kps_xy=kps_10,
        kps_mask=kpm_10,
        raw_frame_bounds=raw_bounds,
    )


def slice_or_resample_subgroup(
    clip10: Resampled10HzClip,
    member_indices: list[int],
    start_step: int,
    end_step: int,
    *,
    max_steps: int = MAX_WINDOW_STEPS,
    distractor_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Extract a subgroup window [K, T, ...] preserving full start-to-end dynamics up to max_steps."""
    sub_indices = list(member_indices)
    is_member = [1.0] * len(member_indices)
    if distractor_indices:
        sub_indices.extend(distractor_indices)
        is_member.extend([0.0] * len(distractor_indices))

    length = end_step - start_step
    if length <= max_steps:
        idx = np.arange(start_step, end_step, dtype=np.int64)
    else:
        idx = np.unique(np.round(np.linspace(start_step, end_step - 1, max_steps)).astype(np.int64))

    ts = clip10.timestamps_10hz[idx]
    duration_s = float((end_step - start_step) / TARGET_HZ)
    return {
        "clip_id": clip10.clip_id,
        "session_id": clip10.session_id,
        "mouse_ids": [clip10.ids[i] for i in sub_indices],
        "gt_member_mask": np.asarray(is_member, dtype=np.float32),
        "torso_px": float(clip10.torso_px),
        "cm_per_pixel": float(clip10.cm_per_pixel),
        "duration_s": duration_s,
        "timestamps": (ts - ts[0]).astype(np.float32),
        "center_xy": clip10.center_xy[sub_indices][:, idx].astype(np.float32),
        "velocity_xy": clip10.velocity_xy[sub_indices][:, idx].astype(np.float32),
        "heading_xy": clip10.heading_xy[sub_indices][:, idx].astype(np.float32),
        "torso_ratio": clip10.torso_ratio[sub_indices][:, idx].astype(np.float32),
        "mean_conf": clip10.mean_conf[sub_indices][:, idx].astype(np.float32),
        "valid_mask": clip10.valid_mask[sub_indices][:, idx].astype(bool),
        "kps_xy": clip10.kps_xy[sub_indices][:, idx].astype(np.float32),
        "kps_mask": clip10.kps_mask[sub_indices][:, idx].astype(bool),
    }
