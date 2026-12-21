"""Lower-bound saturated SE(2)-invariant 7-keypoint & physics-law features for Group v3.1."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

NODE_V3_DIM = 24
EDGE_V3_DIM = 15
HYPER_V3_DIM = 34
TAB_V3_DIM = 42

TAB_V3_NAMES: tuple[str, ...] = (
    "sat_dur_3s",
    "sat_dur_5s",
    "dur_clip8",
    "compact_start",
    "compact_end",
    "compact_mean",
    "far_5cm_end",
    "far_12cm_end",
    "far_12cm_start",
    "neg_delta_sat",
    "pos_delta_sat",
    "abs_delta_sat",
    "rel_change",
    "log_ratio",
    "disp_mono",
    "compact_frac_20",
    "compact_frac_28",
    "kp_contact_frac",
    "kp_close_frac",
    "end_kp_compact",
    "vac_end_sat",
    "vac_delta_sat",
    "mean_r_start_end_sat",
    "travel_sat",
    "c_straight",
    "mean_pol",
    "p75_pol",
    "mean_h_pol",
    "pdc",
    "sync_frac",
    "moving_frac",
    "spd_sat",
    "v_rad_sat",
    "mean_h_inward",
    "min_disp_sat",
    "med_ind_straight",
    "d_min_end_sat",
    "d_max_end_sat",
    "has_3plus",
    "conv_mouse_frac",
    "spd_decay",
    "valid_endpoints_flag",
)

MONOTONIC_CST_V3: dict[int, list[int]] = {
    1: [
        1, 0, 0,
        0, 1, 0,
        0, 0, 1,
        1, -1, 0,
        -1, -1, -1,
        0, 0, 0, 0, 1,
        0, 0, 0,
        0, 0, 0, 0, 0,
        0, 0, 0, 0,
        -1, 1, 0, 0,
        0, 0, 1,
        1, 0, 1,
    ],
    2: [
        0, 1, 0,
        1, 1, 1,
        0, 0, 0,
        0, -1, -1,
        0, 0, 0,
        1, 1, 1, 1, 1,
        -1, -1, 0,
        -1, 0, 0, 0, 0,
        0, 0, -1, -1,
        0, 0, 0, 0,
        0, 0, 1,
        0, 0, 1,
    ],
    3: [
        1, 0, 0,
        0, 0, 0,
        0, 0, 0,
        0, -1, 0,
        0, 0, 0,
        0, 0, 0, 0, 0,
        0, 0, 0,
        1, 1, 1, 1, 1,
        1, 1, 1, 1,
        0, 0, 1, 1,
        0, 0, 1,
        0, 0, 1,
    ],
    4: [
        0, 1, 0,
        0, -1, 0,
        1, 1, 0,
        -1, 1, 0,
        1, 1, 1,
        0, 0, 0, 0, -1,
        1, 1, 1,
        0, 0, 0, 0, 0,
        0, 0, 0, 0,
        1, 0, 0, 0,
        0, 0, 1,
        0, 0, 1,
    ],
}

assert len(TAB_V3_NAMES) == TAB_V3_DIM
assert all(len(v) == TAB_V3_DIM for v in MONOTONIC_CST_V3.values())


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x))))))


def _convex_hull_area_2d(pts: np.ndarray) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    if n == 3:
        return float(0.5 * abs(np.cross(pts[1] - pts[0], pts[2] - pts[0])))
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1], dtype=np.float32)
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _safe_diff(arr: np.ndarray, valid: np.ndarray, ts: np.ndarray) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    t_len = arr.shape[-1]
    if t_len < 2:
        return out
    dt_fwd = np.maximum(ts[1:] - ts[:-1], 1e-3)
    fwd = (arr[..., 1:] - arr[..., :-1]) / dt_fwd
    pair_v = valid[..., 1:] & valid[..., :-1]
    fwd = np.where(pair_v, fwd, 0.0)
    out[..., 1:] = fwd
    out[..., 0] = fwd[..., 0]
    return np.where(valid, out, 0.0).astype(np.float32)


def extract_saturated_subgroup_tensors(sample: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute SE(2)- & scale-invariant, lower-bound saturated v3 node/edge/hyper tensors."""
    c = sample["center_xy"].astype(np.float32)
    v = sample["velocity_xy"].astype(np.float32)
    h = sample["heading_xy"].astype(np.float32)
    torso = sample["torso_ratio"].astype(np.float32)
    conf = sample["mean_conf"].astype(np.float32)
    valid = sample["valid_mask"].astype(bool)
    kps = sample["kps_xy"].astype(np.float32)
    kpm = sample["kps_mask"].astype(bool)
    ts = sample["timestamps"].astype(np.float32)
    duration_s = float(sample["duration_s"])

    k_cnt, t_len = c.shape[:2]
    k_obs = valid.sum(axis=0).astype(np.float32)
    frame_valid = k_obs > 0
    safe_k = np.maximum(k_obs, 1.0)

    p_c = (c * valid[..., None]).sum(axis=0) / safe_k[:, None]
    v_g = (v * valid[..., None]).sum(axis=0) / safe_k[:, None]

    valid_steps = np.flatnonzero(frame_valid)
    if len(valid_steps) > 0:
        q = max(1, len(valid_steps) // 4)
        p_c_start = np.mean(p_c[valid_steps[:q]], axis=0)
        p_c_end = np.mean(p_c[valid_steps[-q:]], axis=0)
    else:
        p_c_start = np.zeros(2, dtype=np.float32)
        p_c_end = np.zeros(2, dtype=np.float32)

    rel_c = c - p_c[None, :, :]
    r_c = np.linalg.norm(rel_c, axis=-1)
    u_r = np.where(r_c[..., None] > 1e-4, rel_c / np.maximum(r_c[..., None], 1e-6), 0.0)

    rel_start = c - p_c_start[None, None, :]
    r_start = np.linalg.norm(rel_start, axis=-1)
    u_rs = np.where(r_start[..., None] > 1e-4, rel_start / np.maximum(r_start[..., None], 1e-6), 0.0)

    rel_end = c - p_c_end[None, None, :]
    r_end = np.linalg.norm(rel_end, axis=-1)
    u_re = np.where(r_end[..., None] > 1e-4, rel_end / np.maximum(r_end[..., None], 1e-6), 0.0)

    speed = np.linalg.norm(v, axis=-1)
    v_g_speed = np.linalg.norm(v_g, axis=-1)
    u_v = np.where(speed[..., None] > 0.15, v / np.maximum(speed[..., None], 1e-6), 0.0)
    u_vg = np.where(v_g_speed[:, None] > 0.15, v_g / np.maximum(v_g_speed[:, None], 1e-6), 0.0)

    v_rad = (v * u_r).sum(axis=-1)
    v_tan = np.abs(v[..., 0] * u_r[..., 1] - v[..., 1] * u_r[..., 0])
    v_rad_start = (v * u_rs).sum(axis=-1)
    v_rad_end = (v * u_re).sum(axis=-1)
    cos_v_vg = (u_v * u_vg[None, :, :]).sum(axis=-1)
    cos_h_vg = (h * u_vg[None, :, :]).sum(axis=-1)
    cos_h_inward = -(h * u_r).sum(axis=-1)
    cos_h_v = (h * u_v).sum(axis=-1)

    t_norm = (np.arange(t_len, dtype=np.float32) / max(t_len - 1, 1))[None, :].repeat(k_cnt, axis=0)
    sat_dur_3 = _sigmoid((duration_s - 3.0) / 0.35)
    sat_dur_5 = _sigmoid((duration_s - 5.0) / 0.45)
    dur_clip8 = min(duration_s, 8.0) / 8.0
    sat_dur_3_b = np.full((k_cnt, t_len), sat_dur_3, dtype=np.float32)
    sat_dur_5_b = np.full((k_cnt, t_len), sat_dur_5, dtype=np.float32)
    dur_clip8_b = np.full((k_cnt, t_len), dur_clip8, dtype=np.float32)
    vg_sp_b = np.broadcast_to(np.tanh(v_g_speed / 2.5)[None, :], (k_cnt, t_len))

    disp_vec = np.zeros((k_cnt, 2), dtype=np.float32)
    net_disp_i = np.zeros(k_cnt, dtype=np.float32)
    net_straight_i = np.zeros(k_cnt, dtype=np.float32)
    for i in range(k_cnt):
        v_idx = np.flatnonzero(valid[i])
        if len(v_idx) >= 2:
            d_vec = c[i, v_idx[-1]] - c[i, v_idx[0]]
            disp_vec[i] = d_vec
            n_d = float(np.linalg.norm(d_vec))
            net_disp_i[i] = n_d
            path_len = float(np.linalg.norm(c[i, v_idx[1:]] - c[i, v_idx[:-1]], axis=-1).sum())
            if path_len > 1e-3:
                net_straight_i[i] = float(np.clip(n_d / (path_len + 1e-4), 0.0, 1.0))

    compact_or_sync_mask = (
        ((r_c < 1.8) & (k_obs[None, :] >= 3)) | ((speed > 0.30) & (cos_v_vg > 0.50))
    ) & valid
    compact_sync_frac_i = compact_or_sync_mask.sum(axis=1).astype(np.float32) / np.maximum(
        valid.sum(axis=1).astype(np.float32), 1.0
    )

    net_disp_b = np.broadcast_to(np.tanh(net_disp_i / 4.0)[:, None], (k_cnt, t_len))
    net_straight_b = np.broadcast_to(net_straight_i[:, None], (k_cnt, t_len))
    compact_sync_b = np.broadcast_to(compact_sync_frac_i[:, None], (k_cnt, t_len))

    node_feats = np.stack(
        [
            np.exp(-r_c / 2.2),
            np.tanh(r_start / 2.5),
            np.exp(-r_end / 2.2),
            np.tanh((r_c - r_start) / 2.0),
            np.tanh(v_rad / 2.0),
            np.tanh(v_tan / 2.0),
            np.tanh(v_rad_start / 2.0),
            np.tanh(v_rad_end / 2.0),
            np.tanh(speed / 2.5),
            vg_sp_b,
            cos_v_vg,
            cos_h_vg,
            cos_h_inward,
            cos_h_v,
            np.clip(torso, 0.0, 2.5),
            np.clip(conf, 0.0, 1.0),
            t_norm,
            sat_dur_3_b,
            sat_dur_5_b,
            dur_clip8_b,
            net_disp_b,
            net_straight_b,
            compact_sync_b,
            valid.astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    node_feats = np.where(valid[..., None], node_feats, 0.0)

    diff_c = c[:, None, :, :] - c[None, :, :, :]
    d_ij = np.linalg.norm(diff_c, axis=-1)
    pair_valid = valid[:, None, :] & valid[None, :, :]

    kp_diff = kps[:, None, :, :, None, :] - kps[None, :, :, None, :, :]
    kp_dist = np.linalg.norm(kp_diff, axis=-1)
    kp_pair_mask = kpm[:, None, :, :, None] & kpm[None, :, :, None, :]
    kp_dist_masked = np.where(kp_pair_mask, kp_dist, np.float32(1e4))
    d_min_ij = kp_dist_masked.min(axis=(-2, -1))
    d_min_ij = np.where(kp_pair_mask.any(axis=(-2, -1)), d_min_ij, d_ij)

    dd_dt = _safe_diff(d_ij, pair_valid, ts)
    cos_vi_vj = (u_v[:, None, :, :] * u_v[None, :, :, :]).sum(axis=-1)
    s_i = speed[:, None, :]
    s_j = speed[None, :, :]
    speed_sim = np.minimum(s_i, s_j) / (np.maximum(s_i, s_j) + 0.1)
    cos_hi_hj = (h[:, None, :, :] * h[None, :, :, :]).sum(axis=-1)
    rel_v = v[None, :, :, :] - v[:, None, :, :]
    rel_speed = np.linalg.norm(rel_v, axis=-1)
    kp_contact_flag = (d_min_ij < 0.75).astype(np.float32)
    kp_close_flag = (d_min_ij < 1.50).astype(np.float32)

    p_ji = c[None, :, :, :] - c[:, None, :, :]
    approach_cos = (rel_v * p_ji).sum(axis=-1) / (rel_speed * d_ij + 1e-3)
    approach_cos = np.clip(approach_cos, -1.0, 1.0)

    disp_norms = np.linalg.norm(disp_vec, axis=-1)
    u_disp = np.where(disp_norms[:, None] > 0.15, disp_vec / np.maximum(disp_norms[:, None], 1e-6), 0.0)
    cos_disp = np.clip((u_disp[:, None, :] * u_disp[None, :, :]).sum(axis=-1), -1.0, 1.0)
    cos_disp_b = np.broadcast_to(cos_disp[:, :, None], (k_cnt, k_cnt, t_len))

    tanh_log_d_ratio = np.zeros((k_cnt, k_cnt), dtype=np.float32)
    tanh_sd_ratio = np.zeros((k_cnt, k_cnt), dtype=np.float32)
    for i in range(k_cnt):
        for j in range(i + 1, k_cnt):
            ov_idx = np.flatnonzero(pair_valid[i, j])
            if len(ov_idx) >= 4:
                q_ij = max(1, len(ov_idx) // 4)
                s_idx, e_idx = ov_idx[:q_ij], ov_idx[-q_ij:]
                d_st = float(np.mean(d_ij[i, j, s_idx]))
                d_en = float(np.mean(d_ij[i, j, e_idx]))
                ldr = float(np.tanh(np.log((d_en + 0.1) / (d_st + 0.1))))
                sp_st = float(np.mean(0.5 * (speed[i, s_idx] + speed[j, s_idx])))
                sp_en = float(np.mean(0.5 * (speed[i, e_idx] + speed[j, e_idx])))
                sdr = float(
                    np.tanh(
                        np.log(
                            ((sp_en + 0.1) / (d_en + 0.25) + 0.05)
                            / ((sp_st + 0.1) / (d_st + 0.25) + 0.05)
                        )
                    )
                )
                tanh_log_d_ratio[i, j] = tanh_log_d_ratio[j, i] = ldr
                tanh_sd_ratio[i, j] = tanh_sd_ratio[j, i] = sdr
    log_d_ratio_b = np.broadcast_to(tanh_log_d_ratio[:, :, None], (k_cnt, k_cnt, t_len))
    sd_ratio_b = np.broadcast_to(tanh_sd_ratio[:, :, None], (k_cnt, k_cnt, t_len))

    edge_feats = np.stack(
        [
            np.exp(-d_ij / 2.2),
            np.tanh(d_ij / 4.0),
            np.exp(-d_min_ij / 1.5),
            np.tanh(dd_dt / 2.5),
            cos_vi_vj,
            speed_sim,
            cos_hi_hj,
            np.tanh(rel_speed / 3.0),
            kp_contact_flag,
            kp_close_flag,
            approach_cos,
            pair_valid.astype(np.float32),
            cos_disp_b,
            log_d_ratio_b,
            sd_ratio_b,
        ],
        axis=-1,
    ).astype(np.float32)
    edge_feats = np.where(pair_valid[..., None], edge_feats, 0.0)

    tri_mask = np.triu(np.ones((k_cnt, k_cnt), dtype=bool), k=1)[:, :, None]
    upper_valid = pair_valid & tri_mask
    d_min_t = np.zeros(t_len, dtype=np.float32)
    d_p25_t = np.zeros(t_len, dtype=np.float32)
    d_med_t = np.zeros(t_len, dtype=np.float32)
    d_mean_t = np.zeros(t_len, dtype=np.float32)
    d_max_t = np.zeros(t_len, dtype=np.float32)
    far_5cm_t = np.zeros(t_len, dtype=np.float32)
    far_12cm_t = np.zeros(t_len, dtype=np.float32)
    compact_t_20 = np.zeros(t_len, dtype=np.float32)
    hull_log_area = np.zeros(t_len, dtype=np.float32)
    has_pairs = upper_valid.any(axis=(0, 1))

    for t in range(t_len):
        if has_pairs[t]:
            vals = d_ij[:, :, t][upper_valid[:, :, t]]
            d_min_t[t] = float(vals.min())
            d_p25_t[t] = float(np.percentile(vals, 25))
            d_med_t[t] = float(np.median(vals))
            d_mean_t[t] = float(vals.mean())
            d_max_t[t] = float(vals.max())
            m_cm = float(vals.mean()) * 4.75
            far_5cm_t[t] = _sigmoid((m_cm - 5.0) / 2.0)
            far_12cm_t[t] = _sigmoid((m_cm - 12.0) / 3.0)
            compact_t_20[t] = float((vals < 2.0).mean())
        obs_t = valid[:, t]
        if int(obs_t.sum()) >= 3:
            hull_log_area[t] = np.log1p(_convex_hull_area_2d(c[obs_t, t]))

    d_mean_dt = _safe_diff(d_mean_t, has_pairs, ts)
    d_max_dt = _safe_diff(d_max_t, has_pairs, ts)
    rg_t = np.sqrt(((r_c ** 2) * valid).sum(axis=0) / safe_k)
    drg_dt = _safe_diff(rg_t, frame_valid, ts)

    r_start_masked = np.where(valid, r_start, np.float32(1e4))
    min_r_start = np.where(frame_valid, r_start_masked.min(axis=0), 0.0)
    mean_r_start = (r_start * valid).sum(axis=0) / safe_k
    mean_r_end = (r_end * valid).sum(axis=0) / safe_k

    pol_unit = np.linalg.norm((u_v * valid[..., None]).sum(axis=0), axis=-1) / safe_k
    pol_weighted = np.linalg.norm((v * valid[..., None]).sum(axis=0), axis=-1) / ((speed * valid).sum(axis=0) + 0.1)
    h_pol_t = np.linalg.norm((h * valid[..., None]).sum(axis=0), axis=-1) / safe_k
    mean_speed_t = (speed * valid).sum(axis=0) / safe_k
    frac_moving = ((speed > 0.35) & valid).sum(axis=0) / safe_k

    if len(valid_steps) >= 2:
        net_c_disp = float(np.linalg.norm(p_c[valid_steps[-1]] - p_c[valid_steps[0]]))
        c_path = float(np.linalg.norm(p_c[valid_steps[1:]] - p_c[valid_steps[:-1]], axis=-1).sum())
        c_straight = float(np.clip(net_c_disp / (c_path + 1e-4), 0.0, 1.0)) if c_path > 1e-3 else 0.0
    else:
        net_c_disp = 0.0
        c_straight = 0.0

    pair_steps = np.flatnonzero(has_pairs)
    qp_edge = max(2, t_len // 4)
    has_start_pair = int(has_pairs[:qp_edge].sum()) >= 2
    has_end_pair = int(has_pairs[-qp_edge:].sum()) >= 2
    if has_start_pair and has_end_pair:
        st_ps = np.flatnonzero(has_pairs[:qp_edge])
        en_ps = (t_len - qp_edge) + np.flatnonzero(has_pairs[-qp_edge:])
        mean_d_start = float(np.mean(d_mean_t[st_ps]))
        mean_d_end = float(np.mean(d_mean_t[en_ps]))
        tanh_log_sep_ratio = float(np.tanh(np.log((mean_d_end + 0.1) / (mean_d_start + 0.1))))
        tanh_delta_sep = float(np.tanh(((mean_d_end - mean_d_start) * 4.75) / 12.0))
    else:
        tanh_log_sep_ratio = 0.0
        tanh_delta_sep = 0.0

    if len(valid_steps) > 0:
        sync_frac = float(((k_obs >= 3) & (pol_unit > 0.5) & (mean_speed_t > 0.3))[valid_steps].mean())
        compact_frac = float((has_pairs & (k_obs >= 3) & (d_med_t < 2.0))[valid_steps].mean())
    else:
        sync_frac = compact_frac = 0.0

    active_disp = (valid.sum(axis=1) >= 2) & (disp_norms > 0.15)
    net_disp_align = (
        float(np.linalg.norm(u_disp[active_disp].sum(axis=0)) / float(active_disp.sum()))
        if int(active_disp.sum()) >= 2 else 0.0
    )

    if len(pair_steps) >= 4:
        d_seq = d_mean_t[pair_steps]
        if float(np.std(d_seq)) > 1e-5:
            ranks = np.argsort(np.argsort(d_seq)).astype(np.float32)
            t_ranks = np.arange(len(d_seq), dtype=np.float32)
            r_cent = ranks - ranks.mean()
            t_cent = t_ranks - t_ranks.mean()
            disp_mono = float(np.dot(r_cent, t_cent) / max(float(np.linalg.norm(r_cent) * np.linalg.norm(t_cent)), 1e-6))
        else:
            disp_mono = 0.0
    else:
        disp_mono = 0.0

    sat3_t = np.full(t_len, sat_dur_3, dtype=np.float32)
    sat5_t = np.full(t_len, sat_dur_5, dtype=np.float32)
    travel_t = np.full(t_len, float(np.tanh(net_c_disp / 4.5)), dtype=np.float32)
    straight_t = np.full(t_len, c_straight, dtype=np.float32)
    log_sep_t = np.full(t_len, tanh_log_sep_ratio, dtype=np.float32)
    delta_sep_t = np.full(t_len, tanh_delta_sep, dtype=np.float32)
    sync_frac_t = np.full(t_len, sync_frac, dtype=np.float32)
    compact_frac_t = np.full(t_len, compact_frac, dtype=np.float32)
    net_disp_align_t = np.full(t_len, net_disp_align, dtype=np.float32)
    disp_mono_t = np.full(t_len, disp_mono, dtype=np.float32)

    hyper_feats = np.stack(
        [
            k_obs / 6.0,
            (k_obs >= 3).astype(np.float32),
            np.exp(-d_min_t / 2.2),
            np.exp(-d_p25_t / 2.2),
            np.exp(-d_med_t / 2.2),
            np.tanh(d_mean_t / 4.0),
            np.tanh(d_max_t / 6.0),
            np.tanh(d_mean_dt / 2.5),
            np.tanh(d_max_dt / 3.0),
            np.tanh(rg_t / 3.0),
            np.tanh(drg_dt / 2.0),
            np.tanh(hull_log_area / 3.0),
            far_5cm_t,
            far_12cm_t,
            compact_t_20,
            np.tanh(min_r_start / 2.5),
            np.tanh(mean_r_start / 3.5),
            np.exp(-mean_r_end / 2.2),
            pol_unit,
            pol_weighted,
            h_pol_t,
            np.tanh(mean_speed_t / 2.5),
            np.tanh(v_g_speed / 2.5),
            frac_moving,
            sat3_t,
            sat5_t,
            travel_t,
            straight_t,
            log_sep_t,
            delta_sep_t,
            sync_frac_t,
            compact_frac_t,
            net_disp_align_t,
            disp_mono_t,
        ],
        axis=-1,
    ).astype(np.float32)
    hyper_feats = np.where(frame_valid[:, None], hyper_feats, 0.0)

    node_feats = np.nan_to_num(node_feats, nan=0.0, posinf=0.0, neginf=0.0)
    edge_feats = np.nan_to_num(edge_feats, nan=0.0, posinf=0.0, neginf=0.0)
    hyper_feats = np.nan_to_num(hyper_feats, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "node_feats": node_feats,
        "edge_feats": edge_feats,
        "hyper_feats": hyper_feats,
        "node_mask": valid,
        "time_mask": np.ones(t_len, dtype=bool),
        "mouse_mask": valid.any(axis=1),
        "gt_member_mask": sample["gt_member_mask"].astype(np.float32),
        "duration_s": np.float32(duration_s),
    }


def extract_physics_tabular_v3(sample: dict[str, Any]) -> np.ndarray:
    """Compute 42-dim dimensionless lower-bound saturated physics tabular features for GBDT."""
    c = sample["center_xy"].astype(np.float32)
    v = sample["velocity_xy"].astype(np.float32)
    h = sample["heading_xy"].astype(np.float32)
    valid = sample["valid_mask"].astype(bool)
    kps = sample["kps_xy"].astype(np.float32)
    kpm = sample["kps_mask"].astype(bool)
    dur = float(sample["duration_s"])
    k_cnt, t_len = c.shape[:2]
    BL_CM = 4.75

    k_obs = valid.sum(axis=0).astype(np.float32)
    safe_k = np.maximum(k_obs, 1.0)
    p_c = (c * valid[..., None]).sum(axis=0) / safe_k[:, None]
    vt_any = np.flatnonzero(k_obs > 0)
    q_w = max(2, t_len // 4)
    q_v = max(2, len(vt_any) // 4) if len(vt_any) >= 2 else 1

    diff = c[:, None, :, :] - c[None, :, :, :]
    d_ij = np.linalg.norm(diff, axis=-1)
    tri = np.triu(np.ones((k_cnt, k_cnt), dtype=bool), k=1)[..., None]
    pm = (valid[:, None, :] & valid[None, :, :]) & tri
    pair_cnt = pm.sum(axis=(0, 1))
    has_p = pair_cnt > 0
    d_mean_t = np.where(has_p, (d_ij * pm).sum(axis=(0, 1)) / np.maximum(pair_cnt, 1), np.nan)
    d_min_t = np.array(
        [float(d_ij[:, :, t][pm[:, :, t]].min()) if has_p[t] else np.nan for t in range(t_len)],
        dtype=np.float32,
    )
    d_max_t = np.array(
        [float(d_ij[:, :, t][pm[:, :, t]].max()) if has_p[t] else np.nan for t in range(t_len)],
        dtype=np.float32,
    )

    kp_diff = kps[:, None, :, :, None, :] - kps[None, :, :, None, :, :]
    kp_d = np.linalg.norm(kp_diff, axis=-1)
    kp_pm = kpm[:, None, :, :, None] & kpm[None, :, :, None, :]
    kp_d_m = np.where(kp_pm, kp_d, np.float32(1e4))
    kp_min_ij = np.where(kp_pm.any(axis=(-2, -1)), kp_d_m.min(axis=(-2, -1)), d_ij)
    pm_sum = max(int(pm.sum()), 1)
    kp_contact_frac = float(((kp_min_ij < 0.75) & pm).sum() / pm_sum)
    kp_close_frac = float(((kp_min_ij < 1.50) & pm).sum() / pm_sum)
    end_pm = pm[:, :, -q_w:]
    end_kp_compact = (
        float(((kp_min_ij[:, :, -q_w:] < 1.25) & end_pm).sum() / max(int(end_pm.sum()), 1))
        if end_pm.any() else 0.0
    )

    p_steps = np.flatnonzero(has_p)
    start_has = int(has_p[:q_w].sum()) >= 2
    end_has = int(has_p[-q_w:].sum()) >= 2
    valid_endpoints_flag = 1.0 if (start_has and end_has) else 0.0

    if valid_endpoints_flag > 0.5:
        st_ps = np.flatnonzero(has_p[:q_w])
        en_ps = (t_len - q_w) + np.flatnonzero(has_p[-q_w:])
        d_start = float(np.nanmean(d_mean_t[st_ps]))
        d_end = float(np.nanmean(d_mean_t[en_ps]))
        d_mean = float(np.nanmean(d_mean_t[p_steps]))
        d_max_end = float(np.nanmean(d_max_t[en_ps]))
        d_min_end = float(np.nanmean(d_min_t[en_ps]))
    elif len(p_steps) >= 2:
        qp = max(1, len(p_steps) // 4)
        d_start = float(np.nanmean(d_mean_t[p_steps[:qp]]))
        d_end = float(np.nanmean(d_mean_t[p_steps[-qp:]]))
        d_mean = float(np.nanmean(d_mean_t[p_steps]))
        d_max_end = float(np.nanmean(d_max_t[p_steps[-qp:]]))
        d_min_end = float(np.nanmean(d_min_t[p_steps[-qp:]]))
    else:
        d_start = d_end = d_mean = d_max_end = d_min_end = 0.0

    if len(p_steps) >= 2:
        d_seq = d_mean_t[p_steps]
        if float(np.std(d_seq)) > 1e-5:
            ranks = np.argsort(np.argsort(d_seq)).astype(np.float32)
            tr = np.arange(len(d_seq), dtype=np.float32)
            rc, tc = ranks - ranks.mean(), tr - tr.mean()
            disp_mono = float(np.dot(rc, tc) / max(float(np.linalg.norm(rc) * np.linalg.norm(tc)), 1e-6))
        else:
            disp_mono = 0.0
        compact_frac_20 = float(np.mean(d_seq < 2.0))
        compact_frac_28 = float(np.mean(d_seq < 2.8))
    else:
        disp_mono = compact_frac_20 = compact_frac_28 = 0.0

    if len(vt_any) >= 2:
        p_c_start = np.mean(p_c[vt_any[:q_v]], axis=0)
        p_c_end = np.mean(p_c[vt_any[-q_v:]], axis=0)
        r_start = np.linalg.norm(c - p_c_start[None, None, :], axis=-1)
        r_end = np.linalg.norm(c - p_c_end[None, None, :], axis=-1)
        r_start_m = np.where(valid, r_start, np.float32(1e4))
        min_r_start_t = np.where(k_obs > 0, r_start_m.min(axis=0), 0.0)
        mean_r_start_t = (r_start * valid).sum(axis=0) / safe_k
        vac_end = float(np.mean(min_r_start_t[vt_any[-q_v:]]))
        vac_delta = vac_end - float(np.mean(min_r_start_t[vt_any[:q_v]]))
        mean_r_start_end = float(np.mean(mean_r_start_t[vt_any[-q_v:]]))
        conv_cnt = act_cnt = 0
        for i in range(k_cnt):
            vi = np.flatnonzero(valid[i])
            if len(vi) >= 4:
                act_cnt += 1
                qi = max(1, len(vi) // 4)
                if float(np.mean(r_end[i, vi[-qi:]])) < float(np.mean(r_end[i, vi[:qi]])) - 0.5:
                    conv_cnt += 1
        conv_mouse_frac = conv_cnt / max(act_cnt, 1)
        c_seq = p_c[vt_any]
        net_c_disp = float(np.linalg.norm(c_seq[-1] - c_seq[0]))
        c_path = float(np.linalg.norm(np.diff(c_seq, axis=0), axis=-1).sum())
        c_straight = float(np.clip(net_c_disp / max(c_path, 1e-5), 0.0, 1.0)) if c_path > 1e-3 else 0.0
    else:
        vac_end = vac_delta = mean_r_start_end = conv_mouse_frac = net_c_disp = c_straight = 0.0

    spd = np.linalg.norm(v, axis=-1)
    u_v = np.where(spd[..., None] > 0.20, v / np.maximum(spd[..., None], 1e-6), 0.0)
    pol_t = np.linalg.norm((u_v * valid[..., None]).sum(axis=0), axis=-1) / safe_k
    h_pol_t = np.linalg.norm((h * valid[..., None]).sum(axis=0), axis=-1) / safe_k
    vt3 = k_obs >= min(k_cnt, 3)
    mean_pol = float(pol_t[vt3].mean()) if vt3.any() else 0.0
    p75_pol = float(np.percentile(pol_t[vt3], 75)) if vt3.any() else 0.0
    mean_h_pol = float(h_pol_t[vt3].mean()) if vt3.any() else 0.0
    mean_spd_t = (spd * valid).sum(axis=0) / safe_k
    mean_spd = float(spd[valid].mean()) if valid.any() else 0.0
    spd_start = float(mean_spd_t[vt_any[:q_v]].mean()) if len(vt_any) >= 2 else 0.0
    spd_end = float(mean_spd_t[vt_any[-q_v:]].mean()) if len(vt_any) >= 2 else 0.0
    spd_decay = float(np.tanh((spd_start - spd_end) / max(spd_start + spd_end, 0.2)))
    sync_frac = float(((pol_t >= 0.50) & (mean_spd_t >= 0.30))[vt3].mean()) if vt3.any() else 0.0
    moving_frac = float((mean_spd_t >= 0.35)[vt3].mean()) if vt3.any() else 0.0

    rel_c = c - p_c[None, :, :]
    r_c = np.linalg.norm(rel_c, axis=-1)
    u_r = np.where(r_c[..., None] > 1e-4, rel_c / np.maximum(r_c[..., None], 1e-6), 0.0)
    v_rad = (v * u_r).sum(axis=-1)
    cos_h_inward = -(h * u_r).sum(axis=-1)
    mean_v_rad = float(v_rad[valid].mean()) if valid.any() else 0.0
    mean_h_inward = float(cos_h_inward[valid].mean()) if valid.any() else 0.0

    u_disps, ind_straights, ind_disps = [], [], []
    for i in range(k_cnt):
        vi = np.flatnonzero(valid[i])
        if len(vi) >= 2:
            dv = c[i, vi[-1]] - c[i, vi[0]]
            nd = float(np.linalg.norm(dv))
            ind_disps.append(nd)
            pl = float(np.linalg.norm(np.diff(c[i, vi], axis=0), axis=-1).sum())
            ind_straights.append(nd / max(pl, 1e-5) if pl > 1e-3 else 0.0)
            if nd > 0.15:
                u_disps.append(dv / nd)
    pdc = (
        float(
            np.mean(
                [
                    float(np.dot(u_disps[i], u_disps[j]))
                    for i in range(len(u_disps))
                    for j in range(i + 1, len(u_disps))
                ]
            )
        )
        if len(u_disps) >= 2
        else 0.0
    )
    min_ind_disp = float(np.min(ind_disps)) if ind_disps else 0.0
    med_ind_straight = float(np.median(ind_straights)) if ind_straights else 0.0

    sat_dur_3s = _sigmoid((dur - 3.0) / 0.35)
    sat_dur_5s = _sigmoid((dur - 5.0) / 0.45)
    dur_clip8 = min(dur, 8.0) / 8.0

    d_start_cm, d_end_cm = d_start * BL_CM, d_end * BL_CM
    delta_cm = (d_end_cm - d_start_cm) if valid_endpoints_flag > 0.5 else 0.0
    rel_change = (
        float(np.tanh((d_end - d_start) / max(d_start + d_end, 1e-3) * 2.5))
        if valid_endpoints_flag > 0.5
        else 0.0
    )
    log_ratio = (
        float(np.tanh(np.log((d_end + 0.1) / (d_start + 0.1))))
        if valid_endpoints_flag > 0.5
        else 0.0
    )

    compact_start = float(np.exp(-d_start / 2.2)) if start_has else 0.0
    compact_end = float(np.exp(-d_end / 2.2)) if end_has else 0.0
    compact_mean = float(np.exp(-d_mean / 2.2)) if len(p_steps) >= 2 else 0.0
    far_5cm_end = _sigmoid((d_end_cm - 5.0) / 2.0) if end_has else 0.0
    far_12cm_end = _sigmoid((d_end_cm - 12.0) / 3.0) if end_has else 0.0
    far_12cm_start = _sigmoid((d_start_cm - 12.0) / 3.0) if start_has else 0.0
    neg_delta_sat = float(np.tanh(max(0.0, -delta_cm) / 12.0))
    pos_delta_sat = float(np.tanh(max(0.0, delta_cm) / 12.0))
    abs_delta_sat = float(np.tanh(abs(delta_cm) / 12.0))

    feats = np.array(
        [
            sat_dur_3s, sat_dur_5s, dur_clip8,
            compact_start, compact_end, compact_mean,
            far_5cm_end, far_12cm_end, far_12cm_start,
            neg_delta_sat, pos_delta_sat, abs_delta_sat,
            rel_change, log_ratio, disp_mono,
            compact_frac_20, compact_frac_28, kp_contact_frac, kp_close_frac, end_kp_compact,
            float(np.tanh(vac_end / 2.5)), float(np.tanh(max(0.0, vac_delta) / 2.0)), float(np.tanh(mean_r_start_end / 3.0)),
            float(np.tanh(net_c_disp / 4.5)), c_straight, mean_pol, p75_pol, mean_h_pol,
            pdc, sync_frac, moving_frac, float(np.tanh(mean_spd / 2.0)),
            float(np.tanh(mean_v_rad)), mean_h_inward, float(np.tanh(min_ind_disp / 3.0)), med_ind_straight,
            float(np.tanh(d_min_end / 3.0)), float(np.tanh(d_max_end / 6.0)), float(k_cnt >= 3),
            conv_mouse_frac, spd_decay, valid_endpoints_flag,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
