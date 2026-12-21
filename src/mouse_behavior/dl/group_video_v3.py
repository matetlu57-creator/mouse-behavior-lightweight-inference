"""Group v3.1 proposal generation, scoring, physical gating, and NMS decoding.

Identity recovery is intentionally omitted here to uphold repository identity
contracts: missing identities are never inferred from position, pose, or motion.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .group_data_v3 import (
    DATASET_BEHAVIOR_NAMES,
    DATASET_BEHAVIOR_ZH,
    LEGACY_TO_DATASET_NAME,
    Resampled10HzClip,
    TARGET_HZ,
    slice_or_resample_subgroup,
)
from .group_features_v3 import extract_physics_tabular_v3, extract_saturated_subgroup_tensors
from .group_models_v3 import (
    MonotonicPhysicsGBDTEnsemble,
    PerBehaviorFusionModel,
    build_group_v3_model,
    load_gbdt_v3_pickle,
)

V3_MIN_DURATION_SEC: dict[str, float] = {
    "Social clustering": 3.0,
    "Huddling": 5.0,
    "Group locomotion": 3.0,
    "Dispersal": 5.0,
}

DEFAULT_V3_PHYSICS_BOUNDS: dict[str, dict[str, float]] = {
    "Social clustering": {
        "min_duration_s": 3.0,
        "max_delta_sep_cm": -1.0,
        "max_sep_ratio": 0.94,
        "max_final_mean_sep_cm": 15.0,
    },
    "Huddling": {
        "min_duration_s": 5.0,
        "max_final_mean_sep_cm": 13.5,
        "max_mean_sep_cm": 13.5,
        "max_delta_sep_cm": 4.0,
        "max_net_centroid_disp_bl": 2.6,
    },
    "Group locomotion": {
        "min_duration_s": 3.0,
        "min_alignment": 0.45,
        "min_pair_disp_cos": 0.42,
        "min_net_centroid_disp_bl": 2.8,
        "min_path_straightness": 0.55,
        "min_sync_frac": 0.32,
        "max_sep_ratio": 1.30,
        "max_delta_sep_cm": 4.0,
        "min_speed_bl_s": 0.50,
    },
    "Dispersal": {
        "min_duration_s": 5.0,
        "min_final_mean_sep_cm": 5.0,
        "min_delta_sep_cm": 1.5,
        "min_sep_ratio": 1.10,
    },
}

_BUNDLE_CACHE: dict[tuple[str, str, str], "GroupV3Bundle"] = {}
_BOUNDS_CACHE: dict[str, dict[str, dict[str, float]]] = {}


def _jaccard(a: set[int] | Sequence[int], b: set[int] | Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def _connected_components(adj: np.ndarray) -> list[list[int]]:
    n = adj.shape[0]
    visited = [False] * n
    comps: list[list[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(adj[u]):
                vi = int(v)
                if not visited[vi]:
                    visited[vi] = True
                    stack.append(vi)
        comps.append(sorted(comp))
    return comps


def _extract_local_subgroups(
    comp: list[int],
    dist_mat: np.ndarray,
    *,
    max_group_size: int = 6,
    dedup_jaccard: float = 0.65,
    max_cliques: int = 3,
) -> list[list[int]]:
    if len(comp) <= max_group_size:
        return [comp]
    candidates: list[tuple[float, list[int]]] = []
    seen: set[tuple[int, ...]] = set()
    for anchor in comp:
        others = [m for m in comp if m != anchor]
        others.sort(key=lambda m: float(dist_mat[anchor, m]))
        for k in (3, 4, 5):
            if len(others) + 1 >= k:
                cand = tuple(sorted([anchor] + others[: k - 1]))
                if cand not in seen:
                    seen.add(cand)
                    sub_d = dist_mat[np.ix_(cand, cand)]
                    tri = np.triu_indices(len(cand), k=1)
                    mean_d = float(np.mean(sub_d[tri])) if len(tri[0]) else 0.0
                    candidates.append((mean_d, list(cand)))
    candidates.sort(key=lambda item: (item[0], len(item[1])))
    subgroups: list[list[int]] = []
    if len(comp) <= 16:
        subgroups.append(comp)
    for _, cand in candidates:
        if all(_jaccard(cand, prev) < dedup_jaccard for prev in subgroups):
            subgroups.append(cand)
            if len(subgroups) >= max_cliques:
                break
    return subgroups


def propose_window_subgroups(
    clip10: Resampled10HzClip,
    start_step: int,
    end_step: int,
) -> list[list[int]]:
    """High-recall physical graph generator for >=3-mouse subgroup proposals in [start_step, end_step)."""
    t_len = end_step - start_step
    if t_len < 10:
        return []
    min_obs = max(3, int(0.20 * t_len))
    active = [
        i
        for i in range(len(clip10.ids))
        if int(clip10.valid_mask[i, start_step:end_step].sum()) >= min_obs
    ]
    if len(active) < 3:
        return []

    idx_arr = np.asarray(active, dtype=np.int64)
    c = clip10.center_xy[idx_arr, start_step:end_step]
    v = clip10.velocity_xy[idx_arr, start_step:end_step]
    m = clip10.valid_mask[idx_arr, start_step:end_step]
    m_cnt = len(active)

    diff = c[:, None, :, :] - c[None, :, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    pm = m[:, None, :] & m[None, :, :]

    q = max(2, t_len // 4)
    q_init = min(15, max(3, t_len // 5))
    d_med = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    d_start = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    d_start_init = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    d_end = np.full((m_cnt, m_cnt), 1e4, dtype=np.float32)
    v_cos = np.zeros((m_cnt, m_cnt), dtype=np.float32)

    spd = np.linalg.norm(v, axis=-1)
    u_v = np.where(spd[..., None] > 0.30, v / np.maximum(spd[..., None], 1e-6), 0.0)
    moving_frac = ((spd > 0.30) & m).sum(axis=1) / np.maximum(m.sum(axis=1), 1)
    p75_spd = np.array(
        [float(np.percentile(spd[i, m[i]], 75)) if m[i].any() else 0.0 for i in range(m_cnt)]
    )

    min_sync_frames = max(4, int(0.15 * t_len))
    for i in range(m_cnt):
        for j in range(i + 1, m_cnt):
            ov = pm[i, j]
            if int(ov.sum()) >= 2:
                val = float(np.median(dist[i, j, ov]))
                d_med[i, j] = d_med[j, i] = val
            ov_s = pm[i, j, :q]
            if int(ov_s.sum()) >= 2:
                val_s = float(np.median(dist[i, j, :q][ov_s]))
                d_start[i, j] = d_start[j, i] = val_s
            ov_si = pm[i, j, :q_init]
            if int(ov_si.sum()) >= 2:
                val_si = float(np.median(dist[i, j, :q_init][ov_si]))
                d_start_init[i, j] = d_start_init[j, i] = val_si
            ov_e = pm[i, j, -q:]
            if int(ov_e.sum()) >= 2:
                val_e = float(np.median(dist[i, j, -q:][ov_e]))
                d_end[i, j] = d_end[j, i] = val_e
            ov_mv = ov & (spd[i] > 0.30) & (spd[j] > 0.30)
            if int(ov_mv.sum()) >= min_sync_frames:
                cs = (u_v[i, ov_mv] * u_v[j, ov_mv]).sum(axis=-1)
                v_cos[i, j] = v_cos[j, i] = float(np.median(cs))

    raw_groups: list[list[int]] = []

    for thr_m, thr_e in ((2.3, 2.1), (3.2, 2.7)):
        adj = (d_med < thr_m) | (d_end < thr_e)
        np.fill_diagonal(adj, False)
        for comp in _connected_components(adj):
            if len(comp) >= 3:
                raw_groups.extend(_extract_local_subgroups(comp, d_end, max_group_size=6))

    disp_adjs = [
        d_start_init < 2.6,
        (d_start_init < 3.6) & (d_end < 1e3) & (d_end > d_start_init + 0.6),
        (d_start_init < 4.5) & (d_end < 1e3) & (d_end > d_start_init * 1.15) & (d_end > 2.0),
    ]
    for adj in disp_adjs:
        np.fill_diagonal(adj, False)
        for comp in _connected_components(adj):
            if len(comp) >= 3:
                raw_groups.extend(_extract_local_subgroups(comp, d_start_init, max_group_size=6))

    is_mover = (moving_frac >= 0.30) | (p75_spd >= 0.45)
    for cos_thr, dist_thr in ((0.55, 8.5), (0.50, 5.5)):
        adj = (v_cos > cos_thr) & (d_med < dist_thr) & is_mover[:, None] & is_mover[None, :]
        np.fill_diagonal(adj, False)
        for comp in _connected_components(adj):
            if len(comp) >= 3:
                raw_groups.extend(_extract_local_subgroups(comp, d_med, max_group_size=5))

    unique_groups: list[list[int]] = []
    seen_exact: set[tuple[int, ...]] = set()
    for g in raw_groups:
        mapped = tuple(sorted(active[x] for x in g))
        if mapped in seen_exact or len(mapped) < 3:
            continue
        seen_exact.add(mapped)
        if all(_jaccard(mapped, prev) < 0.80 for prev in unique_groups):
            unique_groups.append(list(mapped))
            if len(unique_groups) >= 12:
                break
    return unique_groups


def collate_feature_dicts(items: list[dict[str, np.ndarray]]) -> dict[str, Tensor]:
    """Pad variable (K, T) extracted feature dicts into batched PyTorch tensors."""
    bsz = len(items)
    k_max = max(int(x["node_feats"].shape[0]) for x in items)
    t_max = max(int(x["node_feats"].shape[1]) for x in items)
    d_node = items[0]["node_feats"].shape[-1]
    d_edge = items[0]["edge_feats"].shape[-1]
    d_hyper = items[0]["hyper_feats"].shape[-1]

    node_feats = np.zeros((bsz, k_max, t_max, d_node), dtype=np.float32)
    edge_feats = np.zeros((bsz, k_max, k_max, t_max, d_edge), dtype=np.float32)
    hyper_feats = np.zeros((bsz, t_max, d_hyper), dtype=np.float32)
    node_mask = np.zeros((bsz, k_max, t_max), dtype=bool)
    time_mask = np.zeros((bsz, t_max), dtype=bool)
    mouse_mask = np.zeros((bsz, k_max), dtype=bool)
    gt_member_mask = np.zeros((bsz, k_max), dtype=np.float32)
    duration_s = np.zeros(bsz, dtype=np.float32)

    for b, x in enumerate(items):
        k, t = x["node_feats"].shape[:2]
        node_feats[b, :k, :t] = x["node_feats"]
        edge_feats[b, :k, :k, :t] = x["edge_feats"]
        hyper_feats[b, :t] = x["hyper_feats"]
        node_mask[b, :k, :t] = x["node_mask"]
        time_mask[b, :t] = x["time_mask"]
        mouse_mask[b, :k] = x["mouse_mask"]
        gt_member_mask[b, :k] = x["gt_member_mask"]
        duration_s[b] = x["duration_s"]

    return {
        "node_feats": torch.from_numpy(node_feats),
        "edge_feats": torch.from_numpy(edge_feats),
        "hyper_feats": torch.from_numpy(hyper_feats),
        "node_mask": torch.from_numpy(node_mask),
        "time_mask": torch.from_numpy(time_mask),
        "mouse_mask": torch.from_numpy(mouse_mask),
        "gt_member_mask": torch.from_numpy(gt_member_mask),
        "duration_s": torch.from_numpy(duration_s),
    }


def compute_physical_metrics(
    clip10: Resampled10HzClip,
    member_indices: list[int],
    start_step: int,
    end_step: int,
) -> dict[str, float]:
    """Compute physical verification metrics (distance in cm, alignment, travel, duration)."""
    c = clip10.center_xy[member_indices, start_step:end_step]
    v = clip10.velocity_xy[member_indices, start_step:end_step]
    m = clip10.valid_mask[member_indices, start_step:end_step]
    t_len = c.shape[1]
    k_cnt = len(member_indices)
    px_to_cm = clip10.torso_px * clip10.cm_per_pixel

    diff = c[:, None, :, :] - c[None, :, :, :]
    dist_bl = np.linalg.norm(diff, axis=-1)
    dist_cm = dist_bl * px_to_cm
    tri = np.triu(np.ones((k_cnt, k_cnt), dtype=bool), k=1)[..., None]
    pm = (m[:, None, :] & m[None, :, :]) & tri

    q = max(2, t_len // 4)
    start_vals = dist_cm[:, :, :q][pm[:, :, :q]]
    end_vals = dist_cm[:, :, -q:][pm[:, :, -q:]]
    final_mean_sep = float(np.mean(end_vals)) if len(end_vals) else 0.0
    final_min_sep = (
        float(np.min(dist_cm[:, :, -1][pm[:, :, -1]]))
        if pm[:, :, -1].any()
        else (float(np.median(end_vals)) if len(end_vals) else 0.0)
    )
    start_mean_sep = float(np.mean(start_vals)) if len(start_vals) else 0.0
    delta_sep_cm = final_mean_sep - start_mean_sep
    sep_ratio = final_mean_sep / max(start_mean_sep, 1e-3)

    pair_cnt_t = pm.sum(axis=(0, 1))
    valid_pair_t = pair_cnt_t > 0
    mean_sep_t_cm = np.where(valid_pair_t, (dist_cm * pm).sum(axis=(0, 1)) / np.maximum(pair_cnt_t, 1), np.nan)
    mean_sep_cm = float(np.nanmean(mean_sep_t_cm)) if valid_pair_t.any() else 0.0
    mean_sep_t_bl = mean_sep_t_cm / max(px_to_cm, 1e-6)
    compact_frac = float(np.nanmean(mean_sep_t_bl[valid_pair_t] < 2.8)) if valid_pair_t.any() else 0.0

    k_obs = m.sum(axis=0)
    vt_c = np.flatnonzero(k_obs >= 1)
    centroid_t = (c * m[..., None]).sum(axis=0) / np.maximum(k_obs, 1)[:, None]
    if len(vt_c) >= 2:
        c_seq = centroid_t[vt_c]
        net_centroid_disp_bl = float(np.linalg.norm(c_seq[-1] - c_seq[0]))
        centroid_path_len_bl = float(np.linalg.norm(np.diff(c_seq, axis=0), axis=-1).sum())
        path_straightness = (
            float(np.clip(net_centroid_disp_bl / max(centroid_path_len_bl, 1e-6), 0.0, 1.0))
            if centroid_path_len_bl > 1e-4
            else 0.0
        )
    else:
        net_centroid_disp_bl = 0.0
        path_straightness = 0.0

    disp_vecs: list[np.ndarray] = []
    for i in range(k_cnt):
        vt_i = np.flatnonzero(m[i])
        if len(vt_i) >= 2:
            d_vec = c[i, vt_i[-1]] - c[i, vt_i[0]]
            n_d = float(np.linalg.norm(d_vec))
            if n_d > 0.15:
                disp_vecs.append(d_vec / n_d)
    pair_cos_vals: list[float] = []
    for i in range(len(disp_vecs)):
        for j in range(i + 1, len(disp_vecs)):
            pair_cos_vals.append(float(np.dot(disp_vecs[i], disp_vecs[j])))
    pair_disp_cos = float(np.mean(pair_cos_vals)) if pair_cos_vals else 0.0

    spd = np.linalg.norm(v, axis=-1)
    u_v = np.where(spd[..., None] > 0.2, v / np.maximum(spd[..., None], 1e-6), 0.0)
    pol = np.linalg.norm((u_v * m[..., None]).sum(axis=0), axis=-1) / np.maximum(k_obs, 1)
    valid_t = k_obs >= min(k_cnt, 3)
    mean_pol = float(pol[valid_t].mean()) if valid_t.any() else 0.0
    mean_spd_t = (spd * m).sum(axis=0) / np.maximum(k_obs, 1)
    mean_speed_bl_s = float(spd[m].mean()) if m.any() else 0.0
    sync_frac = float(((pol >= 0.50) & (mean_spd_t >= 0.30))[valid_t].mean()) if valid_t.any() else 0.0

    return {
        "member_count": float(k_cnt),
        "duration_s": float((end_step - start_step) / TARGET_HZ),
        "start_mean_sep_cm": round(start_mean_sep, 2),
        "final_mean_sep_cm": round(final_mean_sep, 2),
        "final_min_sep_cm": round(final_min_sep, 2),
        "mean_sep_cm": round(mean_sep_cm, 2),
        "delta_sep_cm": round(delta_sep_cm, 2),
        "sep_ratio": round(sep_ratio, 3),
        "net_centroid_disp_bl": round(net_centroid_disp_bl, 3),
        "path_straightness": round(path_straightness, 3),
        "pair_disp_cos": round(pair_disp_cos, 3),
        "mean_velocity_alignment": round(mean_pol, 3),
        "mean_speed_bl_s": round(mean_speed_bl_s, 3),
        "sync_frac": round(sync_frac, 3),
        "compact_frac": round(compact_frac, 3),
    }


def calibrate_v3_physics_bounds(stats: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    bounds = copy.deepcopy(DEFAULT_V3_PHYSICS_BOUNDS)
    if not stats:
        return bounds
    raw_per = stats.get("per_class") if isinstance(stats.get("per_class"), dict) else stats
    if not isinstance(raw_per, dict):
        return bounds
    per_cls = {LEGACY_TO_DATASET_NAME.get(k, k): v for k, v in raw_per.items()}

    def _q(cls_name: str, metric: str, q_key: str) -> float | None:
        cls_obj = per_cls.get(cls_name)
        if not isinstance(cls_obj, dict):
            return None
        q_map = cls_obj.get("quantiles", cls_obj)
        m_obj = q_map.get(metric)
        if isinstance(m_obj, dict) and q_key in m_obj and m_obj[q_key] is not None:
            return float(m_obj[q_key])
        return None

    sc_fs_p95 = _q("Social clustering", "final_mean_sep_cm", "p95")
    if sc_fs_p95 is not None:
        bounds["Social clustering"]["max_final_mean_sep_cm"] = round(max(14.0, sc_fs_p95 * 1.45), 3)
    sc_sr_p95 = _q("Social clustering", "sep_ratio", "p95")
    if sc_sr_p95 is not None:
        bounds["Social clustering"]["max_sep_ratio"] = round(min(0.95, max(0.80, sc_sr_p95 * 1.50)), 3)

    hud_fs_p95 = _q("Huddling", "final_mean_sep_cm", "p95")
    if hud_fs_p95 is not None:
        bounds["Huddling"]["max_final_mean_sep_cm"] = round(max(12.5, hud_fs_p95 * 1.35), 3)
        bounds["Huddling"]["max_mean_sep_cm"] = round(max(12.5, hud_fs_p95 * 1.35), 3)
    hud_cd_p95 = _q("Huddling", "net_centroid_disp_bl", "p95")
    if hud_cd_p95 is not None:
        bounds["Huddling"]["max_net_centroid_disp_bl"] = round(max(2.4, hud_cd_p95 * 1.65), 3)

    gl_al_p05 = _q("Group locomotion", "mean_velocity_alignment", "p05")
    if gl_al_p05 is not None:
        bounds["Group locomotion"]["min_alignment"] = round(max(0.42, min(0.58, gl_al_p05 * 0.85)), 3)
    gl_cd_p05 = _q("Group locomotion", "net_centroid_disp_bl", "p05")
    if gl_cd_p05 is not None:
        bounds["Group locomotion"]["min_net_centroid_disp_bl"] = round(max(2.5, gl_cd_p05 * 0.65), 3)
    gl_pdc_p05 = _q("Group locomotion", "pair_disp_cos", "p05")
    if gl_pdc_p05 is not None:
        bounds["Group locomotion"]["min_pair_disp_cos"] = round(max(0.40, min(0.62, gl_pdc_p05 * 0.78)), 3)
    gl_spd_p05 = _q("Group locomotion", "mean_speed_bl_s", "p05")
    if gl_spd_p05 is not None:
        bounds["Group locomotion"]["min_speed_bl_s"] = round(max(0.45, min(0.80, gl_spd_p05 * 0.65)), 3)

    disp_d_p05 = _q("Dispersal", "delta_sep_cm", "p05")
    if disp_d_p05 is not None:
        bounds["Dispersal"]["min_delta_sep_cm"] = round(max(1.0, min(3.5, disp_d_p05 * 0.40)), 3)
    return bounds


def load_v3_physics_bounds(stats_json_path: str | Path | None = None) -> dict[str, dict[str, float]]:
    if stats_json_path is None:
        return copy.deepcopy(DEFAULT_V3_PHYSICS_BOUNDS)
    p = Path(stats_json_path)
    if not p.is_file():
        return copy.deepcopy(DEFAULT_V3_PHYSICS_BOUNDS)
    return calibrate_v3_physics_bounds(json.loads(p.read_text(encoding="utf-8-sig")))


def _passes_v3_physical_gate(
    cls_name: str,
    metrics: dict[str, float],
    bounds: dict[str, dict[str, float]],
) -> bool:
    if metrics["member_count"] < 3:
        return False
    b = bounds.get(cls_name, {})
    min_dur = float(b.get("min_duration_s", V3_MIN_DURATION_SEC[cls_name]))
    if metrics["duration_s"] < min_dur:
        return False

    if cls_name == "Social clustering":
        if metrics["delta_sep_cm"] > float(b.get("max_delta_sep_cm", -1.0)):
            return False
        if metrics["sep_ratio"] > float(b.get("max_sep_ratio", 0.94)):
            return False
        if metrics["final_mean_sep_cm"] > float(b.get("max_final_mean_sep_cm", 15.0)):
            return False
    elif cls_name == "Huddling":
        if metrics["final_mean_sep_cm"] > float(b.get("max_final_mean_sep_cm", 13.5)):
            return False
        if metrics["mean_sep_cm"] > float(b.get("max_mean_sep_cm", 13.5)):
            return False
        if metrics["delta_sep_cm"] > float(b.get("max_delta_sep_cm", 4.0)):
            return False
        if metrics["net_centroid_disp_bl"] > float(b.get("max_net_centroid_disp_bl", 2.6)):
            return False
    elif cls_name == "Group locomotion":
        if metrics["mean_velocity_alignment"] < float(b.get("min_alignment", 0.45)):
            return False
        if metrics["pair_disp_cos"] < float(b.get("min_pair_disp_cos", 0.42)):
            return False
        if metrics["net_centroid_disp_bl"] < float(b.get("min_net_centroid_disp_bl", 2.8)):
            return False
        if metrics["path_straightness"] < float(b.get("min_path_straightness", 0.55)):
            return False
        if metrics["sync_frac"] < float(b.get("min_sync_frac", 0.32)):
            return False
        if metrics["sep_ratio"] > float(b.get("max_sep_ratio", 1.30)):
            return False
        if metrics["delta_sep_cm"] > float(b.get("max_delta_sep_cm", 4.0)):
            return False
        if metrics.get("mean_speed_bl_s", 1.0) < float(b.get("min_speed_bl_s", 0.50)):
            return False
    elif cls_name == "Dispersal":
        if metrics["final_mean_sep_cm"] <= float(b.get("min_final_mean_sep_cm", 5.0)):
            return False
        if metrics["delta_sep_cm"] < float(b.get("min_delta_sep_cm", 1.5)):
            return False
        if metrics["sep_ratio"] < float(b.get("min_sep_ratio", 1.10)):
            return False
    return True


def _nms_events_v3(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(events, key=lambda e: (-e["confidence"], -e["duration_s"]))
    kept: list[dict[str, Any]] = []
    for ev in ordered:
        s_ev = set(ev["mouse_ids"])
        dur_ev = max(1e-6, float(ev["end_time"]) - float(ev["start_time"]))
        suppress = False
        evict_indices: list[int] = []

        for idx, k_ev in enumerate(kept):
            s_k = set(k_ev["mouse_ids"])
            dur_k = max(1e-6, float(k_ev["end_time"]) - float(k_ev["start_time"]))
            inter = max(0.0, min(ev["end_time"], k_ev["end_time"]) - max(ev["start_time"], k_ev["start_time"]))
            if inter <= 0.0:
                continue
            union = max(1e-6, max(ev["end_time"], k_ev["end_time"]) - min(ev["start_time"], k_ev["start_time"]))
            t_iou = inter / union
            m_jac = _jaccard(s_ev, s_k)
            ov_coef = len(s_ev & s_k) / max(1, min(len(s_ev), len(s_k)))
            t_contain_ev_in_k = inter / dur_ev
            t_contain_k_in_ev = inter / dur_k
            t_contain_min = inter / min(dur_ev, dur_k)

            if k_ev["behavior"] == ev["behavior"]:
                if (t_iou >= 0.30 or t_contain_min >= 0.70) and ov_coef >= 0.50:
                    suppress = True
                    break
            else:
                if t_iou >= 0.70 and m_jac >= 0.70:
                    suppress = True
                    break
                if ov_coef >= 0.65:
                    if dur_k >= dur_ev and t_contain_ev_in_k >= 0.75:
                        suppress = True
                        break
                    if t_contain_k_in_ev >= 0.75 and (
                        (ev["behavior"] == "Dispersal" and dur_ev > dur_k)
                        or (dur_ev >= 1.35 * dur_k and ev["confidence"] >= 0.80 * k_ev["confidence"])
                    ):
                        evict_indices.append(idx)
                elif ov_coef >= 0.50:
                    if (
                        k_ev["behavior"] == "Dispersal"
                        and dur_k >= 6.0
                        and dur_k > dur_ev
                        and ev["behavior"] in ("Group locomotion", "Social clustering")
                        and t_contain_ev_in_k >= 0.75
                    ):
                        suppress = True
                        break
                    if (
                        ev["behavior"] == "Dispersal"
                        and dur_ev >= 6.0
                        and dur_ev > dur_k
                        and k_ev["behavior"] in ("Group locomotion", "Social clustering")
                        and t_contain_k_in_ev >= 0.75
                    ):
                        evict_indices.append(idx)

        if not suppress:
            if evict_indices:
                evict_set = set(evict_indices)
                kept = [k_ev for idx, k_ev in enumerate(kept) if idx not in evict_set]
            kept.append(ev)

    kept.sort(key=lambda e: (e["start_time"], e["behavior"]))
    return kept


def _resolve_torch_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    text = str(device).strip().lower()
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(text)


class GroupV3Bundle:
    """Loaded v3.1 dual neural ensembles + MonotonicPhysicsGBDT + PerBehaviorFusion."""

    def __init__(
        self,
        hg_models: list[torch.nn.Module],
        ms_models: list[torch.nn.Module],
        gbdt: MonotonicPhysicsGBDTEnsemble,
        fusion: PerBehaviorFusionModel,
        device: torch.device,
        precision: str = "fp32",
    ) -> None:
        self.hg_models = hg_models
        self.ms_models = ms_models
        self.gbdt = gbdt
        self.fusion = fusion
        self.device = device
        self.precision = precision

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "auto",
        precision: str = "fp32",
    ) -> "GroupV3Bundle":
        mdir = Path(model_dir)
        if not mdir.is_dir():
            raise FileNotFoundError(f"Group v3.1 model directory not found: {mdir}")
        dev = _resolve_torch_device(device)

        def _load_family(sub: str, default_arch: str) -> list[torch.nn.Module]:
            paths = sorted((mdir / sub).glob("seed_*.pt"))
            if not paths:
                raise FileNotFoundError(f"No checkpoints matching seed_*.pt in {mdir / sub}")
            loaded: list[torch.nn.Module] = []
            for cp in paths:
                ckpt = torch.load(cp, map_location="cpu", weights_only=False)
                m = build_group_v3_model(
                    ckpt.get("model_name", default_arch),
                    dim=int(ckpt.get("dim", 64)),
                    dropout=float(ckpt.get("dropout", 0.22)),
                ).to(dev).eval()
                m.load_state_dict(ckpt["state_dict"])
                loaded.append(m)
            return loaded

        hg_models = _load_family("st_hypergraph_v3", "st_hypergraph_v3")
        ms_models = _load_family("mstcn_hyperpool_v3", "mstcn_hyperpool_v3")
        gbdt = load_gbdt_v3_pickle(mdir / "gbdt_v3.pkl")
        fusion_cfg = json.loads((mdir / "fusion_config_v3.json").read_text(encoding="utf-8"))
        fusion = PerBehaviorFusionModel.from_dict(fusion_cfg)
        return cls(hg_models, ms_models, gbdt, fusion, dev, precision=precision)


def get_cached_group_v3_bundle(
    model_dir: str | Path,
    *,
    device: str | torch.device = "auto",
    precision: str = "fp32",
) -> GroupV3Bundle:
    dev = _resolve_torch_device(device)
    key = (str(Path(model_dir).resolve()), str(dev), str(precision))
    bundle = _BUNDLE_CACHE.get(key)
    if bundle is None:
        bundle = GroupV3Bundle.load(model_dir, device=dev, precision=precision)
        _BUNDLE_CACHE[key] = bundle
    return bundle


def get_cached_physics_bounds(model_dir: str | Path) -> dict[str, dict[str, float]]:
    mdir = Path(model_dir).resolve()
    key = str(mdir)
    bounds = _BOUNDS_CACHE.get(key)
    if bounds is None:
        stats_path = mdir / "cache" / "train_physics_stats.json"
        bounds = load_v3_physics_bounds(stats_path if stats_path.is_file() else None)
        _BOUNDS_CACHE[key] = bounds
    return bounds


def generate_v3_video_proposals(clip10: Resampled10HzClip) -> list[dict[str, Any]]:
    t_len = len(clip10.timestamps_10hz)
    if t_len < 20:
        return []
    wins: list[tuple[int, int]] = []
    if t_len <= 115:
        wins.append((0, t_len))
    win_specs = [(45, 22), (75, 35), (120, 50)]
    if t_len > 150:
        win_specs.append((150, 75))
    for win_len, stride in win_specs:
        if t_len < max(win_len - 5, 25):
            continue
        if t_len <= win_len:
            wins.append((0, t_len))
            continue
        starts = list(range(0, t_len - win_len + 1, stride))
        if starts[-1] != t_len - win_len:
            starts.append(t_len - win_len)
        for st in starts:
            wins.append((st, st + win_len))

    seen_win: set[tuple[int, int]] = set()
    proposals: list[dict[str, Any]] = []
    for st, en in wins:
        if (st, en) in seen_win:
            continue
        seen_win.add((st, en))
        for grp in propose_window_subgroups(clip10, st, en):
            proposals.append({"start_step": st, "end_step": en, "member_indices": grp})
    return proposals


@torch.no_grad()
def score_proposals_v3(
    bundle: GroupV3Bundle,
    clip10: Resampled10HzClip,
    proposals: list[dict[str, Any]],
    *,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not proposals:
        return (
            np.zeros((0, 5), dtype=np.float32),
            np.zeros((0, 1, 5), dtype=np.float32),
            np.zeros((0, 1), dtype=np.float32),
        )

    feat_items: list[dict[str, np.ndarray]] = []
    tab_rows: list[np.ndarray] = []
    for prop in proposals:
        item = slice_or_resample_subgroup(clip10, prop["member_indices"], prop["start_step"], prop["end_step"])
        feat_items.append(extract_saturated_subgroup_tensors(item))
        tab_rows.append(extract_physics_tabular_v3(item))

    x_tab = np.stack(tab_rows, axis=0)
    p_gbdt = bundle.gbdt.predict_ovr_probs(x_tab)

    use_amp = bundle.device.type == "cuda" and bundle.precision in ("fp16", "bf16")
    amp_dtype = torch.bfloat16 if bundle.precision == "bf16" else torch.float16

    p_hg_list, f_hg_list, m_hg_list = [], [], []
    p_ms_list, f_ms_list, m_ms_list = [], [], []
    max_t = max(it["node_feats"].shape[1] for it in feat_items)
    max_k = max(it["node_feats"].shape[0] for it in feat_items)

    for st_i in range(0, len(feat_items), batch_size):
        batch = collate_feature_dicts(feat_items[st_i : st_i + batch_size])
        nf = batch["node_feats"].to(bundle.device)
        ef = batch["edge_feats"].to(bundle.device)
        hf = batch["hyper_feats"].to(bundle.device)
        nm = batch["node_mask"].to(bundle.device)
        tm = batch["time_mask"].to(bundle.device)
        mm = batch["mouse_mask"].to(bundle.device)
        dur = batch["duration_s"].to(bundle.device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            hg_c: Any = 0.0
            hg_f: Any = 0.0
            hg_m: Any = 0.0
            for mdl in bundle.hg_models:
                out = mdl(nf, ef, hf, nm, tm, mm, dur)
                hg_c = hg_c + torch.sigmoid(out["clip_ovr_logits"]).float() / len(bundle.hg_models)
                hg_f = hg_f + torch.sigmoid(out["frame_ovr_logits"]).float() / len(bundle.hg_models)
                hg_m = hg_m + torch.sigmoid(out["member_logits"]).float() / len(bundle.hg_models)

            ms_c: Any = 0.0
            ms_f: Any = 0.0
            ms_m: Any = 0.0
            for mdl in bundle.ms_models:
                out = mdl(nf, ef, hf, nm, tm, mm, dur)
                ms_c = ms_c + torch.sigmoid(out["clip_ovr_logits"]).float() / len(bundle.ms_models)
                ms_f = ms_f + torch.sigmoid(out["frame_ovr_logits"]).float() / len(bundle.ms_models)
                ms_m = ms_m + torch.sigmoid(out["member_logits"]).float() / len(bundle.ms_models)

        fc_hg = hg_f.cpu().numpy()
        fc_ms = ms_f.cpu().numpy()
        mc_hg = hg_m.cpu().numpy()
        mc_ms = ms_m.cpu().numpy()
        if fc_hg.shape[1] < max_t:
            pad_t = max_t - fc_hg.shape[1]
            fc_hg = np.pad(fc_hg, ((0, 0), (0, pad_t), (0, 0)))
            fc_ms = np.pad(fc_ms, ((0, 0), (0, pad_t), (0, 0)))
        if mc_hg.shape[1] < max_k:
            pad_k = max_k - mc_hg.shape[1]
            mc_hg = np.pad(mc_hg, ((0, 0), (0, pad_k)))
            mc_ms = np.pad(mc_ms, ((0, 0), (0, pad_k)))

        p_hg_list.append(hg_c.cpu().numpy())
        p_ms_list.append(ms_c.cpu().numpy())
        f_hg_list.append(fc_hg)
        f_ms_list.append(fc_ms)
        m_hg_list.append(mc_hg)
        m_ms_list.append(mc_ms)

    p_hg = np.concatenate(p_hg_list, axis=0)
    p_ms = np.concatenate(p_ms_list, axis=0)
    f_hg = np.concatenate(f_hg_list, axis=0)
    f_ms = np.concatenate(f_ms_list, axis=0)
    m_probs = 0.5 * (np.concatenate(m_hg_list, axis=0) + np.concatenate(m_ms_list, axis=0))

    fused_ovr = bundle.fusion.fuse_ovr_probs(p_hg, p_ms, p_gbdt)
    _, clip_probs_5 = bundle.fusion.decode_5class(fused_ovr)

    frame_ovr = np.zeros_like(f_hg)
    for b_idx in range(4):
        w_hg, w_ms, _ = bundle.fusion.weights[b_idx]
        w_neural = max(float(w_hg + w_ms), 1e-6)
        frame_ovr[:, :, b_idx] = (w_hg * f_hg[:, :, b_idx] + w_ms * f_ms[:, :, b_idx]) / w_neural
    f_none = np.clip(1.0 - np.max(frame_ovr, axis=-1, keepdims=True), 0.0, 1.0)
    frame_probs_5 = np.concatenate([f_none, frame_ovr], axis=-1).astype(np.float32)
    return clip_probs_5, frame_probs_5, m_probs.astype(np.float32)


def decode_video_group_events_v3(
    clip10: Resampled10HzClip,
    proposals: list[dict[str, Any]],
    clip_probs: np.ndarray,
    frame_probs: np.ndarray,
    member_probs: np.ndarray,
    *,
    class_thresholds: dict[str, float] | None = None,
    member_threshold: float = 0.35,
    enforce_rules: bool = True,
    physics_bounds: dict[str, dict[str, float]] | None = None,
    stats_json: str | Path | None = None,
    zone_trace: Any = None,
) -> list[dict[str, Any]]:
    """Decode Stage-1 v3 proposals using exact dataset folder names, physical gates, and NMS.

    ``zone_trace`` is accepted only for signature compatibility and must remain
    ``None`` so missing identities are never fabricated.
    """
    if zone_trace is not None:
        raise ValueError("zone_trace/ID recovery is disabled: missing identities must not be inferred")
    if class_thresholds is None:
        class_thresholds = {name: 0.45 for name in DATASET_BEHAVIOR_NAMES[1:]}
    if physics_bounds is None:
        physics_bounds = load_v3_physics_bounds(stats_json)

    thr_vec = np.array(
        [float(class_thresholds.get(name, 0.45)) for name in DATASET_BEHAVIOR_NAMES[1:]],
        dtype=np.float32,
    )

    win_dets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, prop in enumerate(proposals):
        probs = clip_probs[i]
        eligible_pos = [pos for pos in range(4) if float(probs[pos + 1]) >= float(thr_vec[pos])]
        if not eligible_pos:
            continue
        eligible_pos.sort(key=lambda pos: float(probs[pos + 1]), reverse=True)

        mem_idx = list(prop["member_indices"])
        k_len = len(mem_idx)
        m_scores = member_probs[i, :k_len]
        kept_pos = [j for j in range(k_len) if float(m_scores[j]) >= member_threshold]
        refined_idx = [mem_idx[j] for j in kept_pos] if len(kept_pos) >= 3 else mem_idx

        st, en = int(prop["start_step"]), int(prop["end_step"])
        chosen_pos: int | None = None
        if enforce_rules:
            win_metrics = compute_physical_metrics(clip10, refined_idx, st, en)
            for pos in eligible_pos:
                cname = DATASET_BEHAVIOR_NAMES[pos + 1]
                if _passes_v3_physical_gate(cname, win_metrics, physics_bounds):
                    chosen_pos = pos
                    break
            if chosen_pos is None:
                continue
        else:
            chosen_pos = eligible_pos[0]

        cls_id = chosen_pos + 1
        cls_name = DATASET_BEHAVIOR_NAMES[cls_id]
        score = float(probs[cls_id])
        t_real = min(en - st, frame_probs.shape[1])
        win_dets[cls_name].append(
            {
                "behavior": cls_name,
                "score": score,
                "member_indices": refined_idx,
                "mouse_ids": [clip10.ids[idx] for idx in refined_idx],
                "start_step": st,
                "end_step": en,
                "frame_curve": frame_probs[i, :t_real, cls_id],
            }
        )

    events: list[dict[str, Any]] = []
    t_total = len(clip10.timestamps_10hz)
    for cls_name, dets in win_dets.items():
        dets.sort(key=lambda d: (d["start_step"], -d["score"]))
        clusters: list[list[dict[str, Any]]] = []
        for det in dets:
            placed = False
            for cl in clusters:
                cl_end = max(x["end_step"] for x in cl)
                cl_members = set().union(*(x["mouse_ids"] for x in cl))
                if det["start_step"] <= cl_end + 10 and _jaccard(det["mouse_ids"], cl_members) >= 0.45:
                    cl.append(det)
                    placed = True
                    break
            if not placed:
                clusters.append([det])

        for cl in clusters:
            best_det = max(cl, key=lambda x: x["score"])
            st = min(x["start_step"] for x in cl)
            en = max(x["end_step"] for x in cl)
            mem_votes: dict[int, float] = defaultdict(float)
            total_w = 0.0
            for x in cl:
                total_w += x["score"]
                for idx in x["member_indices"]:
                    mem_votes[idx] += x["score"]
            merged_idx = sorted([idx for idx, w in mem_votes.items() if w >= 0.40 * total_w])
            if len(merged_idx) < 3:
                merged_idx = sorted(best_det["member_indices"])

            curve_sum = np.zeros(en - st, dtype=np.float32)
            curve_cnt = np.zeros(en - st, dtype=np.float32)
            for x in cl:
                xs, xe = x["start_step"] - st, x["end_step"] - st
                c_res = x["frame_curve"]
                if len(c_res) != (xe - xs):
                    c_res = np.interp(
                        np.linspace(0, len(c_res) - 1, xe - xs),
                        np.arange(len(c_res)),
                        c_res,
                    ).astype(np.float32)
                curve_sum[xs:xe] += c_res * x["score"]
                curve_cnt[xs:xe] += x["score"]
            curve = curve_sum / np.maximum(curve_cnt, 1e-6)
            if (en - st) > 120:
                active_steps = np.flatnonzero(curve >= 0.30)
                if len(active_steps) >= 20:
                    st_ref = st + int(active_steps[0])
                    en_ref = st + int(active_steps[-1]) + 1
                    st, en = st_ref, en_ref

            st = max(0, min(st, t_total - 1))
            en = max(st + 1, min(en, t_total))
            metrics = compute_physical_metrics(clip10, merged_idx, st, en)
            if enforce_rules and not _passes_v3_physical_gate(cls_name, metrics, physics_bounds):
                continue

            start_frame = int(clip10.raw_frame_bounds[st, 0])
            end_frame = int(clip10.raw_frame_bounds[en - 1, 1]) - 1
            events.append(
                {
                    "mouse_ids": [int(clip10.ids[idx]) for idx in merged_idx],
                    "recovered_mouse_ids": [],
                    "behavior": cls_name,
                    "behavior_zh": DATASET_BEHAVIOR_ZH[cls_name],
                    "start_time": round(float(st / TARGET_HZ), 3),
                    "end_time": round(float(en / TARGET_HZ), 3),
                    "duration_s": round(float(metrics["duration_s"]), 3),
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "confidence": round(float(best_det["score"]), 4),
                    "metrics": metrics,
                }
            )

    return _nms_events_v3(events)
