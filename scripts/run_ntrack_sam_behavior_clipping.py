#!/usr/bin/env python3
"""Run canonical behavior inference, modular refinement, and RFID-labeled clip export on nTrack-SAM sessions."""
from __future__ import annotations

import argparse
import copy
import logging
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from _bootstrap import REPO_ROOT  # noqa: F401
from mouse_behavior.behavior.event_boundaries import EventBoundary
from mouse_behavior.behavior.segment_clipping import refine_behavior_segments, select_behavior_segments
from mouse_behavior.behavior.segment_clipping_group import refine_isolation_segments
from mouse_behavior.behavior.segment_clipping_common import (
    _observed_support_intervals,
    normalize_behavior_key,
    qualify_clip_duration,
)
from mouse_behavior.behavior.segment_clipping_social import discover_fast_chasing_candidates
from mouse_behavior.canonical_video_pipeline import (
    TrackStore,
    config_seed_parameters,
    infer_video_events,
    rule_execution_binding,
)
from mouse_behavior.config import load_config
from mouse_behavior.evaluation.group_cropping_validation import CachedTrackStore
from mouse_behavior.evaluation.segment_export import _sha256, _write_json
from mouse_behavior.identity.ntrack_sam_adapter import (
    annotate_events_with_rfid,
    bind_ntrack_sam_identity_tracks,
)
from mouse_behavior.visualization.behavior_packages import export_packages, write_manifests

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
DEFAULT_BEHAVIORS = "chase,attack,huddle,social_clustering,dispersal,group_locomotion,isolation"

SOCIAL_KEYS = frozenset({"approach", "attack", "chasing", "head_contact", "tail_contact", "together"})
GROUP_KEYS = frozenset({"huddle", "social_clustering", "dispersal", "group_locomotion", "isolation"})
DL_COLLECTIVE_GROUP_KEYS = frozenset({"huddle", "social_clustering", "dispersal", "group_locomotion"})
BEHAVIOR_NON_OVERLAP_PRIORITY: dict[str, int] = {
    "attack": 0,
    "chasing": 1,
    "dispersal": 2,
    "huddle": 3,
    "group_locomotion": 4,
    "social_clustering": 5,
    "isolation": 6,
}


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and tuples into JSON-serializable Python types."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _resolve_config_path(config: Path) -> Path:
    if config.is_file():
        return config.resolve()
    candidate = REPO_ROOT / config
    if candidate.is_file():
        return candidate.resolve()
    raise FileNotFoundError(f"config file not found: {config}")


def _parse_target_behaviors(behaviors_csv: str) -> tuple[list[str], set[str]]:
    raw = [part.strip() for part in behaviors_csv.split(",") if part.strip()]
    if not raw:
        raise ValueError("at least one behavior must be specified in --behaviors")
    keys = {normalize_behavior_key(item) for item in raw}
    keys.discard("")
    if not keys:
        raise ValueError(f"no valid canonical behaviors parsed from: {behaviors_csv!r}")
    return raw, keys


def discover_session_inputs(session_dir: Path) -> tuple[Path, Path, Path | None]:
    """Locate source video, identity_tracks.json, and optional session manifest inside a session directory."""
    resolved = session_dir.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"session directory not found: {resolved}")
    identity_tracks = resolved / "identity_tracks.json"
    if not identity_tracks.is_file():
        raise FileNotFoundError(f"missing identity_tracks.json in {resolved}")

    named_video = resolved / f"{resolved.name}.mp4"
    if named_video.is_file():
        video = named_video
    else:
        mp4s = sorted(resolved.glob("*.mp4"))
        if len(mp4s) == 1:
            video = mp4s[0]
        elif not mp4s:
            raise FileNotFoundError(f"no .mp4 video found in {resolved}")
        else:
            raise ValueError(f"multiple .mp4 files found in {resolved}; expected {named_video.name}")

    manifest: Path | None = None
    for candidate in (
        resolved / f"{resolved.name}_manifest.json",
        resolved / "session_manifest.json",
    ):
        if candidate.is_file():
            manifest = candidate
            break
    if manifest is None:
        extra_manifests = sorted(resolved.glob("*_manifest.json"))
        if extra_manifests:
            manifest = extra_manifests[0]
    return video, identity_tracks, manifest


def discover_batch_sessions(batch_root: Path) -> list[Path]:
    """Discover session_* subdirectories sorted by ascending identity_tracks.json file size."""
    resolved = batch_root.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"batch root not found: {resolved}")
    sessions = [
        path
        for path in resolved.iterdir()
        if path.is_dir() and path.name.startswith("session_") and (path / "identity_tracks.json").is_file()
    ]
    if not sessions:
        raise FileNotFoundError(f"no session_* directories with identity_tracks.json found in {resolved}")
    return sorted(sessions, key=lambda p: ((p / "identity_tracks.json").stat().st_size, p.name))


def discover_rfid_isolation_candidates(
    store: Any,
    binding: Mapping[str, Any],
    scale: Mapping[str, Any],
    params: Any,
) -> list[dict[str, Any]]:
    """Discover per-mouse Isolation bouts on persistent-RFID timelines without whole-video veto."""
    info = binding["source_video"]
    fps = float(info["fps"])
    frame_count = int(info["frame_count"])
    cm_per_px = float(scale["cm_per_pixel"])
    iso_dist_cm = float(getattr(params, "isolation_distance_cm", 20.0))
    min_obs_s = max(float(getattr(params, "isolation_min_duration_s", 10.0)), 10.0)
    max_gap_s = float(getattr(params, "isolation_max_gap_s", 2.0) or 2.0)

    # Per-track sorted list of (frame_index, is_isolated_bool) on >=2-mouse frames.
    timeline: dict[int, list[tuple[int, bool]]] = {}
    for row in store.rows(0, frame_count):
        fn = int(row.get("source_frame", row.get("frame", -1)))
        if not (0 <= fn < frame_count):
            continue
        ids: list[int] = []
        centers: list[np.ndarray] = []
        for detection in row.get("detections", ()):
            points = np.asarray(detection.get("keypoints") or [], float)
            center = None
            if points.shape == (7, 3):
                good = np.isfinite(points).all(axis=1) & (points[:, 2] >= 0.25)
                if good.any():
                    body = np.array([3, 4, 5])
                    subset = body[good[body]]
                    center = np.median(points[subset if len(subset) else np.flatnonzero(good), :2], axis=0)
            if center is None:
                box = np.asarray(detection.get("box") or [], float)
                if box.shape == (4,) and np.isfinite(box).all() and (box[2:] > box[:2]).all():
                    center = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=float)
            if center is None:
                continue
            ids.append(int(detection["track_id"]))
            centers.append(center * cm_per_px)
        if len(ids) < 2:
            continue
        pts = np.asarray(centers, dtype=float)
        dists = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        for tid, min_cm in zip(ids, dists.min(axis=1)):
            if np.isfinite(min_cm):
                timeline.setdefault(tid, []).append((fn, bool(min_cm > iso_dist_cm)))

    candidates: list[dict[str, Any]] = []
    for tid in sorted(timeline):
        obs = timeline[tid]
        bout_start: int | None = None
        last_true: int | None = None
        obs_iso_count = 0

        def _flush() -> None:
            if bout_start is None or last_true is None:
                return
            if obs_iso_count / fps > min_obs_s + 1e-9:
                bout_end = last_true + 1
                candidates.append(
                    {
                        "event_id": f"rfid_isolation_{tid}_{bout_start:08d}_{bout_end:08d}",
                        "behavior": "Isolation",
                        "canonical_behavior": "isolation",
                        "mouse_ids": [int(tid)],
                        "target_mouse_id": int(tid),
                        "actor_id": -1,
                        "target_id": -1,
                        "participants": [],
                        "role_status": "not_applicable",
                        "start_frame": int(bout_start),
                        "end_frame": int(bout_end),
                        "discovery_source": "rfid_isolation_timeline_v1",
                    }
                )

        for fn, is_iso in obs:
            if not is_iso:
                _flush()
                bout_start = None
                last_true = None
                obs_iso_count = 0
                continue
            if bout_start is None or last_true is None:
                bout_start = fn
                last_true = fn
                obs_iso_count = 1
                continue
            gap_frames = fn - last_true - 1
            # Any <= 20 cm frame inside the gap would have already appeared in obs and split above.
            if gap_frames / fps <= max_gap_s + 1e-9:
                last_true = fn
                obs_iso_count += 1
            else:
                _flush()
                bout_start = fn
                last_true = fn
                obs_iso_count = 1
        _flush()
    return candidates


def _recompute_observation_and_boundary_fields(
    events: Sequence[Mapping[str, Any]],
    store: Any,
    fps: float,
    total_frames: int,
) -> list[dict[str, Any]]:
    updated: list[dict[str, Any]] = []
    for item in events:
        event = copy.deepcopy(dict(item))
        s_ev, e_ev = int(event["start_frame"]), int(event["end_frame"])
        mids_ev = {int(m) for m in event.get("mouse_ids", ())}
        is_idsw = bool(event.get("has_visual_id_switch"))
        obs_mask = np.zeros(max(0, e_ev - s_ev), dtype=bool)
        for row in store.rows(s_ev, e_ev):
            fn = int(row.get("source_frame", row.get("frame", -1)))
            if s_ev <= fn < e_ev:
                present = {int(d["track_id"]) for d in row.get("detections", ()) if "track_id" in d}
                obs_mask[fn - s_ev] = (len(mids_ev & present) >= 2) if is_idsw else mids_ev.issubset(present)
        obs_intervals = _observed_support_intervals(obs_mask, s_ev)
        obs_count = int(obs_mask.sum())
        event["observed_all_participants_frame_intervals"] = obs_intervals
        event["observed_all_participants_frame_count"] = obs_count
        event["inferred_or_partially_unobserved_frame_count"] = max(0, (e_ev - s_ev) - obs_count)
        if not event.get("canonical_support_frame_intervals"):
            event["canonical_support_frame_intervals"] = obs_intervals
            event["canonical_support_frame_count"] = obs_count
        event["boundary"] = EventBoundary(s_ev, e_ev, s_ev, e_ev, fps).as_dict()

        contexts = event.get("inference_parent_contexts", [])
        if "process_boundary_status" not in event:
            event["process_boundary_status"] = {
                "start_closed_in_context": (
                    any(c["context_start"] < s_ev < c["context_end"] for c in contexts)
                    if contexts
                    else (s_ev > 0)
                ),
                "end_closed_in_context": (
                    any(c["context_start"] < e_ev < c["context_end"] for c in contexts)
                    if contexts
                    else (e_ev < total_frames)
                ),
                "starts_at_source_boundary": s_ev == 0,
                "ends_at_source_boundary": e_ev == total_frames,
                "minimum_duration_used_as_crop_length": False,
                "meaning": "Modular fine-cropped nTrack-SAM RFID segment boundaries",
            }
        updated.append(event)
    return updated


def enforce_strict_non_overlapping_clips(
    events: Sequence[Mapping[str, Any]],
    fps: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enforce zero temporal overlap across ALL exported clips (within and across behaviors)."""

    def _priority_key(ev: Mapping[str, Any]) -> tuple[int, float, int, float, int, str]:
        canon = normalize_behavior_key(str(ev.get("canonical_behavior") or ev.get("behavior") or ""))
        prio = BEHAVIOR_NON_OVERLAP_PRIORITY.get(canon, 99)
        s = int(ev["start_frame"])
        e = int(ev["end_frame"])
        span = max(1, e - s)
        obs = int(ev.get("observed_all_participants_frame_count") or 0)
        obs_frac = obs / span
        pbs = ev.get("process_boundary_status") if isinstance(ev.get("process_boundary_status"), Mapping) else {}
        closed = int(
            bool(pbs.get("start_closed_in_context", False))
            and bool(pbs.get("end_closed_in_context", False))
        )
        dur_s = span / fps if fps > 0 else float(span)
        return (
            prio,
            -round(obs_frac, 4),
            -closed,
            -round(dur_s, 3),
            s,
            str(ev.get("event_id", "")),
        )

    ranked = sorted((copy.deepcopy(dict(ev)) for ev in events), key=_priority_key)
    accepted_intervals: list[tuple[int, int]] = []
    retained: list[dict[str, Any]] = []
    retained_by_behavior: Counter[str] = Counter()
    dropped_by_behavior: Counter[str] = Counter()

    for ev in ranked:
        s = int(ev["start_frame"])
        e = int(ev["end_frame"])
        beh = str(ev.get("behavior") or ev.get("canonical_behavior") or "unknown")
        if any(not (e <= a0 or s >= a1) for a0, a1 in accepted_intervals):
            dropped_by_behavior[beh] += 1
            continue
        accepted_intervals.append((s, e))
        retained.append(ev)
        retained_by_behavior[beh] += 1

    retained.sort(key=lambda ev: (int(ev["start_frame"]), int(ev["end_frame"]), str(ev.get("event_id", ""))))
    for prev, curr in zip(retained, retained[1:]):
        if int(prev["end_frame"]) > int(curr["start_frame"]):
            raise AssertionError(
                f"strict non-overlap violated: {prev.get('event_id')} [{prev['start_frame']}, {prev['end_frame']}) "
                f"vs {curr.get('event_id')} [{curr['start_frame']}, {curr['end_frame']})"
            )

    audit = {
        "input_count": len(events),
        "retained_count": len(retained),
        "dropped_overlap_count": len(events) - len(retained),
        "retained_by_behavior": dict(sorted(retained_by_behavior.items())),
        "dropped_by_behavior": dict(sorted(dropped_by_behavior.items())),
    }
    return retained, audit


def _refine_and_select_events(
    merged_events: Sequence[Mapping[str, Any]],
    store: TrackStore,
    binding: Mapping[str, Any],
    scale: Mapping[str, Any],
    params: Any,
    target_keys: set[str],
    *,
    strict_non_overlapping: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fps = float(binding["source_video"]["fps"])
    total_frames = int(binding["source_video"]["frame_count"])
    target_events = [
        copy.deepcopy(dict(ev))
        for ev in merged_events
        if normalize_behavior_key(str(ev.get("canonical_behavior") or ev.get("behavior") or "")) in target_keys
    ]

    social_inputs = [
        ev
        for ev in target_events
        if normalize_behavior_key(str(ev.get("canonical_behavior") or ev.get("behavior") or "")) in SOCIAL_KEYS
    ]
    group_inputs = [
        ev
        for ev in target_events
        if normalize_behavior_key(str(ev.get("canonical_behavior") or ev.get("behavior") or "")) in GROUP_KEYS
    ]
    other_inputs = [
        ev
        for ev in target_events
        if normalize_behavior_key(str(ev.get("canonical_behavior") or ev.get("behavior") or ""))
        not in (SOCIAL_KEYS | GROUP_KEYS)
    ]

    audit: dict[str, Any] = {
        "pre_target_count": len(target_events),
        "discovered_chasing_count": 0,
        "discovered_id_switch_chasing_count": 0,
        "discovered_isolation_count": 0,
        "social_selection_audit": {},
        "group_selection_audit": {},
    }

    cached_store = CachedTrackStore(store, preload_max_frames=35000, max_lru_frames=16384)
    try:
        social_selected: list[dict[str, Any]] = []
        if target_keys & SOCIAL_KEYS:
            t_soc = time.monotonic()
            social_refined, social_refine_audit = refine_behavior_segments(
                social_inputs,
                cached_store,
                binding,
                scale=scale,
                parameters=params,
                enable_huddle_sliding=False,
                enable_approach_requalification=False,
                enable_fine_cropping=True,
                discover_id_switch_chasing=("chasing" in target_keys),
            )
            audit["discovered_id_switch_chasing_count"] = int(
                social_refine_audit.get("discovered_id_switch_chasing_count", 0)
            )
            LOGGER.info(
                "[stage social_refine] %d -> %d events (+%d id_switch_chasing) in %.2fs",
                len(social_inputs),
                len(social_refined),
                audit["discovered_id_switch_chasing_count"],
                time.monotonic() - t_soc,
            )

            if "chasing" in target_keys:
                t_fast = time.monotonic()
                discovered_chases = discover_fast_chasing_candidates(
                    cached_store,
                    binding,
                    scale=scale,
                    parameters=params,
                    existing_events=social_refined,
                )
                existing_chase_spans = [
                    (
                        frozenset(int(m) for m in ev.get("mouse_ids", ())[:2]),
                        int(ev["start_frame"]),
                        int(ev["end_frame"]),
                    )
                    for ev in social_refined
                    if normalize_behavior_key(str(ev.get("canonical_behavior") or ev.get("behavior") or ""))
                    == "chasing"
                    and len(ev.get("mouse_ids", ())) >= 2
                ]
                for d_ev in discovered_chases:
                    if not qualify_clip_duration(d_ev, fps, parameters=params)["ok"]:
                        continue
                    mids_pair = frozenset(int(m) for m in d_ev.get("mouse_ids", ())[:2])
                    ds, de = int(d_ev["start_frame"]), int(d_ev["end_frame"])
                    if any(p == mids_pair and not (de <= s0 or ds >= e0) for p, s0, e0 in existing_chase_spans):
                        continue
                    existing_chase_spans.append((mids_pair, ds, de))
                    social_refined.append(d_ev)
                    audit["discovered_chasing_count"] += 1
                LOGGER.info(
                    "[stage fast_chasing] +%d discovered (%d raw) in %.2fs",
                    audit["discovered_chasing_count"],
                    len(discovered_chases),
                    time.monotonic() - t_fast,
                )

            social_refined = _recompute_observation_and_boundary_fields(
                social_refined, cached_store, fps, total_frames
            )
            social_selected, social_sel_audit = select_behavior_segments(
                social_refined,
                store=cached_store,
                binding=binding,
                max_per_behavior=None,
                require_closed_boundaries=False,
                require_endpoint_visibility=True,
                strict_non_overlapping_shared_mouse=True,
            )
            audit["social_selection_audit"] = social_sel_audit

        group_selected: list[dict[str, Any]] = []
        if target_keys & GROUP_KEYS:
            t_grp = time.monotonic()
            group_refined, _ = refine_behavior_segments(
                group_inputs,
                cached_store,
                binding,
                scale=scale,
                parameters=params,
                enable_huddle_sliding=True,
                enable_fine_cropping=True,
            )
            LOGGER.info(
                "[stage group_refine] %d -> %d events in %.2fs",
                len(group_inputs),
                len(group_refined),
                time.monotonic() - t_grp,
            )
            if "isolation" in target_keys:
                t_iso = time.monotonic()
                raw_iso = discover_rfid_isolation_candidates(cached_store, binding, scale, params)
                refined_iso = refine_isolation_segments(
                    raw_iso,
                    cached_store,
                    binding,
                    scale=scale,
                    parameters=params,
                )
                audit["discovered_isolation_count"] = len(refined_iso)
                group_refined.extend(refined_iso)
                LOGGER.info(
                    "[stage rfid_isolation] %d raw -> %d refined in %.2fs",
                    len(raw_iso),
                    len(refined_iso),
                    time.monotonic() - t_iso,
                )
            group_refined = _recompute_observation_and_boundary_fields(
                group_refined, cached_store, fps, total_frames
            )
            group_selected, group_sel_audit = select_behavior_segments(
                group_refined,
                store=cached_store,
                binding=binding,
                max_per_behavior=None,
                require_closed_boundaries=False,
                require_endpoint_visibility=False,
                strict_non_overlapping_shared_mouse=True,
            )
            audit["group_selection_audit"] = group_sel_audit

        other_selected: list[dict[str, Any]] = []
        if other_inputs:
            other_refined, _ = refine_behavior_segments(
                other_inputs,
                cached_store,
                binding,
                scale=scale,
                parameters=params,
                enable_huddle_sliding=False,
                enable_approach_requalification=False,
                enable_fine_cropping=True,
            )
            other_refined = _recompute_observation_and_boundary_fields(
                other_refined, cached_store, fps, total_frames
            )
            other_selected, _ = select_behavior_segments(
                other_refined,
                store=cached_store,
                binding=binding,
                max_per_behavior=None,
                require_closed_boundaries=False,
                require_endpoint_visibility=False,
                strict_non_overlapping_shared_mouse=True,
            )

        combined = social_selected + group_selected + other_selected
        final_events = [
            ev
            for ev in combined
            if normalize_behavior_key(str(ev.get("canonical_behavior") or ev.get("behavior") or "")) in target_keys
            and qualify_clip_duration(ev, fps, parameters=params)["ok"]
        ]
        final_events.sort(
            key=lambda ev: (int(ev["start_frame"]), int(ev["end_frame"]), str(ev.get("event_id", "")))
        )
        if strict_non_overlapping:
            final_events, non_overlap_audit = enforce_strict_non_overlapping_clips(final_events, fps)
            audit["non_overlapping_audit"] = non_overlap_audit
        else:
            audit["non_overlapping_audit"] = {"enabled": False}
        LOGGER.info(
            "[stage select] social=%d group=%d other=%d -> qualified=%d (strict_non_overlapping=%s)",
            len(social_selected),
            len(group_selected),
            len(other_selected),
            len(final_events),
            strict_non_overlapping,
        )
        return final_events, audit
    finally:
        cached_store.close()


def run_session(
    session_dir: Path,
    output_dir: Path,
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    behaviors: str = DEFAULT_BEHAVIORS,
    workers: int = 4,
    clip_workers: int = 4,
    clip_codec: str = "libx264",
    clip_preset: str = "veryfast",
    original_video: bool = True,
    target_overlay: bool = False,
    strict_non_overlapping: bool = True,
    consolidate_sam2_overlaps: bool = True,
    mode: str = "clips",
    group_backend: str = "dl_group_v3_1",
    group_model_dir: Path | None = None,
    group_device: str = "auto",
) -> dict[str, Any]:
    """Run full nTrack-SAM canonical inference, modular refinement, RFID enrichment, and clip export for one session."""
    if original_video and target_overlay:
        raise ValueError("original_video and target_overlay are mutually exclusive")
    started = time.monotonic()
    resolved_output = output_dir.resolve()
    resolved_output.mkdir(parents=True, exist_ok=True)
    resolved_config = _resolve_config_path(config_path)
    requested_behaviors, target_keys = _parse_target_behaviors(behaviors)

    video, identity_tracks, manifest_path = discover_session_inputs(session_dir)
    receipt: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "running",
        "session_name": session_dir.resolve().name,
        "session_dir": str(session_dir.resolve()),
        "video_path": str(video),
        "identity_tracks_path": str(identity_tracks),
        "session_manifest_path": str(manifest_path) if manifest_path is not None else None,
        "config_path": str(resolved_config),
        "mode": mode,
        "requested_behaviors": requested_behaviors,
        "target_behavior_keys": sorted(target_keys),
    }

    try:
        t_bind = time.monotonic()
        db_path = resolved_output / "tracks.sqlite"
        binding, scale = bind_ntrack_sam_identity_tracks(
            video,
            identity_tracks,
            db_path,
            session_manifest=manifest_path,
            consolidate_sam2_overlaps=consolidate_sam2_overlaps,
        )
        store = TrackStore(db_path)
        LOGGER.info(
            "[stage bind] %s: %d frames, %d tracks in %.2fs",
            session_dir.resolve().name,
            binding["source_video"]["frame_count"],
            len(binding.get("visual_track_ids", ())),
            time.monotonic() - t_bind,
        )

        raw_cfg = load_config(resolved_config)
        params = config_seed_parameters(raw_cfg)
        group_dl_cfg = raw_cfg.get("group_dl") if isinstance(raw_cfg.get("group_dl"), dict) else {}
        eff_group_backend = (
            group_backend if (target_keys & DL_COLLECTIVE_GROUP_KEYS) else "heuristic"
        )
        eff_group_model_dir = (
            group_model_dir if group_model_dir is not None else group_dl_cfg.get("model_dir")
        )
        eff_group_device = (
            group_device if group_device != "auto" else str(group_dl_cfg.get("device", "auto"))
        )
        binding.update(
            rule_execution_binding(
                params,
                posture_mode="disabled",
                group_backend=eff_group_backend,
                group_model_dir=eff_group_model_dir,
            )
        )
        binding["clipping_duration_policy"] = "calibrated_clip_v1"

        t_infer = time.monotonic()
        merged_events, inference_audit = infer_video_events(
            store,
            binding,
            scale,
            params,
            core_seconds=20,
            context_seconds=10,
            workers=workers,
            posture_mode="disabled",
            enable_fine_cropping=False,
            max_events_per_behavior=None,
            group_backend=eff_group_backend,
            group_model_dir=eff_group_model_dir,
            group_device=eff_group_device,
        )
        LOGGER.info(
            "[stage infer_video_events] %d merged events in %.2fs",
            len(merged_events),
            time.monotonic() - t_infer,
        )

        final_events, refinement_audit = _refine_and_select_events(
            merged_events,
            store,
            binding,
            scale,
            params,
            target_keys,
            strict_non_overlapping=strict_non_overlapping,
        )
        final_events = _json_safe(annotate_events_with_rfid(final_events, binding))
        binding = _json_safe(binding)
        scale = _json_safe(scale)

        _write_json(resolved_output / "input_binding.json", binding)
        _write_json(resolved_output / "scale_receipt.json", scale)
        _write_json(resolved_output / "events.json", final_events)

        rows: list[dict[str, Any]] = []
        payload_names = ["input_binding.json", "scale_receipt.json", "events.json", "tracks.sqlite"]
        if mode == "clips":
            t_exp = time.monotonic()
            rows = export_packages(
                resolved_output / "clips",
                video,
                store,
                final_events,
                binding,
                scale,
                workers=clip_workers,
                qualification_context=inference_audit,
                clip_preset=clip_preset,
                clip_context_seconds=0.0,
                original_video=original_video,
                clip_codec=clip_codec,
                target_overlay=target_overlay,
            )
            write_manifests(resolved_output, rows)
            payload_names.extend(["manifest.json", "manifest.csv"])
            LOGGER.info(
                "[stage export_packages] %d clips exported in %.2fs",
                len(rows),
                time.monotonic() - t_exp,
            )

        source_preserved_sha256 = _sha256(video)
        if source_preserved_sha256 != binding["source_video"]["sha256"]:
            raise ValueError("source video changed during the run")

        counts_by_behavior = dict(Counter(str(ev["canonical_behavior"]) for ev in final_events))
        elapsed_s = round(time.monotonic() - started, 3)
        receipt.update(
            status="complete",
            counts_by_behavior=counts_by_behavior,
            event_count=len(final_events),
            clip_count=len(rows),
            payload_sha256={name: _sha256(resolved_output / name) for name in payload_names},
            source_preserved_sha256=source_preserved_sha256,
            elapsed_s=elapsed_s,
            clip_codec=clip_codec,
            clip_preset=clip_preset,
            original_video=original_video,
            target_overlay=target_overlay,
            strict_non_overlapping=strict_non_overlapping,
            consolidate_sam2_overlaps=consolidate_sam2_overlaps,
            sam2_consolidation=binding.get("sam2_consolidation"),
            inference_audit=inference_audit,
            refinement_audit=refinement_audit,
        )
        _write_json(resolved_output / "run_receipt.json", _json_safe(receipt))
        return receipt
    except Exception as error:
        receipt.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            elapsed_s=round(time.monotonic() - started, 3),
        )
        _write_json(resolved_output / "run_receipt.json", _json_safe(receipt))
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--session-dir", type=Path, help="Single nTrack-SAM session directory")
    target.add_argument("--batch-root", type=Path, help="Directory containing session_* subdirectories")
    parser.add_argument("--output-root", type=Path, required=True, help="Output root directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML config path")
    parser.add_argument("--behaviors", default=DEFAULT_BEHAVIORS, help="Comma-separated target canonical behaviors")
    parser.add_argument("--workers", type=int, default=4, help="Inference worker count")
    parser.add_argument("--clip-workers", type=int, default=4, help="Clip export worker count")
    parser.add_argument("--clip-codec", choices=("libx264", "h264_nvenc"), default="libx264")
    parser.add_argument("--clip-preset", choices=("veryfast", "ultrafast"), default="veryfast")
    parser.add_argument(
        "--target-overlay",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Render target-only overlay on exported clips (default: disabled -> clean raw original video)",
    )
    parser.add_argument(
        "--strict-non-overlapping",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce zero temporal overlap across all exported clips (default: enabled)",
    )
    parser.add_argument(
        "--consolidate-sam2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Suppress SAM2 boxes colliding with YOLO or other SAM2 tracks (default: enabled)",
    )
    parser.add_argument("--mode", choices=("infer", "clips"), default="clips")
    parser.add_argument(
        "--group-backend",
        choices=("dl_group_v3_1", "heuristic"),
        default="dl_group_v3_1",
        help="Backend for the 4 collective group behaviors (auto-falls back to heuristic if none targeted)",
    )
    parser.add_argument("--group-model-dir", type=Path, default=None)
    parser.add_argument("--group-device", default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    use_original_video = not args.target_overlay

    if args.session_dir is not None:
        session_out = args.output_root.resolve() / args.session_dir.resolve().name
        receipt = run_session(
            args.session_dir,
            session_out,
            config_path=args.config,
            behaviors=args.behaviors,
            workers=args.workers,
            clip_workers=args.clip_workers,
            clip_codec=args.clip_codec,
            clip_preset=args.clip_preset,
            original_video=use_original_video,
            target_overlay=args.target_overlay,
            strict_non_overlapping=args.strict_non_overlapping,
            consolidate_sam2_overlaps=args.consolidate_sam2,
            mode=args.mode,
            group_backend=args.group_backend,
            group_model_dir=args.group_model_dir,
            group_device=args.group_device,
        )
        LOGGER.info(
            "Session %s complete: %d events, %d clips in %.2fs",
            receipt["session_name"],
            receipt["event_count"],
            receipt["clip_count"],
            receipt["elapsed_s"],
        )
        return 0

    batch_started = time.monotonic()
    sessions = discover_batch_sessions(args.batch_root)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    session_summaries: list[dict[str, Any]] = []
    aggregate_counts: Counter[str] = Counter()

    for session_dir in sessions:
        LOGGER.info("Starting session %s", session_dir.name)
        receipt = run_session(
            session_dir,
            output_root / session_dir.name,
            config_path=args.config,
            behaviors=args.behaviors,
            workers=args.workers,
            clip_workers=args.clip_workers,
            clip_codec=args.clip_codec,
            clip_preset=args.clip_preset,
            original_video=use_original_video,
            target_overlay=args.target_overlay,
            strict_non_overlapping=args.strict_non_overlapping,
            consolidate_sam2_overlaps=args.consolidate_sam2,
            mode=args.mode,
            group_backend=args.group_backend,
            group_model_dir=args.group_model_dir,
            group_device=args.group_device,
        )
        aggregate_counts.update(receipt.get("counts_by_behavior", {}))
        session_summaries.append(
            {
                "session_name": receipt["session_name"],
                "session_dir": receipt["session_dir"],
                "output_dir": str((output_root / session_dir.name).resolve()),
                "status": receipt["status"],
                "event_count": receipt["event_count"],
                "clip_count": receipt["clip_count"],
                "counts_by_behavior": receipt["counts_by_behavior"],
                "elapsed_s": receipt["elapsed_s"],
            }
        )

    batch_summary = {
        "schema_version": "1.0",
        "status": "complete",
        "batch_root": str(args.batch_root.resolve()),
        "output_root": str(output_root),
        "mode": args.mode,
        "original_video": use_original_video,
        "target_overlay": args.target_overlay,
        "strict_non_overlapping": args.strict_non_overlapping,
        "consolidate_sam2_overlaps": args.consolidate_sam2,
        "session_count": len(session_summaries),
        "total_event_count": sum(item["event_count"] for item in session_summaries),
        "total_clip_count": sum(item["clip_count"] for item in session_summaries),
        "counts_by_behavior": dict(aggregate_counts),
        "elapsed_s": round(time.monotonic() - batch_started, 3),
        "sessions": session_summaries,
    }
    _write_json(output_root / "batch_summary.json", _json_safe(batch_summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
