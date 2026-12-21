"""Main-repository adapter for Group v3.1 collective behavior DL inference.

Replaces only ``huddle``, ``social_clustering``, ``group_locomotion``, and
``dispersal``. ``isolation`` plus all social and individual rules stay untouched.
``torch`` and ``sklearn`` are imported lazily inside runtime functions.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mouse_behavior.behavior.duration_policy import qualify_event_duration
from mouse_behavior.behavior.event_boundaries import EventBoundary
from mouse_behavior.behavior.segment_clipping_common import _observed_support_intervals
from mouse_behavior.evaluation.blind_top1 import Candidate
from mouse_behavior.evaluation.exported_dataset_models import LABEL_TO_CANONICAL

from . import DEFAULT_GROUP_V3_MODEL_DIR, DL_GROUP_V3_BACKEND
from .group_data_v3 import (
    DATASET_BEHAVIOR_NAMES,
    DATASET_TO_CANONICAL_BEHAVIOR,
    build_group_clip_from_features,
    build_group_clip_from_rows,
    resample_tracks_10hz,
)

if TYPE_CHECKING:
    from mouse_behavior.evaluation.exported_dataset_models import ExportedFeatures

_DISPLAY_LABELS = {value: key for key, value in LABEL_TO_CANONICAL.items()}


def resolve_group_v3_model_dir(model_dir: str | Path | None = None) -> Path:
    if model_dir is not None and str(model_dir).strip():
        return Path(model_dir).expanduser()
    return DEFAULT_GROUP_V3_MODEL_DIR


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_v3_model_manifest_sha256(model_dir: str | Path | None = None) -> dict[str, str]:
    """Return portable relative-path SHA-256 digests for Group v3.1 artifacts."""
    mdir = resolve_group_v3_model_dir(model_dir)
    if not mdir.is_dir():
        return {}
    rel_paths: list[str] = ["fusion_config_v3.json", "gbdt_config_v3.json", "gbdt_v3.pkl"]
    for sub in ("st_hypergraph_v3", "mstcn_hyperpool_v3"):
        sub_dir = mdir / sub
        if sub_dir.is_dir():
            for pt in sorted(sub_dir.glob("seed_*.pt")):
                rel_paths.append(f"{sub}/{pt.name}")
    stats_rel = "cache/train_physics_stats.json"
    if (mdir / stats_rel).is_file():
        rel_paths.append(stats_rel)
    manifest: dict[str, str] = {}
    for rel in sorted(set(rel_paths)):
        fp = mdir / rel
        if fp.is_file():
            manifest[rel] = _sha256_file(fp)
    return manifest


def _validate_no_id_recovery(use_id_recovery: bool) -> None:
    if use_id_recovery:
        raise ValueError(
            "use_id_recovery=True is disabled: missing identities must not be inferred from position/pose/motion"
        )


def _merge_half_open_intervals(intervals: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if not intervals:
        return ()
    ordered = sorted((int(a), int(b)) for a, b in intervals if int(a) < int(b))
    if not ordered:
        return ()
    merged: list[tuple[int, int]] = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return tuple(merged)


def _event_jaccard(a: list[int] | set[int], b: list[int] | set[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def _deduplicate_cross_chunk_events(events: list[dict[str, Any]], total_frames: int) -> list[dict[str, Any]]:
    """Deduplicate overlapping same-behavior predictions emitted from adjacent macro chunks."""
    if len(events) <= 1:
        return events

    def _priority(ev: dict[str, Any]) -> tuple[int, float, int]:
        ctx = ev.get("_chunk_bounds") or (0, total_frames)
        cs, ce = int(ctx[0]), int(ctx[1])
        s, e = int(ev["start_frame"]), int(ev["end_frame"])
        touches_interior_edge = (cs > 0 and s <= cs + 1) or (ce < total_frames and e >= ce - 1)
        return (0 if touches_interior_edge else 1, float(ev.get("confidence", 0.0)), int(ev["frame_count"]))

    ordered = sorted(events, key=_priority, reverse=True)
    kept: list[dict[str, Any]] = []
    for ev in ordered:
        beh = ev["canonical_behavior"]
        s1, e1 = int(ev["start_frame"]), int(ev["end_frame"])
        m1 = set(ev["mouse_ids"])
        suppressed = False
        for k_ev in kept:
            if k_ev["canonical_behavior"] != beh:
                continue
            s2, e2 = int(k_ev["start_frame"]), int(k_ev["end_frame"])
            inter = max(0, min(e1, e2) - max(s1, s2))
            if inter <= 0:
                continue
            union = max(1, max(e1, e2) - min(s1, s2))
            t_iou = inter / union
            jac = _event_jaccard(m1, set(k_ev["mouse_ids"]))
            if jac >= 0.5 or (bool(m1 & set(k_ev["mouse_ids"])) and t_iou >= 0.2):
                suppressed = True
                break
        if not suppressed:
            kept.append(ev)
    for ev in kept:
        ev.pop("_chunk_bounds", None)
    kept.sort(key=lambda e: (int(e["start_frame"]), int(e["end_frame"]), str(e["event_id"])))
    return kept


def _extract_binding_scale(scale: Mapping[str, Any] | None) -> float | None:
    if not isinstance(scale, Mapping):
        return None
    raw = scale.get("cm_per_pixel")
    if raw is None:
        return None
    val = float(raw)
    return val if math.isfinite(val) and val > 0.0 else None


def _run_group_v3_on_clip(
    clip_raw: Any,
    *,
    model_dir: str | Path | None = None,
    device: str = "auto",
    precision: str = "fp32",
    enforce_rules: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Run Group v3.1 proposal generation, scoring, and decoding on a ``GroupClipRaw``."""
    from .group_video_v3 import (
        decode_video_group_events_v3,
        generate_v3_video_proposals,
        get_cached_group_v3_bundle,
        get_cached_physics_bounds,
        score_proposals_v3,
    )

    clip10 = resample_tracks_10hz(clip_raw)
    if len(clip10.timestamps_10hz) < 10:
        return [], 0
    proposals = generate_v3_video_proposals(clip10)
    if not proposals:
        return [], 0

    mdir = resolve_group_v3_model_dir(model_dir)
    bundle = get_cached_group_v3_bundle(mdir, device=device, precision=precision)
    physics_bounds = get_cached_physics_bounds(mdir)
    c_probs, f_probs, m_probs = score_proposals_v3(bundle, clip10, proposals)
    class_thresholds = {
        name: float(bundle.fusion.thresholds[idx])
        for idx, name in enumerate(DATASET_BEHAVIOR_NAMES[1:])
    }
    decoded = decode_video_group_events_v3(
        clip10,
        proposals,
        c_probs,
        f_probs,
        m_probs,
        class_thresholds=class_thresholds,
        enforce_rules=enforce_rules,
        physics_bounds=physics_bounds,
        zone_trace=None,
    )
    return decoded, len(proposals)


def _format_dl_group_event(
    decoded_ev: Mapping[str, Any],
    *,
    clip_raw: Any,
    chunk_start: int,
    chunk_end: int,
    fps: float,
) -> dict[str, Any]:
    ds_behavior = str(decoded_ev["behavior"])
    canonical = DATASET_TO_CANONICAL_BEHAVIOR[ds_behavior]
    local_start = max(0, min(int(decoded_ev["start_frame"]), int(clip_raw.frame_count) - 1))
    # Convert Group v3.1 inclusive end_frame to half-open [start_frame, end_frame).
    local_end = max(local_start + 1, min(int(decoded_ev["end_frame"]) + 1, int(clip_raw.frame_count)))
    start_frame = int(chunk_start) + local_start
    end_frame = min(int(chunk_end), int(chunk_start) + local_end)
    if end_frame <= start_frame:
        end_frame = start_frame + 1
    mouse_ids = sorted(int(m) for m in decoded_ev["mouse_ids"])
    frame_count = int(end_frame - start_frame)
    duration_s = float(frame_count / fps)
    conf = float(decoded_ev["confidence"])

    id_to_slot = {int(tid): slot for slot, tid in enumerate(clip_raw.ids)}
    obs_slots = [id_to_slot[m] for m in mouse_ids if m in id_to_slot]
    if obs_slots and len(obs_slots) == len(mouse_ids):
        obs_mask = np.asarray(clip_raw.observation_mask[obs_slots, local_start:local_end], dtype=bool).all(axis=0)
    else:
        obs_mask = np.zeros(frame_count, dtype=bool)
    obs_intervals = _observed_support_intervals(obs_mask, start_frame)
    obs_count = int(obs_mask.sum())

    digest = hashlib.sha256(
        f"{DL_GROUP_V3_BACKEND}:{canonical}:{tuple(mouse_ids)}:{start_frame}:{end_frame}".encode()
    ).hexdigest()[:10]
    event_id = f"{canonical}_dlv3_{start_frame:08d}_{end_frame:08d}_{digest}"
    return {
        "event_id": event_id,
        "behavior": canonical,
        "canonical_behavior": canonical,
        "display_label": _DISPLAY_LABELS.get(canonical, ds_behavior),
        "mouse_ids": mouse_ids,
        "actor_id": None,
        "target_id": None,
        "role_known": False,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "frame_count": frame_count,
        "start_time_s": float(start_frame / fps),
        "end_time_s": float(end_frame / fps),
        "duration_s": duration_s,
        "score": conf,
        "confidence": conf,
        "evidence_confidence": conf,
        "detector_backend": DL_GROUP_V3_BACKEND,
        "dl_group_v3_metrics": dict(decoded_ev.get("metrics") or {}),
        "canonical_support_frame_intervals": [[start_frame, end_frame]],
        "observed_all_participants_frame_intervals": obs_intervals,
        "observed_all_participants_frame_count": obs_count,
        "inferred_or_partially_unobserved_frame_count": max(0, frame_count - obs_count),
        "boundary": EventBoundary(start_frame, end_frame, start_frame, end_frame, fps).as_dict(),
        "inference_parent_contexts": [
            {
                "context_start": int(chunk_start),
                "context_end": int(chunk_end),
                "process_start": start_frame,
                "process_end": end_frame,
            }
        ],
        "_chunk_bounds": (int(chunk_start), int(chunk_end)),
    }


def infer_group_v3_from_store(
    store: Any,
    binding: Mapping[str, Any],
    scale: Mapping[str, Any] | None,
    *,
    model_dir: str | Path | None = None,
    device: str = "auto",
    precision: str = "fp32",
    macro_window_s: float = 180.0,
    macro_overlap_s: float = 30.0,
    enforce_rules: bool = True,
    use_id_recovery: bool = False,
    parameters: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream macro-chunks from ``TrackStore`` and detect the 4 collective group behaviors."""
    _validate_no_id_recovery(use_id_recovery)
    src = binding.get("source_video") or {}
    fps = float(src["fps"])
    total_frames = int(src["frame_count"])
    width = int(src.get("width") or 0)
    height = int(src.get("height") or 0)
    session_id = str(src.get("path") or src.get("video_filename") or "video")
    cm_per_pixel = _extract_binding_scale(scale)

    win_frames = max(1, int(round(float(macro_window_s) * fps)))
    ov_frames = max(0, min(win_frames - 1, int(round(float(macro_overlap_s) * fps))))
    step_frames = max(1, win_frames - ov_frames)

    chunks_processed = 0
    chunks_skipped_sparse = 0
    total_proposals = 0
    raw_events: list[dict[str, Any]] = []
    duration_rejected: list[dict[str, Any]] = []

    starts: list[int] = [0] if total_frames <= win_frames else list(range(0, total_frames, step_frames))
    for chunk_start in starts:
        chunk_end = min(total_frames, chunk_start + win_frames)
        if chunk_end - chunk_start <= 0:
            continue
        rows = list(store.rows(chunk_start, chunk_end))
        clip_raw = build_group_clip_from_rows(
            rows,
            frame_count=chunk_end - chunk_start,
            fps=fps,
            width=width,
            height=height,
            cm_per_pixel=cm_per_pixel,
            frame_origin=chunk_start,
            reorder_export_keypoints=True,
            clip_id=f"{Path(session_id).stem}_{chunk_start}_{chunk_end}",
            session_id=session_id,
        )
        if clip_raw is None:
            chunks_skipped_sparse += 1
            continue
        decoded, n_props = _run_group_v3_on_clip(
            clip_raw,
            model_dir=model_dir,
            device=device,
            precision=precision,
            enforce_rules=enforce_rules,
        )
        chunks_processed += 1
        total_proposals += n_props
        for d_ev in decoded:
            raw_events.append(
                _format_dl_group_event(
                    d_ev,
                    clip_raw=clip_raw,
                    chunk_start=chunk_start,
                    chunk_end=chunk_end,
                    fps=fps,
                )
            )
        if chunk_end >= total_frames:
            break

    deduped = _deduplicate_cross_chunk_events(raw_events, total_frames)
    qualified: list[dict[str, Any]] = []
    for ev in deduped:
        qual = qualify_event_duration(ev, fps, parameters=parameters)
        if qual["ok"]:
            qualified.append(ev)
        else:
            duration_rejected.append({"event_id": ev["event_id"], "behavior": ev["canonical_behavior"], "qualification": qual})

    audit: dict[str, Any] = {
        "backend": DL_GROUP_V3_BACKEND,
        "model_dir": str(resolve_group_v3_model_dir(model_dir)),
        "device": str(device),
        "precision": str(precision),
        "macro_window_s": float(macro_window_s),
        "macro_overlap_s": float(macro_overlap_s),
        "enforce_rules": bool(enforce_rules),
        "use_id_recovery": False,
        "chunks_total": len(starts),
        "chunks_processed": chunks_processed,
        "chunks_skipped_sparse": chunks_skipped_sparse,
        "total_proposals": total_proposals,
        "raw_event_count": len(raw_events),
        "deduped_event_count": len(deduped),
        "qualified_event_count": len(qualified),
        "duration_rejected_count": len(duration_rejected),
    }
    return qualified, audit


def infer_group_v3_events_from_features(
    features: ExportedFeatures,
    *,
    model_dir: str | Path | None = None,
    device: str = "auto",
    precision: str = "fp32",
    enforce_rules: bool = True,
    use_id_recovery: bool = False,
) -> list[dict[str, Any]]:
    """Run Group v3.1 on ``ExportedFeatures`` and return canonical event dicts."""
    _validate_no_id_recovery(use_id_recovery)
    clip_raw = build_group_clip_from_features(features)
    if clip_raw is None:
        return []
    decoded, _ = _run_group_v3_on_clip(
        clip_raw,
        model_dir=model_dir,
        device=device,
        precision=precision,
        enforce_rules=enforce_rules,
    )
    fps = float(features.fps)
    out: list[dict[str, Any]] = []
    for d_ev in decoded:
        ev = _format_dl_group_event(
            d_ev,
            clip_raw=clip_raw,
            chunk_start=0,
            chunk_end=clip_raw.frame_count,
            fps=fps,
        )
        ev.pop("_chunk_bounds", None)
        out.append(ev)
    return out


def infer_group_v3_candidates_from_features(
    features: ExportedFeatures,
    *,
    model_dir: str | Path | None = None,
    device: str = "auto",
    precision: str = "fp32",
    enforce_rules: bool = True,
    use_id_recovery: bool = False,
) -> tuple[Candidate, ...]:
    """Run Group v3.1 on ``ExportedFeatures`` and return ``Candidate`` tuples."""
    events = infer_group_v3_events_from_features(
        features,
        model_dir=model_dir,
        device=device,
        precision=precision,
        enforce_rules=enforce_rules,
        use_id_recovery=use_id_recovery,
    )
    if not events:
        return ()
    fps = float(features.fps)
    grouped_intervals: dict[tuple[str, tuple[int, ...]], list[tuple[int, int]]] = defaultdict(list)
    grouped_conf: dict[tuple[str, tuple[int, ...]], float] = {}
    for ev in events:
        key = (str(ev["canonical_behavior"]), tuple(sorted(int(m) for m in ev["mouse_ids"])))
        grouped_intervals[key].append((int(ev["start_frame"]), int(ev["end_frame"])))
        grouped_conf[key] = max(grouped_conf.get(key, 0.0), float(ev.get("confidence", 0.0)))

    candidates: list[Candidate] = []
    for (beh, target_ids), raw_ivs in sorted(grouped_intervals.items()):
        merged_ivs = _merge_half_open_intervals(raw_ivs)
        if not merged_ivs:
            continue
        total_s = float(sum(b - a for a, b in merged_ivs) / max(fps, 1e-9))
        candidates.append(
            Candidate(
                behavior=beh,
                target_ids=target_ids,
                evidence=total_s,
                frame_intervals=merged_ivs,
                support_frame_intervals=merged_ivs,
                cohesion=grouped_conf[(beh, target_ids)],
            )
        )
    return tuple(candidates)
