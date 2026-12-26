"""Modular behavior segment clipping, boundary verification, fine-cropping, and selection.

Unifies and modularizes:
- Shared trajectory/scale/boundary utilities (`segment_clipping_common`)
- Individual-layer fine-cropping (`segment_clipping_individual`: Rearing, Grooming, Static, Moving)
- Social/pair-layer fine-cropping (`segment_clipping_social`: Approach, Attack, Chasing, Contact, Together)
- Group/collective-layer fine-cropping (`segment_clipping_group`: Huddling, Social clustering, Dispersal, Group locomotion, Isolation)
- Non-overlapping behavior segment selection (`select_behavior_segments`) with
  NO default output count cap (`max_per_behavior=None` by default).

Visual IDs remain strictly tracker-owned (`track_id` / `visual_track_id`); missing
identities or unobserved endpoints are never fabricated.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import Any

from mouse_behavior.behavior.duration_policy import qualify_event_duration
from mouse_behavior.behavior.hierarchy_schema import (
    INTRA_LAYER_PRIORITY_RANK,
    LAYER_GROUP,
    LAYER_INDIVIDUAL,
    LAYER_SOCIAL,
    TOGETHER_CONTACT_DUAL_BEHAVIORS,
    are_social_behaviors_cooccurring_allowed,
    behavior_layer,
    canonicalize_hierarchy_behavior,
)
from mouse_behavior.behavior.segment_clipping_common import (
    InMemoryTrackStore,
    MIN_CLIP_DURATION_S_BY_BEHAVIOR,
    MIN_PARTICIPANTS_BY_BEHAVIOR,
    _resolve_fps,
    _resolve_parameters,
    _resolve_video_info,
    endpoint_observations,
    endpoints_fully_observed,
    event_participant_ids,
    is_process_boundary_closed,
    max_duration_s_for_behavior,
    min_clip_duration_policy_for_behavior,
    min_clip_duration_s_for_behavior,
    min_participants_for_behavior,
    normalize_behavior_key,
    qualify_clip_duration,
    update_segment_bounds,
)
from mouse_behavior.behavior.segment_clipping_group import (
    refine_dispersal_segments,
    refine_group_locomotion_segments,
    refine_huddle_segments,
    refine_isolation_segments,
    refine_social_clustering_segments,
)
from mouse_behavior.behavior.segment_clipping_individual import (
    refine_grooming_segments,
    refine_moving_segments,
    refine_locomotion_segments,
    refine_rearing_segments,
    refine_static_segments,
)
from mouse_behavior.behavior.segment_clipping_social import (
    discover_id_switch_chasing_candidates,
    refine_approach_segments,
    refine_attack_segments,
    refine_chasing_segments,
    refine_contact_and_together_segments,
    sync_together_contact_dual_labels,
)
from mouse_behavior.evaluation.exported_dataset_models import HeuristicParameters

__all__ = [
    "InMemoryTrackStore",
    "MIN_CLIP_DURATION_S_BY_BEHAVIOR",
    "MIN_PARTICIPANTS_BY_BEHAVIOR",
    "endpoint_observations",
    "endpoints_fully_observed",
    "find_same_behavior_target_overlaps",
    "is_process_boundary_closed",
    "min_clip_duration_policy_for_behavior",
    "min_clip_duration_s_for_behavior",
    "min_participants_for_behavior",
    "project_top_layer_clip_segments",
    "qualify_clip_duration",
    "refine_approach_segments",
    "refine_attack_segments",
    "refine_behavior_segments",
    "refine_chasing_segments",
    "refine_contact_and_together_segments",
    "refine_dispersal_segments",
    "refine_grooming_segments",
    "refine_group_locomotion_segments",
    "refine_huddle_segments",
    "refine_isolation_segments",
    "refine_moving_segments",
    "refine_locomotion_segments",
    "refine_rearing_segments",
    "refine_social_clustering_segments",
    "refine_static_segments",
    "select_behavior_segments",
    "update_segment_bounds",
]


def _deduplicate_same_behavior_overlaps(
    events: Sequence[Mapping[str, Any]],
    fps: float,
    *,
    params: HeuristicParameters | None = None,
    strict_shared_mouse: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Keep highest-priority non-overlapping segments per behavior and target/shared mouse ID(s)."""
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, raw in enumerate(events):
        ev = copy.deepcopy(dict(raw))
        beh_raw = str(ev.get("canonical_behavior") or ev.get("behavior") or "")
        norm_beh = normalize_behavior_key(beh_raw) or beh_raw
        grouped.setdefault(norm_beh, []).append((idx, ev))

    retained_indexed: list[tuple[int, dict[str, Any]]] = []
    dropped = 0
    for candidates in grouped.values():
        ranked = sorted(
            candidates,
            key=lambda item: _segment_priority_key(item[1], fps, params=params),
            reverse=True,
        )
        chosen: list[tuple[int, dict[str, Any]]] = []
        for idx, cand in ranked:
            s = int(cand["start_frame"])
            e = int(cand["end_frame"])
            cand_ids = tuple(event_participant_ids(cand))
            cand_set = set(cand_ids)
            if strict_shared_mouse:
                overlaps = any(
                    bool(cand_set & set(event_participant_ids(existing)))
                    and not (e <= int(existing["start_frame"]) or s >= int(existing["end_frame"]))
                    for _, existing in chosen
                )
            else:
                overlaps = any(
                    tuple(event_participant_ids(existing)) == cand_ids
                    and not (e <= int(existing["start_frame"]) or s >= int(existing["end_frame"]))
                    for _, existing in chosen
                )
            if overlaps:
                dropped += 1
                continue
            chosen.append((idx, cand))
        retained_indexed.extend(chosen)

    retained_indexed.sort(key=lambda item: item[0])
    return [ev for _, ev in retained_indexed], dropped


def find_same_behavior_target_overlaps(
    events: Sequence[Mapping[str, Any]],
    *,
    shared_mouse: bool = False,
) -> list[tuple[str, str, str, list[int]]]:
    """Return overlapping `(behavior, event_id_a, event_id_b, shared_ids)` pairs."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for ev in events:
        beh_raw = str(ev.get("canonical_behavior") or ev.get("behavior") or "")
        norm_beh = normalize_behavior_key(beh_raw) or beh_raw
        grouped.setdefault(norm_beh, []).append(ev)

    conflicts: list[tuple[str, str, str, list[int]]] = []
    for norm_beh, rows in grouped.items():
        ordered = sorted(
            rows,
            key=lambda ev: (int(ev["start_frame"]), int(ev["end_frame"]), str(ev.get("event_id", ""))),
        )
        for idx, left in enumerate(ordered):
            l_end = int(left["end_frame"])
            l_ids = tuple(event_participant_ids(left))
            l_set = set(l_ids)
            for right in ordered[idx + 1 :]:
                r_start = int(right["start_frame"])
                if r_start >= l_end:
                    break
                r_ids = tuple(event_participant_ids(right))
                r_set = set(r_ids)
                if shared_mouse:
                    overlap_ids = sorted(l_set & r_set)
                    is_conflict = bool(overlap_ids)
                else:
                    is_conflict = bool(l_ids) and (l_ids == r_ids)
                    overlap_ids = list(l_ids) if is_conflict else []
                if is_conflict:
                    conflicts.append(
                        (
                            norm_beh,
                            str(left.get("event_id", "")),
                            str(right.get("event_id", "")),
                            overlap_ids,
                        )
                    )
    return conflicts


_DL_GROUP_V3_BACKEND = "dl_group_v3_1"
_DL_COLLECTIVE_GROUP_KEYS = frozenset({"huddle", "social_clustering", "dispersal", "group_locomotion"})


def _is_dl_group_v3_event(event: Mapping[str, Any]) -> bool:
    if str(event.get("detector_backend") or "") != _DL_GROUP_V3_BACKEND:
        return False
    beh = normalize_behavior_key(str(event.get("canonical_behavior") or event.get("behavior") or ""))
    return beh in _DL_COLLECTIVE_GROUP_KEYS


def _cap_dl_group_event_duration(event: Mapping[str, Any], fps: float) -> tuple[dict[str, Any], bool]:
    """Truncate over-max DL group events to the configured cap instead of dropping them."""
    ev = copy.deepcopy(dict(event))
    beh = normalize_behavior_key(str(ev.get("canonical_behavior") or ev.get("behavior") or ""))
    max_s = max_duration_s_for_behavior(beh)
    start = int(ev["start_frame"])
    end = int(ev["end_frame"])
    if max_s is not None and fps > 0.0 and ((end - start) / fps) > float(max_s) + 1e-9:
        max_frames = max(1, int(math.floor(float(max_s) * fps + 1e-9)))
        while max_frames > 1 and (max_frames / fps) > float(max_s) + 1e-9:
            max_frames -= 1
        capped = update_segment_bounds(ev, start, start + max_frames, fps, suffix="dl_cap")
        capped["duration_capped_to_max"] = True
        capped["uncapped_end_frame"] = end
        capped["uncapped_duration_s"] = round((end - start) / fps, 6)
        capped["detector_backend"] = _DL_GROUP_V3_BACKEND
        return capped, True
    ev.setdefault("duration_capped_to_max", False)
    return ev, False


def refine_behavior_segments(
    events: Sequence[Mapping[str, Any]],
    store: Any,
    binding: Mapping[str, Any],
    scale: Mapping[str, Any] | None = None,
    parameters: HeuristicParameters | None = None,
    *,
    enable_huddle_sliding: bool = True,
    enable_approach_requalification: bool = False,
    enable_fine_cropping: bool = True,
    discover_id_switch_chasing: bool = False,
    deduplicate_overlapping: bool = True,
    scene_guard: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Unified segment refinement pipeline combining Codex and calibrated fine-cropping."""
    current = [copy.deepcopy(dict(e)) for e in events]
    dl_group_events = [e for e in current if _is_dl_group_v3_event(e)]
    heuristic_events = [e for e in current if not _is_dl_group_v3_event(e)]
    audit: dict[str, Any] = {
        "input_count": len(current),
        "huddle_audit": [],
        "approach_audit": [],
        "discovered_id_switch_chasing_count": 0,
        "dl_group_bypassed_clipper_count": len(dl_group_events),
        "dl_group_duration_capped_count": 0,
        "rejected_insufficient_participants": 0,
        "rejected_below_min_duration": 0,
        "rejected_duplicate_or_overlapping": 0,
    }
    current = heuristic_events
    if (
        enable_huddle_sliding
        and scale is not None
        and any(
            normalize_behavior_key(str(e.get("canonical_behavior") or e.get("behavior") or "")) == "huddle"
            for e in current
        )
    ):
        current, huddle_audit = refine_huddle_segments(current, store, binding, scale)
        audit["huddle_audit"] = huddle_audit

    if (
        enable_approach_requalification
        and scale is not None
        and any(
            normalize_behavior_key(str(e.get("canonical_behavior") or e.get("behavior") or "")) == "approach"
            for e in current
        )
    ):
        current, approach_audit = refine_approach_segments(
            current,
            store,
            binding,
            scale,
            parameters=parameters,
            scene_guard=scene_guard,
        )
        audit["approach_audit"] = approach_audit

    if enable_fine_cropping:
        current = refine_rearing_segments(current, store, binding, scale=scale, parameters=parameters)
        current = refine_grooming_segments(current, store, binding, scale=scale, parameters=parameters)
        if not enable_approach_requalification:
            current, approach_crop_audit = refine_approach_segments(
                current,
                store,
                binding,
                scale=scale,
                parameters=parameters,
                scene_guard=scene_guard,
                requalify=False,
            )
            if approach_crop_audit:
                audit["approach_audit"] = approach_crop_audit
        current = refine_attack_segments(current, store, binding, scale=scale, parameters=parameters)
        current = refine_chasing_segments(current, store, binding, scale=scale, parameters=parameters)
        if discover_id_switch_chasing:
            idsw_chases = discover_id_switch_chasing_candidates(
                store,
                binding,
                scale=scale,
                parameters=parameters,
                existing_events=current,
            )
            if idsw_chases:
                current.extend(idsw_chases)
                audit["discovered_id_switch_chasing_count"] = len(idsw_chases)
        current = refine_contact_and_together_segments(
            current, store, binding, scale=scale, parameters=parameters
        )
        if any(
            normalize_behavior_key(str(e.get("canonical_behavior") or e.get("behavior") or "")) == "social_clustering"
            for e in current
        ):
            current = refine_social_clustering_segments(current, store, binding, scale=scale, parameters=parameters)
        if any(
            normalize_behavior_key(str(e.get("canonical_behavior") or e.get("behavior") or "")) == "dispersal"
            for e in current
        ):
            current = refine_dispersal_segments(current, store, binding, scale=scale, parameters=parameters)
        if any(
            normalize_behavior_key(str(e.get("canonical_behavior") or e.get("behavior") or "")) == "group_locomotion"
            for e in current
        ):
            current = refine_group_locomotion_segments(current, store, binding, scale=scale, parameters=parameters)
        current = refine_isolation_segments(current, store, binding, scale=scale, parameters=parameters)
        current = refine_static_segments(current, store, binding, scale=scale, parameters=parameters)
        current = refine_moving_segments(current, store, binding, scale=scale, parameters=parameters)

    fps_val = _resolve_fps(binding)
    eff_params = _resolve_parameters(binding, parameters)
    if dl_group_events:
        capped_dl: list[dict[str, Any]] = []
        capped_count = 0
        for ev in dl_group_events:
            capped_ev, was_capped = _cap_dl_group_event_duration(ev, fps_val)
            if was_capped:
                capped_count += 1
            capped_dl.append(capped_ev)
        audit["dl_group_duration_capped_count"] = capped_count
        current.extend(capped_dl)
    filtered: list[dict[str, Any]] = []
    for ev in current:
        beh = str(ev.get("canonical_behavior") or ev.get("behavior") or "")
        if len(event_participant_ids(ev)) < min_participants_for_behavior(beh):
            audit["rejected_insufficient_participants"] += 1
            continue
        if not qualify_clip_duration(ev, fps_val, parameters=eff_params)["ok"]:
            audit["rejected_below_min_duration"] += 1
            continue
        filtered.append(ev)

    if deduplicate_overlapping and filtered:
        filtered, dropped_overlaps = _deduplicate_same_behavior_overlaps(
            filtered,
            fps_val,
            params=eff_params,
            strict_shared_mouse=True,
        )
        audit["rejected_duplicate_or_overlapping"] = dropped_overlaps

    audit["output_count"] = len(filtered)
    return filtered, audit


def _event_duration_ok(
    event: Mapping[str, Any],
    fps: float,
    *,
    parameters: HeuristicParameters | None = None,
) -> bool:
    return bool(qualify_clip_duration(event, fps, parameters=parameters)["ok"])


def _segment_priority_key(
    event: Mapping[str, Any],
    fps: float,
    *,
    params: HeuristicParameters | None = None,
) -> tuple[int, int, int, int, float, float, int, float, int]:
    """Higher tuple values indicate stronger measured support for deduplicating overlapping bouts."""
    start = int(event["start_frame"])
    end = int(event["end_frame"])
    span = max(1, end - start)
    beh = str(event.get("canonical_behavior") or event.get("behavior") or "")
    unique_ids = event_participant_ids(event)
    valid_participants = 1 if len(unique_ids) >= min_participants_for_behavior(beh) else 0
    duration_ok = 1 if _event_duration_ok(event, fps, parameters=params) else 0
    audit_blk = event.get("audit") if isinstance(event.get("audit"), Mapping) else {}
    kin_raw = event.get(
        "kinematic_ok",
        event.get(
            "full_crop_precision_ok",
            audit_blk.get("full_crop_precision_ok", audit_blk.get("kinematic_ok", True)),
        ),
    )
    kinematic_ok = 1 if bool(kin_raw) else 0
    boundary_closed = 1 if is_process_boundary_closed(event) else 0
    observed = int(event.get("observed_all_participants_frame_count", span))
    support = int(event.get("canonical_support_frame_count", observed))
    obs_ratio = min(1.0, observed / span)
    supp_ratio = min(1.0, support / span)
    dur_s = span / fps
    return (
        valid_participants,
        duration_ok,
        kinematic_ok,
        boundary_closed,
        round(supp_ratio, 4),
        round(obs_ratio, 4),
        len(unique_ids),
        round(dur_s, 3),
        -start,
    )


def _merge_half_open_intervals(
    intervals: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    ordered = sorted((int(s), int(e)) for s, e in intervals if int(s) < int(e))
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for bs, be in ordered[1:]:
        ps, pe = merged[-1]
        if bs <= pe:
            merged[-1] = (ps, max(pe, be))
        else:
            merged.append((bs, be))
    return merged


def _intersect_two_half_open_interval_lists(
    left: Sequence[tuple[int, int]],
    right: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        a0, a1 = left[i]
        b0, b1 = right[j]
        s = max(a0, b0)
        e = min(a1, b1)
        if s < e:
            out.append((s, e))
        if a1 <= b1:
            i += 1
        else:
            j += 1
    return out


def _intersect_half_open_interval_lists(
    interval_lists: Sequence[Sequence[tuple[int, int]]],
) -> list[tuple[int, int]]:
    if not interval_lists:
        return []
    current = _merge_half_open_intervals(interval_lists[0])
    if not current:
        return []
    for raw in interval_lists[1:]:
        nxt = _merge_half_open_intervals(raw)
        if not nxt:
            return []
        current = _intersect_two_half_open_interval_lists(current, nxt)
        if not current:
            return []
    return current


def _subtract_half_open_intervals(
    start: int,
    end: int,
    blocked: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return half-open sub-intervals of ``[start, end)`` uncovered by ``blocked``."""
    if end <= start:
        return []
    if not blocked:
        return [(start, end)]
    clipped = sorted(
        (max(start, int(bs)), min(end, int(be)))
        for bs, be in blocked
        if int(bs) < int(be) and int(be) > start and int(bs) < end
    )
    if not clipped:
        return [(start, end)]
    merged: list[tuple[int, int]] = [clipped[0]]
    for bs, be in clipped[1:]:
        ps, pe = merged[-1]
        if bs <= pe:
            merged[-1] = (ps, max(pe, be))
        else:
            merged.append((bs, be))
    out: list[tuple[int, int]] = []
    cursor = start
    for bs, be in merged:
        if bs > cursor:
            out.append((cursor, bs))
        cursor = max(cursor, be)
    if cursor < end:
        out.append((cursor, end))
    return out


def _projection_participant_ids(event: Mapping[str, Any]) -> list[int]:
    ids = event_participant_ids(event)
    if ids:
        return ids
    seen: set[int] = set()
    for field in ("member_ids", "member_ids_at_peak"):
        raw = event.get(field)
        if isinstance(raw, (list, tuple, set)):
            for item in raw:
                if not isinstance(item, bool):
                    seen.add(int(item))
    for field in ("actor_id", "target_id"):
        val = event.get(field)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            seen.add(val)
    return sorted(seen)


def _projection_event_score(event: Mapping[str, Any]) -> float:
    for key in ("score", "peak_score", "mean_score", "evidence_confidence", "confidence"):
        if key not in event:
            continue
        raw = event.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    return 0.0


def _validate_projection_bounds(event: Mapping[str, Any]) -> tuple[int, int]:
    start = event.get("start_frame")
    end = event.get("end_frame")
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, Integral)
        or not isinstance(end, Integral)
        or not 0 <= int(start) < int(end)
    ):
        raise ValueError(
            f"event bounds must be nonnegative half-open integer frame indices: "
            f"start_frame={start!r}, end_frame={end!r} (event_id={event.get('event_id')!r})"
        )
    return int(start), int(end)


def _has_nonempty_intervals(event: Mapping[str, Any], key: str) -> bool:
    raw = event.get(key)
    return isinstance(raw, list) and len(raw) > 0


def _fragment_preserves_evidence(
    frag: Mapping[str, Any],
    *,
    had_observed_intervals: bool,
    had_support_intervals: bool,
) -> bool:
    if had_observed_intervals and int(frag.get("observed_all_participants_frame_count", 0)) <= 0:
        return False
    if had_support_intervals and int(frag.get("canonical_support_frame_count", 0)) <= 0:
        return False
    return True


def _clip_projected_fragment(
    event: Mapping[str, Any],
    new_start: int,
    new_end: int,
    fps: float,
    seen_event_ids: set[str],
) -> dict[str, Any]:
    old_start, old_end = int(event["start_frame"]), int(event["end_frame"])
    frag = update_segment_bounds(event, new_start, new_end, fps, suffix="top_layer")
    # Clip any remaining event-local *_frame_intervals (e.g. role_unknown_frame_intervals,
    # measured_frame_intervals) while leaving parent provenance intervals intact.
    already_clipped = {
        "canonical_support_frame_intervals",
        "observed_all_participants_frame_intervals",
        "role_support_frame_intervals",
        "parent_candidate_frame_intervals",
    }
    for key, value in list(frag.items()):
        if key.endswith("_frame_intervals") and key not in already_clipped and isinstance(value, list):
            clipped = []
            for interval in value:
                if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                    continue
                a, b = int(interval[0]), int(interval[1])
                ca, cb = max(int(new_start), a), min(int(new_end), b)
                if ca < cb:
                    clipped.append([ca, cb])
            frag[key] = clipped
            count_key = key.replace("_intervals", "_count")
            if count_key in frag:
                frag[count_key] = int(sum(b - a for a, b in clipped))
    status = frag.get("process_boundary_status")
    if isinstance(status, dict):
        if new_start != old_start:
            if "starts_at_source_boundary" in status:
                status["starts_at_source_boundary"] = int(new_start) == 0
            status["start_trimmed_by_top_layer"] = True
        if new_end != old_end:
            if "ends_at_source_boundary" in status:
                status["ends_at_source_boundary"] = False
            status["end_trimmed_by_top_layer"] = True
        status["top_layer_projected"] = True
    base_id = str(frag.get("event_id") or "")
    candidate_id = base_id
    disambig = 1
    while candidate_id in seen_event_ids:
        candidate_id = f"{base_id}_{disambig}"
        disambig += 1
    frag["event_id"] = candidate_id
    seen_event_ids.add(candidate_id)
    return frag


def project_top_layer_clip_segments(
    events: Sequence[Mapping[str, Any]],
    fps: float,
    *,
    parameters: HeuristicParameters | None = None,
    binding: Mapping[str, Any] | None = None,
    enforce_duration: bool = True,
    enforce_max_duration: bool = True,
    allow_together_contact_cooccurrence: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Project 3-layer behavior events into top-layer-only presentation clip segments.

    Strict top-down masking per participant mouse aligned 1:1 with ``hierarchy_schema.py``
    and per-mouse top-layer rendering in ``draw_overlay`` / ``overlay.py``:
      - An event is masked on a frame **if and only if every participant mouse
        in the event is covered on that frame** by a higher-layer or strictly
        higher intra-layer priority event (equivalently, an event survives on
        every frame where at least one participant displays it as top layer).
      - Layer 1 (group) events are arbitrated in intra-layer priority order
        and mask covered frames for their member mice.
      - Layer 2 (social) events have any frames where *every* participant mouse
        is covered by Layer 1 (group) or a strictly higher-priority Layer 2
        (social) event subtracted; cross-boundary social events (where one
        participant is in Group and another is outside Group) remain
        half-displayed for the uncovered participant and mask that participant's
        Layer 3 individual clips.
      - Layer 3 (individual) events have any frames covered by Layer 1 group,
        surviving Layer 2 social, or strictly higher-priority Layer 3
        individual events subtracted; surviving residual pieces that meet
        standalone duration qualification and preserve measured evidence are
        retained.
      - Non-canonical review events (``behavior_layer(...) is None``) pass through
        unchanged.

    Underlying full 3-layer events in ``hierarchical_events.json`` / ``events.json``
    are never mutated; this projection operates strictly on deep copies for
    clip presentation/export.
    """
    if isinstance(fps, bool) or not isinstance(fps, Real) or not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise ValueError("fps must be finite and positive")
    fps_val = float(fps)
    eff_params = _resolve_parameters(binding, parameters)
    use_calibrated_clip = (
        binding is None
        or (isinstance(binding, Mapping) and binding.get("clipping_duration_policy") == "calibrated_clip_v1")
    )

    def _duration_qualifies(ev: Mapping[str, Any]) -> bool:
        if not enforce_duration:
            return True
        if use_calibrated_clip:
            return bool(
                qualify_clip_duration(
                    ev,
                    fps_val,
                    parameters=eff_params,
                    enforce_max_duration=enforce_max_duration,
                )["ok"]
            )
        return bool(qualify_event_duration(ev, fps_val, parameters=eff_params)["ok"])

    indexed: list[tuple[int, dict[str, Any], str | None, str]] = []
    seen_event_ids: set[str] = set()
    for idx, raw in enumerate(events):
        ev = copy.deepcopy(dict(raw))
        beh_raw = str(ev.get("canonical_behavior") or ev.get("behavior") or "")
        can_beh = canonicalize_hierarchy_behavior(beh_raw)
        layer = behavior_layer(can_beh)
        if layer is not None:
            _validate_projection_bounds(ev)
        if ev.get("event_id"):
            seen_event_ids.add(str(ev["event_id"]))
        indexed.append((idx, ev, layer, can_beh))

    def _intra_sort_key(item: tuple[int, dict[str, Any], str | None, str]) -> tuple[int, float, int, int, int]:
        idx, ev, _, can_beh = item
        s, e = int(ev["start_frame"]), int(ev["end_frame"])
        return (
            INTRA_LAYER_PRIORITY_RANK.get(can_beh, 99),
            -_projection_event_score(ev),
            -(e - s),
            s,
            idx,
        )

    projected_by_index: dict[int, list[dict[str, Any]]] = {idx: [] for idx in range(len(indexed))}
    group_covered: dict[int, list[tuple[int, int]]] = {}
    social_covered: dict[int, list[tuple[int, int]]] = {}
    social_covered_typed: dict[int, list[tuple[int, int, str, tuple[int, ...]]]] = {}
    individual_covered: dict[int, list[tuple[int, int]]] = {}

    audit: dict[str, Any] = {
        "enabled": True,
        "input_count": len(indexed),
        "output_count": 0,
        "retained_group": 0,
        "retained_social": 0,
        "retained_cross_boundary_social": 0,
        "retained_individual": 0,
        "passthrough_non_canonical": 0,
        "suppressed_events": 0,
        "suppressed_social_by_group": 0,
        "trimmed_or_split_social_by_group": 0,
        "suppressed_individual_by_upper": 0,
        "trimmed_or_split_individual_by_upper": 0,
        "suppressed_intra_layer": 0,
        "trimmed_or_split_intra_layer": 0,
        "dropped_short_residuals_after_projection": 0,
        "dropped_unsupported_residuals_after_projection": 0,
    }

    # Pass 0: Non-canonical passthrough.
    for idx, ev, layer, _ in indexed:
        if layer is None:
            projected_by_index[idx].append(ev)
            audit["passthrough_non_canonical"] += 1

    # Pass 1: Layer 1 (group) — higher-priority group behaviors mask lower-priority group behaviors
    # per mouse (strictly higher rank only, so explicit same-behavior overlap settings are honored).
    group_by_rank: dict[int, list[tuple[int, dict[str, Any], str | None, str]]] = {}
    for item in indexed:
        if item[2] == LAYER_GROUP:
            group_by_rank.setdefault(INTRA_LAYER_PRIORITY_RANK.get(item[3], 99), []).append(item)
    for rank in sorted(group_by_rank):
        rank_claims: list[tuple[list[int], int, int]] = []
        for idx, ev, _, _ in sorted(group_by_rank[rank], key=_intra_sort_key):
            s, e = int(ev["start_frame"]), int(ev["end_frame"])
            mids = _projection_participant_ids(ev)
            blocked = (
                _intersect_half_open_interval_lists([group_covered.get(mid, ()) for mid in mids])
                if mids
                else []
            )
            pieces = _subtract_half_open_intervals(s, e, blocked)
            if not pieces:
                audit["suppressed_intra_layer"] += 1
                audit["suppressed_events"] += 1
                continue
            if pieces == [(s, e)]:
                projected_by_index[idx].append(ev)
                rank_claims.append((mids, s, e))
                audit["retained_group"] += 1
                continue
            audit["trimmed_or_split_intra_layer"] += 1
            had_obs = _has_nonempty_intervals(ev, "observed_all_participants_frame_intervals")
            had_sup = _has_nonempty_intervals(ev, "canonical_support_frame_intervals")
            kept_any = False
            for ps, pe in pieces:
                frag = _clip_projected_fragment(ev, ps, pe, fps_val, seen_event_ids)
                if not _fragment_preserves_evidence(frag, had_observed_intervals=had_obs, had_support_intervals=had_sup):
                    audit["dropped_unsupported_residuals_after_projection"] += 1
                    continue
                if _duration_qualifies(frag):
                    projected_by_index[idx].append(frag)
                    rank_claims.append((mids, ps, pe))
                    audit["retained_group"] += 1
                    kept_any = True
                else:
                    audit["dropped_short_residuals_after_projection"] += 1
            if not kept_any:
                audit["suppressed_events"] += 1
        for mids, cs, ce in rank_claims:
            for mid in mids:
                group_covered.setdefault(mid, []).append((cs, ce))

    # Pass 2: Layer 2 (social) masked only on frames where ALL participant mice
    # are covered by Layer 1 (group) or strictly higher-priority Layer 2 (social)
    # events (aligned 1:1 with per-mouse top-layer rendering / half-display).
    def _is_cross_boundary_social(mids: Sequence[int], cs: int, ce: int) -> bool:
        return bool(mids) and any(
            any(bs < ce and be > cs for bs, be in group_covered.get(mid, ()))
            for mid in mids
        )

    social_by_rank: dict[int, list[tuple[int, dict[str, Any], str | None, str]]] = {}
    for item in indexed:
        if item[2] == LAYER_SOCIAL:
            social_by_rank.setdefault(INTRA_LAYER_PRIORITY_RANK.get(item[3], 99), []).append(item)
    for rank in sorted(social_by_rank):
        rank_claims_social: list[tuple[list[int], int, int, str, tuple[int, ...]]] = []
        for idx, ev, _, can_beh in sorted(social_by_rank[rank], key=_intra_sort_key):
            s, e = int(ev["start_frame"]), int(ev["end_frame"])
            mids = _projection_participant_ids(ev)
            pair_key = tuple(sorted(mids))
            group_blocked = (
                _intersect_half_open_interval_lists([group_covered.get(mid, ()) for mid in mids])
                if mids
                else []
            )
            per_mouse_blocked: list[list[tuple[int, int]]] = []
            for mid in mids:
                mouse_ivs = list(group_covered.get(mid, ()))
                for cs, ce, other_beh, other_pair in social_covered_typed.get(mid, ()):
                    if (
                        allow_together_contact_cooccurrence
                        and len(pair_key) == 2
                        and pair_key == other_pair
                        and are_social_behaviors_cooccurring_allowed(can_beh, other_beh)
                    ):
                        continue
                    mouse_ivs.append((cs, ce))
                per_mouse_blocked.append(mouse_ivs)
            blocked = (
                _intersect_half_open_interval_lists(per_mouse_blocked)
                if mids
                else []
            )
            pieces = _subtract_half_open_intervals(s, e, blocked)
            group_overlaps = any(bs < e and be > s for bs, be in group_blocked)
            if not pieces:
                if group_overlaps:
                    audit["suppressed_social_by_group"] += 1
                else:
                    audit["suppressed_intra_layer"] += 1
                audit["suppressed_events"] += 1
                continue
            if pieces == [(s, e)]:
                projected_by_index[idx].append(ev)
                rank_claims_social.append((mids, s, e, can_beh, pair_key))
                audit["retained_social"] += 1
                if _is_cross_boundary_social(mids, s, e):
                    audit["retained_cross_boundary_social"] += 1
                continue
            if group_overlaps:
                audit["trimmed_or_split_social_by_group"] += 1
            else:
                audit["trimmed_or_split_intra_layer"] += 1
            had_obs = _has_nonempty_intervals(ev, "observed_all_participants_frame_intervals")
            had_sup = _has_nonempty_intervals(ev, "canonical_support_frame_intervals")
            kept_any = False
            for ps, pe in pieces:
                frag = _clip_projected_fragment(ev, ps, pe, fps_val, seen_event_ids)
                if not _fragment_preserves_evidence(frag, had_observed_intervals=had_obs, had_support_intervals=had_sup):
                    audit["dropped_unsupported_residuals_after_projection"] += 1
                    continue
                if _duration_qualifies(frag):
                    projected_by_index[idx].append(frag)
                    rank_claims_social.append((mids, ps, pe, can_beh, pair_key))
                    audit["retained_social"] += 1
                    if _is_cross_boundary_social(mids, ps, pe):
                        audit["retained_cross_boundary_social"] += 1
                    kept_any = True
                else:
                    audit["dropped_short_residuals_after_projection"] += 1
            if not kept_any:
                audit["suppressed_events"] += 1
        for mids, cs, ce, can_beh, pair_key in rank_claims_social:
            for mid in mids:
                social_covered.setdefault(mid, []).append((cs, ce))
                social_covered_typed.setdefault(mid, []).append((cs, ce, can_beh, pair_key))

    # Pass 3: Layer 3 (individual) masked by Layer 1 (group) + surviving Layer 2 (social)
    # + strictly higher-priority Layer 3 individual behaviors per mouse.
    individual_by_rank: dict[int, list[tuple[int, dict[str, Any], str | None, str]]] = {}
    for item in indexed:
        if item[2] == LAYER_INDIVIDUAL:
            individual_by_rank.setdefault(INTRA_LAYER_PRIORITY_RANK.get(item[3], 99), []).append(item)
    for rank in sorted(individual_by_rank):
        rank_claims_ind: list[tuple[list[int], int, int]] = []
        for idx, ev, _, _ in sorted(individual_by_rank[rank], key=_intra_sort_key):
            s, e = int(ev["start_frame"]), int(ev["end_frame"])
            mids = _projection_participant_ids(ev)
            upper_blocked = [
                iv
                for mid in mids
                for iv in (*group_covered.get(mid, ()), *social_covered.get(mid, ()))
            ]
            intra_blocked = [iv for mid in mids for iv in individual_covered.get(mid, ())]
            blocked = [*upper_blocked, *intra_blocked]
            pieces = _subtract_half_open_intervals(s, e, blocked)
            upper_overlaps = any(bs < e and be > s for bs, be in upper_blocked)
            if not pieces:
                if upper_overlaps:
                    audit["suppressed_individual_by_upper"] += 1
                else:
                    audit["suppressed_intra_layer"] += 1
                audit["suppressed_events"] += 1
                continue
            if pieces == [(s, e)]:
                projected_by_index[idx].append(ev)
                rank_claims_ind.append((mids, s, e))
                audit["retained_individual"] += 1
                continue
            if upper_overlaps:
                audit["trimmed_or_split_individual_by_upper"] += 1
            else:
                audit["trimmed_or_split_intra_layer"] += 1
            had_obs = _has_nonempty_intervals(ev, "observed_all_participants_frame_intervals")
            had_sup = _has_nonempty_intervals(ev, "canonical_support_frame_intervals")
            kept_any = False
            for ps, pe in pieces:
                frag = _clip_projected_fragment(ev, ps, pe, fps_val, seen_event_ids)
                if not _fragment_preserves_evidence(frag, had_observed_intervals=had_obs, had_support_intervals=had_sup):
                    audit["dropped_unsupported_residuals_after_projection"] += 1
                    continue
                if _duration_qualifies(frag):
                    projected_by_index[idx].append(frag)
                    rank_claims_ind.append((mids, ps, pe))
                    audit["retained_individual"] += 1
                    kept_any = True
                else:
                    audit["dropped_short_residuals_after_projection"] += 1
            if not kept_any:
                audit["suppressed_events"] += 1
        for mids, cs, ce in rank_claims_ind:
            for mid in mids:
                individual_covered.setdefault(mid, []).append((cs, ce))

    output = [ev for idx in range(len(indexed)) for ev in projected_by_index[idx]]
    if allow_together_contact_cooccurrence and any(
        canonicalize_hierarchy_behavior(str(ev.get("canonical_behavior") or ev.get("behavior") or ""))
        in TOGETHER_CONTACT_DUAL_BEHAVIORS
        for ev in output
    ):
        sync_together_contact_dual_labels(output)
    audit["output_count"] = len(output)
    return output, audit


def select_behavior_segments(
    events: Sequence[Mapping[str, Any]],
    store: Any = None,
    binding: Mapping[str, Any] | None = None,
    *,
    behaviors: Sequence[str] | None = None,
    max_per_behavior: int | None = None,
    require_closed_boundaries: bool = True,
    require_endpoint_visibility: bool = True,
    strict_non_overlapping_same_ids: bool = True,
    strict_non_overlapping_shared_mouse: bool = True,
    time_bucket_seconds: float | None = None,
    top_layer_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select and deduplicate behavior segments without any default output count limit.

    Parameters
    ----------
    events:
        Candidate behavior segment dicts.
    store:
        Optional `TrackStore` used to verify endpoint visibility when
        `require_endpoint_visibility=True`.
    binding:
        Optional run binding or `source_video` dict providing `fps`, `frame_count`,
        and `effective_parameters`.
    behaviors:
        Optional subset of canonical or display behavior names to retain. When
        `None` (default), all behaviors present in `events` are retained.
    max_per_behavior:
        Optional maximum number of segments per behavior. Defaults to `None`
        (unlimited: every qualifying segment is returned).
    require_closed_boundaries:
        Reject segments whose `process_boundary_status` marks window clipping or
        unclosed context boundaries.
    require_endpoint_visibility:
        When `store` is provided, require all participants in `mouse_ids` to be
        observed at both `start_frame` and `end_frame - 1`.
    strict_non_overlapping_same_ids:
        Prevent temporally overlapping segments for the exact same
        `(canonical_behavior, tuple(mouse_ids))`.
    strict_non_overlapping_shared_mouse:
        Prevent any two retained segments of the same behavior from sharing any
        participant mouse and overlapping temporally (`[start_frame, end_frame)`).
    time_bucket_seconds:
        Optional coarse time-bucket spacing in seconds. Defaults to `None`
        (disabled so no valid segments are dropped by time bucketing).
    """
    if max_per_behavior is not None and (type(max_per_behavior) is not int or max_per_behavior < 1):
        raise ValueError("max_per_behavior must be None or a positive integer")
    if time_bucket_seconds is not None and (not math.isfinite(time_bucket_seconds) or time_bucket_seconds <= 0):
        raise ValueError("time_bucket_seconds must be None or a positive finite number")
    if type(top_layer_only) is not bool:
        raise ValueError("top_layer_only must be a boolean")

    fps = _resolve_fps(binding)
    video_info = _resolve_video_info(binding)
    params = _resolve_parameters(binding)
    allowed = set(behaviors) if behaviors is not None else None

    grouped: dict[str, list[dict[str, Any]]] = {}
    rejected_counts: dict[str, int] = {
        "filtered_behavior": 0,
        "insufficient_participants": 0,
        "duration_policy": 0,
        "unclosed_boundary": 0,
        "unobserved_endpoints": 0,
        "duplicate_or_overlapping": 0,
    }

    seen_exact: set[tuple[str, tuple[int, ...], int, int]] = set()
    for raw in events:
        event = copy.deepcopy(dict(raw))
        canonical = str(event.get("canonical_behavior") or event.get("behavior") or "")
        display = str(event.get("behavior") or canonical)
        norm_beh = normalize_behavior_key(canonical) or canonical
        if allowed is not None and canonical not in allowed and display not in allowed and norm_beh not in allowed:
            rejected_counts["filtered_behavior"] += 1
            continue
        if len(event_participant_ids(event)) < min_participants_for_behavior(canonical):
            rejected_counts["insufficient_participants"] += 1
            continue
        if not _event_duration_ok(event, fps, parameters=params):
            rejected_counts["duration_policy"] += 1
            continue
        if require_closed_boundaries and not is_process_boundary_closed(event):
            rejected_counts["unclosed_boundary"] += 1
            continue
        if require_endpoint_visibility and store is not None:
            if not endpoints_fully_observed(store, event, video_info):
                rejected_counts["unobserved_endpoints"] += 1
                continue
        key = (
            norm_beh,
            tuple(int(m) for m in event.get("mouse_ids", ())),
            int(event["start_frame"]),
            int(event["end_frame"]),
        )
        if key in seen_exact:
            rejected_counts["duplicate_or_overlapping"] += 1
            continue
        seen_exact.add(key)
        grouped.setdefault(norm_beh, []).append(event)

    selected_all: list[dict[str, Any]] = []
    counts_by_behavior: dict[str, int] = {}

    for norm_beh, candidates in grouped.items():
        ranked = sorted(
            candidates,
            key=lambda ev: _segment_priority_key(ev, fps, params=params),
            reverse=True,
        )
        chosen: list[dict[str, Any]] = []
        used_buckets: set[tuple[tuple[int, ...], int]] = set()

        for cand in ranked:
            mids = tuple(int(m) for m in cand.get("mouse_ids", ()))
            cand_ids_sorted = tuple(event_participant_ids(cand))
            cand_mouse_set = set(cand_ids_sorted)
            s = int(cand["start_frame"])
            e = int(cand["end_frame"])
            cand_ids = cand_ids_sorted or tuple(sorted(mids))
            if strict_non_overlapping_shared_mouse:
                overlaps = any(
                    bool(cand_mouse_set & set(event_participant_ids(existing)))
                    and not (e <= int(existing["start_frame"]) or s >= int(existing["end_frame"]))
                    for existing in chosen
                )
                if overlaps:
                    rejected_counts["duplicate_or_overlapping"] += 1
                    continue
            elif strict_non_overlapping_same_ids:
                overlaps = any(
                    (tuple(event_participant_ids(existing)) or tuple(sorted(int(m) for m in existing.get("mouse_ids", ()))))
                    == cand_ids
                    and not (e <= int(existing["start_frame"]) or s >= int(existing["end_frame"]))
                    for existing in chosen
                )
                if overlaps:
                    rejected_counts["duplicate_or_overlapping"] += 1
                    continue
            if time_bucket_seconds is not None:
                bucket_frames = max(1, int(round(time_bucket_seconds * fps)))
                bkey = (cand_ids, s // bucket_frames)
                if bkey in used_buckets:
                    rejected_counts["duplicate_or_overlapping"] += 1
                    continue
                used_buckets.add(bkey)
            chosen.append(cand)
            if max_per_behavior is not None and len(chosen) >= max_per_behavior:
                break

        chosen.sort(key=lambda ev: (int(ev["start_frame"]), int(ev["end_frame"]), str(ev.get("event_id", ""))))
        for ev in chosen:
            c_key = str(ev.get("canonical_behavior") or ev.get("behavior") or norm_beh)
            counts_by_behavior[c_key] = counts_by_behavior.get(c_key, 0) + 1
        selected_all.extend(chosen)

    top_layer_audit: dict[str, Any] | None = None
    if top_layer_only:
        selected_all, top_layer_audit = project_top_layer_clip_segments(
            selected_all,
            fps,
            parameters=params,
            binding=binding,
            enforce_duration=True,
            enforce_max_duration=True,
        )
        counts_by_behavior = {}
        for ev in selected_all:
            c_key = str(ev.get("canonical_behavior") or ev.get("behavior") or "")
            counts_by_behavior[c_key] = counts_by_behavior.get(c_key, 0) + 1

    selected_all.sort(
        key=lambda ev: (
            int(ev["start_frame"]),
            int(ev["end_frame"]),
            str(ev.get("canonical_behavior", "")),
            str(ev.get("event_id", "")),
        )
    )
    summary: dict[str, Any] = {
        "total_input_events": len(events),
        "total_selected_events": len(selected_all),
        "max_per_behavior": max_per_behavior,
        "counts_by_behavior": counts_by_behavior,
        "rejected_counts": rejected_counts,
    }
    if top_layer_audit is not None:
        summary["top_layer_projection"] = top_layer_audit
    return selected_all, summary
