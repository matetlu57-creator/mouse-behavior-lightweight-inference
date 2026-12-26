"""Top-down 3-layer behavior arbitrator and containment DAG assembler.

Consumes raw behavior events (or candidate intervals) produced from blind full-ID
trajectories and outputs a structured, mutually-consistent 3-layer hierarchy:
  Layer 1 (group)      -> strict single-group per mouse per frame + phase transitions
  Layer 2 (social)     -> Isolation physical consistency + authorized Together<->Contact
                          co-occurrence on the same pair/frame (Attack > Chasing > HeadContact >
                          TailContact > Approach > Together; HeadContact vs TailContact and
                          Attack/Chasing/Approach remain strictly mutually exclusive)
                          + top-down group_scope & parent_group_event_ids
  Layer 3 (individual) -> strict 4-choose-1 per mouse per frame, NEVER erased by L1/L2,
                          preserves base_motion_state + double-layer parent links
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mouse_behavior.behavior.hierarchy_schema import (
    BASE_MOTION_INDIVIDUAL_BEHAVIORS,
    BEHAVIOR_TO_LAYER,
    CANONICAL_TO_DISPLAY_NAME,
    COLLECTIVE_GROUP_BEHAVIORS,
    DIRECTED_SOCIAL_BEHAVIORS,
    DYNAMIC_COLLECTIVE_GROUP_BEHAVIORS,
    DYNAMIC_COLLECTIVE_OVER_ISOLATION_MIN_SCORE_RATIO,
    INTRA_LAYER_PRIORITY_RANK,
    LAYER_GROUP,
    LAYER_INDIVIDUAL,
    LAYER_SOCIAL,
    POSTURE_INDIVIDUAL_BEHAVIORS,
    TOGETHER_CANONICAL,
    TOGETHER_CONTACT_DUAL_BEHAVIORS,
    are_social_behaviors_cooccurring_allowed,
    behavior_entity_type,
    canonicalize_hierarchy_behavior,
    classify_social_dual_state,
    normalize_dual_labels,
)


def _subtract_intervals(
    start: int,
    end: int,
    blocked: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return half-open sub-intervals of [start, end) not covered by ``blocked``."""
    if end <= start:
        return []
    if not blocked:
        return [(start, end)]
    # Merge and clip blocked intervals to [start, end)
    clipped = sorted(
        (max(start, bs), min(end, be))
        for bs, be in blocked
        if be > start and bs < end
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


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Merge overlapping or adjacent half-open integer intervals."""
    if not intervals:
        return ()
    ordered = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    if not ordered:
        return ()
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return tuple(merged)


def _interval_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _norm_mouse_ids(raw: Any) -> tuple[int, ...]:
    if not raw:
        return ()
    return tuple(sorted({int(x) for x in raw}))


def _bounded_unit(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, number)) if math.isfinite(number) else 0.0


def _interval_fraction(raw: Any, start: int, end: int) -> float:
    if not raw or end <= start:
        return 0.0
    support = [(int(a), int(b)) for a, b in raw if int(a) < int(b)]
    unsupported = _subtract_intervals(start, end, support)
    return 1.0 - sum(b - a for a, b in unsupported) / (end - start)


@dataclass(frozen=True)
class AmbiguousAlternative:
    canonical_behavior: str
    mouse_ids: tuple[int, ...]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_behavior": self.canonical_behavior,
            "mouse_ids": list(self.mouse_ids),
            "confidence": round(self.confidence, 6),
        }


@dataclass(frozen=True)
class ContainmentEdge:
    """Directed top-down containment link between an upper-layer and lower-layer event."""

    parent_event_id: str
    child_event_id: str
    parent_layer: str
    child_layer: str
    overlap_frames: int
    relation: str = "contains"

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_event_id": self.parent_event_id,
            "child_event_id": self.child_event_id,
            "parent_layer": self.parent_layer,
            "child_layer": self.child_layer,
            "overlap_frames": int(self.overlap_frames),
            "relation": self.relation,
        }


@dataclass(frozen=True)
class HierarchicalBehaviorEvent:
    """One arbitrated behavior event within the 3-layer hierarchy."""

    event_id: str
    layer: str
    entity_type: str
    canonical_behavior: str
    behavior: str
    mouse_ids: tuple[int, ...]
    start_frame: int
    end_frame: int
    score: float
    fps: float
    actor_id: int | None = None
    target_id: int | None = None
    group_scope: str | None = None
    base_motion_state: str | None = None
    parent_event_ids: tuple[str, ...] = ()
    child_event_ids: tuple[str, ...] = ()
    parent_group_event_ids: tuple[str, ...] = ()
    parent_social_event_ids: tuple[str, ...] = ()
    source_event: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    ambiguous_alternatives: tuple[AmbiguousAlternative, ...] = ()
    role_status: str | None = None
    core_mouse_ids: tuple[int, ...] = ()
    peripheral_mouse_ids: tuple[int, ...] = ()
    cohesion: float | None = None
    cooccurring_event_ids: tuple[str, ...] = ()
    cooccurring_canonical_behaviors: tuple[str, ...] = ()
    cooccurring_behaviors: tuple[str, ...] = ()
    cooccurring_frame_intervals: tuple[tuple[int, int], ...] = ()
    cooccurring_behavior_frame_intervals: dict[str, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    social_dual_state: str | None = None
    dual_labels: tuple[str, ...] = ()
    dual_label_display: str | None = None
    dual_label_display_zh: str | None = None

    @property
    def duration_s(self) -> float:
        return (self.end_frame - self.start_frame) / max(self.fps, 1e-9)

    def to_flat_event_dict(self, *, hierarchical: bool = False) -> dict[str, Any]:
        """Project into a backwards-compatible events.json record with hierarchy fields."""
        base = copy.deepcopy(self.source_event) if isinstance(self.source_event, dict) else {}
        base["event_id"] = self.event_id
        base["layer"] = self.layer
        base["entity_type"] = self.entity_type
        base["canonical_behavior"] = self.canonical_behavior
        base["behavior"] = self.behavior
        base["mouse_ids"] = list(self.mouse_ids)
        base["start_frame"] = int(self.start_frame)
        base["end_frame"] = int(self.end_frame)
        base["start_time_s"] = round(self.start_frame / max(self.fps, 1e-9), 6)
        base["end_time_s"] = round(self.end_frame / max(self.fps, 1e-9), 6)
        base["duration_s"] = round(self.duration_s, 6)
        base["score"] = round(float(self.score), 6)
        evidence_confidence = round(_bounded_unit(self.confidence), 6)
        if isinstance(base.get("confidence"), str):
            if hierarchical:
                base["confidence_label"] = base["confidence"]
                base["confidence"] = evidence_confidence
            else:
                base["evidence_confidence"] = evidence_confidence
        else:
            base["confidence"] = evidence_confidence
        base["ambiguous_alternatives"] = [item.to_dict() for item in self.ambiguous_alternatives]
        if self.layer == LAYER_SOCIAL:
            base["actor_id"] = self.actor_id if self.actor_id is not None else -1
            base["target_id"] = self.target_id if self.target_id is not None else -1
            base["role_status"] = self.role_status or "unknown"
        elif self.actor_id is not None and self.actor_id >= 0:
            base["actor_id"] = int(self.actor_id)
        if self.layer != LAYER_SOCIAL and self.target_id is not None and self.target_id >= 0:
            base["target_id"] = int(self.target_id)
        if self.layer == LAYER_GROUP:
            base["core_mouse_ids"] = list(self.core_mouse_ids)
            base["peripheral_mouse_ids"] = list(self.peripheral_mouse_ids)
            if self.cohesion is not None:
                base["cohesion"] = round(self.cohesion, 6)
        if self.group_scope is not None:
            base["group_scope"] = self.group_scope
        if self.base_motion_state is not None:
            base["base_motion_state"] = self.base_motion_state
        base["parent_event_ids"] = list(self.parent_event_ids)
        base["child_event_ids"] = list(self.child_event_ids)
        base["parent_group_event_ids"] = list(self.parent_group_event_ids)
        base["parent_social_event_ids"] = list(self.parent_social_event_ids)
        if self.canonical_behavior in TOGETHER_CONTACT_DUAL_BEHAVIORS or self.social_dual_state is not None:
            info = (
                {
                    "social_dual_state": self.social_dual_state,
                    "dual_labels": list(self.dual_labels),
                    "cooccurring_canonical_behaviors": list(self.cooccurring_canonical_behaviors),
                    "cooccurring_behaviors": list(self.cooccurring_behaviors),
                    "dual_label_display": self.dual_label_display,
                    "dual_label_display_zh": self.dual_label_display_zh,
                }
                if self.social_dual_state is not None
                else (classify_social_dual_state(self.canonical_behavior, self.cooccurring_canonical_behaviors) or {})
            )
            base["social_dual_state"] = info.get("social_dual_state")
            base["dual_labels"] = list(info.get("dual_labels", ()))
            base["dual_label_display"] = info.get("dual_label_display")
            base["dual_label_display_zh"] = info.get("dual_label_display_zh")
            base["cooccurring_event_ids"] = list(self.cooccurring_event_ids)
            base["cooccurring_canonical_behaviors"] = list(info.get("cooccurring_canonical_behaviors", ()))
            base["cooccurring_behaviors"] = list(info.get("cooccurring_behaviors", ()))
            base["cooccurring_frame_intervals"] = [[int(s), int(e)] for s, e in self.cooccurring_frame_intervals]
            if self.canonical_behavior == TOGETHER_CANONICAL:
                base["cooccurring_head_contact_frame_intervals"] = [
                    [int(s), int(e)]
                    for s, e in self.cooccurring_behavior_frame_intervals.get("nose_head_contact", ())
                ]
                base["cooccurring_tail_contact_frame_intervals"] = [
                    [int(s), int(e)]
                    for s, e in self.cooccurring_behavior_frame_intervals.get("nose_tail_contact", ())
                ]
            elif self.canonical_behavior in {"nose_head_contact", "nose_tail_contact"}:
                base["cooccurring_together_frame_intervals"] = [
                    [int(s), int(e)]
                    for s, e in self.cooccurring_behavior_frame_intervals.get(TOGETHER_CANONICAL, ())
                ]
        return base


@dataclass(frozen=True)
class LayerBlindTop1:
    """Deterministic layer-scoped blind Top-1 selection (zero ASCII tie-breaking)."""

    layer: str
    canonical_behavior: str | None
    display_behavior: str | None
    mouse_ids: tuple[int, ...]
    score: float
    event_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "canonical_behavior": self.canonical_behavior,
            "display_behavior": self.display_behavior,
            "mouse_ids": list(self.mouse_ids),
            "score": round(float(self.score), 6),
            "event_id": self.event_id,
        }


@dataclass(frozen=True)
class HierarchicalBehaviorOutput:
    """Authoritative 3-layer structured output with bidirectional containment DAG."""

    fps: float
    total_frames: int
    group_events: tuple[HierarchicalBehaviorEvent, ...]
    social_events: tuple[HierarchicalBehaviorEvent, ...]
    individual_events: tuple[HierarchicalBehaviorEvent, ...]
    containment_edges: tuple[ContainmentEdge, ...]
    arbitration_audit: dict[str, Any]
    cooccurring_social_links: tuple[dict[str, Any], ...] = ()
    allow_together_contact_cooccurrence: bool = True

    def events_by_layer(self, layer: str) -> tuple[HierarchicalBehaviorEvent, ...]:
        if layer == LAYER_GROUP:
            return self.group_events
        if layer == LAYER_SOCIAL:
            return self.social_events
        if layer == LAYER_INDIVIDUAL:
            return self.individual_events
        raise ValueError(f"unknown hierarchy layer: {layer!r}")

    def all_events(self) -> tuple[HierarchicalBehaviorEvent, ...]:
        return (*self.group_events, *self.social_events, *self.individual_events)

    def select_layer_blind_top1(self, layer: str) -> LayerBlindTop1:
        """Select the single strongest event within ``layer`` using deterministic physical salience.

        Ranking key (never uses behavior spelling / ASCII order):
          1. Aggregated evidence score per (canonical_behavior, mouse_ids)
          2. Intra-layer priority rank (higher priority wins ties)
          3. Measured cohesion and supported core size (for group layer ties)
          4. Earlier start_frame
          5. Numeric mouse_ids tuple
        """
        events = self.events_by_layer(layer)
        if not events:
            return LayerBlindTop1(layer, None, None, (), 0.0, None)
        agg: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}
        for ev in events:
            key = (ev.canonical_behavior, ev.mouse_ids)
            entry = agg.get(key)
            if entry is None:
                agg[key] = {
                    "score": float(ev.score),
                    "start_frame": int(ev.start_frame),
                    "event_id": ev.event_id,
                    "cohesion": ev.cohesion or 0.0,
                    "core_size": len(ev.core_mouse_ids),
                }
            else:
                entry["score"] += float(ev.score)
                if ev.cohesion is not None and ev.cohesion >= entry["cohesion"]:
                    entry["cohesion"] = ev.cohesion
                    entry["core_size"] = max(len(ev.core_mouse_ids), entry["core_size"])
                if ev.start_frame < entry["start_frame"]:
                    entry["start_frame"] = int(ev.start_frame)
                    entry["event_id"] = ev.event_id
        demote_isolation = False
        if layer == LAYER_GROUP:
            max_dyn_score = max(
                (
                    float(v["score"])
                    for (beh, mids), v in agg.items()
                    if beh in DYNAMIC_COLLECTIVE_GROUP_BEHAVIORS and len(mids) >= 3
                ),
                default=0.0,
            )
            max_iso_score = max(
                (float(v["score"]) for (beh, _), v in agg.items() if beh == "isolation"),
                default=0.0,
            )
            demote_isolation = (
                max_dyn_score > 0.0
                and max_dyn_score + 1e-12
                >= DYNAMIC_COLLECTIVE_OVER_ISOLATION_MIN_SCORE_RATIO * max_iso_score
            )
        best_key, best_val = min(
            agg.items(),
            key=lambda kv: (
                1 if (demote_isolation and kv[0][0] == "isolation") else 0,
                -round(float(kv[1]["score"]), 9),
                INTRA_LAYER_PRIORITY_RANK.get(kv[0][0], 99),
                -round(kv[1]["cohesion"], 9),
                -kv[1]["core_size"],
                -len(kv[0][1]),
                int(kv[1]["start_frame"]),
                kv[0][1],
            ),
        )
        can_beh, mids = best_key
        return LayerBlindTop1(
            layer=layer,
            canonical_behavior=can_beh,
            display_behavior=CANONICAL_TO_DISPLAY_NAME.get(can_beh, can_beh),
            mouse_ids=mids,
            score=float(best_val["score"]),
            event_id=str(best_val["event_id"]),
        )

    def entity_layer_winner(
        self,
        layer: str,
        target_ids: Sequence[int],
    ) -> tuple[str | None, float, dict[str, float]]:
        """Look up the winning behavior for exact ``target_ids`` within locked ``H[layer]``."""
        key_ids = _norm_mouse_ids(target_ids)
        if not key_ids:
            return None, 0.0, {}
        totals: dict[str, float] = {}
        for ev in self.events_by_layer(layer):
            if ev.mouse_ids == key_ids:
                totals[ev.canonical_behavior] = totals.get(ev.canonical_behavior, 0.0) + float(ev.score)
        if not totals:
            return None, 0.0, {}
        winner = min(
            totals.items(),
            key=lambda kv: (
                -round(float(kv[1]), 9),
                INTRA_LAYER_PRIORITY_RANK.get(kv[0], 99),
            ),
        )
        return winner[0], float(winner[1]), totals

    def background_emission_stats(
        self,
        gt_layer: str,
        gt_target_ids: Sequence[int],
    ) -> dict[str, Any]:
        """Measure non-target entity emissions per layer to audit precision/over-firing."""
        gt_ids = _norm_mouse_ids(gt_target_ids)
        non_target_group_entities = {
            (ev.canonical_behavior, ev.mouse_ids)
            for ev in self.group_events
            if not (gt_layer == LAYER_GROUP and ev.mouse_ids == gt_ids)
        }
        non_target_social_pairs = {
            ev.mouse_ids
            for ev in self.social_events
            if not (gt_layer == LAYER_SOCIAL and ev.mouse_ids == gt_ids)
        }
        non_target_social_events = sum(
            1
            for ev in self.social_events
            if not (gt_layer == LAYER_SOCIAL and ev.mouse_ids == gt_ids)
        )
        non_target_posture_mice = {
            ev.mouse_ids[0]
            for ev in self.individual_events
            if ev.canonical_behavior in POSTURE_INDIVIDUAL_BEHAVIORS
            and ev.mouse_ids
            and not (gt_layer == LAYER_INDIVIDUAL and ev.mouse_ids == gt_ids)
        }
        non_target_individual_mice = {
            ev.mouse_ids[0]
            for ev in self.individual_events
            if ev.mouse_ids
            and not (gt_layer == LAYER_INDIVIDUAL and ev.mouse_ids == gt_ids)
        }
        return {
            "non_target_group_entity_count": len(non_target_group_entities),
            "non_target_social_active_pair_count": len(non_target_social_pairs),
            "non_target_social_event_count": non_target_social_events,
            "non_target_posture_mouse_count": len(non_target_posture_mice),
            "non_target_individual_mouse_count": len(non_target_individual_mice),
        }

    def containment_consistency_audit(self) -> dict[str, Any]:
        """Verify all top-down physical and intra-layer exclusivity invariants."""
        # 1. Same-layer same-entity same-frame overlap checks
        def _count_conflicts(events: Sequence[HierarchicalBehaviorEvent], *, by_mouse: bool) -> int:
            by_key: dict[Any, list[tuple[int, int]]] = {}
            for ev in events:
                keys = ev.mouse_ids if by_mouse else (ev.mouse_ids,)
                for k in keys:
                    by_key.setdefault(k, []).append((ev.start_frame, ev.end_frame))
            conflict_frames = 0
            for intervals in by_key.values():
                if len(intervals) < 2:
                    continue
                intervals.sort()
                prev_end = intervals[0][1]
                for s, e in intervals[1:]:
                    if s < prev_end:
                        conflict_frames += min(e, prev_end) - s
                    prev_end = max(prev_end, e)
            return conflict_frames

        group_conflicts = _count_conflicts(self.group_events, by_mouse=True)
        # Social exclusivity allows authorized Together <-> Contact overlaps on the same pair;
        # head_contact vs tail_contact, same-behavior overlaps, and attack/chase/approach overlaps
        # remain hard conflicts.
        social_by_pair: dict[tuple[int, ...], list[HierarchicalBehaviorEvent]] = {}
        for ev in self.social_events:
            social_by_pair.setdefault(ev.mouse_ids, []).append(ev)
        social_conflicts = 0
        authorized_co_overlap_frames = 0
        for evs in social_by_pair.values():
            if len(evs) < 2:
                continue
            bad_ivs: list[tuple[int, int]] = []
            auth_ivs: list[tuple[int, int]] = []
            for i in range(len(evs)):
                ea = evs[i]
                for j in range(i + 1, len(evs)):
                    eb = evs[j]
                    os_f = max(ea.start_frame, eb.start_frame)
                    oe_f = min(ea.end_frame, eb.end_frame)
                    if os_f >= oe_f:
                        continue
                    if (
                        self.allow_together_contact_cooccurrence
                        and are_social_behaviors_cooccurring_allowed(
                            ea.canonical_behavior, eb.canonical_behavior
                        )
                    ):
                        auth_ivs.append((os_f, oe_f))
                    else:
                        bad_ivs.append((os_f, oe_f))
            social_conflicts += sum(e - s for s, e in _merge_intervals(bad_ivs))
            authorized_co_overlap_frames += sum(e - s for s, e in _merge_intervals(auth_ivs))
        individual_conflicts = _count_conflicts(self.individual_events, by_mouse=True)

        # 2. Isolation vs collective group & Isolation vs close social conflict frames
        iso_by_mouse: dict[int, list[tuple[int, int]]] = {}
        coll_by_mouse: dict[int, list[tuple[int, int]]] = {}
        for ev in self.group_events:
            if ev.canonical_behavior == "isolation":
                for m in ev.mouse_ids:
                    iso_by_mouse.setdefault(m, []).append((ev.start_frame, ev.end_frame))
            else:
                for m in ev.mouse_ids:
                    coll_by_mouse.setdefault(m, []).append((ev.start_frame, ev.end_frame))

        iso_group_conflict = 0
        for m, iso_ivs in iso_by_mouse.items():
            for s1, e1 in iso_ivs:
                for s2, e2 in coll_by_mouse.get(m, ()):
                    iso_group_conflict += _interval_overlap(s1, e1, s2, e2)

        iso_social_conflict = 0
        for ev in self.social_events:
            for m in ev.mouse_ids:
                for s1, e1 in iso_by_mouse.get(m, ()):
                    iso_social_conflict += _interval_overlap(s1, e1, ev.start_frame, ev.end_frame)

        # 3. Huddling child coverage
        huddle_events = [ev for ev in self.group_events if ev.canonical_behavior == "huddle"]
        huddle_with_children = sum(1 for ev in huddle_events if len(ev.child_event_ids) > 0)

        return {
            "group_same_mouse_conflict_frames": group_conflicts,
            "social_same_pair_conflict_frames": social_conflicts,
            "social_authorized_together_contact_overlap_frames": authorized_co_overlap_frames,
            "individual_same_mouse_conflict_frames": individual_conflicts,
            "isolation_collective_conflict_frames": iso_group_conflict,
            "isolation_social_conflict_frames": iso_social_conflict,
            "huddling_event_count": len(huddle_events),
            "huddling_with_child_events": huddle_with_children,
            "containment_edge_count": len(self.containment_edges),
            "all_invariants_clean": (
                group_conflicts == 0
                and social_conflicts == 0
                and individual_conflicts == 0
                and iso_group_conflict == 0
                and iso_social_conflict == 0
            ),
        }

    def flatten_to_events_json(self) -> list[dict[str, Any]]:
        """Project all 3 layers into a sorted flat event list compatible with events.json."""
        flat = [ev.to_flat_event_dict() for ev in self.all_events()]
        flat.sort(
            key=lambda e: (
                int(e["start_frame"]),
                int(e["end_frame"]),
                0 if e["layer"] == LAYER_GROUP else (1 if e["layer"] == LAYER_SOCIAL else 2),
                INTRA_LAYER_PRIORITY_RANK.get(str(e["canonical_behavior"]), 99),
                str(e["event_id"]),
            )
        )
        return flat

    def entity_timelines(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """Project all 3 layers into per-entity chronological event streams.

        Keys:
          - ``individual``: ``"<mouse_id>"`` -> non-overlapping individual events
          - ``social``: ``"<id_a>_<id_b>"`` -> non-overlapping pair social events
          - ``group``: ``"<id_1>_<id_2>_..."`` -> group events for that exact member tuple
          - ``group_by_mouse``: ``"<mouse_id>"`` -> non-overlapping group state per mouse
        """
        ind_map: dict[str, list[dict[str, Any]]] = {}
        for ev in self.individual_events:
            if ev.mouse_ids:
                ind_map.setdefault(str(ev.mouse_ids[0]), []).append(
                    ev.to_flat_event_dict(hierarchical=True)
                )
        soc_map: dict[str, list[dict[str, Any]]] = {}
        for ev in self.social_events:
            if len(ev.mouse_ids) == 2:
                pkey = f"{ev.mouse_ids[0]}_{ev.mouse_ids[1]}"
                soc_map.setdefault(pkey, []).append(ev.to_flat_event_dict(hierarchical=True))
        grp_map: dict[str, list[dict[str, Any]]] = {}
        grp_mouse_map: dict[str, list[dict[str, Any]]] = {}
        for ev in self.group_events:
            if ev.mouse_ids:
                ed = ev.to_flat_event_dict(hierarchical=True)
                gkey = "_".join(map(str, ev.mouse_ids))
                grp_map.setdefault(gkey, []).append(ed)
                for mid in ev.mouse_ids:
                    grp_mouse_map.setdefault(str(mid), []).append(ed)
        for bucket in (ind_map, soc_map, grp_map, grp_mouse_map):
            for seq in bucket.values():
                seq.sort(key=lambda e: (int(e["start_frame"]), int(e["end_frame"]), str(e["event_id"])))
        return {
            LAYER_INDIVIDUAL: dict(sorted(ind_map.items(), key=lambda kv: int(kv[0]))),
            LAYER_SOCIAL: dict(sorted(soc_map.items())),
            LAYER_GROUP: dict(sorted(grp_map.items())),
            "group_by_mouse": dict(sorted(grp_mouse_map.items(), key=lambda kv: int(kv[0]))),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "hierarchical_behavior_output_v1",
            "fps": float(self.fps),
            "total_frames": int(self.total_frames),
            "layers": {
                LAYER_GROUP: [ev.to_flat_event_dict(hierarchical=True) for ev in self.group_events],
                LAYER_SOCIAL: [ev.to_flat_event_dict(hierarchical=True) for ev in self.social_events],
                LAYER_INDIVIDUAL: [ev.to_flat_event_dict(hierarchical=True) for ev in self.individual_events],
            },
            "entity_timelines": self.entity_timelines(),
            "layer_blind_top1": {
                LAYER_GROUP: self.select_layer_blind_top1(LAYER_GROUP).to_dict(),
                LAYER_SOCIAL: self.select_layer_blind_top1(LAYER_SOCIAL).to_dict(),
            },
            "containment_edges": [edge.to_dict() for edge in self.containment_edges],
            "cooccurring_social_links": list(self.cooccurring_social_links),
            "arbitration_audit": self.arbitration_audit,
            "containment_consistency": self.containment_consistency_audit(),
        }


def _extract_raw_record(
    raw: Mapping[str, Any],
    idx: int,
    fps: float,
) -> dict[str, Any] | None:
    can = canonicalize_hierarchy_behavior(
        str(raw.get("canonical_behavior") or raw.get("behavior") or "")
    )
    layer = BEHAVIOR_TO_LAYER.get(can)
    if layer is None:
        return None
    mids = _norm_mouse_ids(raw.get("mouse_ids"))
    if not mids:
        return None
    start = int(raw["start_frame"])
    end = int(raw["end_frame"])
    if end <= start:
        return None
    raw_score = raw.get("score")
    score = float(raw_score) if raw_score is not None else (end - start) / max(fps, 1e-9)
    eid = str(raw.get("event_id") or f"{can}_{'_'.join(map(str, mids))}_{start}_{end}_{idx}")
    actor_raw = raw.get("actor_id")
    target_raw = raw.get("target_id")
    actor_id = int(actor_raw) if actor_raw is not None and int(actor_raw) >= 0 else None
    target_id = int(target_raw) if target_raw is not None and int(target_raw) >= 0 else None
    role_status = raw.get("role_status")
    if layer == LAYER_SOCIAL:
        if can not in DIRECTED_SOCIAL_BEHAVIORS:
            actor_id = target_id = None
            role_status = "undirected_not_applicable"
        elif (len(mids) != 2 or {actor_id, target_id} != set(mids)
              or role_status in ("ambiguous", "unknown", "unknown_in_cropped_interval")):
            actor_id = target_id = None
            role_status = "ambiguous" if role_status == "ambiguous" else "unknown"
        else:
            role_status = ("event_direction_with_measured_support"
                           if role_status == "event_direction_with_measured_support"
                           else "measured_directed_role")
    cohesion = raw.get("cohesion") if layer == LAYER_GROUP else None
    core_ids = peripheral_ids = ()
    if layer == LAYER_GROUP:
        peripheral = set(_norm_mouse_ids(raw.get("peripheral_mouse_ids"))) & set(mids)
        if "core_mouse_ids" in raw:
            core_ids = tuple(mid for mid in mids if mid in _norm_mouse_ids(raw["core_mouse_ids"])
                             and mid not in peripheral)
        else:
            core_ids = tuple(mid for mid in mids if mid not in peripheral)
        peripheral_ids = tuple(mid for mid in mids if mid not in core_ids)
    support = raw.get("canonical_support_frame_intervals")
    if support is None:
        support = raw.get("observed_all_participants_frame_intervals")
    confidence = raw.get("confidence")
    if not isinstance(confidence, (int, float)):
        confidence = raw.get("evidence_confidence")
    confidence = _bounded_unit(confidence) if confidence is not None else _interval_fraction(support, start, end)
    return {
        "event_id": eid,
        "layer": layer,
        "entity_type": behavior_entity_type(can),
        "canonical_behavior": can,
        "behavior": CANONICAL_TO_DISPLAY_NAME.get(can, can),
        "mouse_ids": mids,
        "start_frame": start,
        "end_frame": end,
        "score": max(0.0, score),
        "actor_id": actor_id,
        "target_id": target_id,
        "role_status": role_status,
        "confidence": confidence,
        "cohesion": _bounded_unit(cohesion) if cohesion is not None else None,
        "core_mouse_ids": core_ids,
        "peripheral_mouse_ids": peripheral_ids,
        "source_event": copy.deepcopy(dict(raw)),
    }


def assemble_hierarchical_output(
    raw_events: Sequence[Mapping[str, Any]],
    *,
    fps: float,
    total_frames: int | None = None,
    enforce_single_group_per_frame: bool = True,
    enforce_social_exclusivity: bool = True,
    enforce_isolation_consistency: bool = True,
    allow_together_contact_cooccurrence: bool = True,
    min_surviving_frames: int = 1,
) -> HierarchicalBehaviorOutput:
    """Arbitrate raw events strictly top-down (Group -> Social -> Individual) and build DAG."""
    if fps <= 0:
        raise ValueError("fps must be positive")

    parsed_by_layer: dict[str, list[dict[str, Any]]] = {
        LAYER_GROUP: [],
        LAYER_SOCIAL: [],
        LAYER_INDIVIDUAL: [],
    }
    inferred_total = 0
    ignored_unknown = 0
    for idx, raw in enumerate(raw_events):
        rec = _extract_raw_record(raw, idx, fps)
        if rec is None:
            ignored_unknown += 1
            continue
        parsed_by_layer[rec["layer"]].append(rec)
        inferred_total = max(inferred_total, int(rec["end_frame"]))

    eff_total_frames = int(total_frames) if total_frames is not None else inferred_total
    audit: dict[str, Any] = {
        "input_total": len(raw_events),
        "ignored_unknown_or_empty": ignored_unknown,
        "group_under_min_members_dropped": 0,
        "group_clustering_trimmed_at_huddle": 0,
        "group_overlaps_trimmed_or_dropped": 0,
        "social_blocked_by_isolation": 0,
        "social_pair_conflicts_trimmed_or_dropped": 0,
        "social_authorized_together_contact_cooccurrences": 0,
        "individual_conflicts_trimmed_or_dropped": 0,
    }

    # ------------------------------------------------------------------
    # PHASE B1: Layer 1 (Group) Arbitrator — strict single-group per mouse per frame
    # ------------------------------------------------------------------
    # Collective group behaviors require >= 3 mice; exclude 2-mouse leaving-subset
    # fragments so they never outrank or erase valid >= 3-mouse collective events.
    raw_group: list[dict[str, Any]] = []
    for g in parsed_by_layer[LAYER_GROUP]:
        if g["canonical_behavior"] != "isolation" and len(g["mouse_ids"]) < 3:
            audit["group_under_min_members_dropped"] += 1
            continue
        raw_group.append(g)
    # Phase transition: trim social_clustering when overlapping huddling on shared members begins.
    huddle_spans_by_mouse: dict[int, list[tuple[int, int]]] = {}
    for g in raw_group:
        if g["canonical_behavior"] == "huddle":
            for m in g["mouse_ids"]:
                huddle_spans_by_mouse.setdefault(m, []).append((g["start_frame"], g["end_frame"]))

    phase_adjusted_group: list[dict[str, Any]] = []
    for g in raw_group:
        if g["canonical_behavior"] == "social_clustering":
            blocked = [
                iv
                for m in g["mouse_ids"]
                for iv in huddle_spans_by_mouse.get(m, ())
            ]
            pieces = _subtract_intervals(g["start_frame"], g["end_frame"], blocked)
            if len(pieces) != 1 or pieces[0] != (g["start_frame"], g["end_frame"]):
                audit["group_clustering_trimmed_at_huddle"] += 1
            for p_idx, (ps, pe) in enumerate(pieces):
                if pe - ps < min_surviving_frames:
                    continue
                frac = (pe - ps) / max(1, g["end_frame"] - g["start_frame"])
                ng = dict(g)
                ng["start_frame"] = ps
                ng["end_frame"] = pe
                ng["score"] = g["score"] * frac
                if len(pieces) > 1 or ps != g["start_frame"] or pe != g["end_frame"]:
                    ng["event_id"] = f"{g['event_id']}__g{p_idx}"
                phase_adjusted_group.append(ng)
        else:
            phase_adjusted_group.append(g)

    # Sort Group candidates deterministically:
    # 1. Collective k>=3 behaviors always take precedence over single-mouse Isolation.
    # 2. Within collective behaviors (after Social clustering -> Huddling phase split),
    #    higher evidence score wins, breaking ties by intra-layer priority
    #    (Huddle > Social clustering > Dispersal > Group locomotion), then measured
    #    cohesion, supported core size, earlier start_frame, and numeric mouse_ids.
    phase_adjusted_group.sort(
        key=lambda g: (
            1 if g["canonical_behavior"] == "isolation" else 0,
            -round(float(g["score"]), 9),
            INTRA_LAYER_PRIORITY_RANK[g["canonical_behavior"]],
            -round(g["cohesion"] or 0.0, 9),
            -len(g["core_mouse_ids"]),
            -len(g["mouse_ids"]),
            int(g["start_frame"]),
            g["mouse_ids"],
        )
    )

    claimed_group_by_mouse: dict[int, list[tuple[int, int]]] = {}
    surviving_group_raw: list[dict[str, Any]] = []
    for g in phase_adjusted_group:
        if not enforce_single_group_per_frame:
            surviving_group_raw.append(g)
            continue
        blocked = [
            iv
            for m in g["mouse_ids"]
            for iv in claimed_group_by_mouse.get(m, ())
        ]
        pieces = _subtract_intervals(g["start_frame"], g["end_frame"], blocked)
        if not pieces or pieces != [(g["start_frame"], g["end_frame"])]:
            audit["group_overlaps_trimmed_or_dropped"] += 1
        for p_idx, (ps, pe) in enumerate(pieces):
            if pe - ps < min_surviving_frames:
                continue
            frac = (pe - ps) / max(1, g["end_frame"] - g["start_frame"])
            ng = dict(g)
            ng["start_frame"] = ps
            ng["end_frame"] = pe
            ng["score"] = g["score"] * frac
            if len(pieces) > 1 or ps != g["start_frame"] or pe != g["end_frame"]:
                ng["event_id"] = f"{g['event_id']}__sg{p_idx}"
            surviving_group_raw.append(ng)
            for m in ng["mouse_ids"]:
                claimed_group_by_mouse.setdefault(m, []).append((ps, pe))

    # Build lookup tables for Top-Down context
    iso_intervals_by_mouse: dict[int, list[tuple[int, int]]] = {}
    collective_group_raw: list[dict[str, Any]] = []
    for g in surviving_group_raw:
        if g["canonical_behavior"] == "isolation":
            for m in g["mouse_ids"]:
                iso_intervals_by_mouse.setdefault(m, []).append((g["start_frame"], g["end_frame"]))
        elif g["canonical_behavior"] in COLLECTIVE_GROUP_BEHAVIORS:
            collective_group_raw.append(g)

    # ------------------------------------------------------------------
    # PHASE B2: Layer 2 (Social) Arbitrator — Attack > Chasing > Contact > Approach > Together
    # ------------------------------------------------------------------
    raw_social = sorted(
        parsed_by_layer[LAYER_SOCIAL],
        key=lambda s: (
            INTRA_LAYER_PRIORITY_RANK[s["canonical_behavior"]],
            -round(float(s["score"]), 9),
            -(s["end_frame"] - s["start_frame"]),
            int(s["start_frame"]),
            s["mouse_ids"],
        ),
    )

    claimed_social_by_pair: dict[tuple[int, ...], list[tuple[int, int, str]]] = {}
    surviving_social_raw: list[dict[str, Any]] = []
    for s in raw_social:
        pair_key = s["mouse_ids"]
        blocked: list[tuple[int, int]] = []
        if enforce_isolation_consistency:
            iso_blocked = [
                iv
                for m in pair_key
                for iv in iso_intervals_by_mouse.get(m, ())
            ]
            if any(_interval_overlap(s["start_frame"], s["end_frame"], bs, be) > 0 for bs, be in iso_blocked):
                audit["social_blocked_by_isolation"] += 1
            blocked.extend(iso_blocked)
        if enforce_social_exclusivity:
            pair_claimed = claimed_social_by_pair.get(pair_key, [])
            pair_blocked: list[tuple[int, int]] = []
            for bs, be, other_beh in pair_claimed:
                if (
                    allow_together_contact_cooccurrence
                    and are_social_behaviors_cooccurring_allowed(s["canonical_behavior"], other_beh)
                ):
                    continue
                pair_blocked.append((bs, be))
            if any(_interval_overlap(s["start_frame"], s["end_frame"], bs, be) > 0 for bs, be in pair_blocked):
                audit["social_pair_conflicts_trimmed_or_dropped"] += 1
            blocked.extend(pair_blocked)

        pieces = _subtract_intervals(s["start_frame"], s["end_frame"], blocked)
        for p_idx, (ps, pe) in enumerate(pieces):
            if pe - ps < min_surviving_frames:
                continue
            frac = (pe - ps) / max(1, s["end_frame"] - s["start_frame"])
            ns = dict(s)
            ns["start_frame"] = ps
            ns["end_frame"] = pe
            ns["score"] = s["score"] * frac
            if len(pieces) > 1 or ps != s["start_frame"] or pe != s["end_frame"]:
                ns["event_id"] = f"{s['event_id']}__s{p_idx}"
            # Determine top-down group_scope
            pair_set = set(pair_key)
            within = False
            boundary = False
            for g in collective_group_raw:
                if _interval_overlap(ps, pe, g["start_frame"], g["end_frame"]) <= 0:
                    continue
                g_set = set(g["mouse_ids"])
                if pair_set.issubset(g_set):
                    within = True
                    break
                if pair_set.intersection(g_set):
                    boundary = True
            ns["group_scope"] = (
                "within_group" if within else ("boundary_cross_group" if boundary else "outside_group")
            )
            surviving_social_raw.append(ns)
            claimed_social_by_pair.setdefault(pair_key, []).append((ps, pe, ns["canonical_behavior"]))

    # ------------------------------------------------------------------
    # PHASE B3: Layer 3 (Individual) Arbitrator — 4-choose-1, NEVER erased by L1/L2
    # ------------------------------------------------------------------
    raw_ind = parsed_by_layer[LAYER_INDIVIDUAL]
    # Track raw base motion states (locomotion / stationary) per mouse for diagnostics
    base_motion_by_mouse: dict[int, list[tuple[int, int, str]]] = {}
    for ind in raw_ind:
        if ind["canonical_behavior"] in BASE_MOTION_INDIVIDUAL_BEHAVIORS:
            for m in ind["mouse_ids"]:
                base_motion_by_mouse.setdefault(m, []).append(
                    (ind["start_frame"], ind["end_frame"], ind["canonical_behavior"])
                )

    raw_ind_sorted = sorted(
        raw_ind,
        key=lambda ind: (
            INTRA_LAYER_PRIORITY_RANK[ind["canonical_behavior"]],
            -round(float(ind["score"]), 9),
            -(ind["end_frame"] - ind["start_frame"]),
            int(ind["start_frame"]),
            ind["mouse_ids"],
        ),
    )

    claimed_ind_by_mouse: dict[int, list[tuple[int, int]]] = {}
    surviving_ind_raw: list[dict[str, Any]] = []
    for ind in raw_ind_sorted:
        m_id = ind["mouse_ids"][0]
        blocked = claimed_ind_by_mouse.get(m_id, [])
        pieces = _subtract_intervals(ind["start_frame"], ind["end_frame"], blocked)
        if not pieces or pieces != [(ind["start_frame"], ind["end_frame"])]:
            audit["individual_conflicts_trimmed_or_dropped"] += 1
        for p_idx, (ps, pe) in enumerate(pieces):
            if pe - ps < min_surviving_frames:
                continue
            frac = (pe - ps) / max(1, ind["end_frame"] - ind["start_frame"])
            ni = dict(ind)
            ni["start_frame"] = ps
            ni["end_frame"] = pe
            ni["score"] = ind["score"] * frac
            if len(pieces) > 1 or ps != ind["start_frame"] or pe != ind["end_frame"]:
                ni["event_id"] = f"{ind['event_id']}__i{p_idx}"
            if ni["canonical_behavior"] in BASE_MOTION_INDIVIDUAL_BEHAVIORS:
                ni["base_motion_state"] = ni["canonical_behavior"]
            else:
                # Find dominant overlapping base motion state if present
                best_state: str | None = None
                best_ov = 0
                for bs, be, bstate in base_motion_by_mouse.get(m_id, ()):
                    ov = _interval_overlap(ps, pe, bs, be)
                    if ov > best_ov:
                        best_ov = ov
                        best_state = bstate
                ni["base_motion_state"] = best_state
            surviving_ind_raw.append(ni)
            claimed_ind_by_mouse.setdefault(m_id, []).append((ps, pe))

    # ------------------------------------------------------------------
    # PHASE B4: Build deterministic top-down Containment DAG (L1 -> L2, L1 -> L3, L2 -> L3)
    # ------------------------------------------------------------------
    edges: list[ContainmentEdge] = []
    children_map: dict[str, list[str]] = {}
    parents_map: dict[str, list[str]] = {}
    parent_group_map: dict[str, list[str]] = {}
    parent_social_map: dict[str, list[str]] = {}

    def _link(parent: dict[str, Any], child: dict[str, Any]) -> None:
        ov = _interval_overlap(
            parent["start_frame"], parent["end_frame"], child["start_frame"], child["end_frame"]
        )
        if ov <= 0:
            return
        if not set(child["mouse_ids"]).issubset(set(parent["mouse_ids"])):
            return
        pid, cid = parent["event_id"], child["event_id"]
        edges.append(
            ContainmentEdge(
                parent_event_id=pid,
                child_event_id=cid,
                parent_layer=parent["layer"],
                child_layer=child["layer"],
                overlap_frames=ov,
            )
        )
        children_map.setdefault(pid, []).append(cid)
        parents_map.setdefault(cid, []).append(pid)
        if parent["layer"] == LAYER_GROUP:
            parent_group_map.setdefault(cid, []).append(pid)
        elif parent["layer"] == LAYER_SOCIAL:
            parent_social_map.setdefault(cid, []).append(pid)

    for g in surviving_group_raw:
        for s in surviving_social_raw:
            _link(g, s)
        for ind in surviving_ind_raw:
            _link(g, ind)
    for s in surviving_social_raw:
        for ind in surviving_ind_raw:
            _link(s, ind)

    # PHASE B4b: Bidirectional Together <-> Contact co-occurrence linkage
    co_event_ids_map: dict[str, list[str]] = {}
    co_ivs_map: dict[str, list[tuple[int, int]]] = {}
    co_beh_ivs_map: dict[str, dict[str, list[tuple[int, int]]]] = {}
    cooccurring_social_links: list[dict[str, Any]] = []
    if allow_together_contact_cooccurrence:
        surv_by_pair: dict[tuple[int, ...], list[dict[str, Any]]] = {}
        for s in surviving_social_raw:
            if s["canonical_behavior"] in TOGETHER_CONTACT_DUAL_BEHAVIORS:
                surv_by_pair.setdefault(s["mouse_ids"], []).append(s)
        for pair_key, pair_evs in sorted(surv_by_pair.items()):
            for i in range(len(pair_evs)):
                ea = pair_evs[i]
                for j in range(i + 1, len(pair_evs)):
                    eb = pair_evs[j]
                    if not are_social_behaviors_cooccurring_allowed(
                        ea["canonical_behavior"], eb["canonical_behavior"]
                    ):
                        continue
                    ov_s = max(int(ea["start_frame"]), int(eb["start_frame"]))
                    ov_e = min(int(ea["end_frame"]), int(eb["end_frame"]))
                    if ov_s >= ov_e:
                        continue
                    tog_ev, con_ev = (
                        (ea, eb) if ea["canonical_behavior"] == TOGETHER_CANONICAL else (eb, ea)
                    )
                    tog_id, con_id = tog_ev["event_id"], con_ev["event_id"]
                    con_beh = con_ev["canonical_behavior"]
                    co_event_ids_map.setdefault(tog_id, []).append(con_id)
                    co_event_ids_map.setdefault(con_id, []).append(tog_id)
                    co_ivs_map.setdefault(tog_id, []).append((ov_s, ov_e))
                    co_ivs_map.setdefault(con_id, []).append((ov_s, ov_e))
                    co_beh_ivs_map.setdefault(tog_id, {}).setdefault(con_beh, []).append((ov_s, ov_e))
                    co_beh_ivs_map.setdefault(con_id, {}).setdefault(TOGETHER_CANONICAL, []).append((ov_s, ov_e))
                    cooccurring_social_links.append(
                        {
                            "together_event_id": tog_id,
                            "contact_event_id": con_id,
                            "contact_canonical_behavior": con_beh,
                            "contact_behavior": CANONICAL_TO_DISPLAY_NAME.get(con_beh, con_beh),
                            "mouse_ids": list(pair_key),
                            "overlap_start_frame": ov_s,
                            "overlap_end_frame": ov_e,
                            "overlap_frames": ov_e - ov_s,
                        }
                    )
        audit["social_authorized_together_contact_cooccurrences"] = len(cooccurring_social_links)

    live_co_canonicals_by_event: dict[str, list[str]] = {}
    for s in surviving_social_raw:
        if s["canonical_behavior"] not in TOGETHER_CONTACT_DUAL_BEHAVIORS:
            continue
        eid = s["event_id"]
        beh_ivs = co_beh_ivs_map.get(eid, {})
        if beh_ivs:
            live_co = sorted(beh_ivs.keys(), key=lambda b: INTRA_LAYER_PRIORITY_RANK.get(b, 99))
        elif s["source_event"].get("dual_label_source") == "human_review":
            raw_co = (
                s["source_event"].get("cooccurring_canonical_behaviors")
                or s["source_event"].get("cooccurring_behaviors")
                or ()
            )
            live_co = normalize_dual_labels(s["canonical_behavior"], raw_co, strict=False)
        else:
            live_co = []
        live_co_canonicals_by_event[eid] = live_co

    alternatives_by_entity: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    for layer, rows in parsed_by_layer.items():
        for row in rows:
            keys = row["mouse_ids"] if layer == LAYER_GROUP else (row["mouse_ids"],)
            for key in keys:
                alternatives_by_entity.setdefault((layer, key), []).append(row)

    def _alternatives(item: dict[str, Any]) -> tuple[AmbiguousAlternative, ...]:
        layer, ids = item["layer"], item["mouse_ids"]
        behavior = item["canonical_behavior"]
        start, end, confidence = item["start_frame"], item["end_frame"], item["confidence"]
        co_set = set(live_co_canonicals_by_event.get(item["event_id"], ()))
        options: dict[tuple[str, tuple[int, ...]], float] = {}

        def add(label: str, members: tuple[int, ...], strength: float) -> None:
            same_layer = BEHAVIOR_TO_LAYER.get(label) == layer
            same_entity = (len(set(ids).intersection(members)) >= 2 if layer == LAYER_GROUP
                           and label != "isolation" and behavior != "isolation" else ids == members)
            if (
                same_layer
                and same_entity
                and (label, members) != (behavior, ids)
                and not (members == ids and label in co_set)
                and strength > 0
            ):
                key = label, members
                options[key] = max(options.get(key, 0.0), strength)

        for alternative in item["source_event"].get("ambiguous_alternatives") or ():
            if isinstance(alternative, Mapping):
                label = canonicalize_hierarchy_behavior(alternative.get("canonical_behavior"))
                add(label, _norm_mouse_ids(alternative.get("mouse_ids")),
                    _bounded_unit(alternative.get("confidence")))
        if confidence > 0.0:
            keys = ids if layer == LAYER_GROUP else (ids,)
            for key in keys:
                for other in alternatives_by_entity[(layer, key)]:
                    low, high = other["start_frame"], other["end_frame"]
                    if (_interval_overlap(start, end, low, high) * 2 >= min(end - start, high - low)
                            and abs(confidence - other["confidence"]) <= 0.15):
                        add(other["canonical_behavior"], other["mouse_ids"], other["confidence"])
        ranked = sorted(options, key=lambda key: (
            -round(options[key], 9), INTRA_LAYER_PRIORITY_RANK[key[0]], key[1],
        ))
        return tuple(AmbiguousAlternative(label, members, options[label, members])
                     for label, members in ranked[:3])

    def _materialize(items: list[dict[str, Any]]) -> tuple[HierarchicalBehaviorEvent, ...]:
        def _role(item: dict[str, Any]) -> tuple[int | None, int | None, str | None]:
            actor, target, status = item["actor_id"], item["target_id"], item["role_status"]
            support = item["source_event"].get("role_support_frame_intervals")
            if actor is not None and support is not None and not _interval_fraction(
                support, item["start_frame"], item["end_frame"],
            ):
                return None, None, "unknown"
            return actor, target, status

        out = []
        for item in items:
            actor, target, role_status = _role(item)
            eid = item["event_id"]
            can_beh = item["canonical_behavior"]
            co_eids = tuple(dict.fromkeys(co_event_ids_map.get(eid, ())))
            co_ivs = _merge_intervals(co_ivs_map.get(eid, ()))
            co_beh_ivs = {
                b: _merge_intervals(ivs)
                for b, ivs in co_beh_ivs_map.get(eid, {}).items()
            }
            dual_info = (
                classify_social_dual_state(can_beh, live_co_canonicals_by_event.get(eid, ()))
                if item["layer"] == LAYER_SOCIAL and can_beh in TOGETHER_CONTACT_DUAL_BEHAVIORS
                else None
            )
            out.append(
                HierarchicalBehaviorEvent(
                    event_id=eid,
                    layer=item["layer"],
                    entity_type=item["entity_type"],
                    canonical_behavior=can_beh,
                    behavior=item["behavior"],
                    mouse_ids=item["mouse_ids"],
                    start_frame=item["start_frame"],
                    end_frame=item["end_frame"],
                    score=float(item["score"]),
                    fps=float(fps),
                    actor_id=actor,
                    target_id=target,
                    group_scope=item.get("group_scope"),
                    base_motion_state=item.get("base_motion_state"),
                    parent_event_ids=tuple(dict.fromkeys(parents_map.get(eid, ()))),
                    child_event_ids=tuple(dict.fromkeys(children_map.get(eid, ()))),
                    parent_group_event_ids=tuple(dict.fromkeys(parent_group_map.get(eid, ()))),
                    parent_social_event_ids=tuple(dict.fromkeys(parent_social_map.get(eid, ()))),
                    source_event=item["source_event"],
                    confidence=item["confidence"],
                    ambiguous_alternatives=_alternatives(item),
                    role_status=role_status,
                    core_mouse_ids=item["core_mouse_ids"],
                    peripheral_mouse_ids=item["peripheral_mouse_ids"],
                    cohesion=item["cohesion"],
                    cooccurring_event_ids=co_eids,
                    cooccurring_canonical_behaviors=tuple(dual_info["cooccurring_canonical_behaviors"]) if dual_info else (),
                    cooccurring_behaviors=tuple(dual_info["cooccurring_behaviors"]) if dual_info else (),
                    cooccurring_frame_intervals=co_ivs,
                    cooccurring_behavior_frame_intervals=co_beh_ivs,
                    social_dual_state=dual_info["social_dual_state"] if dual_info else None,
                    dual_labels=tuple(dual_info["dual_labels"]) if dual_info else (),
                    dual_label_display=dual_info["dual_label_display"] if dual_info else None,
                    dual_label_display_zh=dual_info["dual_label_display_zh"] if dual_info else None,
                )
            )
        out.sort(key=lambda e: (e.start_frame, e.end_frame, INTRA_LAYER_PRIORITY_RANK[e.canonical_behavior], e.mouse_ids))
        return tuple(out)

    return HierarchicalBehaviorOutput(
        fps=float(fps),
        total_frames=eff_total_frames,
        group_events=_materialize(surviving_group_raw),
        social_events=_materialize(surviving_social_raw),
        individual_events=_materialize(surviving_ind_raw),
        containment_edges=tuple(edges),
        arbitration_audit=audit,
        cooccurring_social_links=tuple(cooccurring_social_links),
        allow_together_contact_cooccurrence=bool(allow_together_contact_cooccurrence),
    )
