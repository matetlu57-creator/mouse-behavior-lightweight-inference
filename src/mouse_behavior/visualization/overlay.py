"""Behavior-aware text and hierarchy overlays for rendered videos.

The inference events remain unchanged.  This module only converts persisted
events into a compact, human-readable overlay for visual review.
"""

from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..behavior.hierarchy_schema import (
    ALL_HIERARCHY_CANONICAL_BEHAVIORS,
    HIERARCHY_LAYERS,
    INTRA_LAYER_PRIORITY_RANK,
    LAYER_PRIORITY_RANK,
    TOGETHER_CONTACT_DUAL_BEHAVIORS,
    are_social_behaviors_cooccurring_allowed,
    behavior_layer,
    canonicalize_hierarchy_behavior,
    normalize_dual_labels,
)
from ..preprocessing.constants import (
    BEHAVIOR_NAMES_ZH,
    GROUP_BEHAVIORS,
    INDIVIDUAL_BEHAVIORS,
    SOCIAL_BEHAVIORS,
)


CONTACT_ALIASES = {
    "nose_head": "nose_head_contact",
    "nose_tail": "nose_tail_contact",
}
SOCIAL_DISPLAY_BEHAVIORS = frozenset(SOCIAL_BEHAVIORS) | frozenset(CONTACT_ALIASES)
GROUP_DISPLAY_BEHAVIORS = frozenset(GROUP_BEHAVIORS)
INDIVIDUAL_DISPLAY_BEHAVIORS = frozenset(INDIVIDUAL_BEHAVIORS)

DISPLAY_NAMES_ZH = {
    **BEHAVIOR_NAMES_ZH,
    "nose_head": "鼻头接触",
    "nose_tail": "鼻尾接触",
    "nose_head_contact": "鼻头接触",
    "nose_tail_contact": "鼻尾接触",
}

FOCUS_BEHAVIORS = frozenset(
    {
        "moving",
        "locomotion",
        "grooming",
        "rearing",
        "stationary",
        "together",
        "approach",
        # [SUSPENDED-STEP3 2026-10-04] Following/Avoiding 暂停（用户决策），保留待恢复
        # "following",
        "chase",
        # "avoidance",
        "attack",
        "nose_head_contact",
        "nose_tail_contact",
        "huddle",
        "social_clustering",
        "group_locomotion",
        "dispersal",
        "isolation",
    }
)
FOCUS_NAMES_ZH = {
    "chase": "追逐/被追逐",
    # "avoidance": "回避/被回避",
    "attack": "攻击/被攻击",
    "approach": "接近/被接近",
    # "following": "跟随/被跟随",
    "together": "一起",
    "nose_head_contact": "鼻头接触",
    "nose_tail_contact": "鼻尾接触",
    "huddle": "扎堆",
    "social_clustering": "社会聚集",
    "group_locomotion": "群体同步运动",
    "dispersal": "群体分散",
    "isolation": "孤立",
    "moving": "移动",
    "locomotion": "移动",
    "grooming": "理毛",
    "rearing": "站立攀爬",
    "stationary": "静止",
}

ROLE_NAMES_ZH = {
    "approach": {"actor": "主动接近", "target": "被接近", "pair": "接近"},
    # "following": {"actor": "跟随者", "target": "被跟随者", "pair": "跟随"},
    "chase": {"actor": "追逐", "target": "被追逐", "pair": "追逐"},
    # "avoidance": {"actor": "回避", "target": "被回避", "pair": "回避"},
    "attack": {"actor": "攻击", "target": "被攻击", "pair": "攻击"},
}

# OpenCV uses BGR; the Pillow drawing helper below converts these values to
# RGB only at the final text-rendering step.
DEFAULT_TRACK_COLOR_BGR = (80, 220, 80)
UNKNOWN_BEHAVIOR_COLOR_BGR = (170, 170, 170)
EVENT_COLORS_BGR = {
    "together": (80, 190, 190),
    "approach": {"actor": (0, 165, 255), "target": (255, 200, 80), "pair": (80, 190, 255)},
    # "following": {"actor": (20, 180, 255), "target": (255, 180, 40), "pair": (80, 200, 240)},
    "chase": {"actor": (0, 215, 255), "target": (255, 140, 0), "pair": (80, 190, 255)},
    # "avoidance": {"actor": (255, 220, 0), "target": (200, 80, 220), "pair": (220, 160, 0)},
    "attack": {"actor": (0, 0, 255), "target": (255, 0, 255), "pair": (120, 80, 255)},
    "nose_head": (80, 220, 120),
    "nose_tail": (220, 160, 60),
    "nose_head_contact": (80, 220, 120),
    "nose_tail_contact": (220, 160, 60),
    "huddle": (180, 120, 255),
    "social_clustering": (170, 120, 245),
    "group_locomotion": (120, 220, 120),
    "dispersal": (220, 150, 80),
    "isolation": (180, 120, 255),
    "moving": (0, 200, 255),
    "locomotion": (0, 200, 255),
    "grooming": (180, 220, 80),
    "rearing": (220, 160, 220),
    "stationary": (180, 180, 180),
}

CATEGORY_NAMES_ZH = {
    "social": "社交行为",
    "group": "群体行为",
    "social_group": "社交行为/群体行为",
    "mixed": "高层行为+个体行为",
    "individual": "个体行为",
    "none": "个体行为",
}

# Authoritative top-down display priorities derived from hierarchy_schema.py:
# Underlying data keeps up to 3 non-conflicting layers per mouse, while visual
# presentation displays strictly the single highest active layer per mouse:
# Group > Social > Individual (and intra-layer priority from hierarchy_schema).
DISPLAY_PRIORITY: dict[str, int] = {
    **{
        beh: 100 - INTRA_LAYER_PRIORITY_RANK[beh] * 10
        for beh in ALL_HIERARCHY_CANONICAL_BEHAVIORS
    },
    "locomotion": 100 - INTRA_LAYER_PRIORITY_RANK["moving"] * 10,
    "nose_head": 100 - INTRA_LAYER_PRIORITY_RANK["nose_head_contact"] * 10,
    "nose_tail": 100 - INTRA_LAYER_PRIORITY_RANK["nose_tail_contact"] * 10,
}

DISPLAY_CATEGORY_PRIORITY: dict[str, int] = {
    layer: len(HIERARCHY_LAYERS) - LAYER_PRIORITY_RANK[layer]
    for layer in HIERARCHY_LAYERS
}


def format_mouse_id(mouse_id: int) -> str:
    """Format a stable two-digit ID for boxes and the side behavior panel."""

    value = int(mouse_id)
    return f"ID {value:02d}" if value >= 0 else f"ID {value}"


@dataclass(frozen=True)
class MouseOverlay:
    """Text and box style for one tracked mouse in one rendered frame."""

    text: str
    color_bgr: tuple[int, int, int]
    priority: tuple[int, float]


@dataclass(frozen=True)
class BoxLabel:
    """A label anchored to one already-rendered bounding box."""

    bbox: tuple[int, int, int, int]
    text: str
    color_bgr: tuple[int, int, int]


def canonical_behavior(value: Any) -> str:
    """Return one display behavior name without mutating the source event."""

    behavior = str(value or "").strip().lower()
    if not behavior:
        return ""
    if behavior == "locomotion":
        return "moving"
    if behavior in CONTACT_ALIASES:
        return CONTACT_ALIASES[behavior]
    if behavior == "nose_head_and_nose_tail":
        return behavior
    normalized = canonicalize_hierarchy_behavior(str(value or ""))
    return CONTACT_ALIASES.get(normalized, normalized or behavior)


def normalize_focus_behavior(value: Any) -> str | None:
    """Normalize an optional review heading without changing displayed events.

    The Beiyi validation manifest may provide the expected folder label to the
    renderer.  The value is heading-only: it must never alter event selection,
    per-mouse labels, or the group/social/individual hierarchy.
    """

    aliases = {
        "移动": "moving",
        "locomotion": "moving",
        "理毛": "grooming",
        "站立攀爬": "rearing",
        "静止": "stationary",
        "一起": "together",
        "接近": "approach",
        "接近/被接近": "approach",
        "接近-被接近": "approach",
        # "跟随": "following",
        # "跟随/被跟随": "following",
        # "跟随-被跟随": "following",
        "追逐": "chase",
        "追逐/被追逐": "chase",
        "追逐-被追逐": "chase",
        # "回避": "avoidance",
        # "回避/被回避": "avoidance",
        # "回避-被回避": "avoidance",
        "攻击": "attack",
        "攻击行为": "attack",
        "鼻头": "nose_head_contact",
        "鼻头接触": "nose_head_contact",
        "鼻尾": "nose_tail_contact",
        "鼻尾接触": "nose_tail_contact",
        "扎堆": "huddle",
        "扎堆行为": "huddle",
        "社会聚集": "social_clustering",
        "群体同步运动": "group_locomotion",
        "群体分散": "dispersal",
        "孤立": "isolation",
        "孤立行为": "isolation",
    }
    raw = str(value or "").strip().lower()
    behavior = aliases.get(raw, canonical_behavior(raw))
    if behavior == "nose_head":
        behavior = "nose_head_contact"
    elif behavior == "nose_tail":
        behavior = "nose_tail_contact"
    return behavior if behavior in FOCUS_BEHAVIORS else None


def focus_behavior_name_zh(value: Any) -> str:
    """Return the stable Chinese display name for a render focus."""

    behavior = normalize_focus_behavior(value)
    return FOCUS_NAMES_ZH.get(behavior or "", str(value or "重点行为"))


def event_category(event: Mapping[str, Any]) -> str | None:
    behavior = canonical_behavior(event.get("canonical_behavior") or event.get("behavior"))
    return behavior_layer(behavior)


def normalize_contact_events(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Adapt contact CSV rows to the renderer's common event shape."""

    normalized: list[dict[str, Any]] = []
    for row in rows:
        contact_type = canonical_behavior(row.get("contact_type"))
        behaviors = (
            ("nose_head_contact", "nose_tail_contact")
            if contact_type == "nose_head_and_nose_tail"
            else (contact_type,)
        )
        for behavior in behaviors:
            if behavior not in {"nose_head_contact", "nose_tail_contact"}:
                continue
            event = dict(row)
            event.update(
                {
                    "behavior": behavior,
                    "behavior_name_zh": DISPLAY_NAMES_ZH[behavior],
                    "candidate_level": "extended",
                    "event_scope": "pair",
                    "actor_id": row.get("contact_actor_id", -1),
                    "target_id": row.get("contact_target_id", -1),
                    "role_ambiguous": row.get("role_ambiguous", False),
                    "peak_score": row.get("peak_score", 1.0),
                }
            )
            normalized.append(event)
    return normalized


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        result = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default
    return result


def pair_ids(value: Any) -> tuple[int, ...]:
    """Extract non-negative mouse IDs from keys such as ``0_1`` or ``mouse_3``."""

    found: list[int] = []
    for raw in re.findall(r"-?\d+", str(value or "")):
        number = _safe_int(raw)
        if number >= 0 and number not in found:
            found.append(number)
    return tuple(found)


def event_score(event: Mapping[str, Any]) -> float:
    for key in ("peak_score", "mean_score", "mean_behavior_confidence", "score"):
        if key not in event:
            continue
        raw = event.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            score = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(score):
            return score
    return 0.0


def _deduplicate(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, str, str, int, int], dict[str, Any]] = {}
    for source in events:
        event = dict(source)
        behavior = canonical_behavior(event.get("canonical_behavior") or event.get("behavior"))
        category = event_category({"behavior": behavior})
        if category is None:
            continue
        event["_display_behavior"] = behavior
        pair_key = str(event.get("pair_key", ""))
        if not pair_key:
            pair_key = ",".join(map(str, _event_ids(event)))
        key = (
            category,
            behavior,
            pair_key,
            _safe_int(event.get("actor_id")),
            _safe_int(event.get("target_id")),
        )
        previous = best.get(key)
        if previous is None:
            best[key] = event
            continue
        # The frozen target Top-1 event must survive deduplication when an
        # auxiliary trajectory event has the same behavior and participants.
        # Render priority is deliberately checked before numerical evidence.
        try:
            event_priority = int(event.get("_render_priority", 0) or 0)
        except (TypeError, ValueError):
            event_priority = 0
        try:
            previous_priority = int(previous.get("_render_priority", 0) or 0)
        except (TypeError, ValueError):
            previous_priority = 0
        if (event_priority, event_score(event)) > (
            previous_priority,
            event_score(previous),
        ):
            best[key] = event
    return list(best.values())


def _display_priority(event: Mapping[str, Any], focus_behavior: str | None = None) -> int:
    category = event_category(event)
    category_priority = int(DISPLAY_CATEGORY_PRIORITY.get(category or "", 0))
    beh_key = canonical_behavior(event.get("canonical_behavior") or event.get("behavior"))
    behavior_priority = int(DISPLAY_PRIORITY.get(beh_key, 0))
    try:
        render_priority = int(event.get("_render_priority", 0) or 0)
    except (TypeError, ValueError):
        render_priority = 0
    # ``focus_behavior`` is retained in the public signature for backwards
    # compatibility with existing callers.  It is intentionally ignored so
    # an external review label cannot influence the rendered prediction.
    _ = focus_behavior
    return render_priority + category_priority * 1000 + behavior_priority


def _trace_entries(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, (list, tuple)):
        rows = value
    elif isinstance(value, str) and value.strip():
        raw = value.strip()
        try:
            rows = json.loads(raw)
        except json.JSONDecodeError:
            try:
                rows = ast.literal_eval(raw)
            except (SyntaxError, ValueError):
                return []
    else:
        return []
    if not isinstance(rows, (list, tuple)):
        return []
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def resolve_event_for_frame(
    event: Mapping[str, Any],
    frame_index: int,
) -> dict[str, Any] | None:
    """Resolve one identity-bridged pair event to its active IDs this frame.

    A merged event may mention every logical ID observed before and after an
    ID switch.  Those IDs are historical aliases, not simultaneous animals.
    ``role_trace`` is therefore authoritative for rendering; frames in the
    bounded bridge gap have no pair label instead of showing ghost members.
    Legacy events without a trace retain their historical behavior.
    """

    resolved = dict(event)
    role_trace = _trace_entries(event.get("role_trace"))
    frame = int(frame_index)
    if role_trace:
        active_role = None
        for row in role_trace:
            start = _safe_int(row.get("start_frame"), default=-1)
            end = _safe_int(row.get("end_frame"), default=-1)
            if start >= 0 and end >= start and start <= frame <= end:
                active_role = row
                break
        if active_role is None:
            return None
        resolved.update(
            {
                "actor_id": _safe_int(active_role.get("actor_id")),
                "target_id": _safe_int(active_role.get("target_id")),
                "pair_key": str(active_role.get("pair_key", "")).strip(),
            }
        )
        # Historical aliases are not simultaneous pair participants.
        resolved.pop("participant_ids", None)
        resolved.pop("member_ids", None)
        resolved.pop("member_ids_at_peak", None)
        resolved.pop("mouse_ids", None)
        resolved.pop("target_mouse_id", None)

    member_trace = _trace_entries(event.get("member_trace"))
    if member_trace:
        active_members = None
        for row in member_trace:
            start = _safe_int(row.get("start_frame"), default=-1)
            end = _safe_int(row.get("end_frame"), default=-1)
            if start >= 0 and end >= start and start <= frame <= end:
                active_members = list(pair_ids(row.get("member_ids")))
                break
        if not active_members:
            return None
        resolved["member_ids"] = active_members
        resolved.pop("participant_ids", None)
        resolved.pop("member_ids_at_peak", None)
        resolved.pop("mouse_ids", None)
        resolved.pop("target_mouse_id", None)
        if canonical_behavior(resolved.get("behavior")) == "isolation" and len(active_members) == 1:
            resolved["actor_id"] = active_members[0]
    return resolved


def _layer_for_categories(categories: set[str]) -> str:
    if "individual" in categories and len(categories) > 1:
        return "mixed"
    if {"group", "social"}.issubset(categories):
        return "social_group"
    if "group" in categories:
        return "group"
    if {"social", "individual"}.issubset(categories):
        return "mixed"
    if "social" in categories:
        return "social"
    if "individual" in categories:
        return "individual"
    return "none"


def select_display_events(
    active_events: Iterable[Mapping[str, Any]],
    focus_behavior: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Select frame events while preserving co-occurring behavior layers."""

    events = _deduplicate(active_events)
    selected = events

    categories = {event_category(event) for event in selected if event_category(event) is not None}
    layer = _layer_for_categories(categories)
    selected.sort(
        key=lambda event: (
            -int(DISPLAY_CATEGORY_PRIORITY.get(event_category(event) or "", 0)),
            -_display_priority(event, focus_behavior),
            -event_score(event),
            int(event.get("start_frame", 0) or 0),
        )
    )
    return selected, layer


def _event_role(event: Mapping[str, Any], mouse_id: int) -> str | None:
    actor = _safe_int(event.get("actor_id"))
    target = _safe_int(event.get("target_id"))
    if actor == mouse_id:
        return "actor"
    if target == mouse_id:
        return "target"
    return None


def _group_event_ids(event: Mapping[str, Any], behavior: str) -> set[int]:
    if behavior == "isolation":
        target_raw = event.get("target_mouse_id")
        if target_raw is not None and not isinstance(target_raw, bool):
            target_id = _safe_int(target_raw)
            if target_id >= 0:
                return {target_id}
    group_ids: set[int] = set()
    for field in ("member_ids", "member_ids_at_peak", "mouse_ids", "participant_ids"):
        group_ids.update(pair_ids(event.get(field)))
    if behavior == "isolation" and not group_ids:
        actor_id = _safe_int(event.get("actor_id"))
        if actor_id >= 0:
            group_ids.add(actor_id)
    return group_ids


def _event_ids(event: Mapping[str, Any]) -> tuple[int, ...]:
    behavior = canonical_behavior(event.get("canonical_behavior") or event.get("behavior"))
    if behavior == "isolation":
        target_raw = event.get("target_mouse_id")
        if target_raw is not None and not isinstance(target_raw, bool):
            target_id = _safe_int(target_raw)
            if target_id >= 0:
                return (target_id,)
    ids: list[int] = []
    for value in (event.get("actor_id"), event.get("target_id")):
        number = _safe_int(value)
        if number >= 0 and number not in ids:
            ids.append(number)
    for number in pair_ids(event.get("pair_key")):
        if number not in ids:
            ids.append(number)
    # Group events produced by the extended ethogram carry their actual
    # participants.  ``pair_ids`` also handles CSV round-trips such as
    # ``"[1, 4, 9]"`` and ``"1;4;9"`` without introducing a second schema.
    for field in ("participant_ids", "member_ids", "member_ids_at_peak", "mouse_ids"):
        for number in pair_ids(event.get(field)):
            if number not in ids:
                ids.append(number)
    return tuple(ids)


def _event_color(behavior: str, role: str | None = None) -> tuple[int, int, int]:
    value = EVENT_COLORS_BGR.get(behavior, DEFAULT_TRACK_COLOR_BGR)
    if isinstance(value, dict):
        return tuple(value.get(role or "pair", value.get("pair", DEFAULT_TRACK_COLOR_BGR)))
    return tuple(value)


def _event_label(event: Mapping[str, Any], mouse_id: int) -> str:
    behavior = canonical_behavior(event.get("canonical_behavior") or event.get("behavior"))
    role = _event_role(event, mouse_id)
    role_names = ROLE_NAMES_ZH.get(behavior)
    if role_names and role in {"actor", "target"}:
        return role_names[role]
    return DISPLAY_NAMES_ZH.get(behavior, behavior or "未判定")


def build_mouse_overlays(
    display_events: Sequence[Mapping[str, Any]],
    layer: str,
    valid_ids: Iterable[int],
    focus_behavior: str | None = None,
) -> dict[int, MouseOverlay]:
    """Build a top-layer-only ID+behavior label for every valid track in the frame.

    Underlying events may contain up to 3 non-conflicting layers per mouse
    (group / social / individual).  Visual presentation renders strictly the
    highest active layer for each mouse (Group > Social > Individual), using
    the intra-layer priorities from ``hierarchy_schema.py``.
    """

    ids = tuple(sorted({int(value) for value in valid_ids if int(value) >= 0}))
    overlays = {
        mouse_id: MouseOverlay(
            text=f"{format_mouse_id(mouse_id)}｜仅追踪",
            color_bgr=UNKNOWN_BEHAVIOR_COLOR_BGR,
            priority=(0, 0.0),
        )
        for mouse_id in ids
    }
    candidates_by_mouse: dict[
        int, dict[str, list[tuple[tuple[int, float], str, tuple[int, int, int], str, tuple[int, ...], Mapping[str, Any]]]]
    ] = {mouse_id: {"group": [], "social": [], "individual": []} for mouse_id in ids}
    for event in display_events:
        behavior = canonical_behavior(event.get("canonical_behavior") or event.get("behavior"))
        category = event_category(event)
        if category is None:
            continue
        score = event_score(event)
        event_ids = set(_event_ids(event))
        pair_key = tuple(sorted(event_ids))
        if category == "group":
            # Do not invent participants for a group event.  New analysis
            # rows contain member_ids (or mouse_ids / participant_ids, or
            # target_mouse_id/actor_id for isolation); legacy collective CSVs
            # without those fields remain visible in the sidebar summary but
            # leave per-mouse labels intact.
            group_ids = _group_event_ids(event, behavior)
            for mouse_id in ids:
                if mouse_id not in group_ids:
                    continue
                candidates_by_mouse[mouse_id][category].append(
                    (
                        (_display_priority(event, focus_behavior), score),
                        f"群体：{DISPLAY_NAMES_ZH.get(behavior, behavior)}",
                        _event_color(behavior),
                        behavior,
                        tuple(sorted(group_ids)),
                        event,
                    )
                )
            continue

        for mouse_id in event_ids.intersection(ids):
            role = _event_role(event, mouse_id)
            label = _event_label(event, mouse_id)
            prefix = "社交：" if category == "social" else "个体："
            candidates_by_mouse[mouse_id][category].append(
                (
                    (_display_priority(event, focus_behavior), score),
                    f"{prefix}{label}",
                    _event_color(behavior, role),
                    behavior,
                    pair_key,
                    event,
                )
            )

    for mouse_id, categories in candidates_by_mouse.items():
        top_choice = None
        top_category = None
        for category in HIERARCHY_LAYERS:
            values = categories[category]
            if values:
                top_choice = max(values, key=lambda item: (item[0], item[1]))
                top_category = category
                break
        if top_choice is None:
            continue
        label_text = top_choice[1]
        if top_category == "social" and top_choice[3] in TOGETHER_CONTACT_DUAL_BEHAVIORS:
            win_beh, win_pair, win_ev = top_choice[3], top_choice[4], top_choice[5]
            co_zh: list[str] = []
            for item in categories["social"]:
                other_beh, other_pair = item[3], item[4]
                if other_pair == win_pair and are_social_behaviors_cooccurring_allowed(win_beh, other_beh):
                    zh = DISPLAY_NAMES_ZH.get(other_beh, other_beh)
                    if zh not in co_zh:
                        co_zh.append(zh)
            if not co_zh:
                raw_co = win_ev.get("cooccurring_canonical_behaviors") or win_ev.get("cooccurring_behaviors") or ()
                for co_can in normalize_dual_labels(win_beh, raw_co, strict=False):
                    zh = DISPLAY_NAMES_ZH.get(co_can, co_can)
                    if zh not in co_zh:
                        co_zh.append(zh)
            if co_zh:
                label_text = f"{label_text}+{'+'.join(co_zh)}"
        overlays[mouse_id] = MouseOverlay(
            text=f"{format_mouse_id(mouse_id)}｜{label_text}",
            color_bgr=top_choice[2],
            priority=top_choice[0],
        )
    return overlays


def filter_top_layer_display_events(
    display_events: Sequence[Mapping[str, Any]],
    valid_ids: Iterable[int],
    focus_behavior: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Filter frame events to only those winning at least one mouse's top display layer.

    Legacy group events with no explicit member IDs are preserved so summary
    panels do not drop unattributed group annotations.
    """

    ids = tuple(sorted({int(value) for value in valid_ids if int(value) >= 0}))
    events = [dict(event) for event in display_events]
    if not events:
        return [], "none"
    if not ids:
        categories = {event_category(ev) for ev in events if event_category(ev) is not None}
        return events, _layer_for_categories(categories)

    candidates_by_mouse: dict[
        int, dict[str, list[tuple[tuple[int, float], str, int]]]
    ] = {mouse_id: {"group": [], "social": [], "individual": []} for mouse_id in ids}
    unattributed_group_indices: set[int] = set()

    for idx, event in enumerate(events):
        behavior = canonical_behavior(event.get("canonical_behavior") or event.get("behavior"))
        category = event_category(event)
        if category is None:
            continue
        score = event_score(event)
        priority = (_display_priority(event, focus_behavior), score)
        if category == "group":
            group_ids = _group_event_ids(event, behavior)
            if not group_ids:
                unattributed_group_indices.add(idx)
                continue
            label = f"群体：{DISPLAY_NAMES_ZH.get(behavior, behavior)}"
            for mouse_id in ids:
                if mouse_id in group_ids:
                    candidates_by_mouse[mouse_id][category].append((priority, label, idx))
            continue
        event_ids = set(_event_ids(event))
        prefix = "社交：" if category == "social" else "个体："
        for mouse_id in event_ids.intersection(ids):
            label = f"{prefix}{_event_label(event, mouse_id)}"
            candidates_by_mouse[mouse_id][category].append((priority, label, idx))

    winning_indices: set[int] = set(unattributed_group_indices)
    event_meta = [
        (
            canonical_behavior(ev.get("canonical_behavior") or ev.get("behavior")),
            tuple(sorted(_event_ids(ev))),
        )
        for ev in events
    ]
    for categories_map in candidates_by_mouse.values():
        for category in HIERARCHY_LAYERS:
            values = categories_map[category]
            if values:
                winner = max(values, key=lambda item: (item[0], item[1]))
                win_idx = winner[2]
                winning_indices.add(win_idx)
                if category == "social":
                    win_beh, win_pair = event_meta[win_idx]
                    if win_beh in TOGETHER_CONTACT_DUAL_BEHAVIORS and len(win_pair) == 2:
                        for _, _, cand_idx in values:
                            cand_beh, cand_pair = event_meta[cand_idx]
                            if (
                                cand_idx != win_idx
                                and cand_pair == win_pair
                                and are_social_behaviors_cooccurring_allowed(win_beh, cand_beh)
                            ):
                                winning_indices.add(cand_idx)
                break

    visible = [ev for idx, ev in enumerate(events) if idx in winning_indices]
    categories = {event_category(ev) for ev in visible if event_category(ev) is not None}
    return visible, _layer_for_categories(categories)


def _summary_ids(event: Mapping[str, Any]) -> str:
    actor = _safe_int(event.get("actor_id"))
    target = _safe_int(event.get("target_id"))
    actor_label = str(event.get("actor_id_label", "") or "").strip()
    target_label = str(event.get("target_id_label", "") or "").strip()
    if actor_label and target_label:
        return f"{actor_label}→{target_label}"
    if actor >= 0 and target >= 0:
        return f"ID{actor}→ID{target}"
    ids = _event_ids(event)
    if ids:
        return "+".join(f"ID{item}" for item in ids)
    return "群体"


def event_summary(event: Mapping[str, Any]) -> str:
    behavior = canonical_behavior(event.get("canonical_behavior") or event.get("behavior"))
    raw_co = event.get("cooccurring_canonical_behaviors") or event.get("cooccurring_behaviors") or ()
    co_can = normalize_dual_labels(behavior, raw_co, strict=False)
    co_suffix = (
        f"（+{'+'.join(DISPLAY_NAMES_ZH.get(c, c) for c in co_can)}）"
        if co_can
        else ""
    )
    role_names = ROLE_NAMES_ZH.get(behavior)
    if (
        role_names
        and _safe_int(event.get("actor_id")) >= 0
        and _safe_int(event.get("target_id")) >= 0
    ):
        return f"{role_names['actor']}{co_suffix} {_summary_ids(event)}"
    return f"{DISPLAY_NAMES_ZH.get(behavior, behavior or '未判定')}{co_suffix} {_summary_ids(event)}"


def _truncate(text: str, max_chars: int = 56) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def build_panel_lines(
    display_events: Sequence[Mapping[str, Any]],
    layer: str,
    empty_event_text: str | None = None,
) -> list[str]:
    """Return at most two compact Chinese lines for the top-left status tag."""

    first = f"行为层级：{CATEGORY_NAMES_ZH.get(layer, layer)}"
    if layer == "mixed":
        first += "（按参与ID分别显示）"
    if display_events:
        second = "；".join(event_summary(event) for event in display_events[:5])
        if len(display_events) > 5:
            second += f"；另有 {len(display_events) - 5} 项"
        return [first, _truncate(second)]
    return [first, empty_event_text or "当前帧无已判定行为事件，目标仅追踪"]


@lru_cache(maxsize=8)
def resolve_font_path(font_path: Path | None = None) -> Path | None:
    candidates = []
    if font_path is not None:
        candidates.append(Path(font_path))
    configured = os.environ.get("MOUSE_BEHAVIOR_FONT_PATH", "").strip()
    if configured:
        candidates.append(Path(configured))
    candidates.extend(
        [
            Path(r"C:\Windows\Fonts\msyh.ttc"),
            Path(r"C:\Windows\Fonts\simhei.ttf"),
            Path(r"C:\Windows\Fonts\simsun.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        ]
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


@lru_cache(maxsize=32)
def load_font(font_path: Path | None, font_size: int):
    resolved = resolve_font_path(font_path)
    if resolved is None:
        return ImageFont.load_default()
    return ImageFont.truetype(str(resolved), size=max(int(font_size), 10))


def font_size_for_frame(width: int, height: int) -> int:
    return max(12, min(24, int(round(min(width, height) / 80))))


def sidebar_width_for_frame(width: int, height: int) -> int:
    """Return a readable right-panel width without shrinking source imagery."""

    del height  # Kept in the signature so callers can use frame dimensions.
    panel_width = max(420, min(560, int(round(int(width) * 0.24))))
    return panel_width if panel_width % 2 == 0 else panel_width + 1


def _rgb_from_bgr(color_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    return int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0])


def draw_text_overlay(
    frame: np.ndarray,
    box_labels: Sequence[BoxLabel],
    panel_lines: Sequence[str],
    font: Any,
) -> np.ndarray:
    """Draw Chinese text with Pillow while preserving the OpenCV frame API."""

    height, width = frame.shape[:2]
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    underlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    underlay_draw = ImageDraw.Draw(underlay)
    draw = ImageDraw.Draw(image)
    padding = 5
    header_bottom = 0
    if panel_lines:
        text_boxes = [
            draw.textbbox((0, 0), line, font=font, stroke_width=1) for line in panel_lines
        ]
        panel_width = min(
            max(width - 16, 1),
            max((box[2] - box[0] for box in text_boxes), default=0) + padding * 2,
        )
        line_height = max((box[3] - box[1] for box in text_boxes), default=font.size) + 4
        panel_height = line_height * len(panel_lines) + padding * 2
        underlay_draw.rectangle(
            (8, 8, min(width - 8, 8 + panel_width), min(height - 8, 8 + panel_height)),
            fill=(0, 0, 0, 145),
        )
        image = Image.alpha_composite(image, underlay)
        draw = ImageDraw.Draw(image)

        for index, line in enumerate(panel_lines):
            draw.text(
                (8 + padding, 8 + padding + index * line_height),
                line,
                font=font,
                fill=(255, 255, 255, 255),
                stroke_width=1,
                stroke_fill=(0, 0, 0, 255),
            )

        header_bottom = 8 + panel_height
    for item in box_labels:
        x1, y1, x2, y2 = item.bbox
        bounds = draw.textbbox((0, 0), item.text, font=font, stroke_width=1)
        text_width = bounds[2] - bounds[0]
        text_height = bounds[3] - bounds[1]
        x = max(2, min(width - text_width - padding * 2 - 2, x1))
        y = y1 - text_height - padding * 2 - 2
        if y < header_bottom + 2:
            y = y2 + 2
        if y + text_height + padding * 2 > height - 2:
            y = max(2, y1 - text_height - padding * 2 - 2)
        draw.rectangle(
            (x, y, x + text_width + padding * 2, y + text_height + padding * 2),
            fill=(0, 0, 0, 175),
        )
        draw.text(
            (x + padding, y + padding),
            item.text,
            font=font,
            fill=(*_rgb_from_bgr(item.color_bgr), 255),
            stroke_width=1,
            stroke_fill=(0, 0, 0, 255),
        )

    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _split_overlay_text(text: str) -> tuple[str, str]:
    identifier, separator, behavior = str(text).partition("｜")
    if not separator:
        return str(text), ""
    return identifier, behavior


def draw_behavior_sidebar(
    frame: np.ndarray,
    *,
    frame_index: int,
    total_frames: int,
    fps: float,
    active_event_count: int,
    display_events: Sequence[Mapping[str, Any]],
    display_layer: str,
    mouse_overlays: Mapping[int, MouseOverlay],
    valid_ids: Iterable[int],
    font: Any | None = None,
    header_font: Any | None = None,
    small_font: Any | None = None,
    panel_width: int | None = None,
    focus_behavior: str | None = None,
    focus_active: bool = False,
    empty_event_text: str | None = None,
) -> np.ndarray:
    """Append a separate ID-to-behavior panel to the right of ``frame``.

    The source image is kept at its original size. All persistent status text
    is drawn in this new panel so it cannot cover cage pixels or keypoints.
    """

    height, width = frame.shape[:2]
    sidebar_width = int(panel_width or sidebar_width_for_frame(width, height))
    base_size = font_size_for_frame(width, height)
    body_font = font or load_font(None, max(base_size, 14))
    title_font = header_font or load_font(None, max(base_size + 4, 18))
    detail_font = small_font or load_font(None, max(base_size - 1, 12))
    body_size = int(getattr(body_font, "size", max(base_size, 14)))
    title_size = int(getattr(title_font, "size", max(base_size + 4, 18)))
    detail_size = int(getattr(detail_font, "size", max(base_size - 1, 12)))

    panel = Image.new("RGB", (sidebar_width, height), (25, 22, 20))
    draw = ImageDraw.Draw(panel)
    padding = max(12, int(round(sidebar_width * 0.035)))

    normalized_focus = normalize_focus_behavior(focus_behavior)
    title = "小鼠 ID 与当前行为"
    if normalized_focus:
        title = f"{title}｜重点：{focus_behavior_name_zh(normalized_focus)}"
    draw.text(
        (padding, 14),
        _truncate(title, 31),
        font=title_font,
        fill=(245, 245, 245),
    )
    safe_fps = float(fps) if np.isfinite(fps) and fps > 0 else 1.0
    ids = tuple(sorted({int(value) for value in valid_ids if int(value) >= 0}))
    if display_events and ids:
        visible_events, visible_layer = filter_top_layer_display_events(
            display_events,
            ids,
            focus_behavior=normalized_focus,
        )
        shown_event_count = min(int(active_event_count), len(visible_events))
    else:
        visible_events = list(display_events)
        visible_layer = display_layer
        shown_event_count = int(active_event_count)
    progress = (
        f"帧 {int(frame_index) + 1}/{max(int(total_frames), 1)}  "
        f"时间 {int(frame_index) / safe_fps:.2f}秒  事件 {shown_event_count}"
    )
    draw.text(
        (padding, 14 + title_size + 5),
        progress,
        font=detail_font,
        fill=(220, 220, 220),
    )
    focus_status_height = 0
    if normalized_focus:
        focus_status = "当前证据" if bool(focus_active) else "当前帧无证据，保留重点关注"
        focus_y = 14 + title_size + detail_size + 11
        draw.text(
            (padding, focus_y),
            _truncate(f"重点行为状态：{focus_status}", 27),
            font=detail_font,
            fill=(255, 190, 80) if not focus_active else (100, 235, 145),
        )
        focus_status_height = detail_size + 5
    summary_lines = build_panel_lines(visible_events, visible_layer, empty_event_text)
    summary_y = 14 + title_size + detail_size + 15 + focus_status_height
    for index, line in enumerate(summary_lines[:2]):
        draw.text(
            (padding, summary_y + index * (detail_size + 4)),
            _truncate(line, 44),
            font=detail_font,
            fill=(210, 210, 210),
        )

    row_top = summary_y + 2 * (detail_size + 4) + 12
    row_height = max(38, int(round(body_size * 2.35)))
    max_rows = max((height - row_top - 8) // row_height, 0)
    if len(ids) > max_rows and max_rows > 0:
        ids = ids[:max_rows]

    for row_index, mouse_id in enumerate(ids):
        overlay = mouse_overlays.get(
            mouse_id,
            MouseOverlay(
                text=format_mouse_id(mouse_id),
                color_bgr=UNKNOWN_BEHAVIOR_COLOR_BGR,
                priority=(0, 0.0),
            ),
        )
        y1 = row_top + row_index * row_height
        y2 = y1 + row_height - 5
        active = overlay.priority[0] > 0
        background = (56, 45, 40) if active else (33, 30, 28)
        draw.rounded_rectangle((8, y1, sidebar_width - 8, y2), radius=3, fill=background)
        draw.rectangle((8, y1, 14, y2), fill=_rgb_from_bgr(overlay.color_bgr))
        identifier, behavior = _split_overlay_text(overlay.text)
        text_y = y1 + max(2, (row_height - body_size) // 2 - 1)
        draw.text(
            (20, text_y),
            identifier,
            font=body_font,
            fill=_rgb_from_bgr(overlay.color_bgr),
        )
        max_behavior_chars = max((sidebar_width - 125) // max(detail_size, 1), 1)
        draw.text(
            (105, text_y),
            _truncate(behavior or "未判定", max_behavior_chars),
            font=detail_font,
            fill=(245, 245, 245),
        )

    if not ids:
        draw.text(
            (padding, row_top),
            "当前帧未检测到有效小鼠",
            font=body_font,
            fill=(220, 220, 220),
        )

    panel_bgr = cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
    return np.concatenate((frame, panel_bgr), axis=1)


__all__ = [
    "BoxLabel",
    "MouseOverlay",
    "build_mouse_overlays",
    "build_panel_lines",
    "canonical_behavior",
    "draw_behavior_sidebar",
    "draw_text_overlay",
    "event_category",
    "event_summary",
    "filter_top_layer_display_events",
    "focus_behavior_name_zh",
    "font_size_for_frame",
    "format_mouse_id",
    "load_font",
    "normalize_focus_behavior",
    "normalize_contact_events",
    "pair_ids",
    "resolve_event_for_frame",
    "sidebar_width_for_frame",
    "select_display_events",
]
