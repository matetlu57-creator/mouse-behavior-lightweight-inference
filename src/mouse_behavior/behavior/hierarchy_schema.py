"""Single source of truth for the top-down 3-layer mouse behavior hierarchy.

Hierarchy (Top-Down Containment):
  Layer 1 (group)      : Huddling, Social clustering, Dispersal, Group locomotion, Isolation (single-mouse target)
  Layer 2 (social)     : Attack > Chasing > Snout-head_contact > Snout-rear_contact > Approach > Together
  Layer 3 (individual) : Grooming, Rearing, Moving, Static

Rules:
- Intra-layer mutual exclusivity:
  * L1 (group): one mouse belongs to at most 1 group event per frame (strict single-group).
  * L2 (social): one pair belongs to at most 1 social behavior per frame (no dual-label credit).
  * L3 (individual): one mouse belongs to at most 1 individual state per frame.
- Cross-layer top-down containment:
  * L1 events may contain L2 events (mouse_ids subset) and L3 events (member individual states).
  * L2 events may contain L3 events (each participant's individual state).
  * L1 Isolation strictly forbids close-range L2 social events on the same mouse on the same frame.
"""
from __future__ import annotations

import re

LAYER_GROUP = "group"
LAYER_SOCIAL = "social"
LAYER_INDIVIDUAL = "individual"
HIERARCHY_LAYERS: tuple[str, str, str] = (LAYER_GROUP, LAYER_SOCIAL, LAYER_INDIVIDUAL)

# Authoritative intra-layer priority orders (index 0 = highest priority).
GROUP_PRIORITY_ORDER: tuple[str, ...] = (
    "huddle",
    "social_clustering",
    "dispersal",
    "group_locomotion",
    "isolation",
)
# User-approved social priority: Attack > Chasing > Contact > Approach > Together.
SOCIAL_PRIORITY_ORDER: tuple[str, ...] = (
    "attack",
    "chase",
    "nose_head_contact",
    "nose_tail_contact",
    "approach",
    "together",
)
INDIVIDUAL_PRIORITY_ORDER: tuple[str, ...] = (
    "grooming",
    "rearing",
    "moving",
    "stationary",
)

ALL_HIERARCHY_CANONICAL_BEHAVIORS: tuple[str, ...] = (
    *GROUP_PRIORITY_ORDER,
    *SOCIAL_PRIORITY_ORDER,
    *INDIVIDUAL_PRIORITY_ORDER,
)

GROUP_BEHAVIORS: frozenset[str] = frozenset(GROUP_PRIORITY_ORDER)
COLLECTIVE_GROUP_BEHAVIORS: frozenset[str] = frozenset(
    {"huddle", "social_clustering", "dispersal", "group_locomotion"}
)
DYNAMIC_COLLECTIVE_GROUP_BEHAVIORS: frozenset[str] = frozenset(
    {"social_clustering", "dispersal", "group_locomotion"}
)
DYNAMIC_COLLECTIVE_OVER_ISOLATION_MIN_SCORE_RATIO: float = 0.40
SOCIAL_BEHAVIORS: frozenset[str] = frozenset(SOCIAL_PRIORITY_ORDER)
DIRECTED_SOCIAL_BEHAVIORS: frozenset[str] = frozenset(
    {"attack", "chase", "nose_head_contact", "nose_tail_contact", "approach"}
)
INDIVIDUAL_BEHAVIORS: frozenset[str] = frozenset(INDIVIDUAL_PRIORITY_ORDER)
POSTURE_INDIVIDUAL_BEHAVIORS: frozenset[str] = frozenset({"grooming", "rearing"})
BASE_MOTION_INDIVIDUAL_BEHAVIORS: frozenset[str] = frozenset({"moving", "stationary"})

BEHAVIOR_TO_LAYER: dict[str, str] = {
    **{b: LAYER_GROUP for b in GROUP_PRIORITY_ORDER},
    **{b: LAYER_SOCIAL for b in SOCIAL_PRIORITY_ORDER},
    **{b: LAYER_INDIVIDUAL for b in INDIVIDUAL_PRIORITY_ORDER},
}

LAYER_PRIORITY_RANK: dict[str, int] = {
    LAYER_GROUP: 0,
    LAYER_SOCIAL: 1,
    LAYER_INDIVIDUAL: 2,
}

INTRA_LAYER_PRIORITY_RANK: dict[str, int] = {
    **{b: i for i, b in enumerate(GROUP_PRIORITY_ORDER)},
    **{b: i for i, b in enumerate(SOCIAL_PRIORITY_ORDER)},
    **{b: i for i, b in enumerate(INDIVIDUAL_PRIORITY_ORDER)},
}

CANONICAL_TO_DISPLAY_NAME: dict[str, str] = {
    "huddle": "Huddling",
    "social_clustering": "Social clustering",
    "dispersal": "Dispersal",
    "group_locomotion": "Group locomotion",
    "isolation": "Isolation",
    "attack": "Attack",
    "chase": "Chasing",
    "nose_head_contact": "Snout-head_contact",
    "nose_tail_contact": "Snout-rear_contact",
    "approach": "Approach",
    "together": "Together",
    "grooming": "Grooming",
    "rearing": "Rearing",
    "moving": "Moving",
    "stationary": "Static",
}

DIRECTED_ROLE_LABELS: dict[str, tuple[str, str]] = {
    "attack": ("Attacker", "Attacked"),
    "chase": ("Chasing", "Chased"),
    "nose_head_contact": ("Snout_contacting", "Head_contacted"),
    "nose_tail_contact": ("Snout_contacting", "Rear_contacted"),
    "approach": ("Approaching", "Approached"),
}

_ALIAS_MAP: dict[str, str] = {
    "huddle": "huddle",
    "huddling": "huddle",
    "social_clustering": "social_clustering",
    "dispersal": "dispersal",
    "group_locomotion": "group_locomotion",
    "isolation": "isolation",
    "孤立": "isolation",
    "隔离": "isolation",
    "扎堆": "huddle",
    "社会聚集": "social_clustering",
    "群体同步运动": "group_locomotion",
    "群体分散": "dispersal",
    "散开": "dispersal",
    "attack": "attack",
    "攻击": "attack",
    "chase": "chase",
    "chasing": "chase",
    "追逐": "chase",
    "nose_head_contact": "nose_head_contact",
    "nose_head": "nose_head_contact",
    "head_contact": "nose_head_contact",
    "snout_head_contact": "nose_head_contact",
    "鼻头接触": "nose_head_contact",
    "嗅闻头部": "nose_head_contact",
    "nose_tail_contact": "nose_tail_contact",
    "nose_tail": "nose_tail_contact",
    "tail_contact": "nose_tail_contact",
    "snout_rear_contact": "nose_tail_contact",
    "snout_tail_contact": "nose_tail_contact",
    "鼻尾接触": "nose_tail_contact",
    "嗅闻尾部": "nose_tail_contact",
    "approach": "approach",
    "接近": "approach",
    "together": "together",
    "一起": "together",
    "共处": "together",
    "grooming": "grooming",
    "理毛": "grooming",
    "rearing": "rearing",
    "站立": "rearing",
    "站立攀爬": "rearing",
    "爬墙": "rearing",
    "moving": "moving",
    "locomotion": "moving",
    "移动": "moving",
    "stationary": "stationary",
    "static": "stationary",
    "静止": "stationary",
}

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])([A-Z])")


def canonicalize_hierarchy_behavior(label: str | None) -> str:
    """Normalize any canonical, display, clipping, or Chinese behavior name."""
    if not isinstance(label, str):
        return ""
    stripped = label.strip()
    if not stripped:
        return ""
    if stripped in _ALIAS_MAP:
        return _ALIAS_MAP[stripped]
    snake = _CAMEL_RE.sub(r"_\1", stripped).lower().replace("-", "_").replace(" ", "_")
    snake = re.sub(r"_+", "_", snake).strip("_")
    return _ALIAS_MAP.get(snake, snake)


def behavior_layer(label: str | None) -> str | None:
    """Return 'group', 'social', 'individual', or None for unknown behavior."""
    return BEHAVIOR_TO_LAYER.get(canonicalize_hierarchy_behavior(label))


def behavior_entity_type(canonical: str) -> str:
    """Return entity granularity for a canonical behavior."""
    c = canonicalize_hierarchy_behavior(canonical)
    if c == "isolation":
        return "group_singleton"
    if c in COLLECTIVE_GROUP_BEHAVIORS:
        return "group_subset"
    if c in SOCIAL_BEHAVIORS:
        return "pair"
    return "individual"


def layer_display_sort_key(canonical_behavior: str) -> tuple[int, int]:
    """Top-down display sort key: Group (0) -> Social (1) -> Individual (2), then intra-layer priority."""
    c = canonicalize_hierarchy_behavior(canonical_behavior)
    layer = BEHAVIOR_TO_LAYER.get(c)
    if layer is None:
        return (99, 99)
    return (LAYER_PRIORITY_RANK[layer], INTRA_LAYER_PRIORITY_RANK.get(c, 99))
