"""Shared pose and ethogram constants for the lightweight pipeline."""

from __future__ import annotations

from mouse_behavior.behavior.hierarchy_schema import (
    ALL_HIERARCHY_CANONICAL_BEHAVIORS,
    INTRA_LAYER_PRIORITY_RANK,
)

PROJECT_NAME = "mouse-behavior-lightweight-inference"

SOCIAL_BEHAVIORS = (
    "together",
    "approach",
    # [SUSPENDED-STEP3 2026-10-04] Following/Avoiding 暂停（用户决策），保留待恢复
    # "following",
    "chase",
    # [SUSPENDED-STEP3 2026-10-04] Following/Avoiding 暂停（用户决策），保留待恢复
    # "avoidance",
    "attack",
    "nose_head_contact",
    "nose_tail_contact",
)
GROUP_BEHAVIORS = (
    "huddle",
    "social_clustering",
    "group_locomotion",
    "dispersal",
    "isolation",
)
INDIVIDUAL_BEHAVIORS = ("moving", "stationary", "grooming", "rearing")
EXTENDED_BEHAVIORS = SOCIAL_BEHAVIORS + GROUP_BEHAVIORS + INDIVIDUAL_BEHAVIORS
BEHAVIOR_LAYERS = {
    "individual": INDIVIDUAL_BEHAVIORS,
    "social": SOCIAL_BEHAVIORS,
    "group": GROUP_BEHAVIORS,
}
BEHAVIOR_LAYER_ORDER = ("individual", "social", "group")
# Authoritative intra-layer display priority derived from hierarchy_schema.py
# (higher score = higher priority within its layer).
# Group: Huddling > Social clustering > Dispersal > Group locomotion > Isolation
# Social: Attack > Chasing > Snout-head_contact > Snout-rear_contact > Approach > Together
# Individual: Grooming > Rearing > Moving > Static
BEHAVIOR_DISPLAY_PRIORITY = {
    **{
        beh: 100 - INTRA_LAYER_PRIORITY_RANK[beh] * 10
        for beh in ALL_HIERARCHY_CANONICAL_BEHAVIORS
    },
    "locomotion": 100 - INTRA_LAYER_PRIORITY_RANK["moving"] * 10,
    "nose_head": 100 - INTRA_LAYER_PRIORITY_RANK["nose_head_contact"] * 10,
    "nose_tail": 100 - INTRA_LAYER_PRIORITY_RANK["nose_tail_contact"] * 10,
}
BEHAVIOR_NAMES_ZH = {
    "together": "一起",
    "approach": "接近",
    # [SUSPENDED-STEP3 2026-10-04] Following/Avoiding 暂停（用户决策），保留待恢复
    # "following": "跟随",
    "chase": "追逐",
    # [SUSPENDED-STEP3 2026-10-04] Following/Avoiding 暂停（用户决策），保留待恢复
    # "avoidance": "回避",
    "attack": "攻击",
    "nose_head_contact": "鼻头接触",
    "nose_tail_contact": "鼻尾接触",
    "huddle": "扎堆",
    "social_clustering": "社会聚集",
    "group_locomotion": "群体同步运动",
    "dispersal": "群体分散",
    "isolation": "孤立",
    # [STEP4 2026-10-04] 个体层合并：Walking+Running -> Locomotion（用户决策/文档）
    "moving": "移动",
    "locomotion": "移动",
    "stationary": "静止",
    "grooming": "理毛",
    "rearing": "站立攀爬",
}

KP_NOSE = 0
KP_LEFT_EAR = 1
KP_RIGHT_EAR = 2
KP_NECK = 3
KP_LEFT_HIP = 4
KP_RIGHT_HIP = 5
KP_TAIL = 6
KEYPOINTS = 7

SKELETON_EDGES = (
    (KP_NOSE, KP_LEFT_EAR),
    (KP_NOSE, KP_RIGHT_EAR),
    (KP_LEFT_EAR, KP_NECK),
    (KP_RIGHT_EAR, KP_NECK),
    (KP_NECK, KP_LEFT_HIP),
    (KP_NECK, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_TAIL),
    (KP_RIGHT_HIP, KP_TAIL),
)

__all__ = [
    "PROJECT_NAME",
    "SOCIAL_BEHAVIORS",
    "GROUP_BEHAVIORS",
    "INDIVIDUAL_BEHAVIORS",
    "EXTENDED_BEHAVIORS",
    "BEHAVIOR_LAYERS",
    "BEHAVIOR_LAYER_ORDER",
    "BEHAVIOR_DISPLAY_PRIORITY",
    "BEHAVIOR_NAMES_ZH",
    "KP_NOSE",
    "KP_LEFT_EAR",
    "KP_RIGHT_EAR",
    "KP_NECK",
    "KP_LEFT_HIP",
    "KP_RIGHT_HIP",
    "KP_TAIL",
    "KEYPOINTS",
    "SKELETON_EDGES",
]
