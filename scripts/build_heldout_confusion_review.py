#!/usr/bin/env python3
"""Build curated error-display JSON for held-out Together->Contact and Static->Rearing/Grooming clips."""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from _bootstrap import REPO_ROOT  # noqa: F401
from mouse_behavior.visualization.behavior_error_site import LABELS

DEFAULT_REPORT = (
    REPO_ROOT
    / "outputs"
    / "topdown_hierarchy_eval_20261209"
    / "scope_abc_validation"
    / "heldout_report.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "outputs"
    / "heldout_confusion_review_20261214"
    / "confusion_review_report.json"
)

TARGET_TOGETHER_PREDS = frozenset({"Snout-head_contact", "Snout-rear_contact"})
TARGET_STATIC_PREDS = frozenset({"Rearing", "Grooming"})


def _rewrite_clip_for_review(row: dict[str, Any]) -> dict[str, Any]:
    """Copy one held-out record and normalize error-site display fields without modifying source clips."""
    item = copy.deepcopy(row)
    behavior = str(item.get("behavior") or "")
    pred = str(item.get("hier_entity_exact_behavior") or "")
    pred_zh = LABELS.get(pred, pred)

    # ReviewStore.load() accepts dataset in {"A", "B", "C"}; marking these curated
    # held-out review clips as "C" puts the viewer into default_cohort="union",
    # default_status="all" without mutating any read-only F:\ source files.
    item["dataset"] = "C"
    item["in_union_b_priority"] = True

    if behavior == "Static":
        orig_primary = str(item.get("primary_predicted_behavior") or "")
        orig_primary_text = (
            f"通过 ({LABELS.get(orig_primary, orig_primary)})"
            if item.get("primary_correct")
            else f"未通过 ({LABELS.get(orig_primary, orig_primary) if orig_primary else '无输出'})"
        )
        item["failure_reason_zh"] = (
            f"目标鼠标注为静止 (Static)，但 15 类层级个体规则判定为 {pred_zh} ({pred})；"
            f"二分类运动专项原判定：{orig_primary_text}。"
        )
        item["primary_correct"] = False
        item["primary_predicted_behavior"] = pred
        item["pf_target_correct"] = False
        item["pf_target_predicted_behavior"] = pred
        item["failure_category"] = "misclassified"
    elif behavior == "Together":
        item["primary_correct"] = False
        item["primary_predicted_behavior"] = pred
        item["failure_category"] = "misclassified"
        if not str(item.get("failure_reason_zh") or "").strip():
            item["failure_reason_zh"] = (
                f"目标对标注为一起/共处 (Together)，但规则判定为 {pred_zh} ({pred})。"
            )
    return item


def build_confusion_review(report_path: Path, output_path: Path) -> dict[str, Any]:
    """Filter Together->Contact and Static->Rearing/Grooming clips and write the review report JSON."""
    raw = json.loads(report_path.read_text(encoding="utf-8-sig"))
    clips = raw.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"Expected 'clips' list in {report_path}")

    curated: list[dict[str, Any]] = []
    for row in clips:
        behavior = row.get("behavior")
        hier_pred = row.get("hier_entity_exact_behavior")
        if (behavior == "Together" and hier_pred in TARGET_TOGETHER_PREDS) or (
            behavior == "Static" and hier_pred in TARGET_STATIC_PREDS
        ):
            curated.append(_rewrite_clip_for_review(row))

    curated.sort(
        key=lambda r: (
            0 if r.get("behavior") == "Together" else 1,
            str(r.get("primary_predicted_behavior") or ""),
            str(r.get("clip_id") or ""),
        )
    )

    payload = {
        "schema_version": "reconciled_behavior_evaluation_v1",
        "generated_at_epoch_s": raw.get("generated_at_epoch_s"),
        "provenance": dict(raw.get("provenance") or {}),
        "clips": curated,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    counts = Counter(
        (str(r.get("behavior")), str(r.get("primary_predicted_behavior")))
        for r in curated
    )
    return {
        "output": str(output_path),
        "total_clips": len(curated),
        "breakdown": {f"{b} -> {p}": n for (b, p), n in sorted(counts.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    summary = build_confusion_review(args.report, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
