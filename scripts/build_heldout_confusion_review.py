#!/usr/bin/env python3
"""Build curated error-display JSON for held-out validation errors with concrete misclassified behaviors."""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from _bootstrap import REPO_ROOT  # noqa: F401
from mouse_behavior.visualization.behavior_error_site import LABELS

DEFAULT_REPORT = (
    REPO_ROOT
    / "outputs"
    / "topdown_hierarchy_eval_20261209"
    / "eval_report_heuristic_1649_v8_dispersal_option1.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "outputs"
    / "heldout_confusion_review_20261214"
    / "confusion_review_report.json"
)

_PRIORITY_ORDER = {"Together": 0, "Static": 1}


def _display_label(behavior: str) -> str:
    zh = LABELS.get(behavior)
    return f"{zh} ({behavior})" if zh else behavior


def _prepend_detail(prefix: str, existing: str) -> str:
    cleaned = existing.strip()
    return f"{prefix}\n{cleaned}" if cleaned else prefix


def _rewrite_clip_for_review(row: dict[str, Any]) -> dict[str, Any]:
    """Copy one held-out failed record with explicit misclassified behavior & concrete reason text."""
    item = copy.deepcopy(row)
    behavior = str(item.get("behavior") or "")
    hier_pred = str(item.get("hier_entity_exact_behavior") or "").strip() or None
    blind_pred = str(item.get("hier_layer_blind_top1_behavior") or "").strip() or None
    blind_ids = list(item.get("hier_layer_blind_top1_target_ids") or [])
    orig_reason = str(item.get("failure_reason_zh") or "").strip()

    item["dataset"] = "C"
    item["in_union_b_priority"] = True
    item["primary_correct"] = False
    item["pf_target_correct"] = False

    if hier_pred and hier_pred != behavior:
        item["primary_predicted_behavior"] = hier_pred
        item["pf_target_predicted_behavior"] = hier_pred
        item["failure_category"] = "misclassified"
        if behavior == "Static":
            orig_primary = str(row.get("primary_predicted_behavior") or "")
            # Preserve whether the original binary Static check had passed or not before overwriting.
            orig_passed = bool(row.get("primary_correct"))
            orig_primary_text = (
                f"通过 ({_display_label(orig_primary or 'Static')})"
                if orig_passed
                else f"未通过 ({_display_label(orig_primary) if orig_primary else '无输出'})"
            )
            prefix = (
                f"目标鼠标注为 {_display_label('Static')}，但 15 类层级个体规则误识别为 {_display_label(hier_pred)}；"
                f"二分类静止专项原判定：{orig_primary_text}。"
            )
            item["failure_reason_zh"] = _prepend_detail(prefix, orig_reason)
        elif behavior == "Together":
            prefix = (
                f"目标对标注为 {_display_label('Together')}，但 15 类层级社交规则实际误识别为 {_display_label(hier_pred)}。"
            )
            item["failure_reason_zh"] = _prepend_detail(prefix, orig_reason)
        else:
            prefix = f"目标标注为 {_display_label(behavior)}，实际误识别为 {_display_label(hier_pred)}。"
            item["failure_reason_zh"] = orig_reason if _display_label(hier_pred) in orig_reason else _prepend_detail(prefix, orig_reason)
    elif item.get("layer") == "group" and blind_pred == behavior:
        item["primary_predicted_behavior"] = None
        item["pf_target_predicted_behavior"] = None
        item["failure_category"] = "other_ids"
        item["failure_reason_zh"] = _prepend_detail(
            f"群体层已检出 {_display_label(behavior)}，但成员 ID 不完全一致"
            f"（标注目标 ID：{row.get('target_mouse_ids')}，盲测 Top-1 检出 ID：{blind_ids}）。",
            orig_reason,
        )
    elif item.get("layer") == "group" and blind_pred and blind_pred != behavior:
        item["primary_predicted_behavior"] = blind_pred
        item["pf_target_predicted_behavior"] = blind_pred
        item["failure_category"] = "misclassified"
        item["failure_reason_zh"] = _prepend_detail(
            f"目标群标注为 {_display_label(behavior)}，目标集合未成组，"
            f"且群体层盲测 Top-1 误识别为 {_display_label(blind_pred)}（检出 ID：{blind_ids}）。",
            orig_reason,
        )
    else:
        item["primary_predicted_behavior"] = None
        item["pf_target_predicted_behavior"] = None
        item["failure_category"] = "missed"
        item["failure_reason_zh"] = orig_reason or f"目标上未检出 {_display_label(behavior)}（规则未达触发门槛，无输出）。"
    return item


def _compute_full_cohort_stats(clips: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute strict entity-exact Recall/Precision per behavior from the full held-out dataset."""
    per_behavior: dict[str, dict[str, Any]] = {}
    all_behaviors = sorted(
        {str(c.get("behavior") or "") for c in clips}
        | {str(c.get("hier_entity_exact_behavior") or "") for c in clips if c.get("hier_entity_exact_behavior")}
    )
    total_tp = 0
    total_pred = 0
    for beh in all_behaviors:
        if not beh:
            continue
        support = sum(1 for c in clips if c.get("behavior") == beh)
        tp = sum(1 for c in clips if c.get("behavior") == beh and bool(c.get("hier_entity_exact_correct")))
        pred_tot = sum(1 for c in clips if c.get("hier_entity_exact_behavior") == beh)
        total_tp += tp
        total_pred += pred_tot
        per_behavior[beh] = {
            "support": support,
            "primary_accuracy": (tp / support) if support else None,
            "pf_target_recall": (tp / support) if support else None,
            "pf_target_precision": (tp / pred_tot) if pred_tot else None,
        }
    total_clips = len(clips)
    return {
        "C": {
            "summary": {
                "total_clips": total_clips,
                "primary_accuracy": (total_tp / total_clips) if total_clips else None,
                "pf_target_micro_recall": (total_tp / total_clips) if total_clips else None,
                "pf_target_micro_precision": (total_tp / total_pred) if total_pred else None,
            },
            "per_behavior": per_behavior,
        }
    }


def build_confusion_review(
    report_path: Path,
    output_path: Path,
    *,
    include_behaviors: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build curated held-out error-display report covering all failed clips (or filtered behaviors)."""
    raw = json.loads(report_path.read_text(encoding="utf-8-sig"))
    clips = raw.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"Expected 'clips' list in {report_path}")

    allowed = set(include_behaviors) if include_behaviors else None
    curated: list[dict[str, Any]] = []
    for row in clips:
        if row.get("hier_entity_exact_correct"):
            continue
        if allowed is not None and row.get("behavior") not in allowed:
            continue
        curated.append(_rewrite_clip_for_review(row))

    curated.sort(
        key=lambda r: (
            _PRIORITY_ORDER.get(str(r.get("behavior") or ""), 2),
            str(r.get("behavior") or ""),
            str(r.get("failure_category") or ""),
            str(r.get("primary_predicted_behavior") or "zzz"),
            str(r.get("clip_id") or ""),
        )
    )

    payload = {
        "schema_version": "reconciled_behavior_evaluation_v1",
        "generated_at_epoch_s": raw.get("generated_at_epoch_s"),
        "provenance": dict(raw.get("provenance") or {}),
        "cohort_labels": {"C": "F:\\启发式数据集 · 留出验证集 v8 (1,649 段)"},
        "default_cohort": "C",
        "default_status": "failed",
        "default_behavior": "Together",
        "full_cohort_stats": _compute_full_cohort_stats(clips),
        "clips": curated,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    by_behavior: dict[str, dict[str, int]] = {}
    for b in sorted({str(r.get("behavior") or "") for r in curated}):
        sub = [r for r in curated if r.get("behavior") == b]
        c = Counter(
            str(r.get("primary_predicted_behavior"))
            if r.get("primary_predicted_behavior")
            else ("ID不符(行为已检出)" if r.get("failure_category") == "other_ids" else "未检出(无输出)")
            for r in sub
        )
        by_behavior[b] = dict(c.most_common())

    return {
        "output": str(output_path),
        "total_clips": len(curated),
        "breakdown_by_behavior": by_behavior,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--behaviors", nargs="*", default=None)
    args = parser.parse_args()

    summary = build_confusion_review(args.report, args.output, include_behaviors=args.behaviors)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
