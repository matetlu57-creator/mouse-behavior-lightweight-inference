#!/usr/bin/env python3
"""Unzip an exported Mouse Behavior dataset ZIP and clean overlapping detection boxes in tracks.json.

Cleaning rule (target-aware, clip-consistent NMS):
- Preserves raw ZIP untouched; writes cleaned 4-file clip packages into --output-dir.
- Computes per-clip track frequency & mean keypoint confidence so tie-breaking is stable across frames
  (preventing frame-to-frame track_id flickering when confidences are tied, e.g., conf=0.0).
- Priority order for keeping detections when overlapping:
    1. Annotated target mouse (track_id in annotation.mouse_ids)
    2. Higher detection_confidence (rounded to 1e-3)
    3. Higher clip-wide appearance frame count
    4. Higher mean keypoint confidence
    5. Smaller track_id (deterministic tie-breaker)
- Overlap thresholds:
    * Non-target vs any: IoU >= --iou-threshold (default 0.55) OR containment >= --containment-threshold (default 0.85)
    * Target vs target (both in annotation.mouse_ids): IoU >= --target-iou-threshold (default 0.85) only,
      so real Huddling/Together/Attack multi-mouse pairs are never accidentally dropped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _box_iou_and_containment(a: list[float], b: list[float]) -> tuple[float, float]:
    x1 = a[0] if a[0] > b[0] else b[0]
    y1 = a[1] if a[1] > b[1] else b[1]
    x2 = a[2] if a[2] < b[2] else b[2]
    y2 = a[3] if a[3] < b[3] else b[3]
    iw = x2 - x1
    ih = y2 - y1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0, 0.0
    inter = iw * ih
    aa = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = aa + ab - inter
    iou = inter / union if union > 1e-6 else 0.0
    min_area = aa if aa < ab else ab
    containment = inter / min_area if min_area > 1e-6 else 0.0
    return iou, containment


def clean_tracks_frames(
    frames: list[dict[str, Any]],
    target_mouse_ids: set[int],
    *,
    iou_threshold: float = 0.55,
    containment_threshold: float = 0.85,
    target_iou_threshold: float = 0.85,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    frame_counts: Counter[int] = Counter()
    kp_conf_sum: defaultdict[int, float] = defaultdict(float)
    kp_conf_cnt: Counter[int] = Counter()

    for fr in frames:
        for det in fr.get("detections") or ():
            tid = det.get("track_id")
            if tid is None:
                continue
            tid_i = int(tid)
            frame_counts[tid_i] += 1
            kps = det.get("keypoints") or ()
            for kp in kps:
                if isinstance(kp, (list, tuple)) and len(kp) >= 3:
                    kp_conf_sum[tid_i] += float(kp[2])
                    kp_conf_cnt[tid_i] += 1

    mean_kp = {
        tid: (kp_conf_sum[tid] / kp_conf_cnt[tid]) if kp_conf_cnt[tid] > 0 else 0.0
        for tid in frame_counts
    }

    total_before = 0
    total_after = 0
    frames_modified = 0
    cleaned_frames: list[dict[str, Any]] = []

    for fr in frames:
        dets = fr.get("detections") or []
        total_before += len(dets)
        if len(dets) <= 1:
            total_after += len(dets)
            cleaned_frames.append(fr)
            continue

        def _rank(d: dict[str, Any]) -> tuple[int, float, int, float, int]:
            tid_i = int(d.get("track_id", 10**9))
            conf = round(float(d.get("detection_confidence") or 0.0), 3)
            return (
                1 if tid_i in target_mouse_ids else 0,
                conf,
                frame_counts[tid_i],
                mean_kp.get(tid_i, 0.0),
                -tid_i,
            )

        ordered = sorted(dets, key=_rank, reverse=True)
        kept: list[dict[str, Any]] = []
        kept_boxes: list[list[float]] = []
        kept_tids: list[int] = []

        for d in ordered:
            box = d.get("box")
            tid_i = int(d.get("track_id", -1))
            if not isinstance(box, list) or len(box) != 4:
                kept.append(d)
                kept_boxes.append([0.0, 0.0, 0.0, 0.0])
                kept_tids.append(tid_i)
                continue

            is_target_d = tid_i in target_mouse_ids
            suppressed = False
            for k_box, k_tid in zip(kept_boxes, kept_tids):
                iou, cont = _box_iou_and_containment(box, k_box)
                if is_target_d and (k_tid in target_mouse_ids):
                    if iou >= target_iou_threshold:
                        suppressed = True
                        break
                else:
                    if iou >= iou_threshold or cont >= containment_threshold:
                        suppressed = True
                        break
            if not suppressed:
                kept.append(d)
                kept_boxes.append(box)
                kept_tids.append(tid_i)

        if len(kept) != len(dets):
            frames_modified += 1
        kept.sort(key=lambda d: int(d.get("track_id", 10**9)))
        total_after += len(kept)
        new_fr = dict(fr)
        new_fr["detections"] = kept
        cleaned_frames.append(new_fr)

    stats = {
        "detections_before": total_before,
        "detections_after": total_after,
        "detections_removed": total_before - total_after,
        "frames_total": len(frames),
        "frames_modified": frames_modified,
    }
    return cleaned_frames, stats


def unzip_and_clean(
    zip_path: Path,
    output_dir: Path,
    *,
    iou_threshold: float = 0.55,
    containment_threshold: float = 0.85,
    target_iou_threshold: float = 0.85,
) -> dict[str, Any]:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    clip_files: dict[str, dict[str, str]] = defaultdict(dict)
    with zipfile.ZipFile(zip_path, "r") as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            if len(parts) < 3:
                continue
            clip_key = f"{parts[0]}/{parts[1]}"
            clip_files[clip_key][parts[-1]] = info.filename

        total_clips = len(clip_files)
        print(f"Found {total_clips} clips in {zip_path}", flush=True)

        agg = Counter()
        per_behavior: dict[str, Counter[str]] = defaultdict(Counter)

        for idx, (clip_key, files_map) in enumerate(sorted(clip_files.items()), 1):
            behavior, clip_id = clip_key.split("/", 1)
            dest_dir = output_dir / behavior / clip_id
            dest_dir.mkdir(parents=True, exist_ok=True)

            # 1. Read & write annotation.json
            target_ids: set[int] = set()
            if "annotation.json" in files_map:
                ann_bytes = z.read(files_map["annotation.json"])
                (dest_dir / "annotation.json").write_bytes(ann_bytes)
                try:
                    ann_obj = json.loads(ann_bytes.decode("utf-8"))
                    for mid in ann_obj.get("mouse_ids") or ():
                        if isinstance(mid, int):
                            target_ids.add(mid)
                except Exception:
                    pass

            # 2. Copy metadata.json
            if "metadata.json" in files_map:
                (dest_dir / "metadata.json").write_bytes(z.read(files_map["metadata.json"]))

            # 3. Stream copy clip.mp4
            if "clip.mp4" in files_map:
                mp4_dest = dest_dir / "clip.mp4"
                with z.open(files_map["clip.mp4"], "r") as src_f, mp4_dest.open("wb") as dst_f:
                    while True:
                        chunk = src_f.read(1024 * 1024)
                        if not chunk:
                            break
                        dst_f.write(chunk)

            # 4. Clean & write tracks.json
            if "tracks.json" in files_map:
                raw_tracks = json.loads(z.read(files_map["tracks.json"]).decode("utf-8"))
                cleaned_tracks, st = clean_tracks_frames(
                    raw_tracks,
                    target_ids,
                    iou_threshold=iou_threshold,
                    containment_threshold=containment_threshold,
                    target_iou_threshold=target_iou_threshold,
                )
                (dest_dir / "tracks.json").write_text(
                    json.dumps(cleaned_tracks, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
                for k, v in st.items():
                    agg[k] += v
                    per_behavior[behavior][k] += v
                if st["detections_removed"] > 0:
                    agg["clips_modified"] += 1
                    per_behavior[behavior]["clips_modified"] += 1
                per_behavior[behavior]["clips_total"] += 1

            if idx % 500 == 0 or idx == total_clips:
                elapsed = time.time() - t0
                print(
                    f"[{idx}/{total_clips}] elapsed={elapsed:.1f}s | "
                    f"clips_modified={agg['clips_modified']} | "
                    f"removed={agg['detections_removed']}/{agg['detections_before']}",
                    flush=True,
                )

    report = {
        "source_zip": str(zip_path),
        "output_dir": str(output_dir),
        "thresholds": {
            "iou_threshold": iou_threshold,
            "containment_threshold": containment_threshold,
            "target_iou_threshold": target_iou_threshold,
        },
        "total_clips": total_clips,
        "clips_modified": agg["clips_modified"],
        "frames_total": agg["frames_total"],
        "frames_modified": agg["frames_modified"],
        "detections_before": agg["detections_before"],
        "detections_after": agg["detections_after"],
        "detections_removed": agg["detections_removed"],
        "removal_ratio": round(agg["detections_removed"] / max(1, agg["detections_before"]), 4),
        "elapsed_sec": round(time.time() - t0, 2),
        "per_behavior": {b: dict(c) for b, c in sorted(per_behavior.items())},
    }
    report_path = output_dir / "cleaning_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Cleaning report saved to {report_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", dest="zip_path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.55)
    parser.add_argument("--containment-threshold", type=float, default=0.85)
    parser.add_argument("--target-iou-threshold", type=float, default=0.85)
    args = parser.parse_args()
    unzip_and_clean(
        args.zip_path,
        args.output_dir,
        iou_threshold=args.iou_threshold,
        containment_threshold=args.containment_threshold,
        target_iou_threshold=args.target_iou_threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
