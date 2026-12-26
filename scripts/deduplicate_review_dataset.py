#!/usr/bin/env python3
"""Non-destructively deduplicate clips within a Mouse Behavior Review dataset and sync reviews/collections ledgers.

Duplicate criterion:
  Same behavior + same source video filename + identical sorted target mouse_ids +
  temporal annotation interval overlap (inter / min(len_a, len_b) >= --min-cov-threshold, default 0.50).

Retention priority within each duplicate cluster:
  1. Review status priority: pass > needs_recrop > fail > pending
  2. Manually cropped/replaced or ID-edited clips
  3. Longer annotation frame span
  4. Deterministic clip_id order

Redundant clips are MOVED (never deleted) into --archive-dir, and backups of reviews.json /
collections_manifest.json are saved before updating ledgers.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STATUS_PRIORITY = {"pass": 4, "needs_recrop": 3, "fail": 2, "pending": 1}


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _temp_overlap_metrics(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float]:
    inter = max(0, min(a["ef"], b["ef"]) - max(a["sf"], b["sf"]) + 1)
    if inter <= 0:
        return 0.0, 0.0
    la = max(1, a["ef"] - a["sf"] + 1)
    lb = max(1, b["ef"] - b["sf"] + 1)
    union = la + lb - inter
    return inter / union, inter / min(la, lb)


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def deduplicate_dataset(
    dataset_dir: Path,
    output_dir: Path,
    archive_dir: Path,
    *,
    min_cov_threshold: float = 0.50,
    dry_run: bool = False,
) -> dict[str, Any]:
    reviews_path = output_dir / "reviews.json"
    collections_path = output_dir / "collections_manifest.json"

    reviews_doc = (
        json.loads(reviews_path.read_text(encoding="utf-8"))
        if reviews_path.is_file()
        else {"schema": "mouse_clip_reviews_v1", "reviews": {}}
    )
    reviews_map: dict[str, Any] = dict(reviews_doc.get("reviews") or {})

    collections_doc = (
        json.loads(collections_path.read_text(encoding="utf-8"))
        if collections_path.is_file()
        else {"schema": "mouse_clip_collections_v1", "collections": []}
    )
    collections_list: list[dict[str, Any]] = list(collections_doc.get("collections") or [])

    clips: list[dict[str, Any]] = []
    for beh_dir in sorted(dataset_dir.iterdir()):
        if not beh_dir.is_dir():
            continue
        beh = beh_dir.name
        for clip_dir in sorted(beh_dir.iterdir()):
            if not clip_dir.is_dir() or not (clip_dir / "clip.mp4").is_file():
                continue
            ann = (
                json.loads((clip_dir / "annotation.json").read_text(encoding="utf-8"))
                if (clip_dir / "annotation.json").is_file()
                else {}
            )
            meta = (
                json.loads((clip_dir / "metadata.json").read_text(encoding="utf-8"))
                if (clip_dir / "metadata.json").is_file()
                else {}
            )
            src = meta.get("source") or {}
            src_vid = str(src.get("video_filename") or "")
            src_ann = src.get("annotation") or src.get("clip") or {}
            sf = src_ann.get("start_frame")
            ef = src_ann.get("end_frame")
            mids = tuple(sorted(int(m) for m in (ann.get("mouse_ids") or []) if isinstance(m, int)))
            uid = f"{beh}__{clip_dir.name}"
            rev = reviews_map.get(uid)
            status = str(rev.get("status", "pending")) if isinstance(rev, dict) else "pending"
            clips.append({
                "uid": uid,
                "behavior": beh,
                "clip_id": clip_dir.name,
                "clip_dir": clip_dir,
                "src_vid": src_vid,
                "sf": int(sf) if sf is not None else None,
                "ef": int(ef) if ef is not None else None,
                "mids": mids,
                "status": status,
                "has_review": rev is not None,
                "edited": ("collection_provenance" in ann) or ("original_mouse_ids" in ann),
                "span": (int(ef) - int(sf) + 1) if (sf is not None and ef is not None) else 0,
            })

    by_group: defaultdict[tuple[str, str, tuple[int, ...]], list[dict[str, Any]]] = defaultdict(list)
    for c in clips:
        if c["src_vid"] and c["sf"] is not None and c["ef"] is not None:
            by_group[(c["behavior"], c["src_vid"], c["mids"])].append(c)

    clusters: list[dict[str, Any]] = []
    archived_uids: set[str] = set()
    archived_by_behavior: Counter[str] = Counter()
    archived_review_statuses: Counter[str] = Counter()

    for key, items in sorted(by_group.items()):
        if len(items) < 2:
            continue
        items = sorted(items, key=lambda x: (x["sf"], x["ef"], x["clip_id"]))
        parent = list(range(len(items)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[j]["sf"] > items[i]["ef"]:
                    break
                _, cov = _temp_overlap_metrics(items[i], items[j])
                if cov >= min_cov_threshold:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        comp: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
        for idx, it in enumerate(items):
            comp[find(idx)].append(it)

        for members in comp.values():
            if len(members) < 2:
                continue
            members_sorted = sorted(
                members,
                key=lambda c: (
                    STATUS_PRIORITY.get(c["status"], 1),
                    1 if c["edited"] else 0,
                    c["span"],
                    # Prefer smaller clip_id deterministically when all else tied
                ),
                reverse=True,
            )
            # Deterministic secondary tie-break by clip_id ascending when primary tuple matches
            best_key = (
                STATUS_PRIORITY.get(members_sorted[0]["status"], 1),
                1 if members_sorted[0]["edited"] else 0,
                members_sorted[0]["span"],
            )
            tied_top = [
                c for c in members_sorted
                if (STATUS_PRIORITY.get(c["status"], 1), 1 if c["edited"] else 0, c["span"]) == best_key
            ]
            keeper = sorted(tied_top, key=lambda c: c["clip_id"])[0]
            to_archive = [c for c in members if c["uid"] != keeper["uid"]]

            for dup in to_archive:
                archived_uids.add(dup["uid"])
                archived_by_behavior[dup["behavior"]] += 1
                if dup["has_review"]:
                    archived_review_statuses[dup["status"]] += 1

            clusters.append({
                "behavior": keeper["behavior"],
                "source_video": keeper["src_vid"],
                "mouse_ids": list(keeper["mids"]),
                "kept": {
                    "uid": keeper["uid"],
                    "clip_id": keeper["clip_id"],
                    "frame_range": [keeper["sf"], keeper["ef"]],
                    "status": keeper["status"],
                    "edited": keeper["edited"],
                },
                "archived": [
                    {
                        "uid": d["uid"],
                        "clip_id": d["clip_id"],
                        "frame_range": [d["sf"], d["ef"]],
                        "status": d["status"],
                        "edited": d["edited"],
                        "review_backup": reviews_map.get(d["uid"]),
                    }
                    for d in to_archive
                ],
            })

    stamp = _utc_stamp()
    moved_count = 0
    if not dry_run and archived_uids:
        archive_dir.mkdir(parents=True, exist_ok=True)
        uid_to_clip = {c["uid"]: c for c in clips}
        for uid in sorted(archived_uids):
            c = uid_to_clip[uid]
            dst_dir = archive_dir / c["behavior"] / c["clip_id"]
            dst_dir.parent.mkdir(parents=True, exist_ok=True)
            if dst_dir.exists():
                dst_dir = archive_dir / c["behavior"] / f"{c['clip_id']}__{stamp}"
            shutil.move(str(c["clip_dir"]), str(dst_dir))
            moved_count += 1

        # Backup and update reviews.json
        if reviews_path.is_file():
            shutil.copy2(reviews_path, output_dir / f"reviews.before_dedup_{stamp}.json.bak")
            new_reviews = {k: v for k, v in reviews_map.items() if k not in archived_uids}
            reviews_doc["reviews"] = new_reviews
            reviews_doc["updated_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_write_json(reviews_path, reviews_doc)

        # Backup and update collections_manifest.json
        if collections_path.is_file():
            shutil.copy2(collections_path, output_dir / f"collections_manifest.before_dedup_{stamp}.json.bak")
            new_cols = [c for c in collections_list if c.get("clip_uid") not in archived_uids]
            collections_doc["collections"] = new_cols
            collections_doc["updated_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_write_json(collections_path, collections_doc)

    remaining_reviews = {k: v for k, v in reviews_map.items() if k not in archived_uids}
    report = {
        "timestamp_utc": stamp,
        "dry_run": dry_run,
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "archive_dir": str(archive_dir),
        "min_cov_threshold": min_cov_threshold,
        "clips_before": len(clips),
        "clips_archived": len(archived_uids),
        "clips_after": len(clips) - len(archived_uids),
        "moved_dirs": moved_count,
        "clusters_count": len(clusters),
        "archived_by_behavior": dict(sorted(archived_by_behavior.items())),
        "reviews_before": len(reviews_map),
        "reviews_archived_by_status": dict(archived_review_statuses),
        "reviews_after": len(remaining_reviews),
        "reviews_after_by_status": dict(Counter(v.get("status") for v in remaining_reviews.values())),
        "reviewed_clusters": [cl for cl in clusters if cl["kept"]["status"] != "pending" or any(a["status"] != "pending" for a in cl["archived"])],
        "clusters": clusters,
    }
    if not dry_run:
        archive_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(archive_dir / "dedup_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--min-cov-threshold", type=float, default=0.50)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rep = deduplicate_dataset(
        args.dataset_dir,
        args.output_dir,
        args.archive_dir,
        min_cov_threshold=args.min_cov_threshold,
        dry_run=args.dry_run,
    )
    summary = {k: v for k, v in rep.items() if k != "clusters"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
