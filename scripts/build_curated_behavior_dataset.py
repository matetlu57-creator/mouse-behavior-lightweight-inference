#!/usr/bin/env python3
"""Build a verified, zero-overlap curated dataset from reviewed and cropped clips."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import shutil
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from _bootstrap import REPO_ROOT  # noqa: F401
from mouse_behavior.behavior.hierarchy_schema import (
    TOGETHER_CONTACT_DUAL_BEHAVIORS,
    are_social_behaviors_cooccurring_allowed,
    canonicalize_hierarchy_behavior,
    classify_social_dual_state,
    normalize_dual_labels,
)
from mouse_behavior.behavior.segment_clipping_common import normalize_behavior_key
from mouse_behavior.evaluation.segment_export import _sha256, _write_json
from mouse_behavior.visualization.mouse_clip_review_store import (
    MouseClipReviewStore,
    validate_output_dir_separate,
)

LOGGER = logging.getLogger(__name__)
CURATED_SCHEMA_VERSION = "curated_behavior_dataset_v1"
REQUIRED_PACKAGE_FILES = ("clip.mp4", "annotation.json", "metadata.json", "tracks.json")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_session_id_maps(source_dir: Path) -> dict[str, dict[int, str]]:
    maps: dict[str, dict[int, str]] = {}
    for session_dir in sorted(source_dir.iterdir(), key=lambda p: p.name.lower()):
        if not session_dir.is_dir():
            continue
        binding_path = session_dir / "input_binding.json"
        if not binding_path.is_file():
            continue
        binding = _read_json(binding_path)
        raw_map = binding.get("track_id_to_animal_id") if isinstance(binding, Mapping) else None
        if isinstance(raw_map, Mapping):
            parsed: dict[int, str] = {}
            for k, v in raw_map.items():
                if isinstance(v, str) and v.strip():
                    try:
                        parsed[int(k)] = v.strip()
                    except (TypeError, ValueError):
                        continue
            maps[session_dir.name] = parsed
    return maps


def _map_mouse_ids_to_animal_ids(mouse_ids: Sequence[int], id_map: Mapping[int, str]) -> list[str]:
    result: list[str] = []
    for mid in mouse_ids:
        aid = id_map.get(int(mid))
        if aid:
            result.append(aid)
    return result


def _load_clip_track_id_map(tracks_path: Path | None) -> dict[int, str]:
    """Build a fallback ``{track_id: animal_id}`` map from a clip's local ``tracks.json``."""
    if tracks_path is None or not tracks_path.is_file():
        return {}
    id_map: dict[int, str] = {}
    try:
        frames = _read_json(tracks_path)
    except Exception:
        return {}
    if not isinstance(frames, list):
        return {}
    for frame_row in frames:
        if not isinstance(frame_row, Mapping):
            continue
        for det in frame_row.get("detections", ()):
            if not isinstance(det, Mapping):
                continue
            tid = det.get("track_id")
            aid = det.get("animal_id")
            if isinstance(tid, int) and not isinstance(tid, bool) and isinstance(aid, str) and aid.strip():
                id_map.setdefault(tid, aid.strip())
    return id_map


def _resolve_collection_dir(workspace_dir: Path, entry: Mapping[str, Any]) -> Path:
    candidates: list[Path] = []
    raw_out = entry.get("output_dir")
    if isinstance(raw_out, str) and raw_out.strip():
        candidates.append(Path(raw_out.strip()))
    raw_rel = entry.get("rel_dir")
    if isinstance(raw_rel, str) and raw_rel.strip():
        candidates.append(workspace_dir / "collected_clips" / raw_rel.strip())
    export_id = str(entry.get("export_id") or "").strip()
    beh = str(entry.get("behavior") or "").strip()
    if export_id and beh:
        candidates.append(workspace_dir / "collected_clips" / beh / export_id)
    for cand in candidates:
        if cand.is_dir() and (cand / "clip.mp4").is_file():
            return cand
    raise FileNotFoundError(
        f"missing collected clip directory for export_id={export_id!r}; tried {[str(c) for c in candidates]}"
    )


def _extract_source_half_open(
    src_ann: Mapping[str, Any],
    fallback_frame_count: int,
) -> tuple[int, int]:
    boundary = src_ann.get("boundary")
    if isinstance(boundary, Mapping):
        half_open = boundary.get("source_event_half_open")
        if (
            isinstance(half_open, Mapping)
            and isinstance(half_open.get("start"), int)
            and isinstance(half_open.get("end"), int)
        ):
            return int(half_open["start"]), int(half_open["end"])
    fr = src_ann.get("frame_range")
    if isinstance(fr, Mapping) and isinstance(fr.get("start"), int) and isinstance(fr.get("end"), int):
        return int(fr["start"]), int(fr["end"]) + 1
    return 0, int(fallback_frame_count)


def _normalize_actor_target_consistency(ann: dict[str, Any], id_map: Mapping[int, str]) -> None:
    mids = {int(m) for m in ann.get("mouse_ids", ()) if isinstance(m, int)}
    actor_id = ann.get("actor_id", -1)
    target_id = ann.get("target_id", -1)
    if not isinstance(actor_id, int) or actor_id < 0 or actor_id not in mids:
        ann["actor_id"] = -1
        ann["actor_animal_id"] = None
    elif not ann.get("actor_animal_id"):
        ann["actor_animal_id"] = id_map.get(actor_id)

    if not isinstance(target_id, int) or target_id < 0 or target_id not in mids:
        ann["target_id"] = -1
        ann["target_animal_id"] = None
    elif not ann.get("target_animal_id"):
        ann["target_animal_id"] = id_map.get(target_id)


def _prepare_output_dir(output_dir: Path, *, overwrite: bool) -> Path:
    resolved = output_dir.resolve()
    if resolved.exists():
        if not resolved.is_dir():
            raise NotADirectoryError(f"output_dir is not a directory: {resolved}")
        if any(resolved.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"refusing to overwrite non-empty output_dir without --overwrite: {resolved}"
                )
            shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def build_curated_dataset(
    source_dir: Path,
    workspace_dir: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Combine human-approved reviews and deduplicated cropped clips into a clean dataset."""
    src_resolved, ws_resolved = validate_output_dir_separate(source_dir, workspace_dir)
    validate_output_dir_separate(src_resolved, output_dir)
    validate_output_dir_separate(ws_resolved, output_dir)
    out_resolved = _prepare_output_dir(output_dir, overwrite=overwrite)

    store = MouseClipReviewStore(src_resolved, ws_resolved)
    records = store.scan_catalog(force=True)
    reviews_doc = store.load_reviews()
    collections_doc = store.load_collections()
    reviews_map = reviews_doc.get("reviews", {})
    collections_list = collections_doc.get("collections", [])
    session_id_maps = _load_session_id_maps(src_resolved)

    # Deduplicate multiple crops for the same parent clip_uid by keeping the latest created_at.
    crops_by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for col in collections_list:
        parent_uid = str(col.get("clip_uid") or "")
        if parent_uid not in records:
            raise KeyError(f"collection references unknown parent clip_uid: {parent_uid}")
        crops_by_parent[parent_uid].append(dict(col))

    selected_crops: dict[str, dict[str, Any]] = {}
    superseded_duplicate_crops: list[dict[str, Any]] = []
    for parent_uid, items in crops_by_parent.items():
        ordered = sorted(
            items,
            key=lambda it: (str(it.get("created_at") or ""), str(it.get("export_id") or "")),
        )
        selected_crops[parent_uid] = ordered[-1]
        for old in ordered[:-1]:
            superseded_duplicate_crops.append(
                {
                    "parent_clip_uid": parent_uid,
                    "superseded_export_id": old.get("export_id"),
                    "superseded_created_at": old.get("created_at"),
                    "kept_export_id": ordered[-1].get("export_id"),
                }
            )

    # Gather final items: all unique latest crops + directly passed reviews not already cropped.
    superseded_pass_by_crop: list[dict[str, Any]] = []
    excluded_fail_uids: list[str] = []
    excluded_pending_only_uids: list[str] = []
    excluded_unreviewed_uids: list[str] = []

    work_items: list[dict[str, Any]] = []
    for parent_uid, col in selected_crops.items():
        rev = reviews_map.get(parent_uid)
        if isinstance(rev, Mapping) and rev.get("status") == "pass":
            superseded_pass_by_crop.append(
                {
                    "clip_uid": parent_uid,
                    "kept_export_id": col.get("export_id"),
                    "reason": "manual_crop_replaces_parent_full_clip",
                }
            )
        work_items.append(
            {
                "curation_source": "manual_crop_auto_pass",
                "clip_uid": parent_uid,
                "record": records[parent_uid],
                "collection": col,
                "review": rev if isinstance(rev, Mapping) else None,
            }
        )

    for clip_uid, rec in records.items():
        if clip_uid in selected_crops:
            continue
        rev = reviews_map.get(clip_uid)
        if not isinstance(rev, Mapping):
            excluded_unreviewed_uids.append(clip_uid)
            continue
        status = str(rev.get("status") or "pending")
        if status == "pass":
            work_items.append(
                {
                    "curation_source": "review_pass",
                    "clip_uid": clip_uid,
                    "record": rec,
                    "collection": None,
                    "review": rev,
                }
            )
        elif status == "fail":
            excluded_fail_uids.append(clip_uid)
        else:
            excluded_pending_only_uids.append(clip_uid)

    used_curated_ids: set[str] = set()
    prepared_entries: list[dict[str, Any]] = []

    for item in work_items:
        rec = item["record"]
        parent_uid = item["clip_uid"]
        curation_source = item["curation_source"]
        session_name = str(rec.get("session_name") or "")
        id_map = session_id_maps.get(session_name) or _load_clip_track_id_map(rec.get("tracks_path"))

        src_ann = _read_json(rec["annotation_path"]) if rec.get("annotation_path") else {}
        src_meta = _read_json(rec["metadata_path"]) if rec.get("metadata_path") else {}
        parent_s, parent_e = _extract_source_half_open(src_ann, int(rec.get("frame_count") or 0))
        orig_mouse_ids = [int(m) for m in src_ann.get("mouse_ids", rec.get("target_mouse_ids", ())) if isinstance(m, int)]
        orig_animal_ids = [
            str(a) for a in src_ann.get("animal_ids", rec.get("target_animal_ids", ())) if isinstance(a, str)
        ] or _map_mouse_ids_to_animal_ids(orig_mouse_ids, id_map)

        if curation_source == "review_pass":
            rev = item["review"]
            src_clip_dir = Path(rec["clip_dir"])
            for req in REQUIRED_PACKAGE_FILES:
                if not (src_clip_dir / req).is_file():
                    raise FileNotFoundError(f"missing source package file {src_clip_dir / req}")

            orig_behavior = str(src_ann.get("behavior") or rec["behavior"])
            corr_behavior = str(rev.get("corrected_behavior") or "").strip()
            final_behavior = corr_behavior or orig_behavior
            behavior_modified = bool(corr_behavior and corr_behavior != orig_behavior)

            corr_mouse_raw = rev.get("corrected_mouse_ids")
            if isinstance(corr_mouse_raw, list) and corr_mouse_raw:
                final_mouse_ids = [int(m) for m in corr_mouse_raw if isinstance(m, int)]
                corr_animal_raw = rev.get("corrected_animal_ids")
                if isinstance(corr_animal_raw, list) and len(corr_animal_raw) == len(final_mouse_ids):
                    final_animal_ids = [str(a) for a in corr_animal_raw]
                else:
                    final_animal_ids = _map_mouse_ids_to_animal_ids(final_mouse_ids, id_map)
            else:
                final_mouse_ids = list(orig_mouse_ids)
                final_animal_ids = list(orig_animal_ids)

            id_modified = sorted(final_mouse_ids) != sorted(orig_mouse_ids)
            source_start, source_end = parent_s, parent_e
            clip_frame_count = int(rec.get("frame_count") or (source_end - source_start))
            fps = float(rec.get("fps") or 30.0)
            duration_s = float(rec.get("duration_s") or round(clip_frame_count / fps, 6))
            width = int(rec.get("width") or 0)
            height = int(rec.get("height") or 0)

            base_id = str(rec["clip_id"])
            if base_id in used_curated_ids:
                base_id = f"{session_name}__{base_id}" if session_name else f"{base_id}_{len(used_curated_ids)}"
            used_curated_ids.add(base_id)

            new_ann = copy.deepcopy(src_ann)
            new_ann["event_id"] = base_id
            new_ann["behavior"] = final_behavior
            new_ann["canonical_behavior"] = normalize_behavior_key(final_behavior) or final_behavior.lower()
            if behavior_modified:
                new_ann["original_behavior"] = orig_behavior
            new_ann["mouse_ids"] = final_mouse_ids
            new_ann["animal_ids"] = final_animal_ids
            new_ann["identity_semantics"] = src_ann.get("identity_semantics") or "ntrack_sam_rfid_animal_id"
            if id_modified:
                new_ann["original_mouse_ids"] = orig_mouse_ids
                new_ann["original_animal_ids"] = orig_animal_ids
            _normalize_actor_target_consistency(new_ann, id_map)
            new_ann["confidence"] = "human_verified"
            new_ann["screening_status"] = "human_verified"
            new_ann["review_status"] = "pass"
            new_ann["requires_review"] = False
            new_ann["curation_source"] = curation_source
            new_ann["source_session"] = session_name
            new_ann["source_clip_uid"] = parent_uid
            new_ann["id_modified"] = id_modified
            new_ann["behavior_modified"] = behavior_modified
            new_ann["review_tags"] = list(rev.get("tags") or [])
            new_ann["review_note"] = str(rev.get("note") or "")
            dual_info = None
            dual_source = "inherited"
            if canonicalize_hierarchy_behavior(final_behavior) in TOGETHER_CONTACT_DUAL_BEHAVIORS:
                if isinstance(rev.get("cooccurring_behaviors"), list):
                    raw_co = rev["cooccurring_behaviors"]
                    dual_source = "human_review"
                else:
                    raw_co = (
                        src_ann.get("cooccurring_canonical_behaviors")
                        or src_ann.get("cooccurring_behaviors")
                        or []
                    )
                co_can = normalize_dual_labels(final_behavior, raw_co, strict=False)
                dual_info = classify_social_dual_state(final_behavior, co_can)
                if dual_info is not None:
                    new_ann.update(dual_info)
                    new_ann["dual_label_source"] = dual_source

            new_meta = copy.deepcopy(src_meta)
            src_video_copy = src_clip_dir / "clip.mp4"
            src_tracks_copy = src_clip_dir / "tracks.json"
        else:
            col = item["collection"]
            col_dir = _resolve_collection_dir(ws_resolved, col)
            for req in REQUIRED_PACKAGE_FILES:
                if not (col_dir / req).is_file():
                    raise FileNotFoundError(f"missing collected package file {col_dir / req}")

            col_ann = _read_json(col_dir / "annotation.json")
            col_meta = _read_json(col_dir / "metadata.json")
            orig_behavior = str(src_ann.get("behavior") or rec["behavior"])
            final_behavior = str(col.get("behavior") or col_ann.get("behavior") or orig_behavior).strip()
            behavior_modified = final_behavior != orig_behavior

            col_mids = [int(m) for m in col_ann.get("mouse_ids", col.get("mouse_ids", ())) if isinstance(m, int)]
            col_aids = [
                str(a) for a in col_ann.get("animal_ids", ()) if isinstance(a, str) and a.strip()
            ] or _map_mouse_ids_to_animal_ids(col_mids, id_map)
            final_mouse_ids = col_mids
            final_animal_ids = col_aids
            id_modified = sorted(final_mouse_ids) != sorted(orig_mouse_ids)

            crop_s = int(col.get("clip_start_frame", col.get("start_frame", 0)))
            crop_e = int(col.get("clip_end_frame", col.get("end_frame", 0)))
            source_start = parent_s + crop_s
            source_end = parent_s + crop_e
            clip_frame_count = int(col.get("frame_count") or (crop_e - crop_s))
            fps = float(col.get("fps") or rec.get("fps") or 30.0)
            duration_s = float(col.get("duration_s") or round(clip_frame_count / fps, 6))
            col_ver = col.get("verification") if isinstance(col.get("verification"), Mapping) else {}
            width = int(col_ver.get("width") or rec.get("width") or 0)
            height = int(col_ver.get("height") or rec.get("height") or 0)

            base_id = f"{rec['clip_id']}__f{crop_s:06d}_{crop_e:06d}"
            if base_id in used_curated_ids:
                base_id = f"{session_name}__{base_id}" if session_name else f"{base_id}_{len(used_curated_ids)}"
            used_curated_ids.add(base_id)

            new_ann = copy.deepcopy(col_ann)
            new_ann["event_id"] = base_id
            new_ann["behavior"] = final_behavior
            new_ann["canonical_behavior"] = normalize_behavior_key(final_behavior) or final_behavior.lower()
            if behavior_modified:
                new_ann["original_behavior"] = orig_behavior
            new_ann["mouse_ids"] = final_mouse_ids
            new_ann["animal_ids"] = final_animal_ids
            new_ann["identity_semantics"] = src_ann.get("identity_semantics") or "ntrack_sam_rfid_animal_id"
            new_ann.setdefault("actor_id", src_ann.get("actor_id", -1))
            new_ann.setdefault("target_id", src_ann.get("target_id", -1))
            if id_modified:
                new_ann["original_mouse_ids"] = orig_mouse_ids
                new_ann["original_animal_ids"] = orig_animal_ids
            _normalize_actor_target_consistency(new_ann, id_map)
            new_ann["boundary"] = {
                "boundary_schema_version": "1.0",
                "coordinate_system": "source_video_half_open_frames",
                "source_event_half_open": {"start": source_start, "end": source_end},
                "playback_crop_half_open": {"start": source_start, "end": source_end},
                "event_offset_in_playback_half_open": {"start": 0, "end": clip_frame_count},
                "event_frame_count": clip_frame_count,
                "playback_frame_count": clip_frame_count,
                "fps": fps,
            }
            new_ann["confidence"] = "human_verified"
            new_ann["screening_status"] = "human_verified"
            new_ann["review_status"] = "pass"
            new_ann["requires_review"] = False
            new_ann["curation_source"] = curation_source
            new_ann["source_session"] = session_name
            new_ann["source_clip_uid"] = parent_uid
            new_ann["id_modified"] = id_modified
            new_ann["behavior_modified"] = behavior_modified
            dual_info = None
            if canonicalize_hierarchy_behavior(final_behavior) in TOGETHER_CONTACT_DUAL_BEHAVIORS:
                if isinstance(col.get("cooccurring_behaviors"), list):
                    raw_co = col["cooccurring_behaviors"]
                    dual_source = str(col_ann.get("dual_label_source") or "human_review")
                elif isinstance(col_ann.get("cooccurring_canonical_behaviors"), list):
                    raw_co = col_ann["cooccurring_canonical_behaviors"]
                    dual_source = str(col_ann.get("dual_label_source") or "human_review")
                elif isinstance(col_ann.get("cooccurring_behaviors"), list):
                    raw_co = col_ann["cooccurring_behaviors"]
                    dual_source = str(col_ann.get("dual_label_source") or "human_review")
                else:
                    raw_co = (
                        src_ann.get("cooccurring_canonical_behaviors")
                        or src_ann.get("cooccurring_behaviors")
                        or []
                    )
                    dual_source = "inherited"
                co_can = normalize_dual_labels(final_behavior, raw_co, strict=False)
                dual_info = classify_social_dual_state(final_behavior, co_can)
                if dual_info is not None:
                    new_ann.update(dual_info)
                    new_ann["dual_label_source"] = dual_source

            new_meta = copy.deepcopy(col_meta)
            src_video_copy = col_dir / "clip.mp4"
            src_tracks_copy = col_dir / "tracks.json"

        new_meta["curation"] = {
            "schema_version": CURATED_SCHEMA_VERSION,
            "review_status": "pass",
            "curation_source": curation_source,
            "source_session": session_name,
            "source_clip_uid": parent_uid,
            "source_clip_id": rec["clip_id"],
            "source_frame_half_open": {"start": source_start, "end": source_end},
            "id_modified": id_modified,
            "behavior_modified": behavior_modified,
        }

        prepared_entries.append(
            {
                "clip_id": base_id,
                "behavior": final_behavior,
                "canonical_behavior": new_ann["canonical_behavior"],
                "session_name": session_name,
                "source_start": source_start,
                "source_end": source_end,
                "frame_count": clip_frame_count,
                "fps": fps,
                "duration_s": duration_s,
                "width": width,
                "height": height,
                "mouse_ids": final_mouse_ids,
                "animal_ids": final_animal_ids,
                "curation_source": curation_source,
                "source_clip_uid": parent_uid,
                "id_modified": id_modified,
                "behavior_modified": behavior_modified,
                "social_dual_state": dual_info["social_dual_state"] if dual_info else None,
                "cooccurring_behaviors": dual_info["cooccurring_behaviors"] if dual_info else [],
                "src_video_copy": src_video_copy,
                "src_tracks_copy": src_tracks_copy,
                "annotation_doc": new_ann,
                "metadata_doc": new_meta,
            }
        )

    # Verify zero unauthorized temporal overlaps per source session before writing outputs.
    # Authorized Together <-> Snout-head/rear_contact overlaps on the exact same pair are counted.
    authorized_together_contact_overlaps = 0
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in prepared_entries:
        by_session[entry["session_name"]].append(entry)
    for sess, sess_entries in by_session.items():
        sess_entries.sort(key=lambda e: (e["source_start"], e["source_end"], e["clip_id"]))
        for i in range(len(sess_entries)):
            prev = sess_entries[i]
            for j in range(i + 1, len(sess_entries)):
                curr = sess_entries[j]
                if curr["source_start"] >= prev["source_end"]:
                    break
                if (
                    sorted(prev["mouse_ids"]) == sorted(curr["mouse_ids"])
                    and are_social_behaviors_cooccurring_allowed(
                        prev["canonical_behavior"], curr["canonical_behavior"]
                    )
                ):
                    authorized_together_contact_overlaps += 1
                    continue
                raise AssertionError(
                    f"curated temporal overlap in {sess}: "
                    f"{prev['clip_id']} [{prev['source_start']}, {prev['source_end']}) vs "
                    f"{curr['clip_id']} [{curr['source_start']}, {curr['source_end']})"
                )

    prepared_entries.sort(key=lambda e: (e["session_name"], e["source_start"], e["source_end"], e["clip_id"]))
    clips_root = out_resolved / "clips"
    manifest_rows: list[dict[str, Any]] = []

    for entry in prepared_entries:
        target_dir = clips_root / entry["behavior"] / entry["clip_id"]
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(entry["src_video_copy"], target_dir / "clip.mp4")
        shutil.copy2(entry["src_tracks_copy"], target_dir / "tracks.json")
        _write_json(target_dir / "annotation.json", entry["annotation_doc"])
        _write_json(target_dir / "metadata.json", entry["metadata_doc"])

        sha_map = {name: _sha256(target_dir / name) for name in REQUIRED_PACKAGE_FILES}
        manifest_rows.append(
            {
                "clip_id": entry["clip_id"],
                "path": str(target_dir),
                "video_path": str(target_dir / "clip.mp4"),
                "behavior": entry["behavior"],
                "canonical_behavior": entry["canonical_behavior"],
                "session_name": entry["session_name"],
                "source_clip_uid": entry["source_clip_uid"],
                "curation_source": entry["curation_source"],
                "review_status": "pass",
                "mouse_ids": entry["mouse_ids"],
                "animal_ids": entry["animal_ids"],
                "id_modified": entry["id_modified"],
                "behavior_modified": entry["behavior_modified"],
                "social_dual_state": entry["social_dual_state"],
                "cooccurring_behaviors": entry["cooccurring_behaviors"],
                "start_frame": entry["source_start"],
                "end_frame": entry["source_end"],
                "frame_count": entry["frame_count"],
                "fps": entry["fps"],
                "duration_s": entry["duration_s"],
                "width": entry["width"],
                "height": entry["height"],
                "sha256": sha_map,
            }
        )

    counts_by_behavior = dict(sorted(Counter(r["behavior"] for r in manifest_rows).items()))
    counts_by_social_dual_state = dict(
        sorted(Counter(r["social_dual_state"] for r in manifest_rows if r.get("social_dual_state")).items())
    )
    counts_by_session = dict(sorted(Counter(r["session_name"] for r in manifest_rows).items()))
    counts_by_curation_source = dict(sorted(Counter(r["curation_source"] for r in manifest_rows).items()))
    review_id_modified_count = sum(
        1 for r in manifest_rows if r["curation_source"] == "review_pass" and r["id_modified"]
    )
    crop_id_modified_count = sum(
        1 for r in manifest_rows if r["curation_source"] == "manual_crop_auto_pass" and r["id_modified"]
    )
    behavior_modified_count = sum(1 for r in manifest_rows if r["behavior_modified"])

    manifest_doc = {
        "schema_version": CURATED_SCHEMA_VERSION,
        "source_dir": str(src_resolved),
        "workspace_dir": str(ws_resolved),
        "clip_count": len(manifest_rows),
        "counts_by_behavior": counts_by_behavior,
        "counts_by_social_dual_state": counts_by_social_dual_state,
        "counts_by_session": counts_by_session,
        "counts_by_curation_source": counts_by_curation_source,
        "authorized_together_contact_overlaps": authorized_together_contact_overlaps,
        "zero_overlap_verified": True,
        "clips": manifest_rows,
    }
    _write_json(out_resolved / "manifest.json", manifest_doc)

    csv_path = out_resolved / "manifest.csv"
    fieldnames = [
        "clip_id",
        "behavior",
        "canonical_behavior",
        "social_dual_state",
        "cooccurring_behaviors",
        "session_name",
        "curation_source",
        "review_status",
        "mouse_ids",
        "animal_ids",
        "id_modified",
        "behavior_modified",
        "start_frame",
        "end_frame",
        "frame_count",
        "fps",
        "duration_s",
        "path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(
                {
                    **{
                        k: row[k]
                        for k in fieldnames
                        if k not in ("mouse_ids", "animal_ids", "cooccurring_behaviors")
                    },
                    "mouse_ids": json.dumps(row["mouse_ids"]),
                    "animal_ids": json.dumps(row["animal_ids"]),
                    "cooccurring_behaviors": json.dumps(row["cooccurring_behaviors"]),
                }
            )

    summary = {
        "schema_version": CURATED_SCHEMA_VERSION,
        "status": "complete",
        "source_dir": str(src_resolved),
        "workspace_dir": str(ws_resolved),
        "output_dir": str(out_resolved),
        "source_total_clips": len(records),
        "curated_total_clips": len(manifest_rows),
        "counts_by_behavior": counts_by_behavior,
        "counts_by_social_dual_state": counts_by_social_dual_state,
        "counts_by_session": counts_by_session,
        "counts_by_curation_source": counts_by_curation_source,
        "authorized_together_contact_overlaps": authorized_together_contact_overlaps,
        "review_id_modified_count": review_id_modified_count,
        "crop_id_modified_count": crop_id_modified_count,
        "behavior_modified_count": behavior_modified_count,
        "superseded_duplicate_crops": superseded_duplicate_crops,
        "superseded_pass_by_crop": superseded_pass_by_crop,
        "excluded_fail_count": len(excluded_fail_uids),
        "excluded_pending_only_uids": sorted(excluded_pending_only_uids),
        "excluded_unreviewed_uids": sorted(excluded_unreviewed_uids),
        "zero_overlap_verified": True,
    }
    _write_json(out_resolved / "dataset_summary.json", summary)
    return summary


def merge_curated_into_heuristic_dataset(
    curated_dir: Path,
    target_dataset_dir: Path,
    *,
    merge_label: str = "ntrack_sam_20261125_round2",
) -> dict[str, Any]:
    """Additively copy curated 4-file clip packages into ``target_dataset_dir`` with zero overwrites."""
    curated_resolved = curated_dir.resolve()
    target_resolved = target_dataset_dir.resolve()
    if curated_resolved == target_resolved:
        raise ValueError("curated_dir and target_dataset_dir must be distinct")
    if not curated_resolved.is_dir():
        raise FileNotFoundError(f"curated_dir does not exist: {curated_resolved}")
    if not target_resolved.is_dir():
        raise FileNotFoundError(f"target_dataset_dir does not exist: {target_resolved}")

    manifest_path = curated_resolved / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing curated manifest.json: {manifest_path}")
    manifest_doc = _read_json(manifest_path)
    clips = manifest_doc.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"curated manifest.json has invalid clips list: {manifest_path}")

    # Pre-check zero destination collisions before touching any target file.
    collisions: list[str] = []
    copy_plan: list[tuple[dict[str, Any], Path, Path]] = []
    for row in clips:
        beh = str(row["behavior"])
        cid = str(row["clip_id"])
        src_clip_dir = Path(str(row["path"]))
        if not src_clip_dir.is_dir():
            src_clip_dir = curated_resolved / "clips" / beh / cid
        for fname in REQUIRED_PACKAGE_FILES:
            if not (src_clip_dir / fname).is_file():
                raise FileNotFoundError(f"missing curated file before merge: {src_clip_dir / fname}")
        dest_dir = target_resolved / beh / cid
        if dest_dir.exists() or dest_dir.is_symlink():
            collisions.append(str(dest_dir))
        copy_plan.append((row, src_clip_dir, dest_dir))

    if collisions:
        raise FileExistsError(
            f"refusing to overwrite {len(collisions)} existing clip(s) in {target_resolved}: {collisions[:5]}"
        )

    before_counts: dict[str, int] = {}
    for entry in sorted(target_resolved.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            before_counts[entry.name] = sum(1 for c in entry.iterdir() if c.is_dir())
    before_total = sum(before_counts.values())

    added_by_behavior: Counter[str] = Counter()
    added_items: list[dict[str, Any]] = []
    sha256_verified_files = 0

    for row, src_clip_dir, dest_dir in copy_plan:
        beh = str(row["behavior"])
        cid = str(row["clip_id"])
        dest_dir.mkdir(parents=True, exist_ok=False)
        expected_sha = row.get("sha256") if isinstance(row.get("sha256"), Mapping) else {}
        for fname in REQUIRED_PACKAGE_FILES:
            src_file = src_clip_dir / fname
            dst_file = dest_dir / fname
            shutil.copy2(src_file, dst_file)
            actual_sha = _sha256(dst_file)
            exp = expected_sha.get(fname)
            if isinstance(exp, str) and exp and actual_sha != exp:
                raise ValueError(f"SHA-256 mismatch copying {dst_file}: {actual_sha} != {exp}")
            sha256_verified_files += 1
        added_by_behavior[beh] += 1
        added_items.append(
            {
                "behavior": beh,
                "clip_id": cid,
                "rel_path": f"{beh}/{cid}",
                "session_name": row.get("session_name"),
                "curation_source": row.get("curation_source"),
                "mouse_ids": row.get("mouse_ids"),
                "animal_ids": row.get("animal_ids"),
                "id_modified": row.get("id_modified"),
                "frame_count": row.get("frame_count"),
            }
        )

    after_counts: dict[str, int] = {}
    for entry in sorted(target_resolved.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            cnt = sum(1 for c in entry.iterdir() if c.is_dir())
            if cnt > 0:
                after_counts[entry.name] = cnt
    after_total = sum(after_counts.values())
    if after_total != before_total + len(copy_plan):
        raise AssertionError(
            f"unexpected post-merge count: {after_total} != {before_total} + {len(copy_plan)}"
        )

    merged_at = datetime.now(timezone.utc).isoformat()
    target_manifest_path = target_resolved / "dataset_manifest.json"
    backup_manifest_path: Path | None = None
    if target_manifest_path.is_file():
        bak_candidate = target_resolved / f"dataset_manifest_before_merge_{merge_label}.json.bak"
        if not bak_candidate.exists():
            shutil.copy2(target_manifest_path, bak_candidate)
        backup_manifest_path = bak_candidate

        target_manifest = _read_json(target_manifest_path)
        totals = target_manifest.setdefault("totals", {})
        if isinstance(totals, dict):
            totals["pre_merge_final_clips"] = int(totals.get("final_clips", before_total))
            totals["merged_added_clips"] = int(totals.get("merged_added_clips", 0)) + len(copy_plan)
            totals["final_clips"] = after_total
            totals["final_non_empty_behaviors"] = len(after_counts)

        per_beh = target_manifest.setdefault("per_behavior", {})
        if isinstance(per_beh, dict):
            for beh_name, added_cnt in sorted(added_by_behavior.items()):
                entry = per_beh.get(beh_name)
                if not isinstance(entry, dict):
                    entry = {"source_total": 0, "final_count": before_counts.get(beh_name, 0)}
                    per_beh[beh_name] = entry
                entry["merged_added"] = int(entry.get("merged_added", 0)) + added_cnt
                entry["final_count"] = after_counts.get(beh_name, 0)

        merge_history = target_manifest.setdefault("merge_history", [])
        if isinstance(merge_history, list):
            merge_history.append(
                {
                    "merge_label": merge_label,
                    "merged_at": merged_at,
                    "curated_source_dir": str(curated_resolved),
                    "before_total_clips": before_total,
                    "added_clip_count": len(copy_plan),
                    "after_total_clips": after_total,
                    "added_by_behavior": dict(sorted(added_by_behavior.items())),
                    "after_counts_by_behavior": after_counts,
                    "sha256_verified_files": sha256_verified_files,
                }
            )
        _write_json(target_manifest_path, target_manifest)

    receipt = {
        "schema_version": "dataset_merge_receipt_v1",
        "merge_label": merge_label,
        "merged_at": merged_at,
        "curated_source_dir": str(curated_resolved),
        "target_dataset_dir": str(target_resolved),
        "backup_manifest_path": str(backup_manifest_path) if backup_manifest_path else None,
        "before_total_clips": before_total,
        "added_clip_count": len(copy_plan),
        "after_total_clips": after_total,
        "before_counts_by_behavior": before_counts,
        "added_by_behavior": dict(sorted(added_by_behavior.items())),
        "after_counts_by_behavior": after_counts,
        "sha256_verified_files": sha256_verified_files,
        "added_clips": added_items,
    }
    _write_json(target_resolved / f"merge_receipt_{merge_label}.json", receipt)
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Reviewed behavior outputs root")
    parser.add_argument("--workspace-dir", type=Path, required=True, help="Review workspace directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Curated output dataset directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite non-empty output directory")
    parser.add_argument("--merge-into", type=Path, default=None, help="Optional heuristic dataset dir to merge into")
    parser.add_argument("--merge-label", default="ntrack_sam_20261125_round2", help="Merge audit label")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = build_curated_dataset(
        args.source_dir,
        args.workspace_dir,
        args.output_dir,
        overwrite=args.overwrite,
    )
    LOGGER.info(
        "Built curated dataset at %s: %d clips (review_pass=%d, manual_crop_auto_pass=%d)",
        summary["output_dir"],
        summary["curated_total_clips"],
        summary["counts_by_curation_source"].get("review_pass", 0),
        summary["counts_by_curation_source"].get("manual_crop_auto_pass", 0),
    )
    if args.merge_into is not None:
        receipt = merge_curated_into_heuristic_dataset(
            args.output_dir,
            args.merge_into,
            merge_label=args.merge_label,
        )
        LOGGER.info(
            "Merged %d clips into %s (%d -> %d total clips)",
            receipt["added_clip_count"],
            receipt["target_dataset_dir"],
            receipt["before_total_clips"],
            receipt["after_total_clips"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
