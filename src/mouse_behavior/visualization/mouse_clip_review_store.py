"""Read-only dataset store and atomic JSON ledgers for mouse clip review & collection.

Strictly treats ``source_dir`` (e.g. ``F:\\mouse``) as immutable read-only input.
All review decisions and collected clip packages are persisted exclusively under
a separate ``output_dir`` using atomic writes, preserving corrupt ledger files
intact rather than silently overwriting them.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from mouse_behavior.behavior.hierarchy_schema import (
    TOGETHER_CONTACT_DUAL_BEHAVIORS,
    canonicalize_hierarchy_behavior,
    classify_social_dual_state,
    normalize_dual_labels,
)
from mouse_behavior.evaluation.review_transaction import safe_path, write_json

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_DIR = Path("F:/mouse")
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "outputs" / "mouse_clip_review_site"

CATALOG_SCHEMA = "mouse_clip_catalog_v1"
DETAIL_SCHEMA = "mouse_clip_detail_v1"
REVIEWS_SCHEMA = "mouse_clip_reviews_v1"
COLLECTIONS_SCHEMA = "mouse_clip_collections_v1"

VALID_REVIEW_STATUSES = frozenset({"pending", "pass", "fail", "needs_recrop"})

_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_BAD_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_MAX_TRACKS_CACHE_ENTRIES = 8


class CorruptStoreError(RuntimeError):
    """Raised when a persisted JSON ledger exists but is unreadable or schema-invalid."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def sanitize_dir_segment(name: str) -> str:
    """Return a safe single path segment for Windows/POSIX output subdirectories."""
    cleaned = _WINDOWS_BAD_CHARS_RE.sub("_", str(name).strip()).strip(". ")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"invalid directory segment: {name!r}")
    return cleaned


def make_clip_uid(behavior: str, clip_id: str) -> str:
    """Create a deterministic URL-safe clip identifier without spaces or slashes."""
    b_slug = _SLUG_UNSAFE_RE.sub("_", behavior.strip()).strip("_") or "behavior"
    c_slug = _SLUG_UNSAFE_RE.sub("_", clip_id.strip()).strip("_") or "clip"
    return f"{b_slug}__{c_slug}"


def validate_output_dir_separate(source_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    """Ensure ``output_dir`` is neither equal to nor inside ``source_dir``."""
    src_resolved = Path(source_dir).resolve()
    out_resolved = Path(output_dir).resolve()
    if out_resolved == src_resolved or out_resolved.is_relative_to(src_resolved):
        raise ValueError(
            f"output_dir ({out_resolved}) must be strictly outside read-only source_dir ({src_resolved})"
        )
    return src_resolved, out_resolved


def _read_json_readonly(path: Path) -> Any:
    with path.open("rb") as handle:
        raw = handle.read()
    return json.loads(raw.decode("utf-8-sig"))


def _probe_video_header(video_path: Path) -> tuple[float, int, int, int]:
    """Fallback header probe when ``metadata.json`` is missing or incomplete."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return 30.0, 0, 0, 0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        width = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)))
        height = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)))
        frame_count = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)))
        return fps, width, height, frame_count
    finally:
        cap.release()


def _parse_annotation_range(annotation: Mapping[str, Any] | None, frame_count: int) -> list[int] | None:
    if not isinstance(annotation, Mapping):
        return None
    fr = annotation.get("frame_range")
    if not isinstance(fr, Mapping):
        return None
    start = fr.get("start")
    end = fr.get("end")
    if not (_is_strict_int(start) and _is_strict_int(end)):
        return None
    if start < 0 or end < start:
        return None
    if frame_count > 0 and end >= frame_count:
        end = frame_count - 1
    return [int(start), int(end)]


def _parse_target_mouse_ids(annotation: Mapping[str, Any] | None) -> list[int]:
    if not isinstance(annotation, Mapping):
        return []
    raw_ids = annotation.get("mouse_ids")
    if raw_ids is None:
        raw_ids = annotation.get("target_mouse_ids")
    if not isinstance(raw_ids, list):
        return []
    result: list[int] = []
    for item in raw_ids:
        if _is_strict_int(item):
            result.append(int(item))
    return result


def _parse_target_animal_ids(annotation: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(annotation, Mapping):
        return []
    raw_ids = annotation.get("animal_ids")
    if not isinstance(raw_ids, list):
        return []
    return [str(item).strip() for item in raw_ids if isinstance(item, str) and item.strip()]


def _extract_clip_dual_label_info(
    annotation: Mapping[str, Any] | None,
    behavior: str,
) -> dict[str, Any]:
    """Extract normalized Together/contact dual-label metadata from an annotation or manifest item."""
    if canonicalize_hierarchy_behavior(behavior) not in TOGETHER_CONTACT_DUAL_BEHAVIORS:
        return {
            "cooccurring_behaviors": [],
            "social_dual_state": None,
            "dual_label_display_zh": None,
        }
    raw_co: list[str] = []
    if isinstance(annotation, Mapping):
        for key in ("cooccurring_canonical_behaviors", "cooccurring_behaviors", "dual_labels"):
            vals = annotation.get(key)
            if isinstance(vals, list) and vals:
                raw_co = [str(v) for v in vals if isinstance(v, str)]
                break
    co_can = normalize_dual_labels(behavior, raw_co, strict=False)
    info = classify_social_dual_state(behavior, co_can)
    if info is None:
        return {
            "cooccurring_behaviors": [],
            "social_dual_state": None,
            "dual_label_display_zh": None,
        }
    return {
        "cooccurring_behaviors": info["cooccurring_behaviors"],
        "social_dual_state": info["social_dual_state"],
        "dual_label_display_zh": info["dual_label_display_zh"],
    }


class MouseClipReviewStore:
    """Read-only index for ``F:\\mouse`` clips plus writable review/collection ledgers."""

    def __init__(
        self,
        source_dir: Path = DEFAULT_SOURCE_DIR,
        output_dir: Path = DEFAULT_OUTPUT_DIR,
        *,
        allow_in_place: bool = False,
        behaviors: Sequence[str] | None = None,
        clip_uids: Sequence[str] | None = None,
    ) -> None:
        src_resolved, out_resolved = validate_output_dir_separate(source_dir, output_dir)
        self.source_dir = src_resolved
        self.output_dir = out_resolved
        self.allow_in_place = bool(allow_in_place)
        cleaned_behaviors = tuple(str(b).strip() for b in (behaviors or ()) if str(b).strip())
        self.allowed_behaviors: frozenset[str] | None = (
            frozenset(b.lower() for b in cleaned_behaviors) if cleaned_behaviors else None
        )
        cleaned_uids = tuple(str(u).strip() for u in (clip_uids or ()) if str(u).strip())
        self.allowed_clip_uids: frozenset[str] | None = (
            frozenset(cleaned_uids) if cleaned_uids else None
        )
        self.reviews_path = self.output_dir / "reviews.json"
        self.collections_path = self.output_dir / "collections_manifest.json"
        self.collected_clips_dir = self.output_dir / "collected_clips"
        self.replaced_backups_dir = self.output_dir / "replaced_backups"

        self._catalog_lock = threading.RLock()
        self._reviews_lock = threading.RLock()
        self._collections_lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}
        self._catalog_loaded = False
        self._tracks_cache: OrderedDict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = OrderedDict()

    def _allocate_clip_uid(self, folder_behavior: str, raw_clip_id: str, video_path: Path, used_uids: set[str]) -> str:
        base_uid = make_clip_uid(folder_behavior, raw_clip_id)
        clip_uid = base_uid
        if clip_uid in used_uids:
            digest = hashlib.sha1(str(video_path).encode("utf-8")).hexdigest()[:8]
            clip_uid = f"{base_uid}_{digest}"
        used_uids.add(clip_uid)
        return clip_uid

    def _scan_behavior_dir(
        self,
        behavior_dir: Path,
        records: dict[str, dict[str, Any]],
        used_uids: set[str],
        *,
        session_name: str = "",
    ) -> None:
        folder_behavior = behavior_dir.name
        entries = sorted(behavior_dir.iterdir(), key=lambda p: p.name.lower())
        for entry in entries:
            if entry.is_dir():
                video_path = entry / "clip.mp4"
                if not video_path.is_file():
                    continue
                clip_dir = entry
                clip_id = entry.name
                ann_path = clip_dir / "annotation.json"
                meta_path = clip_dir / "metadata.json"
                tracks_path = clip_dir / "tracks.json"
            elif entry.is_file() and entry.suffix.lower() == ".mp4":
                video_path = entry
                clip_dir = behavior_dir
                clip_id = entry.stem
                ann_path = behavior_dir / f"{entry.stem}.annotation.json"
                meta_path = behavior_dir / f"{entry.stem}.metadata.json"
                tracks_path = behavior_dir / f"{entry.stem}.tracks.json"
            else:
                continue

            has_annotation = ann_path.is_file()
            has_metadata = meta_path.is_file()
            has_tracks = tracks_path.is_file()

            annotation: dict[str, Any] | None = None
            if has_annotation:
                try:
                    loaded_ann = _read_json_readonly(ann_path)
                    if isinstance(loaded_ann, dict):
                        annotation = loaded_ann
                except Exception:
                    annotation = None

            metadata: dict[str, Any] | None = None
            if has_metadata:
                try:
                    loaded_meta = _read_json_readonly(meta_path)
                    if isinstance(loaded_meta, dict):
                        metadata = loaded_meta
                except Exception:
                    metadata = None

            clip_meta = metadata.get("clip", {}) if isinstance(metadata, dict) else {}
            fps = clip_meta.get("fps") if isinstance(clip_meta, dict) else None
            width = clip_meta.get("width") if isinstance(clip_meta, dict) else None
            height = clip_meta.get("height") if isinstance(clip_meta, dict) else None
            frame_count = clip_meta.get("frame_count") if isinstance(clip_meta, dict) else None

            valid_meta = (
                isinstance(fps, (int, float))
                and not isinstance(fps, bool)
                and math.isfinite(float(fps))
                and float(fps) > 0
                and _is_strict_int(width)
                and width > 0
                and _is_strict_int(height)
                and height > 0
                and _is_strict_int(frame_count)
                and frame_count > 0
            )
            if valid_meta:
                fps_f = float(fps)
                width_i = int(width)
                height_i = int(height)
                count_i = int(frame_count)
            else:
                fps_f, width_i, height_i, count_i = _probe_video_header(video_path)

            behavior_name = (
                str(annotation.get("behavior")).strip()
                if annotation and isinstance(annotation.get("behavior"), str) and annotation.get("behavior").strip()
                else folder_behavior
            )
            uid_key = f"{session_name}__{clip_id}" if session_name else clip_id
            clip_uid = self._allocate_clip_uid(folder_behavior, uid_key, video_path, used_uids)

            resolved_session = session_name
            if not resolved_session and annotation and isinstance(annotation.get("source_session"), str):
                resolved_session = annotation["source_session"].strip()

            source_info = metadata.get("source", {}) if isinstance(metadata, dict) else {}
            source_video = str(source_info.get("video_filename", "")) if isinstance(source_info, dict) else ""
            if not source_video and resolved_session:
                source_video = resolved_session
            duration_s = round(count_i / fps_f, 4) if fps_f > 0 and count_i > 0 else 0.0

            dual_meta = _extract_clip_dual_label_info(annotation, behavior_name)
            records[clip_uid] = {
                "clip_uid": clip_uid,
                "behavior": behavior_name,
                "folder_behavior": folder_behavior,
                "clip_id": clip_id,
                "session_name": resolved_session,
                "fps": fps_f,
                "width": width_i,
                "height": height_i,
                "frame_count": count_i,
                "duration_s": duration_s,
                "annotation_range": _parse_annotation_range(annotation, count_i),
                "target_mouse_ids": _parse_target_mouse_ids(annotation),
                "target_animal_ids": _parse_target_animal_ids(annotation),
                "cooccurring_behaviors": dual_meta["cooccurring_behaviors"],
                "social_dual_state": dual_meta["social_dual_state"],
                "dual_label_display_zh": dual_meta["dual_label_display_zh"],
                "source_video": source_video,
                "has_tracks": has_tracks,
                "has_annotation": has_annotation,
                "has_metadata": has_metadata,
                "clip_dir": clip_dir,
                "video_path": video_path,
                "annotation_path": ann_path if has_annotation else None,
                "metadata_path": meta_path if has_metadata else None,
                "tracks_path": tracks_path if has_tracks else None,
            }

    def _scan_session_manifest_fast(
        self,
        session_dir: Path,
        records: dict[str, dict[str, Any]],
        used_uids: set[str],
    ) -> bool:
        manifest_path = session_dir / "manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            manifest = _read_json_readonly(manifest_path)
        except Exception:
            return False
        if not isinstance(manifest, dict) or not isinstance(manifest.get("clips"), list):
            return False

        clips_root = session_dir / "clips"
        session_name = session_dir.name
        session_resolved = safe_path(session_dir, [self.source_dir])
        clips_root_resolved: Path | None = None
        if clips_root.is_dir():
            clips_root_resolved = safe_path(clips_root, [self.source_dir])

        # Pre-index existing behavior/clip directories with a single os.scandir pass
        # (does not follow symlinks) to avoid O(N) Path.resolve()/stat syscalls.
        scandir_clips: dict[str, dict[str, Path]] = {}
        clips_root_norm = os.path.normcase(str(clips_root_resolved)) if clips_root_resolved is not None else ""
        session_norm = os.path.normcase(str(session_resolved))
        if clips_root_resolved is not None:
            for b_entry in os.scandir(clips_root_resolved):
                if not b_entry.is_dir(follow_symlinks=False):
                    continue
                sub_map: dict[str, Path] = {}
                for c_entry in os.scandir(b_entry.path):
                    if c_entry.is_dir(follow_symlinks=False):
                        sub_map[os.path.normcase(c_entry.name)] = Path(c_entry.path)
                scandir_clips[os.path.normcase(b_entry.name)] = sub_map

        binding_src: dict[str, Any] = {}
        binding_path = session_dir / "input_binding.json"
        if binding_path.is_file():
            try:
                loaded_binding = _read_json_readonly(binding_path)
                if isinstance(loaded_binding, dict) and isinstance(loaded_binding.get("source_video"), dict):
                    binding_src = loaded_binding["source_video"]
            except Exception:
                binding_src = {}

        default_width = int(binding_src["width"]) if _is_strict_int(binding_src.get("width")) else 0
        default_height = int(binding_src["height"]) if _is_strict_int(binding_src.get("height")) else 0
        default_fps = (
            float(binding_src["fps"])
            if isinstance(binding_src.get("fps"), (int, float))
            and not isinstance(binding_src.get("fps"), bool)
            and math.isfinite(float(binding_src["fps"]))
            and float(binding_src["fps"]) > 0
            else 30.0
        )
        default_source_video = Path(str(binding_src.get("path") or session_name)).name

        for item in manifest["clips"]:
            if not isinstance(item, dict):
                continue
            behavior_name = str(item.get("behavior") or item.get("canonical_behavior") or "").strip()
            clip_id = str(item.get("event_id") or "").strip()
            if not behavior_name or not clip_id:
                continue
            if self.allowed_behaviors is not None and behavior_name.lower() not in self.allowed_behaviors:
                continue

            clip_dir: Path | None = None
            raw_path_str = item.get("path")
            if clips_root_norm and isinstance(raw_path_str, str) and raw_path_str.strip():
                raw_text = raw_path_str.strip()
                raw_norm = os.path.normcase(os.path.normpath(raw_text))
                if not os.path.isabs(raw_text):
                    for base_norm in (session_norm, clips_root_norm):
                        joined = os.path.normcase(os.path.normpath(os.path.join(base_norm, raw_text)))
                        parent_dir, clip_leaf = os.path.split(joined)
                        grand_dir, beh_leaf = os.path.split(parent_dir)
                        if grand_dir == clips_root_norm and beh_leaf in scandir_clips:
                            hit = scandir_clips[beh_leaf].get(clip_leaf)
                            if hit is not None:
                                clip_dir = hit
                                break
                else:
                    parent_dir, clip_leaf = os.path.split(raw_norm)
                    grand_dir, beh_leaf = os.path.split(parent_dir)
                    if grand_dir == clips_root_norm and beh_leaf in scandir_clips:
                        clip_dir = scandir_clips[beh_leaf].get(clip_leaf)

            if clip_dir is None and scandir_clips:
                clip_dir = scandir_clips.get(os.path.normcase(behavior_name), {}).get(os.path.normcase(clip_id))

            sha_map = item.get("sha256") if isinstance(item.get("sha256"), Mapping) else {}
            ver = item.get("verification") if isinstance(item.get("verification"), dict) else {}
            manifest_verified_clip = bool(
                clip_dir is not None
                and isinstance(sha_map.get("clip.mp4"), str)
                and sha_map.get("clip.mp4")
                and _is_strict_int(ver.get("bytes"))
                and int(ver["bytes"]) > 0
            )

            if clip_dir is None:
                candidates: list[Path] = []
                if isinstance(raw_path_str, str) and raw_path_str.strip():
                    raw_p = Path(raw_path_str.strip())
                    if raw_p.is_absolute():
                        candidates.append(raw_p)
                    else:
                        candidates.append(clips_root / raw_p)
                        candidates.append(session_dir / raw_p)
                candidates.append(clips_root / behavior_name / clip_id)

                for cand in candidates:
                    try:
                        resolved = safe_path(cand, [self.source_dir])
                    except Exception:
                        continue
                    if resolved.is_dir() and (resolved / "clip.mp4").is_file():
                        clip_dir = resolved
                        break
                if clip_dir is None:
                    continue
            elif not manifest_verified_clip and not (clip_dir / "clip.mp4").is_file():
                continue

            video_path = clip_dir / "clip.mp4"
            ann_path = clip_dir / "annotation.json"
            meta_path = clip_dir / "metadata.json"
            tracks_path = clip_dir / "tracks.json"
            folder_behavior = clip_dir.parent.name

            raw_fps = ver.get("fps", item.get("fps", default_fps))
            fps_f = (
                float(raw_fps)
                if isinstance(raw_fps, (int, float))
                and not isinstance(raw_fps, bool)
                and math.isfinite(float(raw_fps))
                and float(raw_fps) > 0
                else default_fps
            )
            width_i = int(ver["width"]) if _is_strict_int(ver.get("width")) and ver["width"] > 0 else default_width
            height_i = int(ver["height"]) if _is_strict_int(ver.get("height")) and ver["height"] > 0 else default_height
            raw_count = ver.get("frame_count", item.get("playback_frame_count", item.get("frame_count", 0)))
            count_i = int(raw_count) if _is_strict_int(raw_count) and raw_count > 0 else 0
            if width_i <= 0 or height_i <= 0 or count_i <= 0:
                fps_f, width_i, height_i, count_i = _probe_video_header(video_path)

            ann_range: list[int] | None = None
            offset = item.get("event_offset_in_playback_half_open")
            if isinstance(offset, dict) and _is_strict_int(offset.get("start")) and _is_strict_int(offset.get("end")):
                s_off, e_off = int(offset["start"]), int(offset["end"]) - 1
                if 0 <= s_off <= e_off:
                    if count_i > 0 and e_off >= count_i:
                        e_off = count_i - 1
                    ann_range = [s_off, e_off]
            elif count_i > 0:
                ann_range = [0, count_i - 1]

            target_mouse_ids = [
                int(m) for m in item.get("mouse_ids", []) if _is_strict_int(m)
            ] if isinstance(item.get("mouse_ids"), list) else []
            target_animal_ids = [
                str(a).strip() for a in item.get("animal_ids", []) if isinstance(a, str) and a.strip()
            ] if isinstance(item.get("animal_ids"), list) else []

            clip_uid = self._allocate_clip_uid(folder_behavior, f"{session_name}__{clip_id}", video_path, used_uids)
            duration_s = round(count_i / fps_f, 4) if fps_f > 0 and count_i > 0 else 0.0

            if manifest_verified_clip:
                has_tracks = bool(isinstance(sha_map.get("tracks.json"), str) and sha_map.get("tracks.json"))
                has_annotation = bool(isinstance(sha_map.get("annotation.json"), str) and sha_map.get("annotation.json"))
                has_metadata = bool(isinstance(sha_map.get("metadata.json"), str) and sha_map.get("metadata.json"))
            else:
                has_tracks = tracks_path.is_file()
                has_annotation = ann_path.is_file()
                has_metadata = meta_path.is_file()

            dual_meta = _extract_clip_dual_label_info(item, behavior_name)
            records[clip_uid] = {
                "clip_uid": clip_uid,
                "behavior": behavior_name,
                "folder_behavior": folder_behavior,
                "clip_id": clip_id,
                "session_name": session_name,
                "fps": fps_f,
                "width": width_i,
                "height": height_i,
                "frame_count": count_i,
                "duration_s": duration_s,
                "annotation_range": ann_range,
                "target_mouse_ids": target_mouse_ids,
                "target_animal_ids": target_animal_ids,
                "cooccurring_behaviors": dual_meta["cooccurring_behaviors"],
                "social_dual_state": dual_meta["social_dual_state"],
                "dual_label_display_zh": dual_meta["dual_label_display_zh"],
                "source_video": default_source_video,
                "has_tracks": has_tracks,
                "has_annotation": has_annotation,
                "has_metadata": has_metadata,
                "clip_dir": clip_dir,
                "video_path": video_path,
                "annotation_path": ann_path if has_annotation else None,
                "metadata_path": meta_path if has_metadata else None,
                "tracks_path": tracks_path if has_tracks else None,
            }
        return True

    def scan_catalog(self, *, force: bool = False) -> dict[str, dict[str, Any]]:
        """Scan ``source_dir`` supporting flat behavior folders and multi-session ``clips/`` trees."""
        with self._catalog_lock:
            if self._catalog_loaded and not force:
                return self._records
            if not self.source_dir.is_dir():
                self._records = {}
                self._catalog_loaded = True
                return self._records

            records: dict[str, dict[str, Any]] = {}
            used_uids: set[str] = set()

            root_clips_dir = self.source_dir / "clips"
            if root_clips_dir.is_dir():
                for behavior_dir in sorted(root_clips_dir.iterdir(), key=lambda p: p.name.lower()):
                    if behavior_dir.is_dir() and self._behavior_allowed(behavior_dir.name):
                        self._scan_behavior_dir(behavior_dir, records, used_uids, session_name="")
            else:
                for entry_dir in sorted(self.source_dir.iterdir(), key=lambda p: p.name.lower()):
                    if not entry_dir.is_dir():
                        continue
                    clips_subdir = entry_dir / "clips"
                    if clips_subdir.is_dir():
                        if not self._scan_session_manifest_fast(entry_dir, records, used_uids):
                            for behavior_dir in sorted(clips_subdir.iterdir(), key=lambda p: p.name.lower()):
                                if behavior_dir.is_dir() and self._behavior_allowed(behavior_dir.name):
                                    self._scan_behavior_dir(
                                        behavior_dir,
                                        records,
                                        used_uids,
                                        session_name=entry_dir.name,
                                    )
                    elif self._behavior_allowed(entry_dir.name):
                        self._scan_behavior_dir(entry_dir, records, used_uids, session_name="")

            if self.allowed_clip_uids is not None:
                records = {uid: rec for uid, rec in records.items() if uid in self.allowed_clip_uids}

            self._records = records
            self._catalog_loaded = True
            self._tracks_cache.clear()
            return self._records

    def _behavior_allowed(self, behavior_name: str) -> bool:
        if self.allowed_behaviors is None:
            return True
        return behavior_name.strip().lower() in self.allowed_behaviors

    def ensure_source_exists(self) -> None:
        if not self.source_dir.is_dir():
            raise FileNotFoundError(f"source_dir does not exist: {self.source_dir}")

    def get_record(self, clip_uid: str) -> dict[str, Any]:
        self.ensure_source_exists()
        records = self.scan_catalog()
        if clip_uid not in records:
            raise KeyError(f"unknown clip_uid: {clip_uid}")
        return records[clip_uid]

    def get_catalog(self, *, force_rescan: bool = False) -> dict[str, Any]:
        """Build catalog summary enriched with review status and collection counts."""
        self.ensure_source_exists()
        records = self.scan_catalog(force=force_rescan)

        reviews_map: dict[str, dict[str, Any]] = {}
        try:
            reviews_map = self.load_reviews().get("reviews", {})
        except CorruptStoreError:
            reviews_map = {}

        collection_counts: dict[str, int] = {}
        try:
            for item in self.load_collections().get("collections", []):
                uid = str(item.get("clip_uid", ""))
                if uid:
                    collection_counts[uid] = collection_counts.get(uid, 0) + 1
        except CorruptStoreError:
            collection_counts = {}

        behavior_counts: dict[str, int] = {}
        session_counts: dict[str, int] = {}
        clips: list[dict[str, Any]] = []
        for rec in records.values():
            b_name = rec["behavior"]
            behavior_counts[b_name] = behavior_counts.get(b_name, 0) + 1
            s_name = str(rec.get("session_name") or "")
            if s_name:
                session_counts[s_name] = session_counts.get(s_name, 0) + 1
            rev = reviews_map.get(rec["clip_uid"])
            rev_status = str(rev.get("status", "pending")) if isinstance(rev, dict) else "pending"
            eff_beh = (
                str(rev.get("corrected_behavior")).strip()
                if isinstance(rev, dict) and isinstance(rev.get("corrected_behavior"), str) and rev["corrected_behavior"].strip()
                else b_name
            )
            if isinstance(rev, dict) and isinstance(rev.get("cooccurring_behaviors"), list):
                eff_dual = _extract_clip_dual_label_info({"cooccurring_behaviors": rev["cooccurring_behaviors"]}, eff_beh)
            else:
                eff_dual = _extract_clip_dual_label_info(
                    {"cooccurring_behaviors": rec.get("cooccurring_behaviors", [])}, eff_beh
                )
            clips.append(
                {
                    "clip_uid": rec["clip_uid"],
                    "behavior": b_name,
                    "clip_id": rec["clip_id"],
                    "session_name": s_name,
                    "fps": rec["fps"],
                    "width": rec["width"],
                    "height": rec["height"],
                    "frame_count": rec["frame_count"],
                    "duration_s": rec["duration_s"],
                    "annotation_range": rec["annotation_range"],
                    "target_mouse_ids": rec["target_mouse_ids"],
                    "target_animal_ids": rec.get("target_animal_ids", []),
                    "cooccurring_behaviors": eff_dual["cooccurring_behaviors"],
                    "social_dual_state": eff_dual["social_dual_state"],
                    "dual_label_display_zh": eff_dual["dual_label_display_zh"],
                    "source_video": rec["source_video"],
                    "has_tracks": rec["has_tracks"],
                    "has_annotation": rec["has_annotation"],
                    "has_metadata": rec["has_metadata"],
                    "review_status": rev_status,
                    "collection_count": collection_counts.get(rec["clip_uid"], 0),
                }
            )

        behaviors = [
            {"name": name, "count": count}
            for name, count in sorted(behavior_counts.items(), key=lambda kv: kv[0].lower())
        ]
        sessions = [
            {"name": name, "count": count}
            for name, count in sorted(session_counts.items(), key=lambda kv: kv[0].lower())
        ]
        return {
            "schema": CATALOG_SCHEMA,
            "source_dir": str(self.source_dir),
            "output_dir": str(self.output_dir),
            "total_clips": len(clips),
            "behaviors": behaviors,
            "sessions": sessions,
            "clips": clips,
        }

    def load_tracks_for_clip(self, clip_uid: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Load measured ``tracks.json`` frames and visible-track summary (LRU cached)."""
        rec = self.get_record(clip_uid)
        with self._catalog_lock:
            cached = self._tracks_cache.get(clip_uid)
            if cached is not None:
                self._tracks_cache.move_to_end(clip_uid)
                return cached

        tracks_path: Path | None = rec.get("tracks_path")
        frames: list[dict[str, Any]] = []
        track_stats: dict[int, dict[str, int]] = {}

        if tracks_path is not None and tracks_path.is_file():
            safe_tracks = safe_path(tracks_path, [self.source_dir])
            raw = _read_json_readonly(safe_tracks)
            if not isinstance(raw, list):
                raise ValueError(f"tracks.json is not a frame list: {safe_tracks}")
            fps = rec["fps"] or 30.0
            for item in raw:
                if not isinstance(item, dict):
                    continue
                f_idx = item.get("frame")
                if not _is_strict_int(f_idx) or f_idx < 0:
                    continue
                raw_time = item.get("time")
                t_val = (
                    float(raw_time)
                    if isinstance(raw_time, (int, float))
                    and not isinstance(raw_time, bool)
                    and math.isfinite(float(raw_time))
                    else round(f_idx / fps, 6)
                )
                dets_out: list[dict[str, Any]] = []
                raw_dets = item.get("detections")
                if isinstance(raw_dets, list):
                    for det in raw_dets:
                        if not isinstance(det, dict):
                            continue
                        tid = det.get("track_id")
                        box = det.get("box")
                        if (
                            not _is_strict_int(tid)
                            or not isinstance(box, list)
                            or len(box) != 4
                            or not all(
                                isinstance(v, (int, float))
                                and not isinstance(v, bool)
                                and math.isfinite(float(v))
                                for v in box
                            )
                        ):
                            continue
                        tid_i = int(tid)
                        det_entry: dict[str, Any] = {
                            "track_id": tid_i,
                            "box": [float(v) for v in box],
                        }
                        kpts = det.get("keypoints")
                        if isinstance(kpts, list):
                            det_entry["keypoints"] = kpts
                        det_conf = det.get("detection_confidence")
                        if isinstance(det_conf, (int, float)) and not isinstance(det_conf, bool):
                            det_entry["detection_confidence"] = float(det_conf)
                        if _is_strict_int(det.get("class_id")):
                            det_entry["class_id"] = int(det["class_id"])
                        animal_id = det.get("animal_id")
                        if isinstance(animal_id, str) and animal_id.strip():
                            det_entry["animal_id"] = animal_id.strip()
                        for opt_key in ("identity_source", "box_source", "association_source"):
                            opt_val = det.get(opt_key)
                            if isinstance(opt_val, str) and opt_val.strip():
                                det_entry[opt_key] = opt_val.strip()
                        dets_out.append(det_entry)

                        stat = track_stats.get(tid_i)
                        if stat is None:
                            track_stats[tid_i] = {
                                "track_id": tid_i,
                                "frame_count": 1,
                                "first_frame": int(f_idx),
                                "last_frame": int(f_idx),
                            }
                            if "animal_id" in det_entry:
                                track_stats[tid_i]["animal_id"] = det_entry["animal_id"]
                        else:
                            stat["frame_count"] += 1
                            if f_idx < stat["first_frame"]:
                                stat["first_frame"] = int(f_idx)
                            if f_idx > stat["last_frame"]:
                                stat["last_frame"] = int(f_idx)
                            if "animal_id" in det_entry and "animal_id" not in stat:
                                stat["animal_id"] = det_entry["animal_id"]

                frames.append(
                    {
                        "frame": int(f_idx),
                        "time": t_val,
                        "detections": dets_out,
                    }
                )

        visible_tracks = [track_stats[tid] for tid in sorted(track_stats)]
        result = (frames, visible_tracks)
        with self._catalog_lock:
            self._tracks_cache[clip_uid] = result
            self._tracks_cache.move_to_end(clip_uid)
            while len(self._tracks_cache) > _MAX_TRACKS_CACHE_ENTRIES:
                self._tracks_cache.popitem(last=False)
        return result

    def read_clip_json_files(self, clip_uid: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Read ``annotation.json`` and ``metadata.json`` strictly read-only."""
        rec = self.get_record(clip_uid)
        annotation: dict[str, Any] | None = None
        metadata: dict[str, Any] | None = None

        ann_path: Path | None = rec.get("annotation_path")
        if ann_path is not None and ann_path.is_file():
            safe_ann = safe_path(ann_path, [self.source_dir])
            loaded = _read_json_readonly(safe_ann)
            if isinstance(loaded, dict):
                annotation = loaded

        meta_path: Path | None = rec.get("metadata_path")
        if meta_path is not None and meta_path.is_file():
            safe_meta = safe_path(meta_path, [self.source_dir])
            loaded = _read_json_readonly(safe_meta)
            if isinstance(loaded, dict):
                metadata = loaded

        return annotation, metadata

    def get_clip_detail(self, clip_uid: str) -> dict[str, Any]:
        """Return full clip metadata, measured tracks, review state, and collections."""
        rec = self.get_record(clip_uid)
        annotation, metadata = self.read_clip_json_files(clip_uid)
        frames, visible_tracks = self.load_tracks_for_clip(clip_uid)

        review: dict[str, Any] | None = None
        try:
            review = self.load_reviews().get("reviews", {}).get(clip_uid)
        except CorruptStoreError:
            review = None

        collections: list[dict[str, Any]] = []
        try:
            collections = [
                item
                for item in self.load_collections().get("collections", [])
                if item.get("clip_uid") == clip_uid
            ]
        except CorruptStoreError:
            collections = []

        animal_id_map: dict[str, str] = {}
        prov = metadata.get("provenance") if isinstance(metadata, dict) else None
        if isinstance(prov, dict) and isinstance(prov.get("track_id_to_animal_id"), dict):
            for k, v in prov["track_id_to_animal_id"].items():
                if isinstance(v, str) and v.strip():
                    animal_id_map[str(k)] = v.strip()
        for vt in visible_tracks:
            aid = vt.get("animal_id")
            if isinstance(aid, str) and aid.strip():
                animal_id_map.setdefault(str(vt["track_id"]), aid.strip())
        if isinstance(annotation, dict):
            ann_mids = _parse_target_mouse_ids(annotation)
            ann_aids = _parse_target_animal_ids(annotation)
            if len(ann_mids) == len(ann_aids):
                for mid, aid in zip(ann_mids, ann_aids):
                    animal_id_map.setdefault(str(mid), aid)

        eff_beh = (
            str(review.get("corrected_behavior")).strip()
            if isinstance(review, dict)
            and isinstance(review.get("corrected_behavior"), str)
            and review["corrected_behavior"].strip()
            else rec["behavior"]
        )
        if isinstance(review, dict) and isinstance(review.get("cooccurring_behaviors"), list):
            eff_dual = _extract_clip_dual_label_info(
                {"cooccurring_behaviors": review["cooccurring_behaviors"]}, eff_beh
            )
        else:
            eff_dual = _extract_clip_dual_label_info(annotation, eff_beh)

        clip_summary = {
            "clip_uid": rec["clip_uid"],
            "behavior": rec["behavior"],
            "clip_id": rec["clip_id"],
            "session_name": rec.get("session_name", ""),
            "fps": rec["fps"],
            "width": rec["width"],
            "height": rec["height"],
            "frame_count": rec["frame_count"],
            "duration_s": rec["duration_s"],
            "annotation_range": rec["annotation_range"],
            "target_mouse_ids": rec["target_mouse_ids"],
            "target_animal_ids": rec.get("target_animal_ids", []),
            "cooccurring_behaviors": eff_dual["cooccurring_behaviors"],
            "social_dual_state": eff_dual["social_dual_state"],
            "dual_label_display_zh": eff_dual["dual_label_display_zh"],
            "source_video": rec["source_video"],
            "has_tracks": rec["has_tracks"],
            "has_annotation": rec["has_annotation"],
            "has_metadata": rec["has_metadata"],
            "review_status": str(review.get("status", "pending")) if isinstance(review, dict) else "pending",
            "collection_count": len(collections),
        }

        video_version = rec.get("video_version")
        video_url = f"/api/video/{clip_uid}?v={video_version}" if video_version else f"/api/video/{clip_uid}"

        return {
            "schema": DETAIL_SCHEMA,
            "clip": clip_summary,
            "annotation": annotation,
            "metadata": metadata,
            "video": {
                "url": video_url,
                "fps": rec["fps"],
                "frame_count": rec["frame_count"],
                "width": rec["width"],
                "height": rec["height"],
            },
            "frames": frames,
            "visible_tracks": visible_tracks,
            "animal_id_map": animal_id_map,
            "review": review,
            "collections": collections,
        }

    def get_video_path(self, clip_uid: str) -> Path:
        """Return validated read-only path to a clip's ``clip.mp4``."""
        rec = self.get_record(clip_uid)
        video_path = safe_path(rec["video_path"], [self.source_dir])
        if not video_path.is_file():
            raise FileNotFoundError(f"clip video not found: {video_path}")
        return video_path

    # ------------------------------------------------------------------
    # Reviews Ledger (atomic writes, corrupt-file preservation)
    # ------------------------------------------------------------------

    def _load_reviews_unlocked(self) -> dict[str, Any]:
        if not self.reviews_path.exists():
            return {
                "schema": REVIEWS_SCHEMA,
                "updated_at": None,
                "reviews": {},
            }
        try:
            raw = self.reviews_path.read_bytes().decode("utf-8")
            data = json.loads(raw)
        except Exception as exc:
            raise CorruptStoreError(f"corrupt reviews file {self.reviews_path}: {exc}") from exc

        if not isinstance(data, dict) or not isinstance(data.get("reviews"), dict):
            raise CorruptStoreError(f"invalid reviews schema in {self.reviews_path}")
        return {
            "schema": REVIEWS_SCHEMA,
            "updated_at": data.get("updated_at"),
            "reviews": dict(data["reviews"]),
        }

    def load_reviews(self) -> dict[str, Any]:
        with self._reviews_lock:
            return self._load_reviews_unlocked()

    def update_clip_annotation_in_place(
        self,
        clip_uid: str,
        *,
        mouse_ids: Sequence[int],
        behavior: str | None = None,
        cooccurring_behaviors: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Persist updated target mouse_ids (and optional behavior / dual labels) into annotation.json."""
        if not self.allow_in_place:
            raise PermissionError("in-place annotation update is disabled on this server")
        rec = self.get_record(clip_uid)
        clip_dir = safe_path(rec["clip_dir"], [self.source_dir])
        ann_path = rec.get("annotation_path")
        if ann_path is None:
            ann_path = clip_dir / "annotation.json"
        else:
            ann_path = safe_path(Path(ann_path), [self.source_dir])

        ann_obj: dict[str, Any] = {}
        if ann_path.is_file():
            loaded = _read_json_readonly(ann_path)
            if isinstance(loaded, dict):
                ann_obj = dict(loaded)

        cleaned_ids = sorted({int(m) for m in mouse_ids if _is_strict_int(m) and int(m) >= 0})
        if "original_mouse_ids" not in ann_obj and isinstance(ann_obj.get("mouse_ids"), list):
            ann_obj["original_mouse_ids"] = list(ann_obj["mouse_ids"])
        ann_obj["mouse_ids"] = cleaned_ids
        if behavior and behavior.strip():
            ann_obj["behavior"] = behavior.strip()
        ann_obj.setdefault("behavior", rec["behavior"])
        eff_beh = str(ann_obj.get("behavior", rec["behavior"]))
        dual_info: dict[str, Any] | None = None
        if cooccurring_behaviors is not None:
            co_can = normalize_dual_labels(eff_beh, cooccurring_behaviors, strict=True)
            dual_info = classify_social_dual_state(eff_beh, co_can)
            if dual_info is not None:
                ann_obj.update(dual_info)
                ann_obj["dual_label_source"] = "human_review"
            else:
                for k in (
                    "social_dual_state",
                    "dual_labels",
                    "dual_label_display",
                    "dual_label_display_zh",
                    "cooccurring_canonical_behaviors",
                    "cooccurring_behaviors",
                    "dual_label_source",
                ):
                    ann_obj.pop(k, None)
        ann_obj["id_updated_at"] = _utc_now_iso()
        write_json(ann_path, ann_obj)

        with self._catalog_lock:
            live_rec = self._records.get(clip_uid)
            if live_rec is not None:
                live_rec["target_mouse_ids"] = list(cleaned_ids)
                live_rec["has_annotation"] = True
                live_rec["annotation_path"] = ann_path
                if behavior and behavior.strip():
                    live_rec["behavior"] = behavior.strip()
                if cooccurring_behaviors is not None:
                    live_rec["cooccurring_behaviors"] = dual_info["cooccurring_behaviors"] if dual_info else []
                    live_rec["social_dual_state"] = dual_info["social_dual_state"] if dual_info else None
                    live_rec["dual_label_display_zh"] = dual_info["dual_label_display_zh"] if dual_info else None
        out: dict[str, Any] = {
            "clip_uid": clip_uid,
            "target_mouse_ids": cleaned_ids,
            "behavior": eff_beh,
            "annotation_path": str(ann_path),
        }
        if dual_info is not None:
            out["cooccurring_behaviors"] = dual_info["cooccurring_behaviors"]
            out["social_dual_state"] = dual_info["social_dual_state"]
            out["dual_label_display_zh"] = dual_info["dual_label_display_zh"]
        return out

    def replace_clip_in_place_from_stage(
        self,
        clip_uid: str,
        stage_dir: Path,
        *,
        verification: Mapping[str, Any],
        annotation_payload: Mapping[str, Any],
        metadata_payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Atomically replace the clip's 4 files in source_dir with the newly cropped stage package."""
        if not self.allow_in_place:
            raise PermissionError("in-place clip replacement is disabled on this server")
        rec = self.get_record(clip_uid)
        clip_dir = safe_path(rec["clip_dir"], [self.source_dir])
        if not clip_dir.is_dir():
            raise FileNotFoundError(f"clip directory not found: {clip_dir}")

        # 1. Backup original 4 files to output_dir/replaced_backups before replacing
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir = self.replaced_backups_dir / f"{sanitize_dir_segment(rec['clip_id'])}__{stamp}__{uuid.uuid4().hex[:6]}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("clip.mp4", "annotation.json", "metadata.json", "tracks.json"):
            orig_f = clip_dir / fname
            if orig_f.is_file():
                shutil.copy2(orig_f, backup_dir / fname)

        # 2. Stage copies inside clip_dir first (same filesystem for atomic os.replace on Windows)
        staged_targets: list[tuple[Path, Path]] = []
        try:
            for fname in ("clip.mp4", "annotation.json", "metadata.json", "tracks.json"):
                src_f = stage_dir / fname
                if not src_f.is_file():
                    continue
                tmp_target = clip_dir / f".replace-{uuid.uuid4().hex[:8]}-{fname}"
                shutil.copy2(src_f, tmp_target)
                staged_targets.append((tmp_target, clip_dir / fname))
            for tmp_target, final_target in staged_targets:
                os.replace(tmp_target, final_target)
        except BaseException:
            for tmp_target, _ in staged_targets:
                if tmp_target.exists():
                    try:
                        tmp_target.unlink()
                    except OSError:
                        pass
            raise

        new_frame_count = int(verification["frame_count"])
        new_fps = float(verification["fps"])
        new_width = int(verification["width"])
        new_height = int(verification["height"])
        new_duration_s = round(new_frame_count / new_fps, 4) if new_fps > 0 and new_frame_count > 0 else 0.0
        new_mids = _parse_target_mouse_ids(annotation_payload)
        new_aids = _parse_target_animal_ids(annotation_payload)
        new_beh = str(annotation_payload.get("behavior") or rec["behavior"]).strip() or rec["behavior"]
        video_version = str(int(time.time() * 1000))

        with self._catalog_lock:
            self._tracks_cache.pop(clip_uid, None)
            live_rec = self._records.get(clip_uid)
            if live_rec is not None:
                live_rec["frame_count"] = new_frame_count
                live_rec["fps"] = new_fps
                live_rec["width"] = new_width
                live_rec["height"] = new_height
                live_rec["duration_s"] = new_duration_s
                live_rec["annotation_range"] = _parse_annotation_range(annotation_payload, new_frame_count)
                live_rec["target_mouse_ids"] = new_mids
                live_rec["target_animal_ids"] = new_aids
                live_rec["behavior"] = new_beh
                live_rec["has_tracks"] = (clip_dir / "tracks.json").is_file()
                live_rec["has_annotation"] = (clip_dir / "annotation.json").is_file()
                live_rec["has_metadata"] = (clip_dir / "metadata.json").is_file()
                live_rec["tracks_path"] = clip_dir / "tracks.json"
                live_rec["annotation_path"] = clip_dir / "annotation.json"
                live_rec["metadata_path"] = clip_dir / "metadata.json"
                live_rec["video_path"] = clip_dir / "clip.mp4"
                live_rec["video_version"] = video_version

        # Keep existing review record synchronized with retained mouse_ids and valid frame range
        with self._reviews_lock:
            try:
                current = self._load_reviews_unlocked()
                rev_entry = current.get("reviews", {}).get(clip_uid)
                if isinstance(rev_entry, dict):
                    rev_entry["corrected_mouse_ids"] = list(new_mids)
                    rev_entry["crop_range"] = None
                    rev_entry["updated_at"] = _utc_now_iso()
                    current["updated_at"] = rev_entry["updated_at"]
                    self.output_dir.mkdir(parents=True, exist_ok=True)
                    write_json(self.reviews_path, current)
            except CorruptStoreError:
                pass

        return {
            "clip_uid": clip_uid,
            "clip_dir": str(clip_dir),
            "backup_dir": str(backup_dir),
            "frame_count": new_frame_count,
            "duration_s": new_duration_s,
            "fps": new_fps,
            "width": new_width,
            "height": new_height,
            "target_mouse_ids": new_mids,
            "behavior": new_beh,
            "video_version": video_version,
        }

    def save_review(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and atomically persist one clip review decision."""
        if not isinstance(payload, Mapping):
            raise ValueError("review payload must be a JSON object")

        clip_uid = payload.get("clip_uid")
        if not isinstance(clip_uid, str) or not clip_uid.strip():
            raise ValueError("clip_uid is required")
        clip_uid = clip_uid.strip()
        rec = self.get_record(clip_uid)

        status = payload.get("status")
        if not isinstance(status, str) or status not in VALID_REVIEW_STATUSES:
            raise ValueError(f"status must be one of {sorted(VALID_REVIEW_STATUSES)}")

        raw_tags = payload.get("tags", [])
        if raw_tags is None:
            raw_tags = []
        if not isinstance(raw_tags, list) or not all(isinstance(t, str) for t in raw_tags):
            raise ValueError("tags must be a list of strings")
        tags: list[str] = []
        for t in raw_tags[:32]:
            cleaned = t.strip()
            if cleaned and cleaned not in tags:
                tags.append(cleaned[:120])

        raw_note = payload.get("note", "")
        if raw_note is None:
            raw_note = ""
        if not isinstance(raw_note, str):
            raise ValueError("note must be a string")
        note = raw_note[:4000]

        raw_crop_range = payload.get("crop_range")
        crop_range: list[int] | None = None
        if raw_crop_range is not None:
            if (
                not isinstance(raw_crop_range, list)
                or len(raw_crop_range) != 2
                or not _is_strict_int(raw_crop_range[0])
                or not _is_strict_int(raw_crop_range[1])
            ):
                raise ValueError("crop_range must be null or [start_frame, end_frame] integers")
            s_frame, e_frame = int(raw_crop_range[0]), int(raw_crop_range[1])
            max_frames = rec["frame_count"]
            if s_frame < 0 or e_frame <= s_frame or (max_frames > 0 and e_frame > max_frames):
                raise ValueError(
                    f"crop_range [{s_frame}, {e_frame}) out of bounds for frame_count={max_frames}"
                )
            crop_range = [s_frame, e_frame]

        raw_corrected_behavior = payload.get("corrected_behavior")
        corrected_behavior: str | None = None
        if raw_corrected_behavior is not None:
            if not isinstance(raw_corrected_behavior, str):
                raise ValueError("corrected_behavior must be a string or null")
            cleaned_beh = raw_corrected_behavior.strip()[:120]
            corrected_behavior = cleaned_beh or None

        raw_corrected_mouse_ids = payload.get("corrected_mouse_ids")
        corrected_mouse_ids: list[int] | None = None
        corrected_animal_ids: list[str] | None = None
        if raw_corrected_mouse_ids is not None:
            if not isinstance(raw_corrected_mouse_ids, list) or not all(
                _is_strict_int(m) and int(m) >= 0 for m in raw_corrected_mouse_ids
            ):
                raise ValueError("corrected_mouse_ids must be null or a list of non-negative integers")
            corrected_mouse_ids = sorted({int(m) for m in raw_corrected_mouse_ids})
            id_map: dict[str, str] = {}
            ann_obj, meta_obj = self.read_clip_json_files(clip_uid)
            prov = meta_obj.get("provenance") if isinstance(meta_obj, dict) else None
            if isinstance(prov, dict) and isinstance(prov.get("track_id_to_animal_id"), dict):
                for k, v in prov["track_id_to_animal_id"].items():
                    if isinstance(v, str) and v.strip():
                        id_map[str(k)] = v.strip()
            if isinstance(ann_obj, dict):
                ann_mids = _parse_target_mouse_ids(ann_obj)
                ann_aids = _parse_target_animal_ids(ann_obj)
                if len(ann_mids) == len(ann_aids):
                    for mid, aid in zip(ann_mids, ann_aids):
                        id_map.setdefault(str(mid), aid)
            if not id_map and rec.get("has_tracks"):
                _, vis_tracks = self.load_tracks_for_clip(clip_uid)
                for vt in vis_tracks:
                    aid = vt.get("animal_id")
                    if isinstance(aid, str) and aid.strip():
                        id_map.setdefault(str(vt["track_id"]), aid.strip())
            if id_map:
                mapped_aids = [id_map[str(mid)] for mid in corrected_mouse_ids if str(mid) in id_map]
                if mapped_aids:
                    corrected_animal_ids = mapped_aids

        raw_co = payload.get("cooccurring_behaviors")
        if raw_co is None and "secondary_behaviors" in payload:
            raw_co = payload.get("secondary_behaviors")
        effective_behavior = corrected_behavior or str(rec["behavior"])
        cooccurring_behaviors: list[str] | None = None
        social_dual_state: str | None = None
        if raw_co is not None:
            if not isinstance(raw_co, list) or not all(isinstance(x, str) for x in raw_co):
                raise ValueError("cooccurring_behaviors must be null or a list of strings")
            co_can = normalize_dual_labels(effective_behavior, raw_co, strict=True)
            dual_info = classify_social_dual_state(effective_behavior, co_can)
            if dual_info is not None:
                cooccurring_behaviors = dual_info["cooccurring_behaviors"]
                social_dual_state = dual_info["social_dual_state"]
            else:
                cooccurring_behaviors = []
                social_dual_state = None
        elif canonicalize_hierarchy_behavior(effective_behavior) in TOGETHER_CONTACT_DUAL_BEHAVIORS:
            # Preserve existing state only when caller did not explicitly clear/supply dual labels.
            dual_info = classify_social_dual_state(
                effective_behavior,
                normalize_dual_labels(effective_behavior, rec.get("cooccurring_behaviors", []), strict=False),
            )
            if dual_info is not None:
                social_dual_state = dual_info["social_dual_state"]

        now = _utc_now_iso()
        entry = {
            "status": status,
            "tags": tags,
            "note": note,
            "crop_range": crop_range,
            "corrected_behavior": corrected_behavior,
            "cooccurring_behaviors": cooccurring_behaviors,
            "social_dual_state": social_dual_state,
            "corrected_mouse_ids": corrected_mouse_ids,
            "corrected_animal_ids": corrected_animal_ids,
            "updated_at": now,
        }

        with self._reviews_lock:
            current = self._load_reviews_unlocked()
            current["reviews"][clip_uid] = entry
            current["updated_at"] = now
            self.output_dir.mkdir(parents=True, exist_ok=True)
            write_json(self.reviews_path, current)

        updated_clip: dict[str, Any] | None = None
        if self.allow_in_place and (
            corrected_mouse_ids is not None
            or corrected_behavior is not None
            or cooccurring_behaviors is not None
        ):
            effective_ids = corrected_mouse_ids if corrected_mouse_ids is not None else list(rec["target_mouse_ids"])
            updated_clip = self.update_clip_annotation_in_place(
                clip_uid,
                mouse_ids=effective_ids,
                behavior=corrected_behavior,
                cooccurring_behaviors=cooccurring_behaviors,
            )

        out: dict[str, Any] = {"status": "ok", "clip_uid": clip_uid, "review": entry}
        if updated_clip is not None:
            out["updated_clip"] = updated_clip
        return out

    def export_reviews_csv(self) -> bytes:
        """Render all stored reviews as UTF-8-BOM CSV bytes."""
        data = self.load_reviews()
        reviews = data["reviews"]
        records = self.scan_catalog() if self.source_dir.is_dir() else {}

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "clip_uid",
                "session_name",
                "behavior",
                "corrected_behavior",
                "cooccurring_behaviors",
                "social_dual_state",
                "corrected_mouse_ids",
                "corrected_animal_ids",
                "clip_id",
                "source_video",
                "status",
                "tags",
                "crop_start_frame",
                "crop_end_frame",
                "note",
                "updated_at",
            ]
        )
        for clip_uid, rev in sorted(reviews.items()):
            rec = records.get(clip_uid, {})
            crop_range = rev.get("crop_range") if isinstance(rev, dict) else None
            c_start = crop_range[0] if isinstance(crop_range, list) and len(crop_range) == 2 else ""
            c_end = crop_range[1] if isinstance(crop_range, list) and len(crop_range) == 2 else ""
            tags = rev.get("tags", []) if isinstance(rev, dict) else []
            co_behs = rev.get("cooccurring_behaviors") if isinstance(rev, dict) else None
            dual_state = (rev.get("social_dual_state") or "") if isinstance(rev, dict) else ""
            corr_mids = rev.get("corrected_mouse_ids") if isinstance(rev, dict) else None
            corr_aids = rev.get("corrected_animal_ids") if isinstance(rev, dict) else None
            writer.writerow(
                [
                    clip_uid,
                    rec.get("session_name", ""),
                    rec.get("behavior", ""),
                    (rev.get("corrected_behavior") or "") if isinstance(rev, dict) else "",
                    ";".join(str(b) for b in co_behs) if isinstance(co_behs, list) else "",
                    dual_state,
                    ";".join(str(m) for m in corr_mids) if isinstance(corr_mids, list) else "",
                    ";".join(str(a) for a in corr_aids) if isinstance(corr_aids, list) else "",
                    rec.get("clip_id", ""),
                    rec.get("source_video", ""),
                    rev.get("status", "pending") if isinstance(rev, dict) else "pending",
                    ";".join(str(t) for t in tags),
                    c_start,
                    c_end,
                    rev.get("note", "") if isinstance(rev, dict) else "",
                    rev.get("updated_at", "") if isinstance(rev, dict) else "",
                ]
            )
        return ("\ufeff" + buf.getvalue()).encode("utf-8")

    # ------------------------------------------------------------------
    # Collections Manifest (atomic writes, corrupt-file preservation)
    # ------------------------------------------------------------------

    def _load_collections_unlocked(self) -> dict[str, Any]:
        if not self.collections_path.exists():
            return {
                "schema": COLLECTIONS_SCHEMA,
                "output_dir": str(self.collected_clips_dir),
                "updated_at": None,
                "total": 0,
                "collections": [],
            }
        try:
            raw = self.collections_path.read_bytes().decode("utf-8")
            data = json.loads(raw)
        except Exception as exc:
            raise CorruptStoreError(f"corrupt collections manifest {self.collections_path}: {exc}") from exc

        if not isinstance(data, dict) or not isinstance(data.get("collections"), list):
            raise CorruptStoreError(f"invalid collections manifest schema in {self.collections_path}")

        items = [dict(item) for item in data["collections"] if isinstance(item, dict)]
        return {
            "schema": COLLECTIONS_SCHEMA,
            "output_dir": str(self.collected_clips_dir),
            "updated_at": data.get("updated_at"),
            "total": len(items),
            "collections": items,
        }

    def load_collections(self) -> dict[str, Any]:
        with self._collections_lock:
            return self._load_collections_unlocked()

    def ensure_collections_writable(self) -> None:
        """Fail fast with ``CorruptStoreError`` before running expensive FFmpeg export."""
        with self._collections_lock:
            self._load_collections_unlocked()

    def record_collection(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        """Insert or update a collection record atomically in ``collections_manifest.json``."""
        export_id = str(entry.get("export_id", "")).strip()
        if not export_id:
            raise ValueError("collection entry missing export_id")

        with self._collections_lock:
            current = self._load_collections_unlocked()
            updated_list = [c for c in current["collections"] if c.get("export_id") != export_id]
            record = dict(entry)
            updated_list.append(record)
            payload = {
                "schema": COLLECTIONS_SCHEMA,
                "output_dir": str(self.collected_clips_dir),
                "updated_at": _utc_now_iso(),
                "total": len(updated_list),
                "collections": updated_list,
            }
            self.output_dir.mkdir(parents=True, exist_ok=True)
            write_json(self.collections_path, payload)
        return record

    def get_collection(self, export_id: str) -> dict[str, Any]:
        manifest = self.load_collections()
        for item in manifest["collections"]:
            if item.get("export_id") == export_id:
                return item
        raise KeyError(f"unknown export_id: {export_id}")

    def delete_collection(self, export_id: str) -> dict[str, Any]:
        """Safely remove an exported package strictly inside ``output_dir/collected_clips``."""
        with self._collections_lock:
            current = self._load_collections_unlocked()
            target_entry = next(
                (c for c in current["collections"] if c.get("export_id") == export_id),
                None,
            )
            if target_entry is None:
                raise KeyError(f"unknown export_id: {export_id}")

            raw_dir = target_entry.get("output_dir")
            if not isinstance(raw_dir, str) or not raw_dir.strip():
                raise ValueError("collection entry has invalid output_dir")

            self.collected_clips_dir.mkdir(parents=True, exist_ok=True)
            target_path = safe_path(Path(raw_dir), [self.collected_clips_dir])
            resolved_root = self.collected_clips_dir.resolve()
            resolved_target = target_path.resolve()
            if resolved_target == resolved_root or resolved_target.parent == resolved_root:
                raise ValueError(f"refusing to delete non-package directory: {resolved_target}")
            if resolved_target.is_relative_to(self.source_dir):
                raise ValueError(f"refusing to touch read-only source_dir: {resolved_target}")

            if resolved_target.exists():
                shutil.rmtree(resolved_target)

            remaining = [c for c in current["collections"] if c.get("export_id") != export_id]
            payload = {
                "schema": COLLECTIONS_SCHEMA,
                "output_dir": str(self.collected_clips_dir),
                "updated_at": _utc_now_iso(),
                "total": len(remaining),
                "collections": remaining,
            }
            write_json(self.collections_path, payload)
        return {"status": "ok", "export_id": export_id}

    def get_exported_video_path(self, export_id: str, variant: str = "raw") -> Path:
        """Resolve an exported clip video (``raw`` or ``overlay``) inside ``collected_clips``."""
        if variant not in {"raw", "overlay"}:
            raise ValueError("variant must be 'raw' or 'overlay'")
        entry = self.get_collection(export_id)
        raw_dir = entry.get("output_dir")
        if not isinstance(raw_dir, str) or not raw_dir.strip():
            raise FileNotFoundError(f"collection directory missing for {export_id}")
        filename = "clip.mp4" if variant == "raw" else "clip_overlay.mp4"
        candidate = Path(raw_dir) / filename
        validated = safe_path(candidate, [self.collected_clips_dir])
        if not validated.is_file():
            raise FileNotFoundError(f"exported video not found: {validated}")
        return validated

    def export_collections_csv(self) -> bytes:
        """Render all collected clip packages as UTF-8-BOM CSV bytes."""
        manifest = self.load_collections()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "export_id",
                "clip_uid",
                "source_behavior",
                "source_clip_id",
                "behavior",
                "mouse_ids",
                "start_frame",
                "end_frame",
                "clip_start_frame",
                "clip_end_frame",
                "padding_frames",
                "frame_count",
                "duration_s",
                "fps",
                "has_overlay",
                "output_dir",
                "note",
                "created_at",
            ]
        )
        for item in manifest["collections"]:
            mids = item.get("mouse_ids", [])
            writer.writerow(
                [
                    item.get("export_id", ""),
                    item.get("clip_uid", ""),
                    item.get("source_behavior", ""),
                    item.get("source_clip_id", ""),
                    item.get("behavior", ""),
                    ";".join(str(m) for m in mids),
                    item.get("start_frame", ""),
                    item.get("end_frame", ""),
                    item.get("clip_start_frame", ""),
                    item.get("clip_end_frame", ""),
                    item.get("padding_frames", 0),
                    item.get("frame_count", ""),
                    item.get("duration_s", ""),
                    item.get("fps", ""),
                    bool(item.get("overlay_video_url")),
                    item.get("output_dir", ""),
                    item.get("note", ""),
                    item.get("created_at", ""),
                ]
            )
        return ("\ufeff" + buf.getvalue()).encode("utf-8")
