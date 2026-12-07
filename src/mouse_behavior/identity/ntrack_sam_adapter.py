"""Streaming adapter for nTrack-SAM RFID-stitched identity tracks."""
from __future__ import annotations

import copy
import json
import math
import re
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from mouse_behavior.canonical_video_pipeline import video_info
from mouse_behavior.evaluation.segment_export import _sha256
from mouse_behavior.preprocessing.scale_resolution import (
    LEGACY_REFERENCE_BODY_CM,
    robust_reference_body_px,
)

EXPECTED_SCHEMA_VERSION = "mouse-data-pipeline.identity-tracks/1"
EXPORTED_POSE_ORDER = "nose,right_ear,left_ear,neck,left_hip,right_hip,tail"
IDENTITY_SOURCE = "ntrack_sam_rfid"
IDENTITY_SEMANTICS = "ntrack_sam_rfid_animal_id"
TRAJECTORY_SOURCE = "ntrack_sam_identity_tracks"
KEYPOINT_CONF_THRESHOLD = 0.25
MIN_MEASURABLE_BODY_PX = 10.0
MAX_MEASURABLE_BODY_PX = 300.0
SAM2_OVERLAP_IOU_THRESHOLD = 0.60
SAM2_OVERLAP_CONTAINMENT_THRESHOLD = 0.78
SAM2_OVERLAP_CENTER_RATIO_THRESHOLD = 0.35
HIGH_SUPPRESSION_WARNING_FRACTION = 0.25
HIGH_SUPPRESSION_MIN_FRAMES = 10

_WS_RE = re.compile(r"[ \t\r\n]*")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

__all__ = [
    "EXPECTED_SCHEMA_VERSION",
    "EXPORTED_POSE_ORDER",
    "HIGH_SUPPRESSION_MIN_FRAMES",
    "HIGH_SUPPRESSION_WARNING_FRACTION",
    "IDENTITY_SEMANTICS",
    "IDENTITY_SOURCE",
    "IdentityTracksStream",
    "SAM2_OVERLAP_CENTER_RATIO_THRESHOLD",
    "SAM2_OVERLAP_CONTAINMENT_THRESHOLD",
    "SAM2_OVERLAP_IOU_THRESHOLD",
    "TRAJECTORY_SOURCE",
    "annotate_events_with_rfid",
    "bind_ntrack_sam_identity_tracks",
    "consolidate_frame_detections",
    "iter_identity_tracks_file",
    "normalize_identity_observation",
]


def _is_real_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _finite_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _require_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number, got bool")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return num


def _require_sha256_hex(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.match(value):
        raise ValueError(f"{label} must be a 64-character hex SHA-256 digest")
    return value.lower()


class _ChunkedJSONReader:
    """Bounded-RAM incremental JSON token reader backed by json.JSONDecoder.raw_decode."""

    def __init__(
        self,
        path: Path,
        *,
        chunk_size: int = 2 * 1024 * 1024,
        compact_threshold: int = 1024 * 1024,
        max_buffer_chars: int = 64 * 1024 * 1024,
    ) -> None:
        self._path = Path(path)
        self._handle = self._path.open("r", encoding="utf-8")
        self._chunk_size = int(chunk_size)
        self._compact_threshold = int(compact_threshold)
        self._max_buffer_chars = int(max_buffer_chars)
        self._decoder = json.JSONDecoder()
        self._buf = ""
        self._pos = 0
        self._eof = False

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def _refill(self) -> bool:
        if self._pos > 0 and (
            self._pos >= self._compact_threshold
            or len(self._buf) - self._pos < self._chunk_size // 4
        ):
            self._buf = self._buf[self._pos:]
            self._pos = 0
        if self._eof:
            return False
        chunk = self._handle.read(self._chunk_size)
        if not chunk:
            self._eof = True
            return False
        if (len(self._buf) - self._pos) + len(chunk) > self._max_buffer_chars:
            raise ValueError(
                f"JSON element exceeds streaming buffer limit ({self._max_buffer_chars} chars) in {self._path}"
            )
        self._buf += chunk
        return True

    def skip_ws(self) -> None:
        while True:
            match = _WS_RE.match(self._buf, self._pos)
            if match is not None:
                self._pos = match.end()
            if self._pos < len(self._buf):
                return
            if not self._refill():
                return

    def peek_char(self) -> str:
        self.skip_ws()
        if self._pos >= len(self._buf):
            return ""
        return self._buf[self._pos]

    def consume_char(self, expected: str) -> None:
        ch = self.peek_char()
        if ch != expected:
            raise ValueError(f"expected {expected!r} in {self._path}, got {ch!r}")
        self._pos += 1

    def decode_value(self) -> Any:
        self.skip_ws()
        while True:
            if self._pos >= len(self._buf) and not self._refill():
                raise ValueError(f"unexpected EOF while reading JSON value in {self._path}")
            start = self._pos
            try:
                value, end = self._decoder.raw_decode(self._buf, start)
            except json.JSONDecodeError as exc:
                if self._eof or not self._refill():
                    raise ValueError(f"invalid JSON in {self._path}: {exc}") from exc
                continue
            # Prevent splitting a numeric literal across a chunk boundary (e.g. "123" + "45").
            if end == len(self._buf) and not self._eof and self._buf[start] in "-0123456789":
                if self._refill():
                    continue
            self._pos = end
            if self._pos >= self._compact_threshold:
                self._buf = self._buf[self._pos:]
                self._pos = 0
            return value

    def decode_string(self) -> str:
        ch = self.peek_char()
        if ch != '"':
            raise ValueError(f"expected JSON string key in {self._path}, got {ch!r}")
        value = self.decode_value()
        if not isinstance(value, str):
            raise ValueError(f"expected string in {self._path}, got {type(value).__name__}")
        return value


class IdentityTracksStream:
    """Streaming iterator yielding ``(tag_id, obs_dict)`` with top-level metadata."""

    def __init__(self, path: str | Path, *, chunk_size: int = 2 * 1024 * 1024) -> None:
        self.path = Path(path)
        self.metadata: dict[str, Any] = {}
        self._reader = _ChunkedJSONReader(self.path, chunk_size=chunk_size)
        self._tracks_started = False
        self._tracks_finished = False
        self._root_closed = False
        self._gen: Iterator[tuple[str, dict[str, Any]]] | None = None
        try:
            self._parse_until_tracks()
            self._gen = self._iter_body()
        except BaseException:
            self.close()
            raise

    @property
    def schema_version(self) -> str | None:
        value = self.metadata.get("schema_version")
        return str(value) if value is not None else None

    @property
    def video(self) -> dict[str, Any] | None:
        value = self.metadata.get("video")
        return value if isinstance(value, dict) else None

    @property
    def keypoint_names(self) -> list[str] | None:
        value = self.metadata.get("keypoint_names")
        return value if isinstance(value, list) else None

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()
            self._gen = None
        self._reader.close()

    def __enter__(self) -> IdentityTracksStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __iter__(self) -> IdentityTracksStream:
        return self

    def __next__(self) -> tuple[str, dict[str, Any]]:
        if self._gen is None:
            raise StopIteration
        return next(self._gen)

    def _validate_metadata_entry(self, key: str, value: Any) -> None:
        if key == "schema_version" and value != EXPECTED_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported identity_tracks schema_version: {value!r}; "
                f"expected {EXPECTED_SCHEMA_VERSION!r}"
            )

    def _parse_until_tracks(self) -> None:
        reader = self._reader
        reader.consume_char("{")
        if reader.peek_char() == "}":
            reader.consume_char("}")
            self._root_closed = True
            return
        while True:
            key = reader.decode_string()
            reader.consume_char(":")
            if key == "tracks":
                reader.consume_char("[")
                self._tracks_started = True
                return
            value = reader.decode_value()
            if key in self.metadata:
                raise ValueError(f"duplicate top-level key {key!r} in {self.path}")
            self.metadata[key] = value
            self._validate_metadata_entry(key, value)
            nxt = reader.peek_char()
            if nxt == ",":
                reader.consume_char(",")
                continue
            if nxt == "}":
                reader.consume_char("}")
                self._root_closed = True
                return
            raise ValueError(f"expected ',' or '}}' in root object of {self.path}, got {nxt!r}")

    def _iter_body(self) -> Iterator[tuple[str, dict[str, Any]]]:
        reader = self._reader
        try:
            if not self._tracks_started:
                raise ValueError(f"identity_tracks JSON missing 'tracks' array: {self.path}")
            if reader.peek_char() == "]":
                reader.consume_char("]")
                self._tracks_finished = True
            else:
                while True:
                    yield from self._iter_one_track()
                    nxt = reader.peek_char()
                    if nxt == ",":
                        reader.consume_char(",")
                        continue
                    if nxt == "]":
                        reader.consume_char("]")
                        self._tracks_finished = True
                        break
                    raise ValueError(f"expected ',' or ']' in tracks array of {self.path}, got {nxt!r}")

            if not self._root_closed:
                nxt = reader.peek_char()
                if nxt == ",":
                    reader.consume_char(",")
                    while True:
                        key = reader.decode_string()
                        reader.consume_char(":")
                        if key == "tracks" or key in self.metadata:
                            raise ValueError(f"duplicate top-level key {key!r} in {self.path}")
                        value = reader.decode_value()
                        self.metadata[key] = value
                        self._validate_metadata_entry(key, value)
                        nxt = reader.peek_char()
                        if nxt == ",":
                            reader.consume_char(",")
                            continue
                        if nxt == "}":
                            reader.consume_char("}")
                            self._root_closed = True
                            break
                        raise ValueError(f"expected ',' or '}}' in root object of {self.path}, got {nxt!r}")
                elif nxt == "}":
                    reader.consume_char("}")
                    self._root_closed = True
                else:
                    raise ValueError(f"expected ',' or '}}' after tracks in {self.path}, got {nxt!r}")

            if reader.peek_char() != "":
                raise ValueError(f"unexpected trailing JSON content in {self.path}")
            if self.metadata.get("schema_version") != EXPECTED_SCHEMA_VERSION:
                raise ValueError(
                    f"invalid or missing schema_version in {self.path}: "
                    f"{self.metadata.get('schema_version')!r}"
                )
            if not isinstance(self.metadata.get("video"), dict):
                raise ValueError(f"identity_tracks JSON missing 'video' object: {self.path}")
        finally:
            self._reader.close()

    def _iter_one_track(self) -> Iterator[tuple[str, dict[str, Any]]]:
        reader = self._reader
        reader.consume_char("{")
        tag_id: str | None = None
        buffered_obs: list[dict[str, Any]] | None = None
        if reader.peek_char() != "}":
            while True:
                tkey = reader.decode_string()
                reader.consume_char(":")
                if tkey == "tag_id":
                    raw_tag = reader.decode_value()
                    if not isinstance(raw_tag, str) or not raw_tag.strip():
                        raise ValueError(f"track entry has invalid tag_id: {raw_tag!r}")
                    tag_id = raw_tag.strip()
                elif tkey == "observations":
                    reader.consume_char("[")
                    if reader.peek_char() != "]":
                        while True:
                            obs = reader.decode_value()
                            if not isinstance(obs, dict):
                                raise ValueError("observation entry must be a JSON object")
                            if tag_id is not None:
                                yield (tag_id, obs)
                            else:
                                if buffered_obs is None:
                                    buffered_obs = []
                                buffered_obs.append(obs)
                            nxt = reader.peek_char()
                            if nxt == ",":
                                reader.consume_char(",")
                                continue
                            if nxt == "]":
                                break
                            raise ValueError(
                                f"expected ',' or ']' in observations array of {self.path}, got {nxt!r}"
                            )
                    reader.consume_char("]")
                else:
                    reader.decode_value()

                nxt = reader.peek_char()
                if nxt == ",":
                    reader.consume_char(",")
                    continue
                if nxt == "}":
                    break
                raise ValueError(f"expected ',' or '}}' in track object of {self.path}, got {nxt!r}")
        reader.consume_char("}")
        if tag_id is None:
            raise ValueError(f"track entry missing 'tag_id' in {self.path}")
        if buffered_obs:
            for obs in buffered_obs:
                yield (tag_id, obs)


def iter_identity_tracks_file(path: str | Path, *, chunk_size: int = 2 * 1024 * 1024) -> IdentityTracksStream:
    """Stream ``(tag_id, obs_dict)`` pairs from an identity_tracks JSON file in bounded RAM."""
    return IdentityTracksStream(Path(path), chunk_size=chunk_size)


def normalize_identity_observation(
    obs: Mapping[str, Any],
    track_id: int,
    animal_id: str,
) -> dict[str, Any]:
    """Validate and normalize one identity_tracks observation into TrackStore detection format.

    Keypoints in identity_tracks.json are already in exported order
    (nose, right_ear, left_ear, neck, left_hip, right_hip, tail) and are
    preserved without swapping kp1/kp2. SAM2/interpolated observations without
    any finite keypoint at confidence >= 0.25 emit ``"keypoints": []``.
    """
    if isinstance(track_id, bool) or not isinstance(track_id, Integral) or int(track_id) < 0:
        raise ValueError(f"track_id must be a nonnegative integer, got {track_id!r}")
    animal_str = str(animal_id).strip() if animal_id is not None else ""
    if not animal_str:
        raise ValueError("animal_id must be a non-empty string")

    raw_box = obs.get("bbox_xyxy")
    if not isinstance(raw_box, Sequence) or isinstance(raw_box, (str, bytes)) or len(raw_box) != 4:
        raise ValueError(f"observation bbox_xyxy must have 4 coordinates, got {raw_box!r}")
    x1 = _require_finite_float(raw_box[0], "bbox_xyxy[0]")
    y1 = _require_finite_float(raw_box[1], "bbox_xyxy[1]")
    x2 = _require_finite_float(raw_box[2], "bbox_xyxy[2]")
    y2 = _require_finite_float(raw_box[3], "bbox_xyxy[3]")
    if not (x2 > x1 and y2 > y1):
        raise ValueError(f"bbox_xyxy must satisfy x2 > x1 and y2 > y1, got {[x1, y1, x2, y2]}")

    raw_keypoints = obs.get("keypoints")
    keypoints: list[list[float | None]] = []
    if raw_keypoints is not None and raw_keypoints != []:
        if (
            not isinstance(raw_keypoints, Sequence)
            or isinstance(raw_keypoints, (str, bytes))
            or len(raw_keypoints) != 7
        ):
            raise ValueError("observation keypoints must be null, [], or a 7x3 sequence")
        parsed_points: list[list[float | None]] = []
        has_valid_point = False
        for point in raw_keypoints:
            if not isinstance(point, Sequence) or isinstance(point, (str, bytes)) or len(point) != 3:
                raise ValueError("each keypoint entry must have [x, y, confidence]")
            kx = _finite_float_or_none(point[0])
            ky = _finite_float_or_none(point[1])
            kc = _finite_float_or_none(point[2])
            if kx is not None and ky is not None and kc is not None and kc >= KEYPOINT_CONF_THRESHOLD:
                has_valid_point = True
            parsed_points.append([kx, ky, kc])
        if has_valid_point:
            keypoints = parsed_points

    raw_conf = obs.get("detection_confidence")
    detection_confidence = _finite_float_or_none(raw_conf)
    if raw_conf is not None and detection_confidence is None and not _is_real_number(raw_conf):
        raise ValueError(f"invalid detection_confidence: {raw_conf!r}")

    raw_class = obs.get("class_id")
    if raw_class is None:
        class_id = 0
    elif isinstance(raw_class, bool) or not isinstance(raw_class, Integral):
        raise ValueError(f"invalid class_id: {raw_class!r}")
    else:
        class_id = int(raw_class)

    raw_source_tid = obs.get("source_track_id")
    if raw_source_tid is None:
        source_track_id: int | None = None
    elif isinstance(raw_source_tid, bool) or not isinstance(raw_source_tid, Integral):
        raise ValueError(f"invalid source_track_id: {raw_source_tid!r}")
    else:
        source_track_id = int(raw_source_tid)

    box_source = obs.get("box_source")
    association_source = obs.get("association_source")

    return {
        "track_id": int(track_id),
        "animal_id": animal_str,
        "identity_source": IDENTITY_SOURCE,
        "box": [x1, y1, x2, y2],
        "keypoints": keypoints,
        "detection_confidence": detection_confidence,
        "class_id": class_id,
        "box_source": str(box_source) if box_source is not None else None,
        "association_source": str(association_source) if association_source is not None else None,
        "source_track_id": source_track_id,
    }


def _validate_video_metadata(
    tracks_video: Mapping[str, Any] | None,
    source: Mapping[str, Any],
    expected_source_sha256: str | None,
) -> int:
    if not isinstance(tracks_video, Mapping):
        raise ValueError("identity_tracks JSON missing 'video' dictionary")
    declared_sha = _require_sha256_hex(tracks_video.get("sha256"), "identity_tracks.video.sha256")
    actual_sha = str(source["sha256"]).lower()
    if declared_sha != actual_sha:
        raise ValueError("source video SHA-256 does not match identity_tracks video.sha256")
    if expected_source_sha256 is not None:
        expected = _require_sha256_hex(expected_source_sha256, "expected_source_sha256")
        if expected != actual_sha:
            raise ValueError("source video SHA-256 does not match expected_source_sha256")

    for field in ("width", "height", "frame_count"):
        raw_val = tracks_video.get(field)
        if isinstance(raw_val, bool) or not isinstance(raw_val, Integral):
            raise ValueError(f"identity_tracks.video.{field} must be an integer, got {raw_val!r}")
        if int(raw_val) != int(source[field]):
            raise ValueError(
                f"identity_tracks.video.{field}={int(raw_val)} differs from source video {source[field]}"
            )
    fps_val = _require_finite_float(tracks_video.get("fps"), "identity_tracks.video.fps")
    if not math.isclose(fps_val, float(source["fps"]), rel_tol=1e-6):
        raise ValueError(
            f"identity_tracks.video.fps={fps_val} differs from source video {source['fps']}"
        )

    raw_origin = tracks_video.get("frame_origin", 1)
    if isinstance(raw_origin, bool) or not isinstance(raw_origin, Integral) or int(raw_origin) < 0:
        raise ValueError(f"invalid frame_origin: {raw_origin!r}")
    return int(raw_origin)


def _nose_tail_body_length(keypoints: Sequence[Sequence[float | None]]) -> float | None:
    if len(keypoints) != 7:
        return None
    nose = keypoints[0]
    tail = keypoints[6]
    if (
        nose[0] is None
        or nose[1] is None
        or nose[2] is None
        or tail[0] is None
        or tail[1] is None
        or tail[2] is None
    ):
        return None
    if nose[2] < KEYPOINT_CONF_THRESHOLD or tail[2] < KEYPOINT_CONF_THRESHOLD:
        return None
    length = math.hypot(float(nose[0]) - float(tail[0]), float(nose[1]) - float(tail[1]))
    if MIN_MEASURABLE_BODY_PX <= length <= MAX_MEASURABLE_BODY_PX:
        return length
    return None


def _box_center_and_long_side(box: Sequence[float]) -> tuple[float, float, float]:
    ax1, ay1, ax2, ay2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    cx = 0.5 * (ax1 + ax2)
    cy = 0.5 * (ay1 + ay2)
    long_side = max(1e-6, max(abs(ax2 - ax1), abs(ay2 - ay1)))
    return cx, cy, long_side


def _box_overlap_metrics(box_a: Sequence[float], box_b: Sequence[float]) -> tuple[float, float, float]:
    """Return ``(iou, containment, center_dist_ratio)`` between two ``[x1, y1, x2, y2]`` boxes."""
    ax1, ay1, ax2, ay2 = (float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3]))
    bx1, by1, bx2, by2 = (float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3]))
    acx, acy, along = _box_center_and_long_side(box_a)
    bcx, bcy, blong = _box_center_and_long_side(box_b)
    center_ratio = math.hypot(acx - bcx, acy - bcy) / min(along, blong)
    inter_w = min(ax2, bx2) - max(ax1, bx1)
    inter_h = min(ay2, by2) - max(ay1, by1)
    if inter_w <= 0.0 or inter_h <= 0.0:
        return 0.0, 0.0, center_ratio
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    return (
        inter / union if union > 0.0 else 0.0,
        inter / min_area if min_area > 0.0 else 0.0,
        center_ratio,
    )


def _is_ghost_overlap(
    box_a: Sequence[float],
    box_b: Sequence[float],
    *,
    iou_threshold: float,
    containment_threshold: float,
    center_ratio_threshold: float,
) -> bool:
    """Return True only when two boxes strongly overlap AND share nearly the same center."""
    iou_val, cont_val, center_ratio = _box_overlap_metrics(box_a, box_b)
    return (
        (iou_val >= iou_threshold or cont_val >= containment_threshold)
        and center_ratio <= center_ratio_threshold
    )


def _upstream_sam2_overlap_cleaned(
    tracks_metadata: Mapping[str, Any] | None,
    manifest_data: Mapping[str, Any] | None,
) -> bool:
    """Return True when upstream tracking metadata explicitly declares pixel-level SAM2 dedup."""
    candidates: list[Any] = []
    if isinstance(tracks_metadata, Mapping):
        candidates.append(tracks_metadata.get("sam2_overlap_cleaned"))
        video_meta = tracks_metadata.get("video")
        if isinstance(video_meta, Mapping):
            candidates.append(video_meta.get("sam2_overlap_cleaned"))
    if isinstance(manifest_data, Mapping):
        candidates.append(manifest_data.get("sam2_overlap_cleaned"))
        post = manifest_data.get("tracking_postprocess")
        if isinstance(post, Mapping):
            candidates.append(post.get("sam2_overlap_cleaned"))
    return any(val is True for val in candidates)


def consolidate_frame_detections(
    detections: Sequence[dict[str, Any]],
    *,
    iou_threshold: float = SAM2_OVERLAP_IOU_THRESHOLD,
    containment_threshold: float = SAM2_OVERLAP_CONTAINMENT_THRESHOLD,
    center_ratio_threshold: float = SAM2_OVERLAP_CENTER_RATIO_THRESHOLD,
    upstream_cleaned: bool = False,
    prev_centers: Mapping[int, tuple[float, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep authoritative YOLO detections and valid SAM2 gap-fill boxes without dropping adjacent mice.

    Dual-gate contract:
    - Same-ID exclusivity (YOLO beats SAM2 for the exact same `track_id` in the same frame)
      is always enforced.
    - When `upstream_cleaned=True`, upstream pixel-mask dedup has already separated real
      adjacent mice from drifted ghosts, so cross-ID bbox filtering is skipped to prevent
      double-filtering good boxes.
    - Otherwise (uncleaned legacy inputs), only strict same-entity ghosts satisfying
      `(IoU >= iou_threshold OR containment >= containment_threshold) AND
      center_dist_ratio <= center_ratio_threshold` are suppressed, and SAM2-vs-SAM2
      ghost clusters keep the single most temporally continuous track rather than
      dropping both mice.
    """
    yolo_dets: list[dict[str, Any]] = []
    sam2_dets: list[dict[str, Any]] = []
    for det in detections:
        if str(det.get("box_source") or "") == "sam2_mice":
            sam2_dets.append(det)
        else:
            yolo_dets.append(det)

    stats = {
        "yolo_kept": len(yolo_dets),
        "sam2_input": len(sam2_dets),
        "sam2_suppressed_same_id": 0,
        "sam2_suppressed_by_yolo": 0,
        "sam2_suppressed_by_sam2_collision": 0,
        "sam2_kept_clean_fill": 0,
    }

    yolo_ids = {int(det["track_id"]) for det in yolo_dets if "track_id" in det}
    yolo_boxes = [det["box"] for det in yolo_dets]

    surviving_sam2: list[dict[str, Any]] = []
    for det in sam2_dets:
        tid = int(det["track_id"]) if "track_id" in det else None
        if tid is not None and tid in yolo_ids:
            stats["sam2_suppressed_same_id"] += 1
            continue
        if not upstream_cleaned:
            s_box = det["box"]
            if any(
                _is_ghost_overlap(
                    s_box,
                    y_box,
                    iou_threshold=iou_threshold,
                    containment_threshold=containment_threshold,
                    center_ratio_threshold=center_ratio_threshold,
                )
                for y_box in yolo_boxes
            ):
                stats["sam2_suppressed_by_yolo"] += 1
                continue
        surviving_sam2.append(det)

    if upstream_cleaned or len(surviving_sam2) <= 1:
        clean_sam2 = surviving_sam2
    else:
        n_sam = len(surviving_sam2)
        adjacency: list[set[int]] = [set() for _ in range(n_sam)]
        for i in range(n_sam):
            box_i = surviving_sam2[i]["box"]
            for j in range(i + 1, n_sam):
                box_j = surviving_sam2[j]["box"]
                if _is_ghost_overlap(
                    box_i,
                    box_j,
                    iou_threshold=iou_threshold,
                    containment_threshold=containment_threshold,
                    center_ratio_threshold=center_ratio_threshold,
                ):
                    adjacency[i].add(j)
                    adjacency[j].add(i)

        def _sam_keep_key(idx: int) -> tuple[int, float, float, int]:
            det = surviving_sam2[idx]
            tid = int(det.get("track_id", 10**9))
            cx, cy, _ = _box_center_and_long_side(det["box"])
            if prev_centers is not None and tid in prev_centers:
                px, py = prev_centers[tid]
                has_prev = 0  # smaller tuple sorts first (preferred)
                jump = math.hypot(cx - px, cy - py)
            else:
                has_prev = 1
                jump = float("inf")
            conf = det.get("detection_confidence")
            neg_conf = -float(conf) if isinstance(conf, Real) and math.isfinite(float(conf)) else 0.0
            return (has_prev, jump, neg_conf, tid)

        visited = [False] * n_sam
        clean_sam2 = []
        suppressed_sam2_collisions = 0
        for start in range(n_sam):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            cluster: list[int] = []
            while stack:
                node = stack.pop()
                cluster.append(node)
                for nxt in adjacency[node]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)
            if len(cluster) == 1:
                clean_sam2.append(surviving_sam2[cluster[0]])
            else:
                winner = min(cluster, key=_sam_keep_key)
                clean_sam2.append(surviving_sam2[winner])
                suppressed_sam2_collisions += len(cluster) - 1
        stats["sam2_suppressed_by_sam2_collision"] = suppressed_sam2_collisions

    stats["sam2_kept_clean_fill"] = len(clean_sam2)

    kept = sorted(yolo_dets + clean_sam2, key=lambda item: int(item["track_id"]))
    return kept, stats


def bind_ntrack_sam_identity_tracks(
    video: Path,
    identity_tracks: Path,
    database: Path,
    *,
    session_manifest: Path | None = None,
    expected_source_sha256: str | None = None,
    consolidate_sam2_overlaps: bool = True,
    sam2_overlap_iou_threshold: float = SAM2_OVERLAP_IOU_THRESHOLD,
    sam2_overlap_containment_threshold: float = SAM2_OVERLAP_CONTAINMENT_THRESHOLD,
    sam2_overlap_center_ratio_threshold: float = SAM2_OVERLAP_CENTER_RATIO_THRESHOLD,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate video/tracks, build a continuous TrackStore SQLite DB, and return (binding, scale)."""
    video = Path(video)
    identity_tracks = Path(identity_tracks)
    database = Path(database)
    if database.exists() or database.is_symlink():
        raise FileExistsError(f"refusing to overwrite tracks database: {database}")
    if not video.is_file():
        raise FileNotFoundError(f"source video not found: {video}")
    if not identity_tracks.is_file():
        raise FileNotFoundError(f"identity_tracks file not found: {identity_tracks}")

    manifest_path: Path | None = None
    manifest_sha256: str | None = None
    manifest_data: dict[str, Any] = {}
    if session_manifest is not None:
        manifest_path = Path(session_manifest)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"session manifest not found: {manifest_path}")
        manifest_sha256 = _sha256(manifest_path)
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest_data, dict):
            raise ValueError(f"session manifest must be a JSON object: {manifest_path}")

    source = video_info(video)
    source["sha256"] = _sha256(video)
    identity_tracks_sha256 = _sha256(identity_tracks)
    frame_count = int(source["frame_count"])
    fps = float(source["fps"])

    raw_box_source_counts: Counter[str] = Counter()
    raw_association_source_counts: Counter[str] = Counter()
    box_source_counts: Counter[str] = Counter()
    association_source_counts: Counter[str] = Counter()
    consolidation_totals: Counter[str] = Counter()
    per_track_sam2_input: Counter[int] = Counter()
    per_track_sam2_kept: Counter[int] = Counter()
    tracks_metadata: dict[str, Any] = {}
    keypoint_present_observations = 0
    bbox_only_observations = 0

    with tempfile.TemporaryDirectory(prefix="ntrack_sam_stage_") as stage_dir:
        stage_path = Path(stage_dir) / "stage.sqlite"
        stage_conn = sqlite3.connect(stage_path)
        try:
            stage_conn.execute("PRAGMA journal_mode=OFF")
            stage_conn.execute("PRAGMA synchronous=OFF")
            stage_conn.execute("PRAGMA temp_store=MEMORY")
            stage_conn.execute("PRAGMA cache_size=-32768")
            stage_conn.execute(
                "CREATE TABLE staged("
                "frame INTEGER NOT NULL, "
                "tag_idx INTEGER NOT NULL, "
                "payload TEXT NOT NULL, "
                "PRIMARY KEY(frame, tag_idx)"
                ") WITHOUT ROWID"
            )

            tag_to_temp_idx: dict[str, int] = {}
            frame_origin: int | None = None
            batch: list[tuple[int, int, str]] = []
            batch_size = 10000

            with iter_identity_tracks_file(identity_tracks) as stream:
                if stream.video is not None:
                    frame_origin = _validate_video_metadata(
                        stream.video, source, expected_source_sha256
                    )

                for tag_id, obs in stream:
                    if frame_origin is None:
                        # Fallback if root JSON had video after tracks: read frame_origin once available,
                        # or default to 1 and validate strictly right after stream finishes.
                        raw_video = stream.video
                        frame_origin = int(raw_video.get("frame_origin", 1)) if raw_video else 1

                    raw_fid = obs.get("frame_id")
                    if isinstance(raw_fid, bool) or not isinstance(raw_fid, Integral):
                        raise ValueError(f"observation frame_id must be an integer, got {raw_fid!r}")
                    frame_idx = int(raw_fid) - frame_origin
                    if frame_idx < 0 or frame_idx >= frame_count:
                        raise ValueError(
                            f"observation frame_id={int(raw_fid)} (frame={frame_idx} with origin={frame_origin}) "
                            f"out of video range [0, {frame_count})"
                        )

                    temp_idx = tag_to_temp_idx.get(tag_id)
                    if temp_idx is None:
                        temp_idx = len(tag_to_temp_idx)
                        tag_to_temp_idx[tag_id] = temp_idx

                    det = normalize_identity_observation(obs, track_id=0, animal_id=tag_id)
                    raw_box_source_counts[det["box_source"] or "unknown"] += 1
                    raw_association_source_counts[det["association_source"] or "unknown"] += 1

                    batch.append((frame_idx, temp_idx, json.dumps(det, ensure_ascii=False, allow_nan=False)))
                    if len(batch) >= batch_size:
                        try:
                            stage_conn.executemany("INSERT INTO staged VALUES(?,?,?)", batch)
                        except sqlite3.IntegrityError as exc:
                            raise ValueError("duplicate observation for the same (frame, animal_id)") from exc
                        batch.clear()

                if batch:
                    try:
                        stage_conn.executemany("INSERT INTO staged VALUES(?,?,?)", batch)
                    except sqlite3.IntegrityError as exc:
                        raise ValueError("duplicate observation for the same (frame, animal_id)") from exc
                    batch.clear()

                # Validate root video metadata if it appeared after "tracks" in JSON.
                _validate_video_metadata(stream.video, source, expected_source_sha256)
                tracks_metadata = dict(stream.metadata)

            stage_conn.commit()
            upstream_cleaned = _upstream_sam2_overlap_cleaned(tracks_metadata, manifest_data)

            sorted_tags = sorted(tag_to_temp_idx)
            if not sorted_tags:
                raise ValueError(f"identity_tracks contains no observations: {identity_tracks}")

            animal_id_to_track_id = {tag: idx for idx, tag in enumerate(sorted_tags, start=1)}
            track_id_to_animal_id = {str(idx): tag for idx, tag in enumerate(sorted_tags, start=1)}
            temp_idx_to_track_id = {
                tag_to_temp_idx[tag]: animal_id_to_track_id[tag] for tag in sorted_tags
            }

            database.parent.mkdir(parents=True, exist_ok=True)
            db_conn = sqlite3.connect(database)
            try:
                db_conn.execute("PRAGMA journal_mode=DELETE")
                db_conn.execute("PRAGMA synchronous=NORMAL")
                db_conn.execute("CREATE TABLE frames(frame INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
                db_conn.execute("CREATE TABLE lengths(track INTEGER, pixels REAL)")

                maximum_visible = 0
                detection_counts = [0] * frame_count
                frame_batch: list[tuple[int, str]] = []
                length_batch: list[tuple[int, float]] = []

                cursor = stage_conn.execute("SELECT frame, tag_idx, payload FROM staged ORDER BY frame")
                current_frame = -1
                current_detections: list[dict[str, Any]] = []
                last_seen_center: dict[int, tuple[int, tuple[float, float]]] = {}

                def _flush_up_to(target_frame: int) -> None:
                    nonlocal current_frame, current_detections, maximum_visible
                    nonlocal keypoint_present_observations, bbox_only_observations
                    if current_frame >= 0:
                        for raw_det in current_detections:
                            if str(raw_det.get("box_source") or "") == "sam2_mice":
                                per_track_sam2_input[int(raw_det["track_id"])] += 1
                        if consolidate_sam2_overlaps:
                            recent_prev = {
                                tid: center
                                for tid, (last_f, center) in last_seen_center.items()
                                if 0 < (current_frame - last_f) <= 15
                            }
                            current_detections, frame_stats = consolidate_frame_detections(
                                current_detections,
                                iou_threshold=sam2_overlap_iou_threshold,
                                containment_threshold=sam2_overlap_containment_threshold,
                                center_ratio_threshold=sam2_overlap_center_ratio_threshold,
                                upstream_cleaned=upstream_cleaned,
                                prev_centers=recent_prev,
                            )
                            consolidation_totals.update(frame_stats)
                        else:
                            current_detections.sort(key=lambda item: item["track_id"])

                        for kept_det in current_detections:
                            tid_k = int(kept_det["track_id"])
                            cx_k, cy_k, _ = _box_center_and_long_side(kept_det["box"])
                            last_seen_center[tid_k] = (current_frame, (cx_k, cy_k))
                            if str(kept_det.get("box_source") or "") == "sam2_mice":
                                per_track_sam2_kept[tid_k] += 1
                            box_source_counts[kept_det["box_source"] or "unknown"] += 1
                            association_source_counts[kept_det["association_source"] or "unknown"] += 1
                            if kept_det["keypoints"]:
                                keypoint_present_observations += 1
                                blen = _nose_tail_body_length(kept_det["keypoints"])
                                if blen is not None:
                                    length_batch.append((kept_det["track_id"], blen))
                            else:
                                bbox_only_observations += 1

                        count = len(current_detections)
                        maximum_visible = max(maximum_visible, count)
                        detection_counts[current_frame] = count
                        row = {
                            "frame": current_frame,
                            "time": current_frame / fps,
                            "source_frame": current_frame,
                            "source_time": current_frame / fps,
                            "source_fps": fps,
                            "detections": current_detections,
                        }
                        frame_batch.append(
                            (current_frame, json.dumps(row, ensure_ascii=False, allow_nan=False))
                        )
                        current_detections = []
                    for empty_frame in range(current_frame + 1, target_frame):
                        empty_row = {
                            "frame": empty_frame,
                            "time": empty_frame / fps,
                            "source_frame": empty_frame,
                            "source_time": empty_frame / fps,
                            "source_fps": fps,
                            "detections": [],
                        }
                        frame_batch.append(
                            (empty_frame, json.dumps(empty_row, ensure_ascii=False, allow_nan=False))
                        )
                    if len(frame_batch) >= 5000:
                        db_conn.executemany("INSERT INTO frames VALUES(?,?)", frame_batch)
                        frame_batch.clear()
                    if len(length_batch) >= 10000:
                        db_conn.executemany("INSERT INTO lengths VALUES(?,?)", length_batch)
                        length_batch.clear()

                for frame_idx, temp_idx, payload in cursor:
                    if frame_idx != current_frame:
                        _flush_up_to(frame_idx)
                        current_frame = frame_idx
                    det = json.loads(payload)
                    tid = temp_idx_to_track_id[temp_idx]
                    det["track_id"] = tid
                    current_detections.append(det)

                _flush_up_to(frame_count)
                if frame_batch:
                    db_conn.executemany("INSERT INTO frames VALUES(?,?)", frame_batch)
                    frame_batch.clear()
                if length_batch:
                    db_conn.executemany("INSERT INTO lengths VALUES(?,?)", length_batch)
                    length_batch.clear()

                db_conn.execute("CREATE INDEX length_track ON lengths(track)")
                medians: dict[str, float] = {}
                samples: dict[str, int] = {}
                for tid in sorted(animal_id_to_track_id.values()):
                    values = [v for (v,) in db_conn.execute("SELECT pixels FROM lengths WHERE track=?", (tid,))]
                    if values:
                        medians[str(tid)] = float(np.median(values))
                        samples[str(tid)] = len(values)
                if not medians:
                    raise ValueError("identity_tracks has no measurable nose-to-tail body length")
                db_conn.commit()
            except BaseException:
                db_conn.close()
                if database.exists():
                    database.unlink()
                raise
            else:
                db_conn.close()
        finally:
            stage_conn.close()

    reference = robust_reference_body_px(list(medians.values()))
    warnings = ["Body-length scale is a video-wide estimate; perspective and posture remain sources of error."]
    if bbox_only_observations > 0:
        warnings.append(
            f"{bbox_only_observations} observation(s) are bbox-only without valid keypoints; "
            "bbox centers provide trajectory fallback."
        )

    high_suppression_warnings: list[dict[str, Any]] = []
    if consolidate_sam2_overlaps:
        for tid in sorted(per_track_sam2_input):
            n_in = int(per_track_sam2_input[tid])
            n_kept = int(per_track_sam2_kept.get(tid, 0))
            n_sup = max(0, n_in - n_kept)
            frac = n_sup / n_in if n_in > 0 else 0.0
            if n_sup >= HIGH_SUPPRESSION_MIN_FRAMES and frac >= HIGH_SUPPRESSION_WARNING_FRACTION:
                high_suppression_warnings.append(
                    {
                        "track_id": tid,
                        "animal_id": track_id_to_animal_id.get(str(tid)),
                        "sam2_input": n_in,
                        "sam2_suppressed": n_sup,
                        "suppression_fraction": round(frac, 4),
                    }
                )
    if high_suppression_warnings:
        warnings.append(
            f"{len(high_suppression_warnings)} track(s) had >= {int(HIGH_SUPPRESSION_WARNING_FRACTION * 100)}% "
            "of SAM2 gap-fill boxes suppressed; inspect sam2_consolidation.high_suppression_warnings."
        )

    effective_consolidation_mode = (
        "disabled"
        if not consolidate_sam2_overlaps
        else ("same_id_only_upstream_cleaned" if upstream_cleaned else "strict_ghost_fallback")
    )
    visual_track_ids = sorted(animal_id_to_track_id.values())
    binding: dict[str, Any] = {
        "schema_version": "1.0",
        "source_video": source,
        "cache_status_sha256": identity_tracks_sha256,
        "chunk_sha256": {identity_tracks.name: identity_tracks_sha256},
        "trajectory_source": TRAJECTORY_SOURCE,
        "identity_semantics": IDENTITY_SEMANTICS,
        "identity_tracks_path": str(identity_tracks.resolve()),
        "identity_tracks_sha256": identity_tracks_sha256,
        "session_manifest_path": str(manifest_path.resolve()) if manifest_path is not None else None,
        "session_manifest_sha256": manifest_sha256,
        "track_id_to_animal_id": track_id_to_animal_id,
        "animal_id_to_track_id": animal_id_to_track_id,
        "visual_track_ids": visual_track_ids,
        "global_visual_track_count": len(visual_track_ids),
        "animal_ids": sorted_tags,
        "raw_box_source_counts": dict(sorted(raw_box_source_counts.items())),
        "raw_association_source_counts": dict(sorted(raw_association_source_counts.items())),
        "box_source_counts": dict(sorted(box_source_counts.items())),
        "association_source_counts": dict(sorted(association_source_counts.items())),
        "sam2_consolidation": {
            "enabled": bool(consolidate_sam2_overlaps),
            "upstream_cleaned": bool(upstream_cleaned),
            "effective_mode": effective_consolidation_mode,
            "iou_threshold": float(sam2_overlap_iou_threshold),
            "containment_threshold": float(sam2_overlap_containment_threshold),
            "center_ratio_threshold": float(sam2_overlap_center_ratio_threshold),
            "yolo_kept": int(consolidation_totals.get("yolo_kept", 0)),
            "sam2_input": int(consolidation_totals.get("sam2_input", 0)),
            "sam2_suppressed_same_id": int(consolidation_totals.get("sam2_suppressed_same_id", 0)),
            "sam2_suppressed_by_yolo": int(consolidation_totals.get("sam2_suppressed_by_yolo", 0)),
            "sam2_suppressed_by_sam2_collision": int(
                consolidation_totals.get("sam2_suppressed_by_sam2_collision", 0)
            ),
            "sam2_kept_clean_fill": int(consolidation_totals.get("sam2_kept_clean_fill", 0)),
            "high_suppression_warnings": high_suppression_warnings,
        },
        "keypoint_present_observations": keypoint_present_observations,
        "bbox_only_observations": bbox_only_observations,
        "source_pose_order": EXPORTED_POSE_ORDER,
        "database_sha256": _sha256(database),
        "all_frames_continuous": True,
        "track_truncation": False,
        "detection_count_quantiles": {
            str(q): float(np.quantile(detection_counts, q)) for q in (0, 0.25, 0.5, 0.75, 1)
        },
        "maximum_simultaneous_detections": int(maximum_visible),
    }

    scale: dict[str, Any] = {
        "mode": "fixed_video_body_length",
        "reference_body_cm": LEGACY_REFERENCE_BODY_CM,
        "reference_body_px": reference,
        "cm_per_pixel": LEGACY_REFERENCE_BODY_CM / reference,
        "per_track_median_pixels": medians,
        "per_track_measurable_frames": samples,
        "estimator": "robust_reference_body_px(per-ID whole-video nose-tail medians)",
        "confidence_minimum": KEYPOINT_CONF_THRESHOLD,
        "measurable_pixel_range": [10, 300],
        "source_sha256": source["sha256"],
        "warnings": warnings,
    }
    if manifest_path is not None:
        scale["cage_calibration_reference"] = {
            "manifest_path": str(manifest_path.resolve()),
            "manifest_sha256": manifest_sha256,
            "cage_calibration": manifest_data.get("cage_calibration"),
            "effective_cage_calibration": manifest_data.get("effective_cage_calibration"),
        }
    return binding, scale


def annotate_events_with_rfid(
    events: list[dict[str, Any]],
    binding: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Enrich behavior events with RFID animal IDs while keeping numeric track IDs intact."""
    raw_map = binding.get("track_id_to_animal_id") or {}
    id_map: dict[int, str] = {}
    for key, value in raw_map.items():
        if value is None:
            continue
        try:
            id_map[int(key)] = str(value)
        except (TypeError, ValueError):
            continue

    def _resolve(track_id: Any) -> str | None:
        if track_id is None or isinstance(track_id, bool):
            return None
        try:
            tid = int(track_id)
        except (TypeError, ValueError):
            return None
        if tid < 0:
            return None
        return id_map.get(tid)

    semantics = str(binding.get("identity_semantics") or IDENTITY_SEMANTICS)
    enriched_events: list[dict[str, Any]] = []
    for event in events:
        enriched = copy.deepcopy(dict(event))
        enriched["animal_ids"] = [
            aid for mid in enriched.get("mouse_ids", ()) if (aid := _resolve(mid)) is not None
        ]
        enriched["actor_animal_id"] = _resolve(enriched.get("actor_id"))
        enriched["target_animal_id"] = _resolve(enriched.get("target_id"))
        enriched["identity_semantics"] = semantics

        participants = enriched.get("participants")
        if isinstance(participants, list):
            for participant in participants:
                if isinstance(participant, dict):
                    participant["animal_ids"] = [
                        aid
                        for tid in participant.get("track_ids", ())
                        if (aid := _resolve(tid)) is not None
                    ]

        roles = enriched.get("roles")
        if isinstance(roles, dict):
            init_aid = _resolve(roles.get("initiator_id"))
            tgt_aid = _resolve(roles.get("target_id"))
            roles["initiator_animal_id"] = init_aid if init_aid is not None else enriched["actor_animal_id"]
            roles["target_animal_id"] = tgt_aid if tgt_aid is not None else enriched["target_animal_id"]

        enriched_events.append(enriched)
    return enriched_events
