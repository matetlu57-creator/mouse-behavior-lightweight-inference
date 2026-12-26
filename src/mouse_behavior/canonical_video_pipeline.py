"""Bounded-memory canonical rule inference for a complete tracked video.

This is a separate route from the lightweight social FSM. Visual IDs come only
from the cache, and every published interval is an unconfirmed candidate.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import multiprocessing
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from mouse_behavior.behavior.hierarchy_assembler import assemble_hierarchical_output
from mouse_behavior.behavior.hierarchy_schema import behavior_layer, classify_social_dual_state
from mouse_behavior.behavior.individual_rules import DEFAULT_INDIVIDUAL_CONFIG, individual_rule_masks
from mouse_behavior.behavior.duration_policy import qualify_event_duration
from mouse_behavior.behavior.event_boundaries import EventBoundary
from mouse_behavior.behavior.reviewed_comparisons import ReviewedComparisonScope, bound_comparison_review, bind_comparison_review
from mouse_behavior.config import load_config
from mouse_behavior.evaluation.confirmed_rules import pair_rule_masks, policy_receipt, social_profiles, together_contact_evidence
from mouse_behavior.evaluation.exported_dataset_config import config_seed_parameters
from mouse_behavior.evaluation.exported_dataset_features import load_exported_features
from mouse_behavior.evaluation.exported_dataset_models import LABEL_TO_CANONICAL
from mouse_behavior.evaluation.group_event_rules import group_rule_candidates, isolation_candidates
from mouse_behavior.evaluation.group_heuristic_config import DEFAULT_GROUP_HEURISTIC_CONFIG
from mouse_behavior.evaluation.segment_export import _sha256, _write_json
from mouse_behavior.evaluation.social_event_geometry import observed_path_and_net, observed_motion_statistics
from mouse_behavior.evaluation.social_heuristic_config import (
    DEFAULT_SOCIAL_HEURISTIC_CONFIG,
    UNIFIED_SOCIAL_HEURISTIC_CONFIG,
)
from mouse_behavior.preprocessing.scale_resolution import robust_reference_body_px
from mouse_behavior.tracking.cache import _iter_cache_records

LOGGER = logging.getLogger(__name__)
DISPLAY_LABELS = {value: key for key, value in LABEL_TO_CANONICAL.items()}
ENABLED_BEHAVIORS = tuple(value for value in DISPLAY_LABELS if value not in {"grooming", "rearing"})
PAIR_LABELS = {"approach": "approach", "chasing": "chase", "attack": "attack",
               "together": "together", "head_contact": "nose_head_contact",
               "tail_contact": "nose_tail_contact"}


_VALID_GROUP_BACKENDS = ("heuristic", "dl_group_v3_1")
_DL_GROUP_SOURCE_MODULES = (
    "mouse_behavior.dl.group_data_v3",
    "mouse_behavior.dl.group_features_v3",
    "mouse_behavior.dl.group_models_v3",
    "mouse_behavior.dl.group_video_v3",
    "mouse_behavior.dl.group_v3_adapter",
)


def rule_execution_binding(
    parameters,
    posture_mode: str = "disabled",
    *,
    group_backend: str = "heuristic",
    group_model_dir: str | Path | None = None,
) -> dict:
    """Portable source closure plus the live values used by qualification.

    Source hashes alone cannot detect an in-memory default replacement. Record
    both module defaults and bound function defaults, including the full v3
    temporal configuration, so old events cannot acquire new qualification.
    """
    if group_backend not in _VALID_GROUP_BACKENDS:
        raise ValueError(f"group_backend must be one of {_VALID_GROUP_BACKENDS}, got {group_backend!r}")
    from mouse_behavior.evaluation.exported_dataset import EXPORTED_DATASET_SOURCE_FILES
    from mouse_behavior.behavior.duration_policy import resolve_duration_policy
    from mouse_behavior.behavior import individual_rules
    from mouse_behavior.evaluation import confirmed_rules, group_event_rules, group_heuristic_config, social_heuristic_config
    modules = [individual_rules, confirmed_rules, group_event_rules, group_heuristic_config, social_heuristic_config]
    functions = [pair_rule_masks, individual_rule_masks, group_rule_candidates, isolation_candidates]
    sources = {name.removeprefix("src/").removesuffix(".py").replace("/", ".")
               for name in EXPORTED_DATASET_SOURCE_FILES}
    sources.update((__name__, "mouse_behavior.behavior.duration_policy",
                    "mouse_behavior.behavior.event_boundaries",
                    "mouse_behavior.behavior.reviewed_comparisons",
                    "mouse_behavior.behavior.segment_clipping",
                    "mouse_behavior.behavior.segment_clipping_common",
                    "mouse_behavior.behavior.segment_clipping_group",
                    "mouse_behavior.behavior.segment_clipping_group_clustering",
                    "mouse_behavior.behavior.segment_clipping_group_dispersal",
                    "mouse_behavior.behavior.segment_clipping_group_motion",
                    "mouse_behavior.behavior.segment_clipping_individual",
                    "mouse_behavior.behavior.segment_clipping_social",
                    "mouse_behavior.behavior.segment_clipping_social_approach",
                    "mouse_behavior.behavior.segment_clipping_social_attack_chasing",
                    "mouse_behavior.behavior.segment_clipping_social_contact",
                    "mouse_behavior.evaluation.approach_events",
                    "mouse_behavior.visualization.behavior_packages", "mouse_behavior.evaluation.segment_export",
                    "mouse_behavior.tracking.cache"))
    if posture_mode == "v3_review":
        from mouse_behavior.behavior import posture_adapter, posture_measurements, posture_rules
        modules.extend((posture_adapter, posture_measurements, posture_rules))
        functions.append(posture_rules.infer_posture)
        sources.update(module.__name__ for module in (posture_adapter, posture_measurements, posture_rules))
        sources.add("mouse_behavior.behavior.review_reconciliation")
    model_manifest: dict[str, str] | None = None
    if group_backend == "dl_group_v3_1":
        from mouse_behavior.dl.group_v3_adapter import group_v3_model_manifest_sha256
        sources.update(_DL_GROUP_SOURCE_MODULES)
        model_manifest = group_v3_model_manifest_sha256(group_model_dir)
    defaults = {module.__name__: {name: asdict(value) for name, value in vars(module).items()
                                 if name.startswith("DEFAULT_") and is_dataclass(value) and not isinstance(value, type)}
                for module in modules}
    bound_defaults = {f"{function.__module__}.{function.__name__}": {
        name: asdict(parameter.default) for name, parameter in inspect.signature(function).parameters.items()
        if is_dataclass(parameter.default) and not isinstance(parameter.default, type)
    } for function in functions}
    policies = {behavior: resolve_duration_policy(behavior, parameters=parameters).as_dict()
                for behavior in sorted(DISPLAY_LABELS)}
    runtime = dict(schema_version=1, posture_mode=posture_mode, effective_parameters=asdict(parameters),
                   module_defaults=defaults, bound_function_defaults=bound_defaults, duration_policies=policies)
    if group_backend == "dl_group_v3_1":
        runtime["group_backend"] = group_backend
        runtime["group_model_manifest_sha256"] = model_manifest
    # Resolve the static adapter closure relative to the installed package, not
    # the checkout directory. Absolute installation paths are never identity keys.
    package = Path(__file__).resolve().parent
    hashes = {}
    for module in sorted(sources):
        relative = module.removeprefix("mouse_behavior.").replace(".", "/")
        path = package / f"{relative}.py"
        hashes[module] = _sha256(path)
    result = dict(rule_snapshot_schema=1, rule_runtime_snapshot=runtime,
                  rule_source_sha256=hashes, rule_policy=policy_receipt(),
                  effective_parameters=asdict(parameters), posture_mode=posture_mode)
    if group_backend == "dl_group_v3_1":
        result["group_backend"] = group_backend
        result["group_model_manifest_sha256"] = model_manifest
        if group_model_dir is not None:
            result["group_model_dir"] = str(group_model_dir)
    return result


def verify_rule_execution_binding(binding: dict, *, required: bool = True) -> None:
    """Reject unprovable legacy snapshots and changed source/default policies."""
    claims = {"rule_policy", "rule_source_sha256", "rule_runtime_snapshot", "rule_snapshot_schema"}
    if not required and not claims.intersection(binding):
        return
    if (binding.get("rule_snapshot_schema") != 1 or not isinstance(binding.get("rule_runtime_snapshot"), dict)
            or not isinstance(binding.get("effective_parameters"), dict)):
        raise ValueError("legacy rule snapshot is unsafe for rerender/export; rerun inference to migrate")
    from mouse_behavior.evaluation.exported_dataset_models import HeuristicParameters
    expected = rule_execution_binding(
        HeuristicParameters(**binding["effective_parameters"]),
        binding.get("posture_mode", "disabled"),
        group_backend=binding.get("group_backend", "heuristic"),
        group_model_dir=binding.get("group_model_dir"),
    )
    for key, value in expected.items():
        if binding.get(key) != value:
            raise ValueError(f"rule policy/source snapshot changed ({key}); rerun inference")


def video_info(video: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open source video: {video}")
        result = dict(path=str(video.resolve()), bytes=video.stat().st_size,
                      frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                      fps=float(capture.get(cv2.CAP_PROP_FPS)),
                      width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        capture.release()
    if result["frame_count"] <= 0 or not math.isfinite(result["fps"]) or result["fps"] <= 0:
        raise ValueError("source video has invalid frame count/FPS")
    return result


def _finite(value: Any) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _export_detection(payload: dict) -> dict:
    """Preserve observed IDs; convert internal left/right ears to export order."""
    track = payload.get("visual_track_id")
    if not isinstance(track, (int, np.integer)) or track < 0:
        raise ValueError("cache detection lacks a nonnegative tracker-owned visual_track_id")
    points = np.asarray(payload.get("keypoints_px"), float)
    confidence = np.asarray(payload.get("keypoint_conf"), float)
    box = np.asarray(payload.get("bbox_xyxy"), float)
    if points.shape != (7, 2) or confidence.shape != (7,) or box.shape != (4,):
        raise ValueError("cache detection has invalid seven-point pose/box schema")
    keypoints = [[_finite(points[index, 0]), _finite(points[index, 1]), _finite(confidence[index])]
                 for index in (0, 2, 1, 3, 4, 5, 6)]
    return dict(track_id=int(track), box=[_finite(v) for v in box], keypoints=keypoints,
                detection_confidence=_finite(payload.get("box_conf", 0)),
                class_id=int(payload.get("class_id", 0)))


class TrackStore:
    """SQLite is a bounded intermediate, not an identity or tracking layer."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def rows(self, start: int, end: int, *, rebase: bool = False) -> Iterator[dict]:
        connection = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            for (payload,) in connection.execute(
                "SELECT payload FROM frames WHERE frame>=? AND frame<? ORDER BY frame", (start, end)
            ):
                row = json.loads(payload)
                if rebase:
                    row["frame"] -= start
                    row["time"] = row["frame"] / row.pop("source_fps")
                else:
                    row.pop("source_fps", None)
                yield row
        finally:
            connection.close()

    def window(self, start: int, end: int) -> list[dict]:
        return list(self.rows(start, end, rebase=True))

    def write_tracks(self, path: Path, start: int, end: int) -> None:
        with path.open("x", encoding="utf-8") as handle:
            handle.write("[\n")
            for index, row in enumerate(self.rows(start, end, rebase=True)):
                if index:
                    handle.write(",\n")
                json.dump(row, handle, ensure_ascii=False, allow_nan=False)
            handle.write("\n]\n")


def _source_binding(video: Path, status: dict, receipt_path: Path | None,
                    expected_sha256: str | None) -> tuple[dict, dict]:
    info = video_info(video)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path else {}
    supplied = receipt.get("source_video", {})
    digest = expected_sha256 or supplied.get("sha256") or status.get("source_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("cache needs an explicit source SHA-256 or source receipt")
    actual = _sha256(video)
    if actual.lower() != digest.lower():
        raise ValueError("source SHA-256 does not match the authorized cache binding")
    info["sha256"] = actual
    if expected_sha256 and supplied.get("sha256") and supplied["sha256"].lower() != actual:
        raise ValueError("source receipt SHA-256 conflicts with explicit binding")
    if Path(status.get("video", "")).resolve() != video.resolve():
        raise ValueError("cache status belongs to another source video path")
    if supplied:
        if Path(supplied.get("path", "")).resolve() != video.resolve():
            raise ValueError("source receipt belongs to another video path")
        for field in ("bytes", "frame_count", "width", "height"):
            if field in supplied and int(supplied[field]) != info[field]:
                raise ValueError(f"source receipt {field} differs from source video")
        if "fps" in supplied and not math.isclose(float(supplied["fps"]), info["fps"], rel_tol=1e-6):
            raise ValueError("source receipt FPS differs from source video")
    return info, receipt


def bind_cache(video: Path, cache: Path, database: Path, *, source_receipt: Path | None = None,
               expected_source_sha256: str | None = None) -> tuple[dict, dict]:
    """Validate source, completion and every frame before accepting a pose cache."""
    if database.exists():
        raise FileExistsError(f"refusing to overwrite tracks database: {database}")
    status_path = cache / "yolo_results_status.json"
    status_hash = _sha256(status_path)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    source, supplied_receipt = _source_binding(video, status, source_receipt, expected_source_sha256)
    frames, fps = source["frame_count"], source["fps"]
    if (status.get("status") != "complete" or status.get("next_frame") != frames
            or status.get("total_frames") != frames):
        raise ValueError("pose cache is incomplete or source frame count differs")
    if not math.isclose(float(status.get("fps", 0)), fps, rel_tol=1e-6):
        raise ValueError("cache FPS differs from source video")
    if status.get("trajectory_schema_version", 0) < 1 or status.get("tracking_backend") != "ultralytics":
        raise ValueError("cache does not declare the supported tracker-owned trajectory schema")
    model = supplied_receipt.get("model")
    if (not isinstance(model, dict) or not isinstance(model.get("path"), str)
            or not model["path"].strip() or not isinstance(model.get("sha256"), str)
            or len(model["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in model["sha256"].lower())):
        raise ValueError("complete model binding path/SHA-256 is required in source_receipt")
    model_path = Path(model["path"])
    if not model_path.is_file():
        raise ValueError("model binding path must reference an existing file")
    if Path(status.get("model", "")).resolve() != model_path.resolve():
        raise ValueError("cache model path differs from source receipt")
    if _sha256(model_path) != model["sha256"].lower():
        raise ValueError("cache model SHA-256 differs from source receipt")
    chunks = sorted(cache.glob("yolo_results.*.*.pkl.gz"))
    if not chunks or len(chunks) != status.get("chunk_count"):
        raise ValueError("cache chunk count disagrees with completion status")
    chunk_hashes = {part.name: _sha256(part) for part in chunks}
    ids: set[int] = set()
    maximum_visible = 0
    detection_counts = []
    connection = sqlite3.connect(database)
    try:
        connection.execute("CREATE TABLE frames(frame INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        connection.execute("CREATE TABLE lengths(track INTEGER, pixels REAL)")
        count = 0
        for record in _iter_cache_records(cache):
            if type(record.get("frame")) is not int or record["frame"] != count:
                raise ValueError("cache frame indices must be continuous from zero without duplicates")
            if count >= frames:
                raise ValueError("cache extends beyond the source video")
            detections = [_export_detection(payload) for payload in record.get("pose_detections", [])]
            visible = [row["track_id"] for row in detections]
            if len(set(visible)) != len(visible):
                raise ValueError("duplicate visual ID inside one cache frame")
            ids.update(visible)
            maximum_visible = max(maximum_visible, len(visible))
            detection_counts.append(len(visible))
            row = dict(frame=count, time=count / fps, source_frame=count, source_time=count / fps,
                       source_fps=fps, detections=detections)
            connection.execute("INSERT INTO frames VALUES(?,?)", (count, json.dumps(row, allow_nan=False)))
            for detection in detections:
                ends = np.asarray(detection["keypoints"], float)[[0, 6]]
                if np.isfinite(ends).all() and ends[:, 2].min() >= .25:
                    length = float(np.linalg.norm(ends[0, :2] - ends[1, :2]))
                    if 10 <= length <= 300:
                        connection.execute("INSERT INTO lengths VALUES(?,?)", (detection["track_id"], length))
            count += 1
        if count != frames:
            raise ValueError(f"cache frame indices are not continuous through frame {frames - 1}")
        connection.execute("CREATE INDEX length_track ON lengths(track)")
        medians = {}
        samples = {}
        for track in sorted(ids):
            values = [v for (v,) in connection.execute("SELECT pixels FROM lengths WHERE track=?", (track,))]
            if values:
                medians[str(track)] = float(np.median(values))
                samples[str(track)] = len(values)
        if not medians:
            raise ValueError("source cache has no measurable nose-to-tail body length")
        connection.commit()
    finally:
        connection.close()
    if _sha256(status_path) != status_hash or any(_sha256(cache / name) != digest for name, digest in chunk_hashes.items()):
        raise ValueError("pose cache changed during binding")
    reference = robust_reference_body_px(list(medians.values()))
    warnings = ["Body-length scale is a video-wide estimate; perspective and posture remain sources of error."]
    if len(ids) > maximum_visible:
        warnings.append("Visual ID fragmentation is possible; visual IDs are not biological identities.")
    binding = dict(schema_version="1.0", source_video=source, cache_directory=str(cache.resolve()),
                   cache_status=status, cache_status_sha256=status_hash, chunk_sha256=chunk_hashes,
                   source_receipt_sha256=_sha256(source_receipt) if source_receipt else None,
                   model=model, visual_track_ids=sorted(ids), global_visual_track_count=len(ids),
                   detection_count_quantiles={str(q): float(np.quantile(detection_counts, q)) for q in (0, .25, .5, .75, 1)},
                   maximum_simultaneous_detections=maximum_visible, track_truncation=False,
                   database_sha256=_sha256(database), all_frames_continuous=True)
    scale = dict(mode="fixed_video_body_length", reference_body_cm=7.918,
                 reference_body_px=reference, cm_per_pixel=7.918 / reference,
                 per_track_median_pixels=medians, per_track_measurable_frames=samples,
                 estimator="robust_reference_body_px(per-ID whole-video nose-tail medians)",
                 confidence_minimum=.25, measurable_pixel_range=[10, 300],
                 source_sha256=source["sha256"], warnings=warnings)
    return binding, scale


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


_PIPELINE_DIRECTED_ROLE_NAMES: dict[str, tuple[str, str]] = {
    "approach": ("Approaching", "Approached"),
    "attack": ("Attacker", "Attacked"),
    "chase": ("Chasing", "Chased"),
    "nose_head_contact": ("Snout_contacting", "Head_contacted"),
    "nose_tail_contact": ("Snout_contacting", "Rear_contacted"),
}


def _event(behavior: str, ids, start: int, end: int, actor: int = -1, target: int = -1) -> dict:
    participants = []
    if actor >= 0 and target >= 0:
        role_names = _PIPELINE_DIRECTED_ROLE_NAMES.get(behavior)
        if role_names is not None:
            participants = [dict(role_name=name, role_key=name.lower(), track_ids=[track])
                            for name, track in zip(role_names, (actor, target))]
    return dict(behavior=DISPLAY_LABELS[behavior], canonical_behavior=behavior,
                mouse_ids=sorted(map(int, ids)), actor_id=actor, target_id=target,
                participants=participants, start_frame=start, end_frame=end,
                interval_semantics="source_frames_half_open", confidence="heuristic_candidate",
                screening_status="heuristic_candidate", requires_review=True)


def _evidence(event: dict, observed: np.ndarray, role_support: np.ndarray | None = None) -> dict:
    start, end = event["start_frame"], event["end_frame"]
    bounded = np.zeros(len(observed), bool)
    bounded[start:end] = True
    event["observed_all_participants_frame_intervals"] = _runs(observed & bounded)
    event["observed_all_participants_frame_count"] = int((observed & bounded).sum())
    event["inferred_or_partially_unobserved_frame_count"] = int((~observed & bounded).sum())
    if role_support is not None:
        event["role_status"] = "event_direction_with_measured_support" if event["actor_id"] >= 0 else "unknown"
        event["role_support_frame_intervals"] = _runs(role_support & bounded)
        event["role_unknown_frame_intervals"] = _runs(~role_support & bounded)
        event["role_support_frame_count"] = int((role_support & bounded).sum())
    return event


def _directed_events(mask: np.ndarray, actors: np.ndarray, targets: np.ndarray, ids: list,
                     canonical: str, observed: np.ndarray, *, fps: float,
                     actor_centers: dict[int, np.ndarray] | None = None,
                     min_actor_path_cm: float = 0.) -> list[dict]:
    result = []
    for start, end in _runs(mask):
        known = [(frame, int(actors[frame]), int(targets[frame])) for frame in range(start, end)
                 if actors[frame] in ids and targets[frame] in ids and actors[frame] != targets[frame]]
        if not known:
            if canonical != "approach" or actor_centers is None:
                result.append(_evidence(_event(canonical, ids, start, end), observed, np.zeros(len(mask), bool)))
            continue
        # Unknown rows remain inside the process; only a measured direction
        # reversal starts another event. The raw support ledger is never filled.
        begin, actor, target = start, known[0][1], known[0][2]
        segments = []
        for frame, a, b in known[1:]:
            if (a, b) != (actor, target):
                segments.append((begin, frame, actor, target))
                begin, actor, target = frame, a, b
        segments.append((begin, end, actor, target))
        for begin, stop, actor, target in segments:
            support = (actors == actor) & (targets == target) & observed
            event = _evidence(_event(canonical, ids, begin, stop, actor, target), observed, support)
            if canonical == "approach" and actor_centers is not None:
                path, _ = observed_path_and_net(actor_centers[actor][begin:stop], observed[begin:stop])
                if path + 1e-9 < min_actor_path_cm:
                    continue
                event["actor_observed_path_lower_bound_cm"] = path
            result.append(event)
    qualified = []
    for event in result:
        if not qualify_event_duration(event, fps)["ok"]:
            continue
        if canonical == "chase" and actor_centers is not None:
            start, end = event["start_frame"], event["end_frame"]
            statistics = [observed_motion_statistics(actor_centers[int(track)][start:end],
                observed[start:end], fps) for track in ids]
            if not _chase_travel_qualified(statistics):
                continue
        qualified.append(event)
    return qualified


def _chase_travel_qualified(statistics: list[dict]) -> bool:
    config = DEFAULT_SOCIAL_HEURISTIC_CONFIG
    return all(s["path_cm"] >= config.chasing_min_path_displacement_cm
               and s["net_cm"] >= config.chasing_min_net_displacement_cm
               and s["mean_speed_cm_s"] + 1e-9 >= config.chasing_min_mean_speed_cm_s
               for s in statistics)


def whole_range_isolation_audit(store: TrackStore, binding: dict, scale: dict, params) -> dict:
    """Whole-source distance veto; inference windows cannot hide a near frame.

    Centers use the loader's exact median neck/hips (all-points fallback) and
    point-confidence>=.25 definition. Visual IDs remain tracker observations.
    """
    summaries = {}
    info = binding["source_video"]
    review = bound_comparison_review(binding)
    excluded = set(review.pairs) if review else set()
    for row in store.rows(0, info["frame_count"]):
        ids, centers = [], []
        for detection in row["detections"]:
            points = np.asarray(detection.get("keypoints") or [], float)
            center = None
            if points.shape == (7, 3):
                good = np.isfinite(points).all(axis=1) & (points[:, 2] >= .25)
                if good.any():
                    body = np.array([3, 4, 5])
                    subset = body[good[body]]
                    center = np.median(points[subset if len(subset) else np.flatnonzero(good), :2], axis=0)
            if center is None:
                box = np.asarray(detection.get("box") or [], float)
                if box.shape == (4,) and np.isfinite(box).all() and (box[2:] > box[:2]).all():
                    center = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=float)
            if center is None:
                continue
            ids.append(int(detection["track_id"]))
            centers.append(center * scale["cm_per_pixel"])
        if len(ids) < 2:
            continue
        centers = np.asarray(centers)
        distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        for left, track in enumerate(ids):
            for right in range(left+1, len(ids)):
                if tuple(sorted((track, ids[right]))) in excluded:
                    distances[left, right] = distances[right, left] = np.inf
        for track, distance in zip(ids, distances.min(axis=1)):
            if not np.isfinite(distance):
                continue
            item = summaries.setdefault(str(track), dict(minimum_cm=float(distance), comparison_frames=0))
            item["minimum_cm"] = min(item["minimum_cm"], float(distance))
            item["comparison_frames"] += 1
    minimum_s = max(params.isolation_min_duration_s, DEFAULT_GROUP_HEURISTIC_CONFIG.isolation_min_duration_s)
    for item in summaries.values():
        item["observed_seconds"] = item["comparison_frames"] / info["fps"]
        item["qualified"] = (item["minimum_cm"] > params.isolation_distance_cm
                             and item["observed_seconds"] > minimum_s)
    return dict(scope="entire_bound_source_video_per_visual_id", distance_cm=params.isolation_distance_cm,
                comparator=">", minimum_observed_seconds=minimum_s, tracks=summaries,
                comparison_review=review.as_dict() if review else None)


def _individual_config(params, *, enable_posture_screen: bool = False):
    return replace(DEFAULT_INDIVIDUAL_CONFIG,
                   motion_speed_threshold_cm_s=params.individual_motion_speed_threshold_cm_s,
                   static_min_duration_s=params.stationary_min_duration_s,
                   moving_min_duration_s=params.moving_min_duration_s,
                   static_max_radius_cm=params.stationary_max_center_radius_cm,
                   static_transient_max_s=params.stationary_transient_max_duration_s,
                   static_transient_max_displacement_cm=params.stationary_transient_max_displacement_cm,
                   moving_pause_max_s=params.moving_stop_gap_s,
                   enable_posture_screen=enable_posture_screen)


def infer_window_events(rows: list[dict], fps: float, scale: dict, params, *,
                        posture_mode: str = "disabled",
                        comparison_review: ReviewedComparisonScope | None = None,
                        skip_collective_group: bool = False) -> tuple[list[dict], dict]:
    """Run the canonical three domains with every observed visual ID retained."""
    if posture_mode not in {"disabled", "v3_review", "calibrated"}:
        raise ValueError("posture_mode must be disabled, v3_review, or calibrated")
    if comparison_review is not None and not isinstance(comparison_review, ReviewedComparisonScope):
        raise ValueError("comparisons require an explicit source-bound human review scope")
    track_ids = sorted({d["track_id"] for row in rows for d in row["detections"]})
    audit = dict(track_ids=track_ids, track_truncation=False, frame_count=len(rows))
    if not track_ids:
        return [], audit
    fixed = dict(mode="fixed", cm_per_pixel=scale["cm_per_pixel"],
                 assumed_mouse_body_length_cm=scale["reference_body_cm"])
    with tempfile.TemporaryDirectory(prefix="canonical_features_") as temporary:
        tracks = Path(temporary) / "tracks.json"
        _write_json(tracks, rows)
        features = load_exported_features(tracks, fps=fps, max_tracks=max(2, len(track_ids)), scale_config=fixed)
    if features.track_selection_truncated or list(map(int, features.track_ids)) != track_ids:
        raise ValueError("canonical feature loading truncated visual IDs")
    result = []
    raw_bounds = scale.get("arena_bounds_cm") if isinstance(scale, dict) else None
    arena_bounds_cm = tuple(float(v) for v in raw_bounds) if raw_bounds is not None and len(raw_bounds) == 4 else None
    ind_cfg = _individual_config(params, enable_posture_screen=(posture_mode == "calibrated"))
    ind_res = individual_rule_masks(
        features.centers_cm, features.valid, fps, keypoints_cm=features.collective_keypoints_cm,
        boxes_cm=features.collective_boxes_cm, reference_body_cm=features.reference_body_cm,
        config=ind_cfg, arena_bounds_cm=arena_bounds_cm)
    individual = ind_res.masks
    from mouse_behavior.evaluation.exported_dataset_prediction import _individual_confidence_and_ambiguity
    individual_names = ("stationary", "moving", "grooming", "rearing") if posture_mode == "calibrated" else ("stationary", "moving")
    for name in individual_names:
        for slot, track in enumerate(features.track_ids):
            for start, end in _runs(individual[name][:, slot]):
                ev_ind = _evidence(_event(name, [track], start, end), features.valid[:, slot])
                ind_conf, ind_alts = _individual_confidence_and_ambiguity(
                    name, slot, int(track), start, end,
                    valid=features.valid, diagnostics=ind_res.diagnostics,
                    reference_body_cm=features.reference_body_cm,
                    motion_thresh_cm_s=ind_cfg.motion_speed_threshold_cm_s,
                )
                ev_ind["evidence_confidence"] = round(ind_conf, 6)
                if ind_alts:
                    ev_ind["ambiguous_alternatives"] = ind_alts
                result.append(ev_ind)
    roles: dict[str, np.ndarray] = {}
    unified_social_params = social_profiles(params, UNIFIED_SOCIAL_HEURISTIC_CONFIG)[0]
    social = pair_rule_masks(
        features,
        unified_social_params,
        social_config=UNIFIED_SOCIAL_HEURISTIC_CONFIG,
        roles=roles,
    )
    for name, canonical in PAIR_LABELS.items():
        for edge, (left, right) in enumerate(zip(features.pair_i, features.pair_j)):
            ids = [features.track_ids[left], features.track_ids[right]]
            observed = features.valid[:, left] & features.valid[:, right]
            mask = np.asarray(social[name][:, edge], bool)
            head_mask = np.asarray(social["head_contact"][:, edge], bool)
            tail_mask = np.asarray(social["tail_contact"][:, edge], bool)
            together_mask = np.asarray(social["together"][:, edge], bool)
            if (
                name in {"approach", "chasing", "attack", "head_contact", "tail_contact"}
                and (name + "_actor") in roles
                and (name + "_target") in roles
            ):
                actor = np.asarray(roles[name + "_actor"][:, edge], dtype=int)
                target = np.asarray(roles[name + "_target"][:, edge], dtype=int)
                directed = _directed_events(mask, actor, target, ids, canonical, observed, fps=fps)
                if name in {"head_contact", "tail_contact"}:
                    for ev in directed:
                        s_ev, e_ev = int(ev["start_frame"]), int(ev["end_frame"])
                        span = (np.arange(len(mask)) >= s_ev) & (np.arange(len(mask)) < e_ev)
                        co_tog_ivs = _runs(together_mask & mask & span)
                        dual_info = classify_social_dual_state(
                            canonical, ["together"] if co_tog_ivs else []
                        )
                        if dual_info is not None:
                            ev.update(dual_info)
                        ev["cooccurring_together_frame_intervals"] = co_tog_ivs
                        ev["cooccurring_frame_intervals"] = co_tog_ivs
                result.extend(directed)
            else:
                interaction = together_contact_evidence(features, edge) if name == "together" else None
                for start, end in _runs(mask):
                    event = _evidence(_event(canonical, ids, start, end), observed)
                    if interaction is not None:
                        contact, known = interaction
                        span = (np.arange(len(mask)) >= start) & (np.arange(len(mask)) < end)
                        co_head_ivs = _runs(head_mask & mask & span)
                        co_tail_ivs = _runs(tail_mask & mask & span)
                        co_union_ivs = _runs((head_mask | tail_mask) & mask & span)
                        co_list = [
                            beh
                            for beh, ivs in (
                                ("nose_head_contact", co_head_ivs),
                                ("nose_tail_contact", co_tail_ivs),
                            )
                            if ivs
                        ]
                        dual_info = classify_social_dual_state("together", co_list)
                        if dual_info is not None:
                            event.update(dual_info)
                        event["cooccurring_head_contact_frame_intervals"] = co_head_ivs
                        event["cooccurring_tail_contact_frame_intervals"] = co_tail_ivs
                        event["cooccurring_frame_intervals"] = co_union_ivs
                        event.update(
                            interaction_status=("contact_geometry_present" if contact[start:end].any()
                                                else "no_contact_geometry_observed" if known[start:end].all()
                                                else "contact_geometry_unknown"),
                            contact_geometry_frame_intervals=_runs(contact & mask & span),
                            contact_geometry_known_frame_intervals=_runs(known & mask & span),
                            interaction_semantics="endpoint proximity evidence; physical interaction requires review")
                    elif name in {"head_contact", "tail_contact"}:
                        span = (np.arange(len(mask)) >= start) & (np.arange(len(mask)) < end)
                        co_tog_ivs = _runs(together_mask & mask & span)
                        dual_info = classify_social_dual_state(
                            canonical, ["together"] if co_tog_ivs else []
                        )
                        if dual_info is not None:
                            event.update(dual_info)
                        event["cooccurring_together_frame_intervals"] = co_tog_ivs
                        event["cooccurring_frame_intervals"] = co_tog_ivs
                    result.append(event)
    collective_candidates = () if skip_collective_group else group_rule_candidates(features, params, ())
    candidates = (*collective_candidates, *isolation_candidates(features, params,
        excluded_pairs=comparison_review.pairs if comparison_review else ()))
    audit["isolation_comparison_review"] = comparison_review.as_dict() if comparison_review else None
    slots = {int(track): slot for slot, track in enumerate(features.track_ids)}
    for candidate in candidates:
        if candidate.frame_intervals is None:
            raise ValueError("group rule returned score-only evidence without event frames")
        observed = features.valid[:, [slots[int(track)] for track in candidate.target_ids]].all(axis=1)
        for start, end in candidate.frame_intervals:
            event = _evidence(_event(candidate.behavior, candidate.target_ids, start, end), observed)
            if candidate.cohesion is not None:
                event["cohesion"] = candidate.cohesion
            if candidate.core_mouse_ids is not None:
                event["core_mouse_ids"] = list(candidate.core_mouse_ids)
                event["peripheral_mouse_ids"] = sorted(set(candidate.target_ids) - set(candidate.core_mouse_ids))
            if candidate.support_frame_intervals is not None:
                event["canonical_support_frame_intervals"] = [
                    (max(start, a), min(end, b)) for a, b in candidate.support_frame_intervals
                    if max(start, a) < min(end, b)]
            if candidate.behavior == "isolation":
                unknown = np.zeros(len(features.valid), bool)
                unknown[start:end] = True
                for low, high in event["canonical_support_frame_intervals"]:
                    unknown[low:high] = False
                event["unknown_comparison_frame_intervals"] = _runs(unknown)
                event["unknown_comparison_frame_count"] = int(unknown.sum())
                event["unknown_comparisons_are_not_far_evidence"] = True
            result.append(event)
    if posture_mode == "v3_review":
        from mouse_behavior.behavior.posture_adapter import infer_posture_rows
        # Per-window feature dumps can expand a short video's receipt to GBs.
        # The independent candidate/support ledgers and events are retained;
        # optional diagnostic window details do not change classification.
        posture_events, posture_audit = infer_posture_rows(rows, fps, track_ids=track_ids, diagnostics=False)
        for event in posture_events:
            slot = slots[event["mouse_ids"][0]]
            result.append(_evidence(event, features.valid[:, slot]))
        audit["posture_review"] = posture_audit
    qualified = []
    audit["duration_rejected"] = []
    for event in result:
        qualification = qualify_event_duration(event, fps, parameters=params)
        if qualification["ok"]:
            event["boundary"] = EventBoundary(event["start_frame"], event["end_frame"],
                event["start_frame"], event["end_frame"], fps).as_dict()
            qualified.append(event)
        else:
            audit["duration_rejected"].append(dict(event=event, qualification=qualification))
    return qualified, audit


def merge_events(events: list[dict]) -> list[dict]:
    """Join touching support only for the identical behavior, IDs and roles."""
    groups = defaultdict(list)
    for event in events:
        confirmation_end = event["end_frame"] if event["canonical_behavior"] == "social_clustering" else None
        key = (event["canonical_behavior"], tuple(event["mouse_ids"]), event.get("actor_id", -1),
               event.get("target_id", -1), json.dumps(event.get("participants", []), sort_keys=True), confirmation_end)
        groups[key].append(dict(event))
    merged = []
    for rows in groups.values():
        current = None
        for row in sorted(rows, key=lambda value: (value["start_frame"], value["end_frame"])):
            if current is not None and row["start_frame"] <= current["end_frame"]:
                current["end_frame"] = max(current["end_frame"], row["end_frame"])
                for field, value in row.items():
                    if field.endswith("_frame_intervals"):
                        current[field] = sorted(current.get(field, []) + value)
                    elif field == "inference_parent_contexts":
                        current[field] = current.get(field, []) + value
            else:
                current = row
                merged.append(current)
    merged.sort(key=lambda row: (row["start_frame"], row["end_frame"], row["canonical_behavior"], row["mouse_ids"]))
    for row in merged:
        if "inference_parent_contexts" in row:
            row["inference_parent_contexts"] = [json.loads(value) for value in sorted({
                json.dumps(item, sort_keys=True) for item in row["inference_parent_contexts"]})]
        for field in list(row):
            if field.endswith("_frame_intervals"):
                intervals = []
                for begin, end in sorted(row[field]):
                    if intervals and begin <= intervals[-1][1]:
                        intervals[-1][1] = max(end, intervals[-1][1])
                    else:
                        intervals.append([begin, end])
                row[field] = intervals
                row[field.replace("_intervals", "_count")] = sum(b - a for a, b in intervals)
        if "observed_all_participants_frame_count" in row:
            row["inferred_or_partially_unobserved_frame_count"] = row["end_frame"] - row["start_frame"] - row["observed_all_participants_frame_count"]
        if row["canonical_behavior"] == "together":
            row["interaction_status"] = (
                "contact_geometry_present" if row.get("contact_geometry_frame_count", 0)
                else "no_contact_geometry_observed"
                if row.get("contact_geometry_known_frame_count", 0) == row["end_frame"] - row["start_frame"]
                else "contact_geometry_unknown")
        if "boundary" in row:
            fps = row["boundary"]["fps"]
            row["boundary"] = EventBoundary(row["start_frame"], row["end_frame"],
                row["start_frame"], row["end_frame"], fps).as_dict()
        identity = json.dumps(row, sort_keys=True, allow_nan=False).encode()
        row["event_id"] = f"{row['canonical_behavior']}_{row['start_frame']:08d}_{row['end_frame']:08d}_{hashlib.sha256(identity).hexdigest()[:10]}"
    return merged


def _infer_core_task(spec: tuple) -> tuple[list[dict], dict]:
    database, fps, scale, params, begin, end, window_start, window_end, posture_mode = spec[:9]
    comparison_review = spec[9] if len(spec) > 9 else None
    skip_collective_group = bool(spec[10]) if len(spec) > 10 else False
    rows = TrackStore(Path(database)).window(window_start, window_end)
    selected, audit = infer_window_events(rows, fps, scale, params, posture_mode=posture_mode,
                                         comparison_review=comparison_review,
                                         skip_collective_group=skip_collective_group)
    audit.update(window_start=window_start, window_end=window_end, core_start=begin, core_end=end)
    events = []
    for event in selected:
        start = max(begin, event["start_frame"] + window_start)
        stop = min(end, event["end_frame"] + window_start)
        if start < stop:
            cropped = {**event, "start_frame": start, "end_frame": stop}
            for field, value in event.items():
                if field.endswith("_frame_intervals"):
                    cropped[field] = [(max(start, a + window_start), min(stop, b + window_start))
                                      for a, b in value if max(start, a + window_start) < min(stop, b + window_start)]
            loses_endpoint_semantics = (event["canonical_behavior"] in {"approach", "dispersal", "social_clustering"}
                                       and (start != event["start_frame"] + window_start
                                            or stop != event["end_frame"] + window_start))
            loses_duration = not qualify_event_duration(cropped, fps, parameters=params)["ok"]
            loses_complete_boundary = (start != event["start_frame"] + window_start
                                       or stop != event["end_frame"] + window_start)
            if loses_complete_boundary:
                # A complete qualified parent is real inferred evidence. Retain
                # it instead of padding a shortened fragment. Approach's final
                # proximity and Dispersal's confirmed separation belong to the
                # complete process; duration alone cannot certify a core cut.
                cropped = {**event, "start_frame": event["start_frame"] + window_start,
                           "end_frame": event["end_frame"] + window_start}
                for field, value in event.items():
                    if field.endswith("_frame_intervals"):
                        cropped[field] = [(a + window_start, b + window_start) for a, b in value]
                if loses_duration:
                    cropped["retained_complete_parent_for_duration"] = True
                if loses_endpoint_semantics:
                    cropped["retained_complete_parent_for_semantics"] = True
                cropped["retained_complete_parent_for_boundary"] = True
            if qualify_event_duration(cropped, fps, parameters=params)["ok"]:
                cropped["inference_parent_contexts"] = [dict(
                    process_start=event["start_frame"] + window_start,
                    process_end=event["end_frame"] + window_start,
                    context_start=window_start, context_end=window_end)]
                cropped["boundary"] = EventBoundary(cropped["start_frame"], cropped["end_frame"],
                    cropped["start_frame"], cropped["end_frame"], fps).as_dict()
                events.append(cropped)
    return events, audit


def infer_video_events(store: TrackStore, binding: dict, scale: dict, params, *,
                       core_seconds: float = 20, context_seconds: float = 10,
                       workers: int = 1, posture_mode: str = "disabled",
                       enable_fine_cropping: bool = True,
                       max_events_per_behavior: int | None = None,
                       enforce_hierarchical_arbitration: bool = True,
                       group_backend: str = "heuristic",
                       group_model_dir: str | Path | None = None,
                       group_device: str = "auto",
                       group_macro_window_s: float = 180.0,
                       group_macro_overlap_s: float = 30.0,
                       group_use_id_recovery: bool = False) -> tuple[list[dict], dict]:
    if group_backend not in _VALID_GROUP_BACKENDS:
        raise ValueError(f"group_backend must be one of {_VALID_GROUP_BACKENDS}, got {group_backend!r}")
    if group_use_id_recovery:
        raise ValueError(
            "group_use_id_recovery=True is disabled: missing identities must not be inferred from position/pose/motion"
        )
    use_dl_group = (group_backend == "dl_group_v3_1")
    fps, total = binding["source_video"]["fps"], binding["source_video"]["frame_count"]
    if not math.isfinite(core_seconds) or core_seconds <= 0 or not math.isfinite(context_seconds) or context_seconds < 10:
        raise ValueError("core seconds must be positive and context must be at least 10 seconds")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if max_events_per_behavior is not None and (type(max_events_per_behavior) is not int or max_events_per_behavior < 1):
        raise ValueError("max_events_per_behavior must be None or a positive integer")
    core, context = max(1, round(core_seconds * fps)), math.ceil(context_seconds * fps)
    specs = []
    comparison_review = bound_comparison_review(binding)
    for begin in range(0, total, core):
        end = min(total, begin + core)
        window_start, window_end = max(0, begin - context), min(total, end + context)
        specs.append((str(store.path.resolve()), fps, scale, params, begin, end, window_start, window_end, posture_mode,
                      comparison_review, use_dl_group))
    # Only small immutable task descriptions cross process boundaries. Each
    # child reads its own bounded context from SQLite in read-only mode.
    completed = []

    def collect(result):
        completed.append(result)
        audit = result[1]
        LOGGER.info("[canonical rules] finished core %d..%d/%d, window IDs %d (%d/%d cores)",
                    audit["core_start"], audit["core_end"], total, len(audit["track_ids"]), len(completed), len(specs))

    if workers == 1:
        for spec in specs:
            collect(_infer_core_task(spec))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = [executor.submit(_infer_core_task, spec) for spec in specs]
            for future in as_completed(futures):
                collect(future.result())
    completed.sort(key=lambda value: value[1]["core_start"])
    events, audits = [], []
    for selected, audit in completed:
        events.extend(selected)
        audits.append(audit)
    posture_resolution = {}
    if posture_mode == "v3_review":
        from mouse_behavior.behavior.posture_adapter import resolve_posture_window_audits
        posture_events, posture_resolution = resolve_posture_window_audits(audits, fps)
        events = [event for event in events if event.get("posture_engine") != "v3_decoupled"] + posture_events
    merged = merge_events(events)
    dl_group_audit: dict[str, Any] = {}
    if use_dl_group:
        from mouse_behavior.dl.group_v3_adapter import infer_group_v3_from_store
        dl_events, dl_group_audit = infer_group_v3_from_store(
            store,
            binding,
            scale,
            model_dir=group_model_dir,
            device=group_device,
            macro_window_s=group_macro_window_s,
            macro_overlap_s=group_macro_overlap_s,
            enforce_rules=True,
            use_id_recovery=group_use_id_recovery,
            parameters=params,
        )
        merged.extend(dl_events)
    isolation_audit = whole_range_isolation_audit(store, binding, scale, params)
    # Mean speed is not monotone under overlapping-window unions: two fast
    # qualifying parents can share their fastest portion. Recheck the union
    # from the bound observations, rather than borrowing either parent's mean.
    motion_rejections = []
    approach_rejections = []
    retained = []
    for event in merged:
        if (event["canonical_behavior"] == "isolation"
                and not all(isolation_audit["tracks"].get(str(track), {}).get("qualified", False)
                            for track in event["mouse_ids"])):
            continue
        if event["canonical_behavior"] == "chase":
            ids = event["mouse_ids"]
            rows = store.window(event["start_frame"], event["end_frame"])
            for row in rows:
                row["detections"] = [d for d in row["detections"] if d["track_id"] in ids]
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "tracks.json"
                _write_json(path, rows)
                features = load_exported_features(path, fps=fps, max_tracks=2,
                    scale_config=dict(mode="fixed", cm_per_pixel=scale["cm_per_pixel"],
                                      assumed_mouse_body_length_cm=scale["reference_body_cm"]))
            joint = features.valid.all(axis=1)
            statistics = [observed_motion_statistics(features.centers_cm[:, slot], joint, fps)
                          for slot in range(len(features.track_ids))]
            if len(statistics) != 2 or not _chase_travel_qualified(statistics):
                motion_rejections.append(dict(event_id=event["event_id"], statistics=statistics))
                continue
            event["observed_motion_by_track"] = {str(int(track)): statistics[slot]
                for slot, track in enumerate(features.track_ids)}
        retained.append(event)
    merged = retained
    posture_conflicts = {}
    if posture_mode == "v3_review":
        from mouse_behavior.behavior.review_reconciliation import defer_static_posture_conflicts
        formal, review, posture_conflicts = defer_static_posture_conflicts(merged, fps, parameters=params)
        merged = sorted(formal + review, key=lambda event: (
            event["start_frame"], event["end_frame"], event["event_id"]))
    refinement_audit: dict[str, Any] = {}
    selection_audit: dict[str, Any] = {}
    from mouse_behavior.behavior.segment_clipping import (
        _deduplicate_same_behavior_overlaps,
        find_same_behavior_target_overlaps,
        refine_behavior_segments,
        select_behavior_segments,
    )
    from mouse_behavior.behavior.segment_clipping_common import _observed_support_intervals
    if enable_fine_cropping or max_events_per_behavior is not None:
        if enable_fine_cropping:
            merged, refinement_audit = refine_behavior_segments(
                merged,
                store,
                binding,
                scale=scale,
                parameters=params,
                enable_huddle_sliding=(scale is not None),
                enable_approach_requalification=False,
                enable_fine_cropping=True,
                discover_id_switch_chasing=True,
                deduplicate_overlapping=True,
            )
            for event in merged:
                if "parent_candidate_event_id" in event or event.get("id_membership_relaxed"):
                    s_ev, e_ev = int(event["start_frame"]), int(event["end_frame"])
                    mids_ev = {int(m) for m in event.get("mouse_ids", ())}
                    is_idsw = bool(event.get("has_visual_id_switch"))
                    obs_mask = np.zeros(max(0, e_ev - s_ev), dtype=bool)
                    for row in store.rows(s_ev, e_ev):
                        fn = int(row.get("source_frame", row.get("frame", -1)))
                        if s_ev <= fn < e_ev:
                            present = {int(d["track_id"]) for d in row.get("detections", ()) if "track_id" in d}
                            obs_mask[fn - s_ev] = (len(mids_ev & present) >= 2) if is_idsw else mids_ev.issubset(present)
                    obs_intervals = _observed_support_intervals(obs_mask, s_ev)
                    obs_count = int(obs_mask.sum())
                    event["observed_all_participants_frame_intervals"] = obs_intervals
                    event["observed_all_participants_frame_count"] = obs_count
                    event["inferred_or_partially_unobserved_frame_count"] = max(0, (e_ev - s_ev) - obs_count)
        merged, selection_audit = select_behavior_segments(
            merged,
            store=store,
            binding=binding,
            max_per_behavior=max_events_per_behavior,
            require_closed_boundaries=False,
            require_endpoint_visibility=False,
            strict_non_overlapping_same_ids=True,
            strict_non_overlapping_shared_mouse=True,
        )
    else:
        # Even if fine-cropping is explicitly disabled for raw diagnostics, never
        # emit overlapping segments for the same behavior and same/shared mouse ID(s).
        merged, dropped_overlaps = _deduplicate_same_behavior_overlaps(
            merged,
            fps,
            params=params,
            strict_shared_mouse=True,
        )
        selection_audit = {
            "total_input_events": len(merged) + dropped_overlaps,
            "total_selected_events": len(merged),
            "max_per_behavior": None,
            "rejected_counts": {"duplicate_or_overlapping": dropped_overlaps},
        }
    if enable_fine_cropping:
        from mouse_behavior.behavior.segment_clipping_common import qualify_clip_duration as _duration_check
    else:
        _duration_check = qualify_event_duration

    hier_audit: dict[str, Any] = {}
    hier_cons: dict[str, Any] = {}
    if enforce_hierarchical_arbitration:
        # Top-down 3-layer arbitration & containment assembly (Group -> Social -> Individual):
        # preserves any non-canonical review events (e.g. posture_review) untouched while enforcing
        # strict single-group per mouse per frame, Attack>Chase>Contact>Approach>Together social
        # exclusivity, Isolation physical consistency, and bidirectional parent/child links.
        canonical_events = [
            ev for ev in merged
            if behavior_layer(str(ev.get("canonical_behavior") or ev.get("behavior") or "")) is not None
        ]
        review_passthrough = [
            ev for ev in merged
            if behavior_layer(str(ev.get("canonical_behavior") or ev.get("behavior") or "")) is None
        ]
        hier_out = assemble_hierarchical_output(
            canonical_events,
            fps=fps,
            total_frames=total,
            enforce_single_group_per_frame=True,
            enforce_social_exclusivity=True,
            enforce_isolation_consistency=True,
            allow_together_contact_cooccurrence=True,
        )
        arbitrated_canonical = [
            ev for ev in hier_out.flatten_to_events_json()
            if _duration_check(ev, fps, parameters=params)["ok"]
        ]
        if len(arbitrated_canonical) != len(hier_out.all_events()):
            hier_out = assemble_hierarchical_output(
                arbitrated_canonical,
                fps=fps,
                total_frames=total,
                enforce_single_group_per_frame=True,
                enforce_social_exclusivity=True,
                enforce_isolation_consistency=True,
                allow_together_contact_cooccurrence=True,
            )
            arbitrated_canonical = hier_out.flatten_to_events_json()
        merged = sorted(
            arbitrated_canonical + review_passthrough,
            key=lambda event: (event["start_frame"], event["end_frame"], event["event_id"]),
        )
        hier_audit = hier_out.arbitration_audit
        hier_cons = hier_out.containment_consistency_audit()
    overlap_conflicts = find_same_behavior_target_overlaps(merged, shared_mouse=True)
    if overlap_conflicts:
        raise ValueError(f"overlapping same-behavior shared-mouse events escaped deduplication: {overlap_conflicts[:3]}")
    for event in merged:
        if not _duration_check(event, fps, parameters=params)["ok"]:
            raise ValueError("merged event lost standalone duration qualification")
        contexts = event.get("inference_parent_contexts", [])
        if contexts:
            start, end = event["start_frame"], event["end_frame"]
            if "parent_candidate_event_id" in event:
                start_closed = any(c["context_start"] < start < c["context_end"] for c in contexts)
                end_closed = any(c["context_start"] < end < c["context_end"] for c in contexts)
            else:
                start_closed = any(c["process_start"] == start and start > c["context_start"] for c in contexts)
                end_closed = any(c["process_end"] == end and end < c["context_end"] for c in contexts)
            event["process_boundary_status"] = dict(
                start_closed_in_context=start_closed,
                end_closed_in_context=end_closed,
                starts_at_source_boundary=start == 0, ends_at_source_boundary=end == total,
                minimum_duration_used_as_crop_length=False,
                meaning="Rule-defined endpoints; context/source truncation is not a witnessed biological end")
    return merged, dict(windows=audits, core_seconds=core_seconds, context_seconds=context_seconds,
                                     merged_chase_motion_rejections=motion_rejections,
                                     merged_approach_semantic_rejections=approach_rejections,
                                     whole_range_isolation_audit=isolation_audit,
                                     global_posture_resolution=posture_resolution,
                                     static_posture_conflicts=posture_conflicts,
                                     segment_refinement_audit=refinement_audit,
                                     segment_selection_audit=selection_audit,
                                     hierarchical_arbitration_audit=hier_audit,
                                     hierarchical_containment_consistency=hier_cons,
                                     social_config_name="UNIFIED_SOCIAL_HEURISTIC_CONFIG",
                                     group_backend=group_backend,
                                     dl_group_audit=dl_group_audit,
                                     enable_fine_cropping=enable_fine_cropping,
                                     max_events_per_behavior=max_events_per_behavior,
                                     workers=workers, track_truncation=False, boundary_approximation=True,
                                     boundary_note="Bounded context can change events requiring history beyond the context. Every qualified parent overlapping a core retains its complete inferred bounds; only identical behavior/IDs/roles can merge overlapping contexts. Minimum duration is a gate, never a requested crop length. No observations are fabricated; measured support remains separate.")


def infer_all_behavior_events(
    store: TrackStore,
    binding: dict,
    scale: dict,
    params,
    *,
    core_seconds: float = 20,
    context_seconds: float = 10,
    workers: int = 1,
    enable_fine_cropping: bool = True,
    max_events_per_behavior: int | None = None,
    group_backend: str = "heuristic",
    group_model_dir: str | Path | None = None,
    group_device: str = "auto",
    group_macro_window_s: float = 180.0,
    group_macro_overlap_s: float = 30.0,
    group_use_id_recovery: bool = False,
) -> tuple[list[dict], dict]:
    """Infer all 15 retained behaviors with modular fine-cropping and no segment count cap."""
    return infer_video_events(
        store,
        binding,
        scale,
        params,
        core_seconds=core_seconds,
        context_seconds=context_seconds,
        workers=workers,
        posture_mode="calibrated",
        enable_fine_cropping=enable_fine_cropping,
        max_events_per_behavior=max_events_per_behavior,
        group_backend=group_backend,
        group_model_dir=group_model_dir,
        group_device=group_device,
        group_macro_window_s=group_macro_window_s,
        group_macro_overlap_s=group_macro_overlap_s,
        group_use_id_recovery=group_use_id_recovery,
    )


def _parse_clip_behaviors(clip_behaviors: Sequence[str] | str | None) -> set[str] | None:
    """Normalize and validate an optional behavior allow-list for clip export."""
    if clip_behaviors is None:
        return None
    from mouse_behavior.behavior.segment_clipping_common import (
        MIN_CLIP_DURATION_S_BY_BEHAVIOR,
        normalize_behavior_key,
    )

    if isinstance(clip_behaviors, str):
        raw_items = [part.strip() for part in clip_behaviors.split(",") if part.strip()]
    elif isinstance(clip_behaviors, (bytes, bytearray, bool)):
        raise ValueError("clip_behaviors must be None, a comma-separated string, or a sequence of behavior names")
    else:
        try:
            raw_items = []
            for item in clip_behaviors:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"invalid clip behavior entry: {item!r}")
                raw_items.append(item.strip())
        except TypeError as exc:
            raise ValueError(
                "clip_behaviors must be None, a comma-separated string, or a sequence of behavior names"
            ) from exc
    if not raw_items:
        raise ValueError("clip_behaviors must specify at least one valid behavior name")
    allowed: set[str] = set()
    for item in raw_items:
        key = normalize_behavior_key(item)
        if key not in MIN_CLIP_DURATION_S_BY_BEHAVIOR:
            raise ValueError(f"unknown clip behavior: {item!r}")
        allowed.add(key)
    return allowed


def run_pipeline(video: Path, cache: Path | None, output: Path, config: Path, *,
                 mode: str = "all", source_receipt: Path | None = None,
                 expected_source_sha256: str | None = None, events_from: Path | None = None,
                 core_seconds: float = 20, context_seconds: float = 10, workers: int = 1,
                 clip_workers: int = 1, clip_preset: str = "veryfast", posture_mode: str = "disabled",
                 clip_context_seconds: float = 0., original_video: bool = False, clip_codec: str = "libx264",
                 comparison_reviews: Path | None = None, comparison_sample_id: str | None = None,
                 comparison_tracks: Path | None = None, target_overlay: bool = False,
                 enable_fine_cropping: bool = True, max_events_per_behavior: int | None = None,
                 top_layer_only: bool = True,
                 clip_behaviors: Sequence[str] | str | None = None,
                 group_backend: str = "heuristic",
                 group_model_dir: str | Path | None = None,
                 group_device: str = "auto",
                 group_macro_window_s: float = 180.0,
                 group_macro_overlap_s: float = 30.0,
                 group_use_id_recovery: bool = False) -> dict:
    """Create a new independently inspectable run; never overwrite a prior run."""
    from mouse_behavior.visualization.behavior_packages import export_packages, render_full_package, reuse_full_package, write_manifests
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite run: {output}")
    review_inputs = (comparison_reviews, comparison_sample_id, comparison_tracks)
    if any(value is not None for value in review_inputs) and not all(value is not None for value in review_inputs):
        raise ValueError("comparison review requires its manifest, exact sample ID and original normalized tracks")
    if comparison_reviews is not None and events_from is not None:
        raise ValueError("comparison reviews cannot change persisted inference; rerun inference with the review")
    if mode not in {"all", "infer", "full", "clips"}:
        raise ValueError(f"unknown pipeline mode: {mode}")
    if type(clip_workers) is not int or clip_workers < 1:
        raise ValueError("clip workers must be a positive integer")
    if clip_preset not in ("veryfast", "ultrafast"):
        raise ValueError("clip preset must be veryfast or ultrafast")
    if not math.isfinite(clip_context_seconds) or clip_context_seconds < 0:
        raise ValueError("clip context seconds must be finite and nonnegative")
    if type(original_video) is not bool:
        raise ValueError("original_video must be a boolean")
    if type(target_overlay) is not bool or (target_overlay and original_video):
        raise ValueError("target_overlay must be a boolean and cannot be combined with original_video")
    if clip_codec not in {"libx264", "h264_nvenc"}:
        raise ValueError("clip codec must be libx264 or h264_nvenc")
    if posture_mode not in {"disabled", "v3_review", "calibrated"}:
        raise ValueError("posture_mode must be disabled, v3_review, or calibrated")
    if type(enable_fine_cropping) is not bool:
        raise ValueError("enable_fine_cropping must be a boolean")
    if type(top_layer_only) is not bool:
        raise ValueError("top_layer_only must be a boolean")
    if group_backend not in _VALID_GROUP_BACKENDS:
        raise ValueError(f"group_backend must be one of {_VALID_GROUP_BACKENDS}, got {group_backend!r}")
    if group_use_id_recovery:
        raise ValueError(
            "group_use_id_recovery=True is disabled: missing identities must not be inferred from position/pose/motion"
        )
    allowed_clip_behaviors = _parse_clip_behaviors(clip_behaviors)
    if events_from is None and mode in {"all", "clips"} and not enable_fine_cropping:
        raise ValueError("enable_fine_cropping=True is required when exporting clips (mode='all' or 'clips')")
    output.mkdir(parents=True)
    enabled_list = list(DISPLAY_LABELS) if posture_mode == "calibrated" else list(ENABLED_BEHAVIORS)
    disabled_list = [] if posture_mode == "calibrated" else ["grooming", "rearing"]
    route_label = (
        "canonical confirmed_rules + individual_rules + dl_group_v3_1 (isolation heuristic)"
        if group_backend == "dl_group_v3_1"
        else "canonical confirmed_rules + individual_rules + group_event_rules"
    )
    receipt: dict[str, Any] = dict(status="running", mode=mode, requires_review=True,
                                  route=route_label,
                                  group_backend=group_backend,
                                  enabled_behaviors=enabled_list, disabled_behaviors=disabled_list)
    receipt.update(posture_mode=posture_mode,
                   posture_review_behaviors=["grooming", "rearing"] if posture_mode in {"v3_review", "calibrated"} else [],
                   enable_fine_cropping=enable_fine_cropping,
                   max_events_per_behavior=max_events_per_behavior)
    _write_json(output / "run_receipt.json", receipt)
    try:
        prior = None
        if events_from:
            prior = json.loads((events_from / "run_receipt.json").read_text(encoding="utf-8"))
            if prior.get("status") != "complete":
                raise ValueError("render-only input run is not complete")
            if prior.get("mode") not in {"all", "infer", "full", "clips"}:
                raise ValueError("render-only input run has unknown mode")
            binding = json.loads((events_from / "input_binding.json").read_text(encoding="utf-8"))
            scale = json.loads((events_from / "scale_receipt.json").read_text(encoding="utf-8"))
            if _sha256(video) != binding["source_video"]["sha256"]:
                raise ValueError("render-only source SHA-256 mismatch")
            ledger = prior.get("payload_sha256", {})
            for name in ("events.json", "tracks.sqlite", "scale_receipt.json", "input_binding.json"):
                if name not in ledger or _sha256(events_from / name) != ledger[name]:
                    raise ValueError(f"render-only input changed: {name}")
            verify_rule_execution_binding(binding)
            events = json.loads((events_from / "events.json").read_text(encoding="utf-8"))
            shutil.copy2(events_from / "tracks.sqlite", output / "tracks.sqlite")
            store = TrackStore(output / "tracks.sqlite")
            receipt["events_from"] = str(events_from.resolve())
            receipt["inference_receipt"] = prior
            receipt["posture_mode"] = prior.get("posture_mode", "disabled")
            receipt["posture_review_behaviors"] = prior.get("posture_review_behaviors", [])
        else:
            if cache is None:
                raise ValueError("pose cache is required for canonical inference")
            binding, scale = bind_cache(video, cache, output / "tracks.sqlite", source_receipt=source_receipt,
                                        expected_source_sha256=expected_source_sha256)
            store = TrackStore(output / "tracks.sqlite")
            if comparison_reviews is not None:
                bind_comparison_review(binding, store, comparison_reviews, comparison_sample_id, comparison_tracks)
            raw_cfg = load_config(config)
            params = config_seed_parameters(raw_cfg)
            group_dl_cfg = raw_cfg.get("group_dl") if isinstance(raw_cfg.get("group_dl"), dict) else {}
            eff_group_model_dir = group_model_dir if group_model_dir is not None else group_dl_cfg.get("model_dir")
            eff_group_device = group_device if group_device != "auto" else str(group_dl_cfg.get("device", "auto"))
            eff_macro_win = float(group_dl_cfg.get("macro_window_s", group_macro_window_s)) if group_macro_window_s == 180.0 else float(group_macro_window_s)
            eff_macro_ov = float(group_dl_cfg.get("macro_overlap_s", group_macro_overlap_s)) if group_macro_overlap_s == 30.0 else float(group_macro_overlap_s)
            binding.update(
                rule_execution_binding(
                    params,
                    posture_mode,
                    group_backend=group_backend,
                    group_model_dir=eff_group_model_dir,
                )
            )
            if enable_fine_cropping:
                binding["clipping_duration_policy"] = "calibrated_clip_v1"
            events, audit = infer_video_events(store, binding, scale, params, core_seconds=core_seconds,
                                               context_seconds=context_seconds, workers=workers, posture_mode=posture_mode,
                                               enable_fine_cropping=enable_fine_cropping,
                                               max_events_per_behavior=max_events_per_behavior,
                                               group_backend=group_backend,
                                               group_model_dir=eff_group_model_dir,
                                               group_device=eff_group_device,
                                               group_macro_window_s=eff_macro_win,
                                               group_macro_overlap_s=eff_macro_ov,
                                               group_use_id_recovery=group_use_id_recovery)
            receipt.update(inference_audit=audit, seeded_parameters=asdict(params), policy=policy_receipt(),
                           config_path=str(config.resolve()), config_sha256=_sha256(config))
        _write_json(output / "input_binding.json", binding)
        _write_json(output / "scale_receipt.json", scale)
        _write_json(output / "events.json", events)
        hier_export = assemble_hierarchical_output(
            [
                ev for ev in events
                if behavior_layer(str(ev.get("canonical_behavior") or ev.get("behavior") or "")) is not None
            ],
            fps=float(binding["source_video"]["fps"]),
            total_frames=int(binding["source_video"]["frame_count"]),
            enforce_single_group_per_frame=True,
            enforce_social_exclusivity=True,
            enforce_isolation_consistency=True,
            allow_together_contact_cooccurrence=True,
        )
        _write_json(output / "hierarchical_events.json", hier_export.to_dict())
        rows = []
        if mode != "infer":
            if mode == "clips" and (original_video or target_overlay):
                full = dict(video_path=str(video.resolve()))
            elif mode == "clips" and prior is not None and "full" in prior:
                full = reuse_full_package(events_from, output / "full", prior["full"], events, binding, scale)
                receipt["full_reused_from"] = str((events_from / "full").resolve())
                receipt["full_reuse_source_receipt_sha256"] = _sha256(events_from / "run_receipt.json")
            else:
                full = render_full_package(video, output / "full", store, events, binding, scale)
            if not (mode == "clips" and (original_video or target_overlay)):
                receipt["full"] = full
            if mode in {"all", "clips"}:
                receipt["clip_workers"] = clip_workers
                receipt["clip_ffmpeg_threads"] = 1
                receipt["clip_preset"] = clip_preset
                receipt["clip_crf" if clip_codec == "libx264" else "clip_cq"] = 21
                receipt["clip_codec"] = clip_codec
                receipt["clip_context_seconds"] = clip_context_seconds
                receipt["clip_original_video"] = original_video
                receipt["clip_target_overlay"] = target_overlay
                receipt["clip_verification_decoder_threads"] = 1
                context_receipt = receipt
                while "inference_audit" not in context_receipt and isinstance(context_receipt.get("inference_receipt"), dict):
                    context_receipt = context_receipt["inference_receipt"]
                context = context_receipt.get("inference_audit", {})
                if top_layer_only:
                    from mouse_behavior.behavior.segment_clipping import project_top_layer_clip_segments
                    clip_events, clip_projection_audit = project_top_layer_clip_segments(
                        events,
                        float(binding["source_video"]["fps"]),
                        binding=binding,
                        enforce_duration=True,
                        enforce_max_duration=True,
                    )
                else:
                    clip_events = events
                    clip_projection_audit = {
                        "enabled": False,
                        "input_count": len(events),
                        "output_count": len(events),
                        "suppressed_events": 0,
                    }
                receipt["clip_top_layer_only"] = top_layer_only
                receipt["clip_top_layer_projection"] = clip_projection_audit
                if allowed_clip_behaviors is not None:
                    from mouse_behavior.behavior.segment_clipping_common import normalize_behavior_key

                    before_filter = len(clip_events)
                    clip_events = [
                        ev
                        for ev in clip_events
                        if normalize_behavior_key(str(ev.get("canonical_behavior") or ev.get("behavior") or ""))
                        in allowed_clip_behaviors
                    ]
                    receipt["clip_behaviors"] = sorted(allowed_clip_behaviors)
                    receipt["clip_behavior_filter_suppressed"] = before_filter - len(clip_events)
                else:
                    receipt["clip_behaviors"] = None
                rows = export_packages(output / "clips", Path(full["video_path"]), store, clip_events, binding, scale,
                                       workers=clip_workers, qualification_context=context, clip_preset=clip_preset,
                                       clip_context_seconds=clip_context_seconds, original_video=original_video,
                                       clip_codec=clip_codec, target_overlay=target_overlay,
                                       top_layer_only=False)
        write_manifests(output, rows)
        receipt.update(status="complete", event_count=len(events), clip_count=len(rows),
                       track_truncation=False, source_preserved_sha256=_sha256(video))
        if receipt["source_preserved_sha256"] != binding["source_video"]["sha256"]:
            raise ValueError("source video changed during the run")
        names = ["input_binding.json", "scale_receipt.json", "events.json", "hierarchical_events.json", "manifest.json", "manifest.csv"]
        names.append("tracks.sqlite")
        receipt["payload_sha256"] = {name: _sha256(output / name) for name in names}
        _write_json(output / "run_receipt.json", receipt)
        return receipt
    except Exception as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        _write_json(output / "run_receipt.json", receipt)
        raise


def run_all_behaviors_pipeline(
    video: Path,
    cache: Path | None,
    output: Path,
    config: Path,
    *,
    mode: str = "all",
    source_receipt: Path | None = None,
    expected_source_sha256: str | None = None,
    events_from: Path | None = None,
    core_seconds: float = 20,
    context_seconds: float = 10,
    workers: int = 1,
    clip_workers: int = 1,
    clip_preset: str = "veryfast",
    clip_context_seconds: float = 0.,
    original_video: bool = False,
    clip_codec: str = "libx264",
    comparison_reviews: Path | None = None,
    comparison_sample_id: str | None = None,
    comparison_tracks: Path | None = None,
    target_overlay: bool = False,
    top_layer_only: bool = True,
    clip_behaviors: Sequence[str] | str | None = None,
    group_backend: str = "heuristic",
    group_model_dir: str | Path | None = None,
    group_device: str = "auto",
    group_macro_window_s: float = 180.0,
    group_macro_overlap_s: float = 30.0,
    group_use_id_recovery: bool = False,
) -> dict:
    """Run the unified pipeline recognizing all 15 retained behaviors and exporting requested segments."""
    return run_pipeline(
        video,
        cache,
        output,
        config,
        mode=mode,
        source_receipt=source_receipt,
        expected_source_sha256=expected_source_sha256,
        events_from=events_from,
        core_seconds=core_seconds,
        context_seconds=context_seconds,
        workers=workers,
        clip_workers=clip_workers,
        clip_preset=clip_preset,
        posture_mode="calibrated",
        clip_context_seconds=clip_context_seconds,
        original_video=original_video,
        clip_codec=clip_codec,
        comparison_reviews=comparison_reviews,
        comparison_sample_id=comparison_sample_id,
        comparison_tracks=comparison_tracks,
        target_overlay=target_overlay,
        enable_fine_cropping=True,
        max_events_per_behavior=None,
        top_layer_only=top_layer_only,
        clip_behaviors=clip_behaviors,
        group_backend=group_backend,
        group_model_dir=group_model_dir,
        group_device=group_device,
        group_macro_window_s=group_macro_window_s,
        group_macro_overlap_s=group_macro_overlap_s,
        group_use_id_recovery=group_use_id_recovery,
    )
