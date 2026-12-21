"""Shared individual rules in physical units, independent of annotations.

Short projected length alone cannot identify standing in a top-view recording.
Posture rules require a change over time around a stable posterior anchor.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np

from .static_rule import bounded_stationary_mask

INDIVIDUAL_RULE_REVISION = "2026-12-20-posture-kp-gate-v2"
SUSPENDED_POSTURE_BEHAVIORS = frozenset(("grooming", "rearing"))


@dataclass(frozen=True)
class IndividualHeuristicConfig:
    motion_speed_threshold_cm_s: float = 4.0
    motion_window_s: float = 0.3
    smooth_window_s: float = 0.1
    static_min_duration_s: float = 1.0
    moving_min_duration_s: float = 0.5
    static_max_radius_cm: float = 4.0
    static_transient_max_s: float = 1.0
    static_transient_max_displacement_cm: float = 4.0
    static_detection_gap_max_s: float = 1.0
    moving_pause_max_s: float = 1.0
    # [v16.2 IND-7] Bounds on how much fabricated (unobserved) time the moving
    # pause bridge may introduce. Without them short dropout gaps chain: the real
    # rearing sample had visual track 3384 observed in only 10 of 60 frames yet
    # labelled moving for 33, 29 of them rows where valid == False.
    # Per single bridged gap the unobserved span may not exceed the detection-gap
    # limit already used for Static; across one final bout the cumulative bridged
    # unobserved time is capped in seconds AND as a fraction of the bout, so a bout
    # always keeps a majority of genuinely detected frames.
    moving_bridged_unobserved_max_s: float = 1.0
    moving_bridged_unobserved_max_fraction: float = 0.5
    # Same cumulative bound for the Static path: a per-gap detection limit alone
    # still lets many short dropouts chain into a bout that is mostly fabricated.
    static_bridged_unobserved_max_fraction: float = 0.5
    grooming_signal_window_s: float = 0.3
    grooming_context_window_s: float = 1.2
    grooming_min_duration_s: float = 0.3
    grooming_min_head_amplitude_body_ratio: float = 0.07
    grooming_min_reversals: int = 3
    posterior_max_excursion_body_ratio: float = 0.28
    back_groom_max_nose_posterior_body_ratio: float = 0.45
    rearing_context_window_s: float = 2.0
    rearing_min_duration_s: float = 0.5
    rearing_min_projection_change_body_ratio: float = 0.15
    # Soft nose-to-tail projection ceiling for Rearing; uprightness is gated by
    # scale-free perspective ratios (head-to-torso area, nose-neck/box-major,
    # dynamic neck-posterior shortening, or upward head-tilt against wall).
    rearing_max_short_projection_body_ratio: float = 0.95
    wall_min_neck_excursion_body_ratio: float = 0.14
    # --- v16.2 module 2: posture rebuilt on 7-point trajectory + detection box ---
    #
    # ERA INVARIANCE. evaluation/scale_migration.py multiplies cm_per_pixel by
    # NEW_BODY_LENGTH_CM / OLD_BODY_LENGTH_CM = 7.918 / 10.7 = 0.74 and rewrites
    # assumed_mouse_body_length_cm to 7.918 whenever a frozen receipt predates the
    # active rig, which is the case for every scale receipt in the confirmed
    # calibration set. At runtime reference_body_cm therefore resolves to 7.918 and
    # every centimetre in `features` is 0.74x the value the plan document measured.
    # A threshold written as a cm literal would be 1.35x mis-scaled against the
    # quantity it is compared to, so every gate below is a FRACTION of
    # reference_body_cm (or of reference_body_cm per second) and rescales with it.
    # The fractions are the plan's own arithmetic divided by its 10.7 cm L_ref.
    posterior_min_valid_points: int = 2
    grooming_step_window_s: float = 0.07
    # 1.50 cm/s quantisation dead zone / 10.7 cm. Expressed per body length rather
    # than in cm or px because the noise it suppresses is 0.5-1.0 px of detector
    # jitter, and cm_per_pixel is itself multiplied by 0.74 under migration.
    grooming_step_dead_zone_body_ratio: float = 1.50 / 10.7
    # 7.5 cm/s step-nose gate / 10.7 cm. The plan derived 7.5 from its measured
    # grooming v_nose of 12.29 cm/s (gate = 0.61x measured) while its fastest
    # same-cage static track measured 9.14 cm/s, so the gate sits between them.
    # Keeping it per body length preserves that ordering in every era.
    grooming_min_step_nose_speed_body_ratio: float = 6.0 / 10.7
    grooming_min_nose_posterior_speed_ratio: float = 1.8
    grooming_min_head_posterior_speed_ratio: float = 1.3
    grooming_max_seated_projection_body_ratio: float = 1.15
    grooming_box_pulsation_body_ratio: float = 0.07
    grooming_min_nose_ear_codirection: float = 0.55
    grooming_max_lateral_amplitude_body_ratio: float = 0.12
    grooming_bridge_max_s: float = 0.5
    rearing_max_posterior_excursion_body_ratio: float = 1.15
    rearing_max_box_shrink_ratio: float = 0.78
    rearing_min_spine_collinearity: float = 0.5
    rearing_max_wall_distance_body_ratio: float = 0.85
    # The plan states "window head-neck displacement covariance > 0.05". A raw
    # covariance carries cm^2 units and would scale by 0.74^2 under migration, so
    # this is implemented as the NORMALISED (dimensionless, Pearson) covariance of
    # the head and neck axial displacements, which is era-invariant by construction
    # and reads 0.05 as "very weakly co-directional is already enough" - the gate
    # is an OR with the instantaneous head_neck_cos > 0 arm.
    rearing_min_head_neck_covariance: float = 0.05
    rearing_bridge_max_s: float = 0.6
    box_baseline_percentile: float = 85.0
    # Keep the velocity estimator independent of the permitted Static excursion.
    motion_interpolation_max_gap_s: float = 0.3
    # Appended for positional compatibility; opt-in remains audit-only.
    enable_posture_screen: bool = False
    # Posture screen refinement fields (appended after enable_posture_screen for positional compatibility).
    grooming_fore_aft_min_reversals: int = 5
    grooming_min_sustained_nose_speed_body_ratio: float = 0.50
    grooming_seed_nose_speed_body_ratio: float = 0.85
    grooming_max_center_speed_ratio: float = 1.5
    rearing_veto_max_box_pulsation_body_ratio: float = 0.26
    rearing_veto_min_nose_to_pulsation_ratio: float = 5.5
    # Non-scene_a static-box guard: reject sweep-only rearing when the box neither
    # shrinks nor pulsates (flat resting mouse turning its head near the wall).
    rearing_flat_box_min_rho: float = 0.85
    rearing_flat_box_max_pulsation_body_ratio: float = 0.12
    # Minimum raw-evidence density inside a bridged non-back grooming bout.
    # Prevents sparse static head-probing twitches chained across 0.5 s gaps
    # from fabricating long Grooming bouts while preserving sustained low-frequency
    # and curled dorsal/back grooming.
    grooming_min_raw_evidence_fraction: float = 0.40
    # Duration-policy-compliant short-clip Static protection: when a qualified
    # >= static_min_duration_s stationary bout would be wiped completely below
    # static_min_duration_s by a minor posture fragment (<=35% and <=0.55 s),
    # suppress that minor fragment so the dominant Static bout survives.
    static_minor_posture_veto_max_fraction: float = 0.35
    static_minor_posture_veto_max_s: float = 0.55
    # Optional hard minimum duration for deep projection shortening (0.0 disables
    # the legacy 45%-shortening cliff in favor of scale-free perspective gates).
    rearing_min_short_projection_s: float = 0.0
    # --- Scale-free perspective & posture refinement fields (appended for positional compatibility) ---
    # Rearing overhead perspective: (0.5 * |l_ear-r_ear| * |nose-neck|) / (|l_hip-r_hip| * |neck-post|).
    rearing_min_head_to_torso_area_ratio: float = 0.22
    rearing_recovery_min_head_to_torso_area_ratio: float = 0.25
    rearing_recovery_min_nose_neck_box_ratio: float = 0.30
    rearing_recovery_max_neck_post_window_ratio: float = 0.75
    rearing_recovery_min_box_pulsation_body_ratio: float = 0.15
    rearing_recovery_max_posterior_speed_body_ratio: float = 0.85
    # Upward head-tilt wall-rear branch (nose foreshortens onto ears/neck while back stays elongated).
    rearing_tilt_max_nose_neck_body_ratio: float = 0.18
    rearing_tilt_max_nose_neck_to_torso_ratio: float = 0.45
    rearing_tilt_max_projection_body_ratio: float = 1.02
    # Allow strong torso-shortened / shrunk-box rearing to override brief fore_aft nose jitter.
    rearing_override_grooming_max_neck_hip_body_ratio: float = 0.22
    rearing_override_grooming_max_rho_box: float = 0.85
    # Bout-wide curled dorsal-grooming veto duration inside candidate rearing bouts.
    rearing_dorsal_veto_min_s: float = 0.1
    # Tightened seated-grooming geometry (rejects elongated flat-resting Static & wall-rearing FPs).
    grooming_compact_projection_body_ratio: float = 0.85
    grooming_max_seated_neck_hip_body_ratio: float = 0.38
    grooming_max_seated_box_aspect_ratio: float = 1.40
    grooming_max_seated_nose_neck_box_ratio: float = 0.30
    # Tucked face-washing recovery (compact crouched grooming with rapid snout motion & low pulsation).
    grooming_tucked_max_projection_body_ratio: float = 0.72
    grooming_tucked_max_box_center_post_body_ratio: float = 0.23
    grooming_tucked_max_nose_neck_body_ratio: float = 0.26
    grooming_tucked_min_sustained_nose_speed_body_ratio: float = 0.45
    grooming_tucked_min_nose_to_pulsation_ratio: float = 7.0
    grooming_tucked_min_reversals: int = 2
    grooming_tucked_max_posterior_speed_body_ratio: float = 0.50
    # Protect high-confidence short grooming bouts from static_minor_posture_veto.
    grooming_protect_min_raw_fraction: float = 0.55
    grooming_protect_min_sustained_nose_speed_body_ratio: float = 1.2
    # Require mild neck movement when box pulsation alone drives rearing_upright_recovery
    # (prevents pure horizontal nose probing on a fixed torso from triggering rearing).
    rearing_recovery_min_neck_excursion_body_ratio: float = 0.06
    # --- Keypoint quality gate & head-turn decoupling fields (Stage 2, appended for positional compatibility) ---
    enable_keypoint_quality_gate: bool = True
    kp_oob_margin_box_ratio: float = 0.35
    kp_oob_margin_body_ratio: float = 0.35
    kp_crosstalk_center_distance_ratio: float = 0.85
    kp_flip_max_gap_s: float = 0.15
    kp_flip_max_heading_cos: float = -0.50
    kp_flip_max_cross_to_straight_ratio: float = 0.70
    kp_flip_min_straight_jump_body_ratio: float = 0.60
    kp_flip_max_revert_window_s: float = 0.45
    kp_single_jump_body_ratio: float = 0.90
    rearing_head_turn_max_bending_idx: float = 0.12
    rearing_head_turn_max_spine_collinearity: float = 0.75

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or name == "kp_flip_max_heading_cos":
                continue
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not np.isfinite(self.kp_flip_max_heading_cos) or not -1.0 <= self.kp_flip_max_heading_cos <= 0.0:
            raise ValueError("kp_flip_max_heading_cos must be finite and within [-1, 0]")
        if not 0.0 < self.kp_flip_max_cross_to_straight_ratio <= 1.0:
            raise ValueError("kp_flip_max_cross_to_straight_ratio must be within (0, 1]")
        if not 0.0 < self.kp_crosstalk_center_distance_ratio <= 1.0:
            raise ValueError("kp_crosstalk_center_distance_ratio must be within (0, 1]")
        if not 0.0 <= self.rearing_head_turn_max_spine_collinearity <= 1.0:
            raise ValueError("rearing_head_turn_max_spine_collinearity must be within [0, 1]")
        if not 0.0 <= self.rearing_head_turn_max_bending_idx <= 1.0:
            raise ValueError("rearing_head_turn_max_bending_idx must be within [0, 1]")
        if self.motion_window_s <= 0 or self.grooming_signal_window_s <= 0:
            raise ValueError("signal windows must be positive")
        for fraction_name in (
            "moving_bridged_unobserved_max_fraction",
            "static_bridged_unobserved_max_fraction",
            "grooming_min_raw_evidence_fraction",
            "static_minor_posture_veto_max_fraction",
            "grooming_protect_min_raw_fraction",
            "rearing_recovery_max_neck_post_window_ratio",
            "rearing_override_grooming_max_rho_box",
        ):
            if not 0.0 <= getattr(self, fraction_name) <= 1.0:
                raise ValueError(f"{fraction_name} must be finite and within [0, 1]")
        if self.rearing_recovery_min_head_to_torso_area_ratio < self.rearing_min_head_to_torso_area_ratio:
            raise ValueError(
                "rearing_recovery_min_head_to_torso_area_ratio must be >= rearing_min_head_to_torso_area_ratio"
            )
        if self.grooming_max_seated_box_aspect_ratio < 1.0:
            raise ValueError("grooming_max_seated_box_aspect_ratio must be >= 1.0")
        if self.moving_bridged_unobserved_max_s > self.static_detection_gap_max_s:
            raise ValueError(
                "moving_bridged_unobserved_max_s must not exceed static_detection_gap_max_s"
            )
        if self.grooming_step_window_s <= 0 or self.box_baseline_percentile <= 0:
            raise ValueError("grooming_step_window_s and box_baseline_percentile must be positive")
        if not 0.0 < self.box_baseline_percentile <= 100.0:
            raise ValueError("box_baseline_percentile must be within (0, 100]")
        if int(self.posterior_min_valid_points) not in (1, 2, 3):
            raise ValueError("posterior_min_valid_points must be 1, 2 or 3")
        for unitless in (
            "grooming_min_nose_posterior_speed_ratio",
            "grooming_min_head_posterior_speed_ratio",
            "grooming_min_nose_ear_codirection",
            "rearing_max_box_shrink_ratio",
            "rearing_min_spine_collinearity",
        ):
            value = float(getattr(self, unitless))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{unitless} must be finite and non-negative")
        if not -1.0 <= self.rearing_min_head_neck_covariance <= 1.0:
            raise ValueError("rearing_min_head_neck_covariance must be within [-1, 1]")
        if not 0.0 <= self.rearing_min_spine_collinearity <= 1.0:
            raise ValueError("rearing_min_spine_collinearity must be within [0, 1]")


DEFAULT_INDIVIDUAL_CONFIG = IndividualHeuristicConfig()


@dataclass
class IndividualRuleResult:
    masks: dict[str, np.ndarray]
    diagnostics: dict[str, np.ndarray]


def _runs(mask: np.ndarray):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


def _qualify(mask: np.ndarray, minimum: float, fps: float) -> np.ndarray:
    result = np.zeros_like(mask)
    for slot in range(mask.shape[1]):
        for start, end in _runs(mask[:, slot]):
            if (end - start) / fps + 1e-9 >= minimum:
                result[start:end, slot] = True
    return result


def _enforce_observation_bound(
    mask: np.ndarray,
    observed: np.ndarray,
    bridged_allowed: np.ndarray,
    label: str,
) -> np.ndarray:
    """Invariant (DEFECT IND-7): never claim a frame the detector did not report.

    Gap bridging is the only mechanism allowed to label an unobserved frame, and
    every bridge is bounded at creation time. ``bridged_allowed`` is the exact set
    of frames that a bounded bridge filled in. Any True-while-unobserved frame
    outside that set is a fabrication bug, so it raises instead of being silently
    trimmed: a quiet clamp would let a later edit reintroduce unbounded chaining
    and only show up as unexplained recall changes downstream.
    """

    offenders = mask & ~observed & ~bridged_allowed
    if offenders.any():
        rows = np.flatnonzero(offenders.any(axis=1))[:5].tolist()
        slots = np.flatnonzero(offenders.any(axis=0))[:5].tolist()
        raise RuntimeError(
            f"{label} claims {int(offenders.sum())} unobserved frame(s) that no "
            f"bounded bridge authorised (first rows {rows}, first tracks {slots})"
        )
    return mask


def _bridge_gaps(mask: np.ndarray, max_gap_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Connect runs separated by at most ``max_gap_frames``; report what was filled.

    Returns ``(bridged, filled)``. ``filled`` marks exactly the frames this call
    added, so the caller can hand them to :func:`_enforce_observation_bound` as the
    authoritative allow-list of frames that may be reported while unobserved.
    """

    result = np.asarray(mask, dtype=bool).copy()
    filled = np.zeros_like(result)
    limit = max(int(max_gap_frames), 0)
    if limit <= 0:
        return result, filled
    for slot in range(result.shape[1]):
        segments = list(_runs(result[:, slot]))
        for (_, left_end), (right_start, _) in zip(segments, segments[1:]):
            if 0 < right_start - left_end <= limit:
                result[left_end:right_start, slot] = True
                filled[left_end:right_start, slot] = True
    return result, filled

def _window(values: np.ndarray, frames: int) -> np.ndarray:
    frames = max(1, int(frames)) | 1
    radius = frames // 2
    padded = np.pad(values, ((radius, radius), *((0, 0) for _ in values.shape[1:])), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, frames, axis=0)


def _median(values: np.ndarray, frames: int) -> np.ndarray:
    windows = _window(values, frames)
    return np.ma.median(np.ma.masked_invalid(windows), axis=-1).filled(np.nan)


def _range(values: np.ndarray, frames: int, regime: np.ndarray | None = None) -> np.ndarray:
    windows = _window(values, frames)
    finite = np.isfinite(windows)
    if regime is not None:
        comparable = (_window(regime, frames) == regime[..., None]) & (regime[..., None] != 0)
        finite &= comparable if values.ndim == 2 else comparable[:, :, None, :]
    result = np.max(np.where(finite, windows, -np.inf), axis=-1) - np.min(
        np.where(finite, windows, np.inf), axis=-1
    )
    return np.where(np.any(finite, axis=-1), result, np.nan)


def _velocity(points: np.ndarray, observed: np.ndarray, fps: float, seconds: float,
              *, regime: np.ndarray | None = None) -> np.ndarray:
    """Centered derivatives use contiguous observations of the same visual ID."""
    frames = len(points)
    if frames < 2:
        return np.full_like(points, np.nan, dtype=float)
    half = max(1, int(round(seconds * fps / 2)))
    left = np.maximum(0, np.arange(frames) - half)
    right = np.minimum(frames - 1, np.arange(frames) + half)
    delta = points[right] - points[left]
    counts = np.vstack((np.zeros((1, observed.shape[1]), int), np.cumsum(~observed, axis=0)))
    continuous = (counts[right + 1] - counts[left]) == 0
    if regime is not None:
        changes = np.cumsum(np.r_[np.zeros_like(regime[:1], dtype=bool),
                                 regime[1:] != regime[:-1]], axis=0)
        continuous &= (changes[left] == changes[right]) & (regime != 0)
    result = delta / ((right - left) / fps)[:, None, None]
    return np.where((continuous & observed)[..., None], result, np.nan)


def _rolling_mean_path_speed(
    points: np.ndarray, observed: np.ndarray, fps: float, seconds: float,
    *, max_gap_s: float = 0.3, regime: np.ndarray | None = None,
) -> np.ndarray:
    """Trailing time-weighted mean of adjacent center-speed magnitudes.

    Short gaps are represented by the net displacement between the two
    surrounding observations, divided by their actual elapsed time. Windows
    need at least 60% valid interval samples; averages use only valid samples.
    """
    values = np.asarray(points, dtype=float)
    visible = np.asarray(observed, dtype=bool)
    if values.ndim != 3 or values.shape[-1] != 2 or visible.shape != values.shape[:2]:
        raise ValueError("points must be (frames, mice, 2) and observed (frames, mice)")
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("fps and seconds must be positive and finite")

    frame_count, mouse_count = visible.shape
    if not np.isfinite(max_gap_s) or max_gap_s < 0:
        raise ValueError("max_gap_s must be finite and non-negative")
    interval_speed = np.full((frame_count, mouse_count), np.nan, dtype=float)
    if frame_count < 2:
        return interval_speed
    max_span = int(np.floor(float(max_gap_s) * float(fps) + 1e-9)) + 1
    for mouse in range(mouse_count):
        indices = np.flatnonzero(visible[:, mouse] & np.isfinite(values[:, mouse]).all(axis=1))
        for left, right in zip(indices, indices[1:]):
            span = int(right - left)
            if span <= 0 or span > max_span:
                continue
            if regime is not None and regime[left, mouse] != regime[right, mouse]:
                continue
            speed = float(np.linalg.norm(values[right, mouse] - values[left, mouse])) * fps / span
            interval_speed[left + 1:right + 1, mouse] = speed

    window_frames = float(seconds) * float(fps)
    full_intervals = int(np.floor(window_frames + 1e-10))
    fractional_interval = window_frames - full_intervals
    if fractional_interval < 1e-10:
        fractional_interval = 0.0
    support = full_intervals + int(fractional_interval > 0.0)
    result = np.full((frame_count, mouse_count), np.nan, dtype=float)
    if support <= 0:
        return result

    finite = np.isfinite(interval_speed)
    finite_prefix = np.vstack((np.zeros((1, mouse_count)), np.cumsum(finite, axis=0)))
    speed_prefix = np.vstack((
        np.zeros((1, mouse_count)),
        np.cumsum(np.where(finite, interval_speed, 0.0), axis=0),
    ))

    ends = np.arange(support, frame_count)
    if len(ends):
        starts = ends - support + 1
        finite_count = finite_prefix[ends + 1] - finite_prefix[starts]
        minimum_count = max(1, int(np.ceil(0.6 * support - 1e-12)))
        adequate = finite_count >= minimum_count

        if full_intervals:
            full_start = ends - full_intervals + 1
            totals = speed_prefix[ends + 1] - speed_prefix[full_start]
        else:
            totals = np.zeros((len(ends), mouse_count), dtype=float)
        if fractional_interval:
            oldest = ends - full_intervals
            totals += fractional_interval * np.where(
                finite[oldest], interval_speed[oldest], 0.0
            )
        valid_weight = finite_count.astype(float)
        if fractional_interval:
            oldest = ends - full_intervals
            valid_weight += np.where(finite[oldest], fractional_interval - 1.0, 0.0)
        means = np.divide(totals, valid_weight, out=np.full_like(totals, np.nan),
                          where=valid_weight > 0)
        result[ends] = np.where(adequate, means, np.nan)

    # [v16.2 module 1 item 3] Backfill the leading window. A trailing mean cannot
    # exist before `support` intervals have elapsed, which left frames
    # 0 .. support-1 NaN: on a 40-frame (1.33 s) clip the first 10 frames carried
    # no speed evidence at all, so a genuinely static mouse kept only 30 frames =
    # 0.9996 s and fell just below static_min_duration_s = 1.0 s. Each leading
    # frame now averages the intervals that actually touch it through an expanding
    # window capped at `support`, under the same 60% adequacy rule. Frame 0 borrows
    # interval 1, i.e. the 0->1 displacement, which is real evidence anchored at
    # frame 0; no speed is invented where nothing was observed to move.
    last_interval = frame_count - 1
    for index in range(min(support, frame_count)):
        high = max(1, min(index, last_interval))
        low = max(1, high - support + 1)
        span = high - low + 1
        available = finite_prefix[high + 1] - finite_prefix[low]
        required = max(1, int(np.ceil(0.6 * span - 1e-12)))
        total = speed_prefix[high + 1] - speed_prefix[low]
        filled = np.divide(total, available, out=np.full_like(total, np.nan),
                           where=available >= required)
        result[index] = np.where(np.isfinite(result[index]), result[index], filled)
    return result


def _trailing_mean(values: np.ndarray, frames: int) -> np.ndarray:
    """Trailing mean over ``frames`` samples, ignoring NaN and never inventing one.

    The leading pad is NaN, not zero, and a window with no finite sample at all
    returns NaN. Both matter: padding with zero would read the start of a clip, and
    the far side of a detection dropout, as evidence that the animal was perfectly
    still - a fabricated measurement rather than a missing one. Callers compare
    these means against ``>=`` gates, and NaN fails those, so "no evidence" stays
    "no evidence" instead of silently becoming "stationary".
    """

    frames = max(1, int(frames))
    padded = np.pad(values, ((frames - 1, 0), *((0, 0) for _ in values.shape[1:])),
                    mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, frames, axis=0)
    finite = np.isfinite(windows)
    counts = finite.sum(axis=-1)
    totals = np.where(finite, windows, 0.0).sum(axis=-1)
    return np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)


def _positive_motion_dominance(numerator: np.ndarray, denominator: np.ndarray,
                               minimum_ratio: float) -> np.ndarray:
    """A moving head may dominate a still rear; 0/0 and missing data prove nothing."""
    return (np.isfinite(numerator) & np.isfinite(denominator)
            & (numerator > 0) & (denominator >= 0)
            & (numerator >= minimum_ratio * denominator))


def _step_speed(values: np.ndarray, fps: float, frames: int, dead_zone: float,
                *, regime: np.ndarray | None = None) -> np.ndarray:
    """Mean adjacent-frame step magnitude over a short trailing window.

    Deliberately computed on the UNSMOOTHED series. The v16 grooming rule applied a
    0.1 s median filter and then differenced over a 0.3 s window, which averages
    away the 4-6 Hz fore/aft reversal that IS the grooming signal (a reversal every
    2-3 frames). Steps whose magnitude falls below ``dead_zone`` are set to zero so
    0.5-1.0 px of detector quantisation is not read as movement; steps that cannot
    be computed at all stay NaN so a dropout is never counted as stillness.
    """

    if values.shape[0] < 2:
        return np.zeros(values.shape[:2], dtype=float)
    delta = np.linalg.norm(np.diff(values, axis=0), axis=-1) * fps
    if regime is not None:
        delta = np.where((regime[1:] == regime[:-1]) & (regime[1:] != 0), delta, np.nan)
    gated = np.where(np.isfinite(delta), np.where(delta >= dead_zone, delta, 0.0), np.nan)
    arrival = np.full(delta.shape, np.nan, dtype=float)
    arrival[:] = gated
    return _trailing_mean(np.vstack((np.full((1, *arrival.shape[1:]), np.nan), arrival)), frames)


def _pose_regimes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Identify comparable posterior and head proxies by their measured landmarks."""
    nose, right, left, neck, hip_l, hip_r, tail = np.moveaxis(
        np.isfinite(points).all(axis=-1).astype(np.int8), -1, 0,
    )
    posterior = hip_l + 2 * hip_r + 4 * tail
    ears = right + 2 * left
    # A box edge is a position fallback only. Its changing edge cannot measure pose motion.
    head = np.where(nose, 4 + ears, np.where((ears > 0) & (neck > 0), 8 + ears, 0))
    return posterior, head


def _robust_posterior_and_head(
    points: np.ndarray,
    observed: np.ndarray,
    boxes: np.ndarray | None,
    *,
    min_posterior_points: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posterior anchor and head proxy that survive partial keypoint loss.

    ``points`` is (frames, mice, 7, 2) ordered nose, right ear, left ear, neck,
    left hip, right hip, tail base. The v16 rule gated ALL posture evidence on
    every one of the 7 keypoints being finite, so a paw over the nose while washing
    the face, or a raised head while standing, voided an entire bout (DEFECT
    POST-3). Here:

    * the posterior anchor (hips + tail base, indices 4/5/6) needs at least
      ``min_posterior_points`` of its 3 points finite;
    * the head proxy (indices 0/1/2) averages the finite head points when the nose
      is present, and otherwise extrapolates the ear midpoint along ears-minus-neck,
      i.e. onward in the direction the head points away from the neck;
    * when neither the nose nor a usable ear/neck pair exists, it falls back to the
      detection-box edge midpoint farthest from the posterior anchor - the front of
      the animal as the box sees it.

    Returns ``(posterior, head, anchor_ok)``. ``head`` is NaN where no source
    produced a finite point; nothing is extrapolated from nothing.
    """

    nan2 = np.full(points.shape[:2] + (2,), np.nan, dtype=float)
    rear = points[:, :, [4, 5, 6], :]
    rear_ok = np.isfinite(rear).all(axis=3)
    rear_count = rear_ok.sum(axis=2)
    posterior = np.divide(
        np.where(rear_ok[..., None], rear, 0.0).sum(axis=2),
        rear_count[..., None],
        out=nan2.copy(),
        where=rear_count[..., None] > 0,
    )
    anchor_ok = rear_count >= max(1, int(min_posterior_points))
    posterior = np.where(anchor_ok[..., None], posterior, np.nan)

    ears = points[:, :, [1, 2], :]
    ears_ok = np.isfinite(ears).all(axis=3)
    ears_count = ears_ok.sum(axis=2)
    ear_mid = np.divide(
        np.where(ears_ok[..., None], ears, 0.0).sum(axis=2),
        ears_count[..., None],
        out=nan2.copy(),
        where=ears_count[..., None] > 0,
    )
    neck = points[:, :, 3, :]
    nose = points[:, :, 0, :]
    head_points = points[:, :, [0, 1, 2], :]
    head_ok = np.isfinite(head_points).all(axis=3)
    head_count = head_ok.sum(axis=2)
    head = np.divide(
        np.where(head_ok[..., None], head_points, 0.0).sum(axis=2),
        head_count[..., None],
        out=nan2.copy(),
        where=head_count[..., None] > 0,
    )
    nose_missing = ~np.isfinite(nose).all(axis=2)
    extrapolated = np.isfinite(ear_mid).all(axis=2) & np.isfinite(neck).all(axis=2)
    head = np.where((nose_missing & extrapolated)[..., None], ear_mid + (ear_mid - neck), head)

    still_missing = nose_missing & ~extrapolated
    if boxes is not None and np.any(still_missing):
        front = _box_front_edge(boxes, posterior)
        head = np.where(still_missing[..., None], front, head)
    return posterior, head, anchor_ok


def _box_front_edge(boxes: np.ndarray, posterior: np.ndarray) -> np.ndarray:
    """Box edge midpoint farthest from the posterior anchor, per frame per mouse."""

    x0, y0, x1, y1 = (boxes[..., index] for index in range(4))
    centre_x = (x0 + x1) / 2.0
    centre_y = (y0 + y1) / 2.0
    candidates = np.stack((
        np.stack((centre_x, y0), axis=-1),
        np.stack((centre_x, y1), axis=-1),
        np.stack((x0, centre_y), axis=-1),
        np.stack((x1, centre_y), axis=-1),
    ), axis=0)
    distances = np.linalg.norm(candidates - posterior[None, ...], axis=-1)
    best = np.argmax(np.where(np.isfinite(distances), distances, -np.inf), axis=0)
    gathered = np.take_along_axis(
        candidates.reshape(4, -1, 2), best.reshape(1, -1, 1), axis=0
    ).reshape(candidates.shape[1:])
    return np.where(np.isfinite(posterior).all(axis=2, keepdims=True), gathered, np.nan)


def _box_morphology_and_wall(
    boxes: np.ndarray,
    *,
    baseline_percentile: float = 85.0,
    min_baseline_frames: int = 1,
    reference_body_cm: float | None = None,
    arena_bounds_cm: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Box shrink ratio and distance to the arena envelope.

    ``boxes`` is (frames, mice, 4) as x0, y0, x1, y1 in cm.

    ``rho_box`` is the box major axis max(W, H) divided by that track's own
    ``baseline_percentile``-th percentile major axis when it has enough observations,
    or floored by ``reference_body_cm`` on shorter clips so flat resting mice keep
    ``rho_box ~ 1.0`` while sustained upright rearing still measures real shrinkage.
    ``d_wall`` measures the box margin to a supplied, calibrated arena rectangle.
    """

    width = boxes[..., 2] - boxes[..., 0]
    height = boxes[..., 3] - boxes[..., 1]
    major = np.maximum(width, height)
    finite = np.isfinite(boxes).all(axis=2) & (width > 0) & (height > 0)
    baseline = np.full(major.shape[1:], np.nan, dtype=float)
    for slot in range(major.shape[1]):
        values = major[:, slot][finite[:, slot]]
        if len(values) >= min_baseline_frames:
            baseline[slot] = float(np.percentile(values, float(baseline_percentile)))
        elif len(values) >= 3 and reference_body_cm is not None and reference_body_cm > 0:
            p_val = float(np.percentile(values, float(baseline_percentile)))
            baseline[slot] = max(p_val, float(reference_body_cm))
    rho_box = np.divide(major, baseline[None, ...], out=np.full_like(major, np.nan),
                        where=finite & (baseline[None, ...] > 0))

    if arena_bounds_cm is None:
        return width, height, rho_box, np.full_like(major, np.nan)
    bounds = np.asarray(arena_bounds_cm, dtype=float)
    if bounds.shape != (4,) or not np.isfinite(bounds).all() or not (bounds[2:] > bounds[:2]).all():
        raise ValueError("arena_bounds_cm must be finite (xmin, ymin, xmax, ymax)")
    margins = np.stack((
        boxes[..., 0] - bounds[0],
        boxes[..., 1] - bounds[1],
        bounds[2] - boxes[..., 2],
        bounds[3] - boxes[..., 3],
    ), axis=-1)
    d_wall = np.where(finite, np.maximum(margins.min(axis=-1), 0.0), np.nan)
    return width, height, rho_box, d_wall


def _context_range(values: np.ndarray, frames: int, regime: np.ndarray | None = None) -> np.ndarray:
    """Measure excursions around each frame within a centered sliding window.

    ``_range`` centres a window of half-width ``min(frames, len(values)) // 2`` around
    each frame (unlike the legacy clamped full-clip broadcast), so an end-of-clip head
    turn stays localized to the clip tail while a sustained 1.0-1.5 s upright rear
    plateau still reaches its rise/drop transitions.
    """
    values = np.asarray(values, dtype=float)
    if not len(values):
        return values.copy()
    return _range(values, min(frames, len(values)), regime)


def _min_max_ratio(values: np.ndarray, frames: int) -> np.ndarray:
    """Centered-window min/max ratio for a positive distance series (dimensionless)."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return values.copy()
    windows = _window(values, min(frames, len(values)))
    finite = np.isfinite(windows)
    lo = np.min(np.where(finite, windows, np.inf), axis=-1)
    hi = np.max(np.where(finite, windows, -np.inf), axis=-1)
    has = np.any(finite, axis=-1)
    return np.where(has & (hi > 1e-9), lo / np.maximum(hi, 1e-9), np.nan)

def _windowed_correlation(left: np.ndarray, right: np.ndarray, frames: int) -> np.ndarray:
    """Dimensionless (Pearson) covariance of two signals over a trailing window.

    Used for the head/neck co-direction arm of wall rearing. A raw covariance would
    carry cm^2 units and scale by 0.74^2 under the frozen-scale migration; the
    normalised form is invariant, so the plan's 0.05 threshold stays meaningful.
    """

    frames = max(3, int(frames))
    left_mean = _trailing_mean(left, frames)
    right_mean = _trailing_mean(right, frames)
    product = _trailing_mean(left * right, frames)
    left_square = _trailing_mean(left * left, frames)
    right_square = _trailing_mean(right * right, frames)
    covariance = product - left_mean * right_mean
    spread = np.sqrt(np.maximum(left_square - left_mean ** 2, 0.0) *
                     np.maximum(right_square - right_mean ** 2, 0.0))
    return np.divide(covariance, spread, out=np.zeros_like(covariance), where=spread > 1e-9)


def _sanitize_keypoints_quality(
    raw_points: np.ndarray,
    observed: np.ndarray,
    boxes: np.ndarray | None,
    fps: float,
    reference_body_cm: float,
    config: IndividualHeuristicConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Pure pre-velocity keypoint quality gate; never mutates inputs.

    Masks out-of-box keypoints, neighbor-box crosstalk points, single-frame
    teleport-and-revert spikes, and transient same-ID 180-degree nose-tail flips
    to NaN so downstream step/centered velocities remain NaN (never zero-filled).
    Persistent non-reverting orientation flips bump ``flip_regime_epoch`` so the
    single transition step is broken without discarding subsequent observations.
    """
    clean = np.array(raw_points, dtype=float, copy=True)
    frames, mice = observed.shape
    kp_oob_invalid = np.zeros((frames, mice, 7), dtype=bool)
    kp_crosstalk_invalid = np.zeros((frames, mice, 7), dtype=bool)
    kp_jump_invalid = np.zeros((frames, mice, 7), dtype=bool)
    kp_flip_invalid = np.zeros((frames, mice), dtype=bool)
    flip_regime_epoch = np.zeros((frames, mice), dtype=np.int32)

    if frames == 0 or mice == 0:
        return clean, {
            "keypoint_oob_invalid": kp_oob_invalid,
            "keypoint_crosstalk_invalid": kp_crosstalk_invalid,
            "keypoint_jump_invalid": kp_jump_invalid,
            "keypoint_flip_invalid": kp_flip_invalid,
            "flip_regime_epoch": flip_regime_epoch,
        }

    # (a) Out-of-box keypoints & (b) neighbor-box crosstalk
    if boxes is not None:
        for slot in range(mice):
            b = boxes[:, slot]
            bw = b[:, 2] - b[:, 0]
            bh = b[:, 3] - b[:, 1]
            bf = observed[:, slot] & np.isfinite(b).all(axis=1) & (bw > 0.0) & (bh > 0.0)
            if not bf.any():
                continue
            pad = np.maximum(
                config.kp_oob_margin_box_ratio * np.maximum(bw, bh),
                config.kp_oob_margin_body_ratio * reference_body_cm,
            )
            p_slot = clean[:, slot]
            pf = bf[:, None] & np.isfinite(p_slot).all(axis=2)
            oob = pf & (
                (p_slot[..., 0] < (b[:, 0] - pad)[:, None])
                | (p_slot[..., 0] > (b[:, 2] + pad)[:, None])
                | (p_slot[..., 1] < (b[:, 1] - pad)[:, None])
                | (p_slot[..., 1] > (b[:, 3] + pad)[:, None])
            )
            kp_oob_invalid[:, slot] = oob

            if mice > 1:
                cx_m = 0.5 * (b[:, 0] + b[:, 2])
                cy_m = 0.5 * (b[:, 1] + b[:, 3])
                in_m = (
                    (p_slot[..., 0] >= b[:, 0:1])
                    & (p_slot[..., 0] <= b[:, 2:3])
                    & (p_slot[..., 1] >= b[:, 1:2])
                    & (p_slot[..., 1] <= b[:, 3:4])
                )
                d_m = np.hypot(p_slot[..., 0] - cx_m[:, None], p_slot[..., 1] - cy_m[:, None])
                for other in range(mice):
                    if other == slot:
                        continue
                    bo = boxes[:, other]
                    bof = bf & observed[:, other] & np.isfinite(bo).all(axis=1) & (bo[:, 2] > bo[:, 0]) & (bo[:, 3] > bo[:, 1])
                    if not bof.any():
                        continue
                    in_o = (
                        bof[:, None]
                        & pf
                        & (p_slot[..., 0] >= bo[:, 0:1])
                        & (p_slot[..., 0] <= bo[:, 2:3])
                        & (p_slot[..., 1] >= bo[:, 1:2])
                        & (p_slot[..., 1] <= bo[:, 3:4])
                    )
                    cx_o = 0.5 * (bo[:, 0] + bo[:, 2])
                    cy_o = 0.5 * (bo[:, 1] + bo[:, 3])
                    d_o = np.hypot(p_slot[..., 0] - cx_o[:, None], p_slot[..., 1] - cy_o[:, None])
                    kp_crosstalk_invalid[:, slot] |= (
                        in_o
                        & (~in_m)
                        & (d_o < config.kp_crosstalk_center_distance_ratio * d_m)
                    )

        bad_box_kp = kp_oob_invalid | kp_crosstalk_invalid
        if bad_box_kp.any():
            clean[bad_box_kp] = np.nan

    # (c) Single-keypoint 1-frame teleport-and-revert guard
    if frames >= 3:
        prev_p = clean[:-2]
        cur_p = clean[1:-1]
        next_p = clean[2:]
        tri_ok = (
            observed[1:-1, :, None]
            & np.isfinite(prev_p).all(axis=-1)
            & np.isfinite(cur_p).all(axis=-1)
            & np.isfinite(next_p).all(axis=-1)
        )
        d_prev = np.linalg.norm(cur_p - prev_p, axis=-1)
        d_next = np.linalg.norm(next_p - cur_p, axis=-1)
        d_span = np.linalg.norm(next_p - prev_p, axis=-1)
        jump_thr = config.kp_single_jump_body_ratio * reference_body_cm
        jmp = tri_ok & (d_prev > jump_thr) & (d_next > jump_thr) & (d_span < 0.35 * reference_body_cm)
        kp_jump_invalid[1:-1] = jmp
        if jmp.any():
            clean[1:-1][jmp] = np.nan

    # (d) Same-ID 180-degree nose-tail flip detector
    max_gap = max(3, int(round(config.kp_flip_max_gap_s * fps)))
    max_revert = max(10, int(round(config.kp_flip_max_revert_window_s * fps)))
    min_axis = 0.20 * reference_body_cm
    min_str_jump = config.kp_flip_min_straight_jump_body_ratio * reference_body_cm

    for slot in range(mice):
        nose = clean[:, slot, 0]
        tail = clean[:, slot, 6]
        vec = nose - tail
        vlen = np.linalg.norm(vec, axis=1)
        nt_ok = (
            observed[:, slot]
            & np.isfinite(nose).all(axis=1)
            & np.isfinite(tail).all(axis=1)
            & (vlen >= min_axis)
        )
        prev = -1
        t = 0
        while t < frames:
            if not nt_ok[t]:
                t += 1
                continue
            if prev >= 0 and (t - prev) <= max_gap:
                v0 = vec[prev]
                v1 = vec[t]
                l0 = float(vlen[prev])
                l1 = float(vlen[t])
                cos_h = float(np.dot(v0, v1) / (l0 * l1))
                d_str = float(np.linalg.norm(nose[t] - nose[prev]) + np.linalg.norm(tail[t] - tail[prev]))
                d_crs = float(np.linalg.norm(nose[t] - tail[prev]) + np.linalg.norm(tail[t] - nose[prev]))
                if (
                    cos_h < config.kp_flip_max_heading_cos
                    and d_crs < config.kp_flip_max_cross_to_straight_ratio * d_str
                    and d_str > min_str_jump
                ):
                    t_end = t + 1
                    last_flipped = t
                    scan_limit = min(frames, t + max_revert)
                    j = t + 1
                    while j < scan_limit:
                        if not nt_ok[j]:
                            if (j - last_flipped) > max_gap:
                                break
                            j += 1
                            continue
                        cos_j = float(np.dot(vec[j], v0) / (float(vlen[j]) * l0))
                        if cos_j < -0.35:
                            last_flipped = j
                            t_end = j + 1
                            j += 1
                        else:
                            break
                    reverted = False
                    rev_limit = min(frames, t + max_revert + max_gap)
                    for j in range(t_end, rev_limit):
                        if not nt_ok[j]:
                            continue
                        cos_after = float(np.dot(vec[j], v0) / (float(vlen[j]) * l0))
                        if cos_after > 0.30:
                            reverted = True
                        break
                    short_end_glitch = (
                        (t_end - t) <= 2
                        and (not nt_ok[t_end:].any())
                        and (t - prev) == 1
                        and cos_h < -0.70
                        and d_crs < 0.65 * d_str
                    )
                    if reverted or short_end_glitch:
                        kp_flip_invalid[t:t_end, slot] = True
                        clean[t:t_end, slot, :, :] = np.nan
                        t = t_end
                        continue
                    flip_regime_epoch[t:, slot] += 1
            prev = t
            t += 1

    return clean, {
        "keypoint_oob_invalid": kp_oob_invalid,
        "keypoint_crosstalk_invalid": kp_crosstalk_invalid,
        "keypoint_jump_invalid": kp_jump_invalid,
        "keypoint_flip_invalid": kp_flip_invalid,
        "flip_regime_epoch": flip_regime_epoch,
    }


def individual_rule_masks(
    centers_cm: np.ndarray,
    valid: np.ndarray,
    fps: float,
    keypoints_cm: np.ndarray | None = None,
    boxes_cm: np.ndarray | None = None,
    reference_body_cm: float = 7.918,
    config: IndividualHeuristicConfig = DEFAULT_INDIVIDUAL_CONFIG,
    *,
    arena_bounds_cm: tuple[float, float, float, float] | None = None,
) -> IndividualRuleResult:
    """Return mutually exclusive masks; missing posture does not veto motion.

    Keypoint order: nose, two ears, neck, two hind limbs, tail base.
    ``boxes_cm`` is the optional (frames, mice, 4) detection box as x0, y0, x1, y1
    in centimetres; posture rules use it for box shrinkage, wall proximity and
    grooming pulsation. Wall-specific evidence requires calibrated arena bounds
    in the same coordinate system. The rearing mask describes top-view evidence.
    """
    centers = np.asarray(centers_cm, float)
    observed = np.asarray(valid, bool)
    if centers.shape != (*observed.shape, 2) or observed.ndim != 2:
        raise ValueError("centers must be (frames, mice, 2), valid (frames, mice)")
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(reference_body_cm) or reference_body_cm <= 0:
        raise ValueError("fps and reference_body_cm must be positive and finite")
    if boxes_cm is not None:
        boxes = np.asarray(boxes_cm, float)
        if boxes.shape != (*np.asarray(valid).shape, 4):
            raise ValueError("boxes must be (frames, mice, 4) as x0, y0, x1, y1")
    else:
        boxes = None
    masks = {name: np.zeros_like(observed) for name in ("stationary", "moving", "grooming", "rearing")}
    if not len(centers):
        return IndividualRuleResult(masks, {})
    observed = observed & np.isfinite(centers).all(axis=2)
    centers = np.where(observed[..., None], centers, np.nan)
    if boxes is not None:
        boxes = np.where(observed[..., None], boxes, np.nan)
    smoothed = _median(centers, round(config.smooth_window_s * fps))
    smoothed[~observed] = np.nan
    velocity = _velocity(smoothed, observed, fps, config.motion_window_s)
    speed = _rolling_mean_path_speed(
        smoothed, observed, fps, config.motion_window_s,
        max_gap_s=config.motion_interpolation_max_gap_s,
    )
    diagnostics = {"body_speed_cm_s": speed, "body_velocity_cm_s": velocity}
    low = observed & np.isfinite(speed) & (speed <= config.motion_speed_threshold_cm_s)
    # Measure a short excursion itself using adjacent observed centers.
    raw_step_speed = np.full_like(speed, np.nan)
    raw_step_speed[1:] = np.linalg.norm(centers[1:] - centers[:-1], axis=2) * fps
    # [v16.2 IND-2] A trailing 0.3 s mean lags by roughly half its window, so it
    # erodes BOTH ends of a standstill: a true 1.0 s pause (30 frames at 30 fps)
    # leaves only 0.9333 s of `low` and therefore fails static_min_duration_s =
    # 1.0 s before pause bridging is even considered. The instantaneous
    # adjacent-frame step is sharp, so a frame that genuinely did not move is
    # stationary evidence in its own right. This only widens the CANDIDATE set:
    # bounded_stationary_mask still requires every observed centre of an accepted
    # bout to stay within static_max_radius_cm of the bout median, so a slow drift
    # that travels further than the static bound can never be absorbed. Frame 0 has
    # no preceding sample and stays NaN rather than being asserted "at rest".
    low |= observed & np.isfinite(raw_step_speed) & (
        raw_step_speed <= config.motion_speed_threshold_cm_s
    )
    for slot in range(observed.shape[1]):
        for start, end in _runs(~low[:, slot]):
            if not (0 < start < end < len(centers) and observed[start:end, slot].all()):
                continue
            raw_active = np.count_nonzero(raw_step_speed[start:end, slot] > config.motion_speed_threshold_cm_s)
            excursion = np.linalg.norm(centers[start:end, slot] - centers[start - 1, slot], axis=1)
            if (raw_active / fps <= config.static_transient_max_s + 1e-9
                    and np.max(excursion) <= config.static_transient_max_displacement_cm
                    and np.linalg.norm(centers[end, slot] - centers[start - 1, slot]) <= config.static_max_radius_cm):
                low[start:end, slot] = True
    stationary_gaps: list[tuple[int, int, int]] = []
    stationary = bounded_stationary_mask(
        low, smoothed, observed, fps=fps,
        max_gap_s=config.static_transient_max_s,
        max_missing_gap_s=config.static_detection_gap_max_s,
        max_transient_displacement_cm=config.static_transient_max_displacement_cm,
        max_center_radius_cm=config.static_max_radius_cm,
        bridged_out=stationary_gaps,
        max_bridged_missing_fraction=config.static_bridged_unobserved_max_fraction,
    )
    stationary = _qualify(stationary, config.static_min_duration_s, fps)
    moving = observed & np.isfinite(speed) & (speed > config.motion_speed_threshold_cm_s)
    # Displacement prevents a long, slow drift from disappearing between two
    # speed categories. Rest confined to the spatial bound remains Static.
    local_excursion = np.linalg.norm(_range(smoothed, round(2 * fps)), axis=2)
    moving |= observed & ~stationary & (local_excursion > config.static_max_radius_cm)
    # [v16.2 IND-2] A bout that already qualified as Static survived the spatial
    # bound, which is stronger evidence of rest than the lagging trailing mean at
    # that bout's edges. Let it keep its own frames instead of losing them to
    # smeared moving here and then to `stationary &= ~moving` below. This
    # is the second half of "an already-qualified stationary bout is never consumed
    # by moving"; the pause bridge guard is the first half.
    moving &= ~stationary
    # Frames a bounded posture bridge filled in; see _enforce_observation_bound.
    posture_bridged = np.zeros_like(observed)
    if keypoints_cm is not None and config.enable_posture_screen:
        points = np.asarray(keypoints_cm, float)
        if points.shape != (*observed.shape, 7, 2):
            raise ValueError("keypoints must be (frames, mice, 7, 2)")
        raw_points = np.where(observed[..., None, None], points, np.nan)
        if config.enable_keypoint_quality_gate:
            raw_points, kp_quality = _sanitize_keypoints_quality(
                raw_points, observed, boxes, fps, reference_body_cm, config,
            )
            flip_epoch = kp_quality["flip_regime_epoch"]
        else:
            flip_epoch = np.zeros(observed.shape, dtype=np.int32)
            kp_quality = {
                "keypoint_oob_invalid": np.zeros((*observed.shape, 7), dtype=bool),
                "keypoint_crosstalk_invalid": np.zeros((*observed.shape, 7), dtype=bool),
                "keypoint_jump_invalid": np.zeros((*observed.shape, 7), dtype=bool),
                "keypoint_flip_invalid": np.zeros(observed.shape, dtype=bool),
                "flip_regime_epoch": flip_epoch,
            }
        points = _median(raw_points, round(config.smooth_window_s * fps))
        points[~np.isfinite(raw_points).all(axis=-1)] = np.nan

        # [v16.2 module 2 / DEFECT POST-3] The all-7-keypoints gate is gone. It used
        # to require every one of the 7 keypoints to be finite on every frame,
        # so one paw over the nose while washing the face, or one raised-head frame
        # while standing, voided an entire posture bout. The posterior anchor now
        # needs >= 2 of its 3 points and the head proxy is reconstructed when the
        # nose drops out; smoothed points drive position ranges, unsmoothed points
        # drive the high-frequency step speeds.
        posterior, head, anchor_ok = _robust_posterior_and_head(
            points, observed, boxes,
            min_posterior_points=config.posterior_min_valid_points,
        )
        raw_posterior, raw_head, _ = _robust_posterior_and_head(
            raw_points, observed, boxes,
            min_posterior_points=config.posterior_min_valid_points,
        )
        raw_rear_regime, raw_head_regime = _pose_regimes(raw_points)
        rear_regime, head_regime = _pose_regimes(points)
        raw_rear_regime = np.where(raw_rear_regime > 0, raw_rear_regime + 32 * flip_epoch, 0)
        rear_regime = np.where(rear_regime > 0, rear_regime + 32 * flip_epoch, 0)
        relative_regime = np.where(head_regime > 0, 16 * rear_regime + head_regime, 0)
        raw_relative_regime = np.where(raw_head_regime > 0, 16 * raw_rear_regime + raw_head_regime, 0)
        pose_observed = observed & anchor_ok & np.isfinite(head).all(axis=2)

        neck = points[:, :, 3]
        tail_base = points[:, :, 6]
        axis = neck - tail_base
        axis_length = np.linalg.norm(axis, axis=2)
        unit = np.divide(axis, axis_length[..., None], out=np.full_like(axis, np.nan),
                         where=axis_length[..., None] > 1e-6)
        relative_head = head - posterior
        relative_neck = neck - posterior

        context = round(config.grooming_context_window_s * fps)
        rear_frames = round(config.rearing_context_window_s * fps)
        posterior_excursion = np.linalg.norm(_range(posterior, context, rear_regime), axis=2)
        rear_posterior_excursion = np.linalg.norm(_context_range(posterior, rear_frames, rear_regime), axis=2)
        projection = np.linalg.norm(points[:, :, 0] - tail_base, axis=2)
        projection_change = _context_range(projection, rear_frames)
        deep_rearing_projection = np.isfinite(projection) & (
            projection <= config.rearing_max_short_projection_body_ratio * reference_body_cm)
        compact_groom_projection = np.isfinite(projection) & (
            projection <= 0.95 * reference_body_cm)
        neck_excursion = np.linalg.norm(_context_range(relative_neck, rear_frames, rear_regime), axis=2)
        head_excursion = np.linalg.norm(_context_range(relative_head, rear_frames, relative_regime), axis=2)

        # --- detection-box morphology (optional) --------------------------
        if boxes is not None:
            box_width, box_height, rho_box, d_wall = _box_morphology_and_wall(
                boxes, baseline_percentile=config.box_baseline_percentile,
                min_baseline_frames=max(3, 2 * rear_frames),
                reference_body_cm=reference_body_cm,
                arena_bounds_cm=arena_bounds_cm,
            )
            box_major = np.maximum(box_width, box_height)
            box_minor = np.minimum(box_width, box_height)
            box_aspect = np.divide(
                box_major, box_minor, out=np.full_like(box_major, np.nan),
                where=np.isfinite(box_minor) & (box_minor > 1e-9),
            )
            box_center_x = 0.5 * (boxes[..., 0] + boxes[..., 2])
            box_center_y = 0.5 * (boxes[..., 1] + boxes[..., 3])
            box_center_post_dist = np.hypot(
                box_center_x - posterior[..., 0], box_center_y - posterior[..., 1]
            )
            box_pulsation = np.maximum(_range(box_width, context), _range(box_height, context))
            box_pulsation = np.where(np.isfinite(box_pulsation), box_pulsation, -np.inf)
            has_box = np.isfinite(box_pulsation)
            near_wall = d_wall <= config.rearing_max_wall_distance_body_ratio * reference_body_cm
            raw_shrink_ok = rho_box <= config.rearing_max_box_shrink_ratio
            if len(centers) < max(3, 2 * rear_frames):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    clip_major_span = np.nanmax(box_major, axis=0) - np.nanmin(box_major, axis=0)
                clip_major_span = np.where(np.isfinite(clip_major_span), clip_major_span, 0.0)
                # Guard against a mouse sitting quietly curled (constant short static box across
                # the clip) making a mild head stretch, while preserving real dynamic or upright
                # torso-foreshortened rears without a hard nose-tail shortening cliff.
                neck_post_short = np.linalg.norm(neck - posterior, axis=2)
                shrink_ok = raw_shrink_ok & (
                    (clip_major_span[None, :] >= 0.08 * reference_body_cm)
                    | (np.isfinite(neck_post_short) & (neck_post_short <= 0.38 * reference_body_cm))
                )
            else:
                shrink_ok = raw_shrink_ok
            pulsation_ok = box_pulsation >= config.grooming_box_pulsation_body_ratio * reference_body_cm
        else:
            box_major = np.full(observed.shape, np.nan)
            box_aspect = np.full(observed.shape, np.nan)
            box_center_post_dist = np.full(observed.shape, np.nan)
            rho_box = np.full(observed.shape, np.nan)
            d_wall = np.full(observed.shape, np.nan)
            box_pulsation = np.full(observed.shape, np.nan)
            has_box = np.zeros(observed.shape, dtype=bool)
            shrink_ok = np.zeros(observed.shape, dtype=bool)
            near_wall = np.zeros(observed.shape, dtype=bool)
            pulsation_ok = np.zeros(observed.shape, dtype=bool)

        # --- scale-free perspective & torso-compression ratios -------------
        nose_pt = points[:, :, 0]
        ear_span = np.linalg.norm(points[:, :, 1] - points[:, :, 2], axis=2)
        hip_mid = 0.5 * (points[:, :, 4] + points[:, :, 5])
        hip_span = np.linalg.norm(points[:, :, 4] - points[:, :, 5], axis=2)
        nose_neck_len = np.linalg.norm(nose_pt - neck, axis=2)
        neck_hip_len = np.linalg.norm(neck - hip_mid, axis=2)
        neck_post_len = np.linalg.norm(neck - posterior, axis=2)
        torso_area_proxy = hip_span * neck_post_len
        head_to_torso_area = np.divide(
            0.5 * ear_span * nose_neck_len,
            torso_area_proxy,
            out=np.full_like(nose_neck_len, np.nan),
            where=np.isfinite(torso_area_proxy) & (torso_area_proxy > 1e-6),
        )
        hn_over_bmaj = np.divide(
            nose_neck_len,
            box_major,
            out=np.full_like(nose_neck_len, np.nan),
            where=np.isfinite(box_major) & (box_major > 1e-6),
        )
        hn_over_nh = np.divide(
            nose_neck_len,
            neck_hip_len,
            out=np.full_like(nose_neck_len, np.nan),
            where=np.isfinite(neck_hip_len) & (neck_hip_len > 1e-6),
        )
        np_window_ratio = _min_max_ratio(neck_post_len, rear_frames)
        nn_plus_nt = nose_neck_len + axis_length
        head_turn_bending_idx = np.divide(
            nn_plus_nt - projection,
            nn_plus_nt,
            out=np.full_like(projection, np.nan),
            where=(
                np.isfinite(nose_neck_len)
                & np.isfinite(axis_length)
                & np.isfinite(projection)
                & (nn_plus_nt > 1e-6)
            ),
        )
        torso_compressed = np.isfinite(np_window_ratio) & (
            np_window_ratio <= config.rearing_recovery_max_neck_post_window_ratio
        )

        # --- short-window step speeds on UNSMOOTHED keypoints --------------
        step_frames = max(1, int(round(config.grooming_step_window_s * fps)))
        dead_zone = config.grooming_step_dead_zone_body_ratio * reference_body_cm
        step_nose = _step_speed(raw_points[:, :, 0] - raw_posterior, fps, step_frames, dead_zone,
                                regime=raw_rear_regime)
        step_posterior = _step_speed(raw_posterior, fps, step_frames, dead_zone, regime=raw_rear_regime)
        step_head = _step_speed(raw_head - raw_posterior, fps, step_frames, dead_zone,
                                regime=raw_relative_regime)
        sustained_step_nose = _trailing_mean(
            step_nose, max(1, int(round(config.grooming_signal_window_s * fps)))
        )
        posterior_speed = _rolling_mean_path_speed(
            posterior, pose_observed, fps, config.motion_window_s,
            max_gap_s=config.motion_interpolation_max_gap_s,
            regime=rear_regime,
        )
        speed_ratio = np.divide(step_nose, step_posterior, out=np.full_like(step_nose, np.nan),
                                where=np.isfinite(step_posterior) & (step_posterior > 0))
        head_ratio = np.divide(step_head, step_posterior, out=np.full_like(step_head, np.nan),
                               where=np.isfinite(step_posterior) & (step_posterior > 0))

        # --- rearing features ----------------------------------------------
        rear_stable = pose_observed & (
            rear_posterior_excursion
            <= config.rearing_max_posterior_excursion_body_ratio * reference_body_cm)
        rear_segment = neck - posterior
        front_segment = head - neck
        rear_length = np.linalg.norm(rear_segment, axis=2)
        front_length = np.linalg.norm(front_segment, axis=2)
        spine_collinearity = np.divide(
            np.sum(rear_segment * front_segment, axis=2),
            rear_length * front_length,
            out=np.zeros_like(rear_length),
            where=(rear_length * front_length) > 1e-9,
        )
        local_contraction = (
            (head_excursion >= 0.16 * reference_body_cm)
            & (neck_excursion >= config.wall_min_neck_excursion_body_ratio * reference_body_cm)
        )
        head_turn_only = (
            np.isfinite(head_turn_bending_idx)
            & (head_turn_bending_idx >= config.rearing_head_turn_max_bending_idx)
            & (spine_collinearity < config.rearing_head_turn_max_spine_collinearity)
            & (~torso_compressed)
            & (~shrink_ok)
        )
        scene_a = (shrink_ok | (np.isnan(rho_box) & local_contraction))
        scene_a &= spine_collinearity >= config.rearing_min_spine_collinearity
        scene_a &= (
            (projection_change >= config.rearing_min_projection_change_body_ratio * reference_body_cm)
            | torso_compressed
        )
        scene_a &= ~head_turn_only

        head_neck_cos = np.sum(_velocity(relative_head, pose_observed, fps, 0.3, regime=relative_regime)
                               * _velocity(relative_neck, pose_observed, fps, 0.3, regime=rear_regime), axis=2)
        head_axial = np.sum(relative_head * unit, axis=2)
        neck_axial = np.sum(relative_neck * unit, axis=2)
        comparable = (relative_regime[1:] == relative_regime[:-1]) & (relative_regime[1:] != 0)
        head_step = np.r_[np.full_like(head_axial[:1], np.nan),
                          np.where(comparable, np.diff(head_axial, axis=0), np.nan)]
        neck_step = np.r_[np.full_like(neck_axial[:1], np.nan),
                          np.where(comparable, np.diff(neck_axial, axis=0), np.nan)]
        window_covariance = _windowed_correlation(head_step, neck_step, rear_frames)

        open_sweep_base = (
            ~near_wall
            & (head_excursion >= 0.22 * reference_body_cm)
            & (neck_excursion >= 0.16 * reference_body_cm)
            & (projection_change >= 0.13 * reference_body_cm)
        )
        open_sweep_extended = (
            ~near_wall
            & (head_excursion >= 0.28 * reference_body_cm)
            & (neck_excursion >= 0.20 * reference_body_cm)
            & (projection_change >= 0.20 * reference_body_cm)
            & (~has_box | (box_pulsation >= 0.15 * reference_body_cm))
        )
        open_sweep = open_sweep_base | open_sweep_extended
        wall_sweep = (
            np.isfinite(d_wall)
            & (d_wall >= 0.25 * reference_body_cm)
            & (d_wall <= 0.70 * reference_body_cm)
            & (head_excursion >= 0.13 * reference_body_cm)
            & (neck_excursion >= 0.12 * reference_body_cm)
            & (projection_change >= 0.13 * reference_body_cm)
        )
        classical_sweep = (
            near_wall
            & (neck_excursion >= config.wall_min_neck_excursion_body_ratio * reference_body_cm)
            & (head_excursion >= 0.16 * reference_body_cm)
            & (projection_change >= config.rearing_min_projection_change_body_ratio * reference_body_cm)
        )
        long_flat = (
            (projection > 1.02 * reference_body_cm)
            & has_box
            & (box_pulsation < 0.13 * reference_body_cm)
            & (~shrink_ok)
        )
        classical_sweep &= ~long_flat
        standing_wall = (
            near_wall
            & deep_rearing_projection
            & (head_excursion >= 0.24 * reference_body_cm)
            & (projection_change >= config.rearing_min_projection_change_body_ratio * reference_body_cm)
        )

        scene_b = open_sweep | wall_sweep | classical_sweep | standing_wall
        scene_b &= ((head_neck_cos > 0)
                    | (window_covariance >= config.rearing_min_head_neck_covariance))
        wall_pattern = near_wall & scene_b & rear_stable

        safe_pulsation = np.maximum(
            np.where(has_box, box_pulsation, 0.04 * reference_body_cm),
            0.04 * reference_body_cm,
        )
        safe_proj_change = np.maximum(projection_change, 0.04 * reference_body_cm)
        nose_to_pulsation = sustained_step_nose / safe_pulsation
        nose_to_proj_change = sustained_step_nose / safe_proj_change
        high_pulsation = has_box & (
            box_pulsation > config.rearing_veto_max_box_pulsation_body_ratio * reference_body_cm
        ) & (neck_excursion >= config.wall_min_neck_excursion_body_ratio * reference_body_cm)
        morph_rear = np.where(
            has_box,
            (projection_change >= 0.18 * reference_body_cm)
            & (neck_excursion >= config.wall_min_neck_excursion_body_ratio * reference_body_cm)
            & (nose_to_pulsation < config.rearing_veto_min_nose_to_pulsation_ratio),
            (projection_change >= 0.20 * reference_body_cm)
            & (neck_excursion >= 0.16 * reference_body_cm)
            & (nose_to_proj_change < 4.5),
        )
        stand_veto = standing_wall & np.where(
            has_box,
            nose_to_pulsation < config.rearing_veto_min_nose_to_pulsation_ratio,
            nose_to_proj_change < 4.5,
        )
        rearing_veto = high_pulsation | morph_rear | stand_veto

        # --- grooming ------------------------------------------------------
        stable = (
            pose_observed
            & np.isfinite(posterior_speed)
            & (posterior_speed <= config.motion_speed_threshold_cm_s)
            & np.isfinite(speed)
            & (speed <= config.grooming_max_center_speed_ratio * config.motion_speed_threshold_cm_s)
        )
        stable &= posterior_excursion <= config.posterior_max_excursion_body_ratio * reference_body_cm
        axial = np.sum((head - neck) * unit, axis=2)
        lateral = (head - neck)[..., 0] * unit[..., 1] - (head - neck)[..., 1] * unit[..., 0]
        head_velocity = _velocity(relative_head, pose_observed, fps, config.grooming_step_window_s,
                                  regime=relative_regime)
        axial_velocity = np.sum(head_velocity * unit, axis=2)
        lateral_velocity = head_velocity[..., 0] * unit[..., 1] - head_velocity[..., 1] * unit[..., 0]

        def reversal_count(signal: np.ndarray) -> np.ndarray:
            signs = np.sign(np.where(np.abs(signal) >= 0.02 * reference_body_cm, signal, 0))
            reversals = np.zeros_like(signs)
            reversals[1:] = ((signs[1:] * signs[:-1]) < 0).astype(float)
            return np.sum(_window(reversals, context), axis=-1)

        axial_amp = _range(axial, context, head_regime)
        lateral_amp = _range(lateral, context, head_regime)
        head_neck_amp = _range(front_length, context, head_regime)
        min_amplitude = config.grooming_min_head_amplitude_body_ratio * reference_body_cm
        axial_reversals = reversal_count(axial_velocity)

        nose_relative = raw_points[:, :, 0] - raw_posterior
        ear_pair = raw_points[:, :, [1, 2], :]
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ear_mean = np.nanmean(ear_pair, axis=2)
        ears_relative = ear_mean - raw_posterior
        nose_velocity = _velocity(nose_relative, pose_observed, fps, config.grooming_step_window_s,
                                  regime=raw_rear_regime)
        ears_observed = pose_observed & np.isfinite(ear_pair).all(axis=(2, 3))
        ears_velocity = _velocity(ears_relative, ears_observed, fps, config.grooming_step_window_s,
                                  regime=raw_rear_regime)
        nose_axial_velocity = np.sum(nose_velocity * unit, axis=2)
        ears_axial_velocity = np.sum(ears_velocity * unit, axis=2)
        active_nose = np.abs(nose_axial_velocity) >= .02 * reference_body_cm
        coherent = (nose_axial_velocity * ears_axial_velocity > 0) & active_nose
        coherence = np.sum(_window(coherent, context), axis=-1) / np.maximum(
            np.sum(_window(active_nose, context), axis=-1), 1)

        rigid_rotational_turn = (
            (projection >= 0.90 * reference_body_cm)
            & (_range(axis_length, context) < 1.25 * min_amplitude)
            & (head_neck_amp < np.maximum(0.80 * lateral_amp, min_amplitude))
            & (lateral_amp >= 0.55 * min_amplitude)
            & (coherence >= 0.75)
            & (~pulsation_ok)
        )
        rigid_scan = (
            (
                (projection >= 0.92 * reference_body_cm)
                & (_range(axis_length, context) < min_amplitude)
                & (lateral_amp > np.maximum(axial_amp, min_amplitude))
            )
            | rigid_rotational_turn
        )
        compact_wash = compact_groom_projection & (axial_amp >= min_amplitude) & (axial_amp >= lateral_amp)
        slow_wash = compact_wash & (axial_reversals >= config.grooming_min_reversals)
        seated = np.isfinite(projection) & (
            (projection <= config.grooming_compact_projection_body_ratio * reference_body_cm)
            | (
                (neck_hip_len <= config.grooming_max_seated_neck_hip_body_ratio * reference_body_cm)
                & (
                    ~np.isfinite(box_aspect)
                    | (box_aspect <= config.grooming_max_seated_box_aspect_ratio)
                )
            )
        )
        seated &= (
            ~np.isfinite(hn_over_bmaj)
            | (hn_over_bmaj <= config.grooming_max_seated_nose_neck_box_ratio)
        )
        fore_aft = step_nose >= config.grooming_min_step_nose_speed_body_ratio * reference_body_cm
        fore_aft &= np.isfinite(sustained_step_nose) & (
            sustained_step_nose >= config.grooming_min_sustained_nose_speed_body_ratio * reference_body_cm
        )
        fore_aft &= _positive_motion_dominance(
            step_nose, step_posterior, config.grooming_min_nose_posterior_speed_ratio)
        fore_aft &= _positive_motion_dominance(
            step_head, step_posterior, config.grooming_min_head_posterior_speed_ratio)
        fore_aft &= seated
        fore_aft &= (axial_reversals >= config.grooming_fore_aft_min_reversals) | slow_wash
        fore_aft &= lateral_amp <= config.grooming_max_lateral_amplitude_body_ratio * reference_body_cm
        rearing_head_bob = (
            (spine_collinearity >= 0.85)
            & np.isfinite(head_to_torso_area)
            & (head_to_torso_area >= 0.35)
            & has_box
            & (box_pulsation >= 0.18 * reference_body_cm)
            & (neck_excursion >= 0.14 * reference_body_cm)
        )
        fore_aft &= ~rearing_veto & ~rearing_head_bob & ~rigid_scan
        fore_aft &= pulsation_ok | (coherence >= config.grooming_min_nose_ear_codirection)

        nose_back = np.sum((points[:, :, 0] - neck) * unit, axis=2) < 0
        back_distance = np.linalg.norm(points[:, :, 0] - posterior, axis=2)
        back = nose_back & (
            back_distance <= config.back_groom_max_nose_posterior_body_ratio * reference_body_cm)
        back &= (np.maximum(axial_amp, lateral_amp) >= min_amplitude)
        back &= (np.maximum(axial_reversals, reversal_count(lateral_velocity))
                 >= config.grooming_min_reversals)
        back &= np.linalg.norm(_range(nose_relative, context, raw_rear_regime), axis=2) >= min_amplitude

        tucked_groom_recovery = (
            pose_observed
            & np.isfinite(posterior_speed)
            & (posterior_speed <= config.grooming_tucked_max_posterior_speed_body_ratio * reference_body_cm)
            & (posterior_excursion <= config.posterior_max_excursion_body_ratio * reference_body_cm)
            & np.isfinite(projection)
            & (projection <= config.grooming_tucked_max_projection_body_ratio * reference_body_cm)
            & np.isfinite(box_center_post_dist)
            & (box_center_post_dist <= config.grooming_tucked_max_box_center_post_body_ratio * reference_body_cm)
            & np.isfinite(nose_neck_len)
            & (nose_neck_len <= config.grooming_tucked_max_nose_neck_body_ratio * reference_body_cm)
            & np.isfinite(sustained_step_nose)
            & (sustained_step_nose >= config.grooming_tucked_min_sustained_nose_speed_body_ratio * reference_body_cm)
            & (nose_to_pulsation >= config.grooming_tucked_min_nose_to_pulsation_ratio)
            & (axial_reversals >= config.grooming_tucked_min_reversals)
            & ~rearing_veto
            & ~rearing_head_bob
            & ~rigid_scan
        )

        # --- grooming evidence & qualification -----------------------------
        raw_grooming = (stable & (fore_aft | back) & ~rigid_scan) | tucked_groom_recovery
        grooming_evidence, grooming_filled = _bridge_gaps(
            raw_grooming, round(config.grooming_bridge_max_s * fps))
        grooming = _qualify(grooming_evidence, config.grooming_min_duration_s, fps)
        grooming_seed = (
            (
                np.isfinite(sustained_step_nose)
                & (sustained_step_nose >= config.grooming_seed_nose_speed_body_ratio * reference_body_cm)
            )
            | back
            | slow_wash
            | tucked_groom_recovery
        )
        protected_grooming = np.zeros_like(grooming)
        for slot in range(grooming.shape[1]):
            for bout_start, bout_end in _runs(grooming[:, slot]):
                bout_raw = raw_grooming[bout_start:bout_end, slot]
                has_seed = bool((bout_raw & grooming_seed[bout_start:bout_end, slot]).any())
                has_back = bool(back[bout_start:bout_end, slot].any())
                raw_density = float(np.count_nonzero(bout_raw)) / max(1, bout_end - bout_start)
                if (not has_seed) or (
                    (not has_back)
                    and raw_density + 1e-12 < config.grooming_min_raw_evidence_fraction
                ):
                    grooming[bout_start:bout_end, slot] = False
                    grooming_filled[bout_start:bout_end, slot] = False
                else:
                    sn_slice = sustained_step_nose[bout_start:bout_end, slot]
                    max_sn = float(np.nanmax(sn_slice)) if np.isfinite(sn_slice).any() else 0.0
                    if (
                        raw_density + 1e-12 >= config.grooming_protect_min_raw_fraction
                        and max_sn >= config.grooming_protect_min_sustained_nose_speed_body_ratio * reference_body_cm
                    ):
                        protected_grooming[bout_start:bout_end, slot] = True

        # --- rearing -------------------------------------------------------
        mounted_veto = np.zeros_like(rear_stable)
        if boxes is not None and observed.shape[1] > 1:
            for slot in range(observed.shape[1]):
                b_slot = boxes[:, slot]
                valid_slot = observed[:, slot] & np.isfinite(b_slot).all(axis=1)
                for other in range(observed.shape[1]):
                    if other == slot:
                        continue
                    b_other = boxes[:, other]
                    valid_pair = valid_slot & observed[:, other] & np.isfinite(b_other).all(axis=1)
                    if not valid_pair.any():
                        continue
                    ix1 = np.maximum(b_slot[:, 0], b_other[:, 0])
                    iy1 = np.maximum(b_slot[:, 1], b_other[:, 1])
                    ix2 = np.minimum(b_slot[:, 2], b_other[:, 2])
                    iy2 = np.minimum(b_slot[:, 3], b_other[:, 3])
                    iw = np.maximum(0.0, ix2 - ix1)
                    ih = np.maximum(0.0, iy2 - iy1)
                    inter_area = iw * ih
                    area_slot = np.maximum(0.0, b_slot[:, 2] - b_slot[:, 0]) * np.maximum(0.0, b_slot[:, 3] - b_slot[:, 1])
                    area_other = np.maximum(0.0, b_other[:, 2] - b_other[:, 0]) * np.maximum(0.0, b_other[:, 3] - b_other[:, 1])
                    union = area_slot + area_other - inter_area
                    iou = np.divide(inter_area, union, out=np.zeros_like(inter_area), where=union > 1e-9)
                    min_area = np.minimum(area_slot, area_other)
                    iom = np.divide(inter_area, min_area, out=np.zeros_like(inter_area), where=min_area > 1e-9)
                    dist_c = np.linalg.norm(centers_cm[:, slot] - centers_cm[:, other], axis=1)
                    # Mounting requires close body proximity and substantial box overlap.
                    # Casual side-by-side brushing (e.g. while wall-rearing) does not constitute mounting.
                    overlap = valid_pair & (dist_c <= 0.50 * reference_body_cm) & ((iou >= 0.20) | (iom >= 0.35))
                    mounted_veto[:, slot] |= overlap
        elif observed.shape[1] > 1:
            for slot in range(observed.shape[1]):
                for other in range(observed.shape[1]):
                    if other != slot:
                        valid_pair = observed[:, slot] & observed[:, other]
                        dist_c = np.linalg.norm(centers_cm[:, slot] - centers_cm[:, other], axis=1)
                        mounted_veto[:, slot] |= valid_pair & (dist_c <= 0.50 * reference_body_cm)

        # Dorsal grooming suppression in rearing:
        # Dorsal/flank grooming curls the mouse's body towards the hips/posterior, foreshortening
        # the nose-tail projection and triggering short_projection or wall_pattern without true
        # upright standing posture. Suppress rearing when the mouse exhibits dorsal grooming geometry.
        dorsal_groom_curled = (
            (back_distance <= config.back_groom_max_nose_posterior_body_ratio * reference_body_cm)
            & ((spine_collinearity < config.rearing_min_spine_collinearity) | nose_back)
        )
        dorsal_groom_veto = dorsal_groom_curled | back

        # Flat-resting box guard: when scene_a (short projection + box shrink) did
        # not trigger and box morphology is available, a resting mouse whose box
        # neither shrinks (rho_box > 0.85) nor pulsates (< 0.15 * body_len) is
        # lying flat on the floor with minor head turns rather than rearing.
        flat_static_box = (
            (~scene_a)
            & has_box
            & np.isfinite(rho_box)
            & (rho_box > config.rearing_flat_box_min_rho)
            & (box_pulsation < config.rearing_flat_box_max_pulsation_body_ratio * reference_body_cm)
        )

        rearing_base_pre_groom = (
            rear_stable
            & (scene_a | scene_b)
            & ~flat_static_box
            & ~head_turn_only
            & ~mounted_veto
            & ~dorsal_groom_veto
            & np.isfinite(head_to_torso_area)
            & (head_to_torso_area >= config.rearing_min_head_to_torso_area_ratio)
        )
        rearing_base = rearing_base_pre_groom & ~grooming

        # Scale-free dynamic/morphology cue for upright perspective & head-tilt rearing
        rearing_dyn_cue = (
            torso_compressed
            | (
                has_box
                & (box_pulsation >= config.rearing_recovery_min_box_pulsation_body_ratio * reference_body_cm)
                & (neck_excursion >= config.rearing_recovery_min_neck_excursion_body_ratio * reference_body_cm)
            )
        )
        rearing_upright_dyn = (
            (
                has_box
                & (box_pulsation >= config.rearing_recovery_min_box_pulsation_body_ratio * reference_body_cm)
                & (neck_excursion >= config.rearing_recovery_min_neck_excursion_body_ratio * reference_body_cm)
            )
            | (
                torso_compressed
                & (spine_collinearity >= config.rearing_min_spine_collinearity)
                & (~has_box | (nose_to_pulsation < config.grooming_tucked_min_nose_to_pulsation_ratio))
            )
        )
        rearing_upright_pre_groom = (
            rear_stable
            & np.isfinite(head_to_torso_area)
            & (head_to_torso_area >= config.rearing_recovery_min_head_to_torso_area_ratio)
            & np.isfinite(hn_over_bmaj)
            & (hn_over_bmaj >= config.rearing_recovery_min_nose_neck_box_ratio)
            & rearing_dyn_cue
            & (~has_box | shrink_ok | rearing_upright_dyn)
            & np.isfinite(posterior_speed)
            & (posterior_speed <= config.rearing_recovery_max_posterior_speed_body_ratio * reference_body_cm)
            & ~flat_static_box
            & ~head_turn_only
            & ~mounted_veto
            & ~dorsal_groom_veto
        )
        rearing_upright_recovery = rearing_upright_pre_groom & ~grooming
        # Upward head-tilt wall rear: nose projects onto ears/neck while back stays elongated
        # (no hard nose-tail projection ceiling; guarded by flat_static_box and head_turn_only).
        rearing_tilt_recovery = (
            rear_stable
            & np.isfinite(nose_neck_len)
            & (nose_neck_len <= config.rearing_tilt_max_nose_neck_body_ratio * reference_body_cm)
            & np.isfinite(hn_over_nh)
            & (hn_over_nh <= config.rearing_tilt_max_nose_neck_to_torso_ratio)
            & rearing_dyn_cue
            & np.isfinite(posterior_speed)
            & (posterior_speed <= config.rearing_recovery_max_posterior_speed_body_ratio * reference_body_cm)
            & ~flat_static_box
            & ~head_turn_only
            & ~grooming
            & ~mounted_veto
            & ~dorsal_groom_veto
        )
        # Only strong upright rearing overrides unprotected brief fore_aft nose jitter.
        rearing_override_grooming = (
            rear_stable
            & grooming
            & ~protected_grooming
            & ~tucked_groom_recovery
            & ~back
            & (
                rearing_veto
                | (
                    shrink_ok
                    & (neck_excursion >= 0.12 * reference_body_cm)
                    & (spine_collinearity >= config.rearing_min_spine_collinearity)
                )
            )
            & np.isfinite(head_to_torso_area)
            & (head_to_torso_area >= config.rearing_recovery_min_head_to_torso_area_ratio)
            & ~mounted_veto
            & ~dorsal_groom_veto
        )
        rearing_active = (
            rearing_base
            | rearing_upright_recovery
            | rearing_tilt_recovery
            | rearing_override_grooming
        )
        rearing_evidence, rearing_filled = _bridge_gaps(
            rearing_active, round(config.rearing_bridge_max_s * fps))
        rearing_evidence &= ~(grooming & ~rearing_active) & ~mounted_veto & ~dorsal_groom_veto
        rearing = _qualify(rearing_evidence, config.rearing_min_duration_s, fps)

        # Bout-wide curled dorsal-grooming veto: prevents dorsal/flank grooming bouts
        # from leaking adjacent shortened frames into Rearing.
        if config.rearing_dorsal_veto_min_s > 0.0:
            dorsal_core = nose_back & (
                back_distance <= config.back_groom_max_nose_posterior_body_ratio * reference_body_cm
            )
            min_dorsal_frames = max(1, int(round(config.rearing_dorsal_veto_min_s * fps)))
            for slot in range(rearing.shape[1]):
                for bout_start, bout_end in _runs(rearing[:, slot]):
                    if int(np.count_nonzero(dorsal_core[bout_start:bout_end, slot])) >= min_dorsal_frames:
                        rearing[bout_start:bout_end, slot] = False
                        rearing_filled[bout_start:bout_end, slot] = False

        # Optional hard nose-to-tail shortening gate (disabled at default 0.0 s).
        if config.rearing_min_short_projection_s > 0.0:
            min_deep_frames = max(1, int(round(config.rearing_min_short_projection_s * fps)))
            for slot in range(rearing.shape[1]):
                for bout_start, bout_end in _runs(rearing[:, slot]):
                    deep_ok = (
                        deep_rearing_projection[bout_start:bout_end, slot]
                        & ~grooming[bout_start:bout_end, slot]
                        & ~mounted_veto[bout_start:bout_end, slot]
                        & ~dorsal_groom_veto[bout_start:bout_end, slot]
                    )
                    if int(np.count_nonzero(deep_ok)) < min_deep_frames:
                        rearing[bout_start:bout_end, slot] = False
                        rearing_filled[bout_start:bout_end, slot] = False

        # Keep grooming and rearing mutually exclusive when rearing overrides brief faG.
        grooming &= ~rearing

        # Non-breaking side-channel diagnostics: unjudgeable posture, in-place turn,
        # and co-occurring grooming+rearing posture flag.
        axis_angle = np.arctan2(unit[..., 1], unit[..., 0])
        yaw_span = np.full(observed.shape, np.nan, dtype=float)
        for slot in range(observed.shape[1]):
            ang = axis_angle[:, slot]
            fin_idx = np.flatnonzero(np.isfinite(ang))
            if fin_idx.size >= 2:
                unw = np.full_like(ang, np.nan)
                unw[fin_idx] = np.unwrap(ang[fin_idx])
                yaw_span[:, slot] = _range(unw[:, None], context, flip_epoch[:, slot:slot + 1] + 1)[:, 0]
        smooth_in_place_yaw = (
            pose_observed
            & np.isfinite(yaw_span)
            & (yaw_span >= np.deg2rad(30.0))
            & (local_excursion <= config.static_max_radius_cm)
        )
        in_place_turn = (
            observed
            & ~moving
            & ~rearing
            & ~grooming
            & (
                rigid_rotational_turn
                | (head_turn_only & (lateral_amp >= 0.55 * min_amplitude))
                | smooth_in_place_yaw
            )
        )
        cooccurring_grooming_rearing = grooming & (rearing_base_pre_groom | rearing_upright_pre_groom)
        posture_unjudgeable = observed & ~pose_observed

        posture_bridged |= grooming_filled | rearing_filled
        masks["grooming"], masks["rearing"] = grooming, rearing
        diagnostics.update({"head_relative_speed_cm_s": np.linalg.norm(head_velocity, axis=2),
                            "posterior_excursion_cm": posterior_excursion,
                            "projection_cm": projection, "projection_change_cm": projection_change,
                            "projection_body_ratio": projection / reference_body_cm,
                            "rearing_short_projection": deep_rearing_projection,
                            "head_to_torso_area_ratio": head_to_torso_area,
                            "nose_neck_box_ratio": hn_over_bmaj,
                            "neck_post_window_ratio": np_window_ratio,
                            "head_turn_bending_idx": head_turn_bending_idx,
                            "head_turn_only": head_turn_only,
                            "rearing_upright_recovery": rearing_upright_recovery,
                            "rearing_tilt_recovery": rearing_tilt_recovery,
                            "grooming_tucked_recovery": tucked_groom_recovery,
                            "grooming_fore_aft": fore_aft & stable,
                            "grooming_back": back & stable, "rigid_head_scan": rigid_scan,
                            "wall_like_pattern": wall_pattern,
                            "rho_box": rho_box, "d_wall_cm": d_wall,
                            "box_pulsation_cm": box_pulsation,
                            "spine_collinearity": spine_collinearity,
                            "head_neck_window_covariance": window_covariance,
                            "grooming_step_nose_speed_cm_s": step_nose,
                            "grooming_sustained_nose_speed_cm_s": sustained_step_nose,
                            "grooming_step_posterior_speed_cm_s": step_posterior,
                            "grooming_nose_posterior_speed_ratio": speed_ratio,
                            "grooming_head_posterior_speed_ratio": head_ratio,
                            "scene_a": scene_a, "scene_b": scene_b,
                            "rear_stable": rear_stable, "rearing_evidence": rearing_evidence,
                            "raw_grooming": raw_grooming, "raw_rearing": rearing_active,
                            "keypoint_oob_invalid": kp_quality["keypoint_oob_invalid"],
                            "keypoint_crosstalk_invalid": kp_quality["keypoint_crosstalk_invalid"],
                            "keypoint_jump_invalid": kp_quality["keypoint_jump_invalid"],
                            "keypoint_flip_invalid": kp_quality["keypoint_flip_invalid"],
                            "posture_unjudgeable": posture_unjudgeable,
                            "in_place_turn": in_place_turn,
                            "cooccurring_grooming_rearing": cooccurring_grooming_rearing})
    else:
        protected_grooming = np.zeros_like(observed)
    posture = masks["grooming"] | masks["rearing"]
    moving &= ~posture
    moving_bridged = np.zeros_like(observed)
    for slot in range(observed.shape[1]):
        segments = list(_runs(moving[:, slot]))
        if not segments:
            continue
        anchor_start = segments[0][0]
        bridged_unobserved = 0
        for (_, left_end), (right_start, right_end) in zip(segments, segments[1:]):
            gap = slice(left_end, right_start)
            gap_frames = right_start - left_end
            gap_unobserved = int(np.count_nonzero(~observed[gap, slot]))
            refused = (
                gap_frames <= 0
                or gap_frames / fps > config.moving_pause_max_s + 1e-9
                or stationary[gap, slot].any()
                or posture[gap, slot].any()
                or gap_unobserved / fps > config.static_detection_gap_max_s + 1e-9
            )
            if not refused:
                cumulative = bridged_unobserved + gap_unobserved
                bout_length = right_end - anchor_start
                refused = (
                    cumulative / fps > config.moving_bridged_unobserved_max_s + 1e-9
                    or cumulative
                    > config.moving_bridged_unobserved_max_fraction * bout_length
                )
            if refused:
                anchor_start = right_start
                bridged_unobserved = 0
                continue
            moving[gap, slot] = True
            moving_bridged[gap, slot] = True
            bridged_unobserved += gap_unobserved
    stationary &= ~moving
    if (
        config.static_minor_posture_veto_max_fraction > 0.0
        and config.static_minor_posture_veto_max_s > 0.0
        and posture.any()
    ):
        for slot in range(observed.shape[1]):
            cleared_any = False
            for bout_start, bout_end in _runs(stationary[:, slot]):
                bout_posture = posture[bout_start:bout_end, slot]
                posture_frames = int(np.count_nonzero(bout_posture))
                if posture_frames == 0:
                    continue
                if protected_grooming[bout_start:bout_end, slot].any():
                    continue
                rem = stationary[bout_start:bout_end, slot] & ~bout_posture
                if _qualify(rem[:, None], config.static_min_duration_s, fps).any():
                    continue
                bout_len = bout_end - bout_start
                if (
                    posture_frames / max(1, bout_len)
                    <= config.static_minor_posture_veto_max_fraction + 1e-12
                    and posture_frames / fps <= config.static_minor_posture_veto_max_s + 1e-12
                ):
                    masks["grooming"][bout_start:bout_end, slot] = False
                    masks["rearing"][bout_start:bout_end, slot] = False
                    posture_bridged[bout_start:bout_end, slot] = False
                    cleared_any = True
            if cleared_any:
                masks["grooming"][:, slot] = _qualify(
                    masks["grooming"][:, slot : slot + 1], config.grooming_min_duration_s, fps
                )[:, 0]
                masks["rearing"][:, slot] = _qualify(
                    masks["rearing"][:, slot : slot + 1], config.rearing_min_duration_s, fps
                )[:, 0]
                posture[:, slot] = masks["grooming"][:, slot] | masks["rearing"][:, slot]
    stationary_bridged = np.zeros_like(observed)
    for slot, gap_start, gap_end in stationary_gaps:
        stationary_bridged[gap_start:gap_end, slot] = True
    masks["grooming"] = _enforce_observation_bound(
        masks["grooming"], observed, posture_bridged, "grooming")
    masks["rearing"] = _enforce_observation_bound(
        masks["rearing"], observed, posture_bridged, "rearing")
    masks["stationary"] = _enforce_observation_bound(
        _qualify(stationary & ~posture, config.static_min_duration_s, fps),
        observed, stationary_bridged, "stationary",
    )
    masks["moving"] = _enforce_observation_bound(
        _qualify(moving & ~posture, config.moving_min_duration_s, fps),
        observed, moving_bridged, "moving",
    )
    return IndividualRuleResult(masks, diagnostics)
