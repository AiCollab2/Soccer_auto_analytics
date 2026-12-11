"""Ball trajectory tracking with strict missing-detection honesty."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, List, Optional, Tuple

from soccer_analytics.config import TrackingConfig
from soccer_analytics.detection.ball_detection import BallDetection


@dataclass
class TrackedBallState:
    """Ball state for a single sampled frame.

    When the ball is not detected, `status` is `NOT_VISIBLE` (or `UNKNOWN`
    before any observation / right after a camera cut) and `center` and
    `bbox_xyxy` remain `None` so positions are never fabricated.
    """

    frame_id: int
    timestamp: float
    status: str  # "VISIBLE", "NOT_VISIBLE", "UNKNOWN"
    center: Optional[Tuple[float, float]] = None
    bbox_xyxy: Optional[Tuple[float, float, float, float]] = None
    confidence: float = 0.0
    velocity_px_s: Tuple[float, float] = (0.0, 0.0)
    speed_px_s: float = 0.0
    direction_unit: Optional[Tuple[float, float]] = None
    trajectory: List[Tuple[float, float, float]] = field(default_factory=list)
    # Internal detector search hint ONLY; never exposed as a real ball coordinate.
    search_hint_center: Optional[Tuple[float, float]] = None
    search_hint_radius_px: Optional[float] = None


class BallTracker:
    """Maintains ball velocity, direction, and ROI hints without inventing missing positions."""

    def __init__(self, config: Optional[TrackingConfig] = None) -> None:
        self.config = config or TrackingConfig()
        self._history: Deque[Tuple[float, float, float]] = deque(
            maxlen=self.config.ball_trajectory_history
        )
        self._last_seen_time: Optional[float] = None
        self._last_seen_center: Optional[Tuple[float, float]] = None
        self._last_velocity: Tuple[float, float] = (0.0, 0.0)
        self._has_ever_seen: bool = False

    def reset_for_camera_cut(self) -> None:
        """Clear motion history across shot cuts."""
        self._history.clear()
        self._last_seen_time = None
        self._last_seen_center = None
        self._last_velocity = (0.0, 0.0)
        self._has_ever_seen = False

    def get_search_hint(self, current_timestamp: float) -> Tuple[Optional[Tuple[float, float]], Optional[float]]:
        """Return `(center, radius)` purely for aiming the next detector ROI crop."""
        if self._last_seen_center is None or self._last_seen_time is None:
            return None, None
        gap = max(0.0, current_timestamp - self._last_seen_time)
        if gap > self.config.ball_max_lost_sec_for_roi:
            return None, None
        px = self._last_seen_center[0] + self._last_velocity[0] * min(gap, 0.4)
        py = self._last_seen_center[1] + self._last_velocity[1] * min(gap, 0.4)
        radius = 240.0 + gap * self.config.ball_roi_expand_px_per_sec
        return (px, py), radius

    def update(
        self,
        detections: List[BallDetection],
        frame_id: int,
        timestamp: float,
        is_camera_cut: bool = False,
    ) -> TrackedBallState:
        if is_camera_cut:
            self.reset_for_camera_cut()

        chosen = self._select_consistent_candidate(detections, timestamp)
        if chosen is None:
            status = "NOT_VISIBLE" if self._has_ever_seen else "UNKNOWN"
            hint_center, hint_radius = self.get_search_hint(timestamp)
            return TrackedBallState(
                frame_id=frame_id,
                timestamp=timestamp,
                status=status,
                center=None,
                bbox_xyxy=None,
                confidence=0.0,
                velocity_px_s=(0.0, 0.0),
                speed_px_s=0.0,
                direction_unit=None,
                trajectory=list(self._history),
                search_hint_center=hint_center,
                search_hint_radius_px=hint_radius,
            )

        cx, cy = chosen.center
        vx, vy = 0.0, 0.0
        speed = 0.0
        direction: Optional[Tuple[float, float]] = None

        if self._last_seen_center is not None and self._last_seen_time is not None:
            dt = timestamp - self._last_seen_time
            if dt > 1e-3:
                raw_vx = (cx - self._last_seen_center[0]) / dt
                raw_vy = (cy - self._last_seen_center[1]) / dt
                # Light smoothing with previous velocity when gap is short
                if dt <= 0.45 and math.hypot(*self._last_velocity) > 1.0:
                    vx = 0.7 * raw_vx + 0.3 * self._last_velocity[0]
                    vy = 0.7 * raw_vy + 0.3 * self._last_velocity[1]
                else:
                    vx, vy = raw_vx, raw_vy
                speed = math.hypot(vx, vy)
                if speed > 8.0:
                    direction = (vx / speed, vy / speed)

        self._history.append((timestamp, cx, cy))
        self._last_seen_time = timestamp
        self._last_seen_center = (cx, cy)
        self._last_velocity = (vx, vy)
        self._has_ever_seen = True

        hint_center, hint_radius = self.get_search_hint(timestamp)
        return TrackedBallState(
            frame_id=frame_id,
            timestamp=timestamp,
            status="VISIBLE",
            center=(cx, cy),
            bbox_xyxy=chosen.bbox_xyxy,
            confidence=chosen.confidence,
            velocity_px_s=(vx, vy),
            speed_px_s=speed,
            direction_unit=direction,
            trajectory=list(self._history),
            search_hint_center=hint_center,
            search_hint_radius_px=hint_radius,
        )

    def _select_consistent_candidate(
        self,
        detections: List[BallDetection],
        timestamp: float,
    ) -> Optional[BallDetection]:
        if not detections:
            return None

        if self._last_seen_center is None or self._last_seen_time is None:
            return detections[0]

        gap = max(0.05, timestamp - self._last_seen_time)
        if gap > self.config.ball_max_lost_sec_for_roi:
            return detections[0]

        max_dist = 95.0 + self.config.ball_max_jump_px_per_sec * gap
        best_det: Optional[BallDetection] = None
        best_score = -1.0
        for det in detections:
            dist = math.hypot(
                det.center[0] - self._last_seen_center[0],
                det.center[1] - self._last_seen_center[1],
            )
            if dist > max_dist:
                continue
            # Prefer high-confidence candidates close to the last known position.
            proximity_bonus = 1.0 - min(dist / max(max_dist, 1.0), 1.0)
            score = det.confidence + 0.25 * proximity_bonus
            if score > best_score:
                best_score = score
                best_det = det
        return best_det
