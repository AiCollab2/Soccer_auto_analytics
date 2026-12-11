"""Structured ball state representation with optional pitch coordinate transform."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from soccer_analytics.preprocessing.frame_processor import GoalRegion, PitchContext
from soccer_analytics.tracking.ball_tracker import TrackedBallState

PitchTransform = Callable[[Tuple[float, float]], Tuple[float, float]]


@dataclass
class GameBallState:
    """Temporal ball state consumed by possession and event detectors."""

    frame_id: int
    timestamp: float
    dt: float
    status: str  # "VISIBLE", "NOT_VISIBLE", "UNKNOWN"
    position: Optional[Tuple[float, float]] = None
    pitch_position: Optional[Tuple[float, float]] = None
    velocity_px_s: Tuple[float, float] = (0.0, 0.0)
    speed_px_s: float = 0.0
    direction_unit: Optional[Tuple[float, float]] = None
    movement_state: str = "UNKNOWN"  # "STATIONARY", "SLOW", "MOVING", "FAST", "UNKNOWN"
    confidence: float = 0.0
    visible_goals: List[GoalRegion] = field(default_factory=list)
    trajectory: List[Tuple[float, float, float]] = field(default_factory=list)
    is_camera_cut: bool = False


class BallStateBuilder:
    """Converts TrackedBallState and PitchContext into GameBallState."""

    def __init__(self, pitch_transform: Optional[PitchTransform] = None) -> None:
        self.pitch_transform = pitch_transform

    @staticmethod
    def classify_movement(status: str, speed_px_s: float) -> str:
        if status != "VISIBLE":
            return "UNKNOWN"
        if speed_px_s < 20.0:
            return "STATIONARY"
        if speed_px_s < 90.0:
            return "SLOW"
        if speed_px_s < 260.0:
            return "MOVING"
        return "FAST"

    def build(
        self,
        tracked_ball: TrackedBallState,
        dt: float,
        pitch_context: Optional[PitchContext] = None,
        is_camera_cut: bool = False,
    ) -> GameBallState:
        pitch_pos = None
        if (
            self.pitch_transform is not None
            and tracked_ball.status == "VISIBLE"
            and tracked_ball.center is not None
        ):
            pitch_pos = self.pitch_transform(tracked_ball.center)

        movement = self.classify_movement(tracked_ball.status, tracked_ball.speed_px_s)
        return GameBallState(
            frame_id=tracked_ball.frame_id,
            timestamp=tracked_ball.timestamp,
            dt=dt,
            status=tracked_ball.status,
            position=tracked_ball.center,
            pitch_position=pitch_pos,
            velocity_px_s=tracked_ball.velocity_px_s,
            speed_px_s=tracked_ball.speed_px_s,
            direction_unit=tracked_ball.direction_unit,
            movement_state=movement,
            confidence=tracked_ball.confidence,
            visible_goals=list(pitch_context.visible_goals) if pitch_context else [],
            trajectory=list(tracked_ball.trajectory),
            is_camera_cut=is_camera_cut,
        )
