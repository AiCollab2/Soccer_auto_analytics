"""Rule-based shot candidate detector requiring goal-directed trajectory evidence."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from soccer_analytics.config import EventConfig
from soccer_analytics.events.base import BaseEventDetector, SoccerEvent
from soccer_analytics.game_state.ball_state import GameBallState
from soccer_analytics.game_state.possession import PossessionFrame, PossessionState
from soccer_analytics.preprocessing.frame_processor import GoalRegion
from soccer_analytics.tracking.player_tracker import TrackedPlayer


@dataclass
class _ShotCandidateState:
    shooter_id: int
    shooter_team: str
    release_time: float
    release_pos: Tuple[float, float]
    peak_speed: float
    last_pos: Tuple[float, float]
    last_dir: Optional[Tuple[float, float]]
    target_side: Optional[str] = None
    goal_aligned_frames: int = 0


class ShotDetector(BaseEventDetector):
    """Detects high-velocity ball releases directed toward a goal zone."""

    def __init__(self, config: Optional[EventConfig] = None) -> None:
        self.config = config or EventConfig()
        self._last_possessor_id: Optional[int] = None
        self._last_possessor_team: str = "UNKNOWN"
        self._last_possessor_pos: Optional[Tuple[float, float]] = None
        self._active: Optional[_ShotCandidateState] = None
        self._last_emitted_time: float = -1e9

    def reset(self) -> None:
        self._last_possessor_id = None
        self._last_possessor_team = "UNKNOWN"
        self._last_possessor_pos = None
        self._active = None

    def _matches_goal_direction(
        self,
        ball_pos: Tuple[float, float],
        direction: Tuple[float, float],
        visible_goals: List[GoalRegion],
    ) -> Optional[str]:
        cos_thresh = math.cos(math.radians(self.config.shot_goal_cone_half_angle_deg))
        for goal in visible_goals:
            gx1, gy1, gx2, gy2 = goal.bbox_xyxy
            gcx = goal.goal_line_x
            gcy = 0.5 * (gy1 + gy2)
            vx, vy = gcx - ball_pos[0], gcy - ball_pos[1]
            norm = math.hypot(vx, vy)
            if norm < 1e-3:
                continue
            cos_sim = (direction[0] * vx + direction[1] * vy) / norm
            if cos_sim >= cos_thresh:
                return goal.side
        return None

    def update(
        self,
        ball_state: GameBallState,
        possession: PossessionFrame,
        players: List[TrackedPlayer],
    ) -> List[SoccerEvent]:
        if ball_state.is_camera_cut:
            self.reset()
            return []

        events: List[SoccerEvent] = []

        if (
            self._active is None
            and self._last_possessor_id is not None
            and possession.state == PossessionState.FREE_BALL
            and ball_state.status == "VISIBLE"
            and ball_state.position is not None
            and ball_state.speed_px_s >= self.config.shot_min_ball_speed_px_s
        ):
            target_side = None
            if ball_state.direction_unit is not None and ball_state.visible_goals:
                target_side = self._matches_goal_direction(
                    ball_state.position, ball_state.direction_unit, ball_state.visible_goals
                )
            self._active = _ShotCandidateState(
                shooter_id=self._last_possessor_id,
                shooter_team=self._last_possessor_team,
                release_time=ball_state.timestamp,
                release_pos=self._last_possessor_pos or ball_state.position,
                peak_speed=ball_state.speed_px_s,
                last_pos=ball_state.position,
                last_dir=ball_state.direction_unit,
                target_side=target_side,
                goal_aligned_frames=1 if target_side is not None else 0,
            )

        if self._active is not None:
            if ball_state.status == "VISIBLE" and ball_state.position is not None:
                self._active.last_pos = ball_state.position
                self._active.peak_speed = max(self._active.peak_speed, ball_state.speed_px_s)
                if ball_state.direction_unit is not None:
                    self._active.last_dir = ball_state.direction_unit
                    side = self._matches_goal_direction(
                        ball_state.position, ball_state.direction_unit, ball_state.visible_goals
                    )
                    if side is not None:
                        self._active.target_side = side
                        self._active.goal_aligned_frames += 1

            travel = math.hypot(
                self._active.last_pos[0] - self._active.release_pos[0],
                self._active.last_pos[1] - self._active.release_pos[1],
            )
            elapsed = ball_state.timestamp - self._active.release_time
            finished = (
                possession.state == PossessionState.PLAYER_CONTROLLED
                or elapsed > 2.0
                or ball_state.status != "VISIBLE"
            )
            if finished:
                if (
                    self._active.target_side is not None
                    and self._active.goal_aligned_frames >= 1
                    and travel >= self.config.shot_min_travel_px
                    and self._active.peak_speed >= self.config.shot_min_ball_speed_px_s
                    and (self._active.release_time - self._last_emitted_time)
                    >= self.config.shot_cooldown_sec
                ):
                    conf = min(0.80, 0.42 + min(0.25, self._active.peak_speed / 1500.0) + 0.06 * self._active.goal_aligned_frames)
                    events.append(
                        SoccerEvent(
                            event_type="SHOT",
                            timestamp=self._active.release_time,
                            end_timestamp=ball_state.timestamp,
                            actor_id=self._active.shooter_id,
                            receiver_id=None,
                            team_id=self._active.shooter_team,
                            outcome="SHOT_ON_TARGET_CANDIDATE" if self._active.goal_aligned_frames >= 2 else "SHOT_CANDIDATE",
                            confidence=conf,
                            status="CANDIDATE",
                            metadata={
                                "target_goal_side": self._active.target_side,
                                "peak_ball_speed_px_s": round(self._active.peak_speed, 1),
                                "travel_px": round(travel, 1),
                            },
                        )
                    )
                    self._last_emitted_time = self._active.release_time
                self._active = None

        if (
            possession.state == PossessionState.PLAYER_CONTROLLED
            and possession.possessor_id is not None
        ):
            self._last_possessor_id = possession.possessor_id
            self._last_possessor_team = possession.team_id
            if ball_state.status == "VISIBLE" and ball_state.position is not None:
                self._last_possessor_pos = ball_state.position
        elif possession.state == PossessionState.UNKNOWN and self._active is None:
            self._last_possessor_id = None

        return events
