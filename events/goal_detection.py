"""Goal and GOAL_CANDIDATE detector using visible goal-zone geometry."""

from __future__ import annotations

from typing import List, Optional, Tuple

from soccer_analytics.config import EventConfig
from soccer_analytics.events.base import BaseEventDetector, SoccerEvent
from soccer_analytics.game_state.ball_state import GameBallState
from soccer_analytics.game_state.possession import PossessionFrame, PossessionState
from soccer_analytics.tracking.player_tracker import TrackedPlayer


class GoalDetector(BaseEventDetector):
    """Checks goal-line crossing evidence when goal geometry is visible.

    Never automatically promotes a shot to a goal; emits `GOAL_CANDIDATE`
    requiring human/VAR verification whenever goal-line geometry is uncalibrated.
    """

    def __init__(self, config: Optional[EventConfig] = None) -> None:
        self.config = config or EventConfig()
        self._last_possessor_id: Optional[int] = None
        self._last_possessor_team: str = "UNKNOWN"
        self._prev_ball_pos: Optional[Tuple[float, float]] = None
        self._last_emitted_time: float = -1e9

    def reset(self) -> None:
        self._last_possessor_id = None
        self._last_possessor_team = "UNKNOWN"
        self._prev_ball_pos = None

    def update(
        self,
        ball_state: GameBallState,
        possession: PossessionFrame,
        players: List[TrackedPlayer],
    ) -> List[SoccerEvent]:
        if ball_state.is_camera_cut:
            self.reset()
            return []

        if (
            possession.state == PossessionState.PLAYER_CONTROLLED
            and possession.possessor_id is not None
        ):
            self._last_possessor_id = possession.possessor_id
            self._last_possessor_team = possession.team_id

        events: List[SoccerEvent] = []
        if (
            ball_state.status == "VISIBLE"
            and ball_state.position is not None
            and ball_state.visible_goals
            and (ball_state.timestamp - self._last_emitted_time) >= self.config.goal_cooldown_sec
        ):
            bx, by = ball_state.position
            margin = self.config.goal_candidate_zone_margin_px
            for goal in ball_state.visible_goals:
                gx1, gy1, gx2, gy2 = goal.bbox_xyxy
                in_vertical_band = (gy1 - margin) <= by <= (gy2 + margin)
                if not in_vertical_band:
                    continue

                crossed_line = False
                if self._prev_ball_pos is not None:
                    px = self._prev_ball_pos[0]
                    if goal.side == "LEFT":
                        crossed_line = px >= goal.goal_line_x > bx
                    else:
                        crossed_line = px <= goal.goal_line_x < bx

                inside_mouth = (gx1 <= bx <= gx2) and (gy1 <= by <= gy2)
                if crossed_line or inside_mouth:
                    if goal.geometry_reliable and crossed_line:
                        events.append(
                            SoccerEvent(
                                event_type="GOAL",
                                timestamp=ball_state.timestamp,
                                actor_id=self._last_possessor_id,
                                team_id=self._last_possessor_team,
                                outcome="GOAL_LINE_CROSSED",
                                confidence=0.78,
                                status="CANDIDATE",
                                metadata={"goal_side": goal.side, "geometry_reliable": True},
                            )
                        )
                    else:
                        events.append(
                            SoccerEvent(
                                event_type="GOAL_CANDIDATE",
                                timestamp=ball_state.timestamp,
                                actor_id=self._last_possessor_id,
                                team_id=self._last_possessor_team,
                                outcome="REQUIRES_VERIFICATION",
                                confidence=0.45 if crossed_line else 0.32,
                                status="CANDIDATE",
                                metadata={
                                    "goal_side": goal.side,
                                    "geometry_reliable": goal.geometry_reliable,
                                    "crossed_estimated_line": crossed_line,
                                },
                            )
                        )
                    self._last_emitted_time = ball_state.timestamp
                    break

        if ball_state.status == "VISIBLE" and ball_state.position is not None:
            self._prev_ball_pos = ball_state.position
        return events
