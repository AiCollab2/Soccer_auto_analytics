"""Rule-based interception candidate detector."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from soccer_analytics.config import EventConfig
from soccer_analytics.events.base import BaseEventDetector, SoccerEvent
from soccer_analytics.game_state.ball_state import GameBallState
from soccer_analytics.game_state.possession import PossessionFrame, PossessionState
from soccer_analytics.tracking.player_tracker import TrackedPlayer


@dataclass
class _TrackedPassFlight:
    passer_id: int
    passer_team: str
    start_time: float
    origin: Tuple[float, float]
    direction: Optional[Tuple[float, float]]
    peak_speed: float
    corridor_entered_by: Optional[int] = None


class InterceptionDetector(BaseEventDetector):
    """Detects opponents entering a passing trajectory and gaining control.

    Distinguishes interceptions from ordinary loose-ball pickups by requiring
    both an active pass/clearance trajectory from a recent possessor and
    corridor alignment (or opposing team control within a tight window).
    """

    def __init__(self, config: Optional[EventConfig] = None) -> None:
        self.config = config or EventConfig()
        self._last_possessor_id: Optional[int] = None
        self._last_possessor_team: str = "UNKNOWN"
        self._last_ball_pos: Optional[Tuple[float, float]] = None
        self._flight: Optional[_TrackedPassFlight] = None
        self._last_emitted_time: float = -1e9

    def reset(self) -> None:
        self._last_possessor_id = None
        self._last_possessor_team = "UNKNOWN"
        self._last_ball_pos = None
        self._flight = None

    @staticmethod
    def _point_to_ray_distance(
        point: Tuple[float, float],
        origin: Tuple[float, float],
        direction: Tuple[float, float],
    ) -> Tuple[float, float]:
        """Return `(perpendicular_distance, forward_projection)`."""
        dx = point[0] - origin[0]
        dy = point[1] - origin[1]
        proj = dx * direction[0] + dy * direction[1]
        if proj <= 0.0:
            return math.hypot(dx, dy), proj
        perp = abs(dx * direction[1] - dy * direction[0])
        return perp, proj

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
        player_map = {p.track_id: p for p in players}

        if self._flight is not None:
            if (ball_state.timestamp - self._flight.start_time) > self.config.interception_max_duration_sec:
                self._flight = None

        # Start tracking a pass flight when ball leaves a possessor with sufficient speed
        if (
            self._flight is None
            and self._last_possessor_id is not None
            and possession.possessor_id != self._last_possessor_id
            and ball_state.status == "VISIBLE"
            and ball_state.position is not None
            and ball_state.speed_px_s >= self.config.interception_min_ball_speed_px_s
        ):
            self._flight = _TrackedPassFlight(
                passer_id=self._last_possessor_id,
                passer_team=self._last_possessor_team,
                start_time=ball_state.timestamp,
                origin=self._last_ball_pos or ball_state.position,
                direction=ball_state.direction_unit,
                peak_speed=ball_state.speed_px_s,
            )

        if self._flight is not None:
            if self._flight.direction is None and ball_state.direction_unit is not None:
                self._flight.direction = ball_state.direction_unit
            self._flight.peak_speed = max(self._flight.peak_speed, ball_state.speed_px_s)

            # Check whether an opposing player enters the passing corridor
            if self._flight.direction is not None:
                for p in players:
                    if p.track_id == self._flight.passer_id:
                        continue
                    is_opponent = (
                        self._flight.passer_team != "UNKNOWN"
                        and p.team_id != "UNKNOWN"
                        and p.team_id != self._flight.passer_team
                    )
                    if not is_opponent and self._flight.passer_team != "UNKNOWN":
                        continue
                    perp, proj = self._point_to_ray_distance(
                        p.footpoint, self._flight.origin, self._flight.direction
                    )
                    if proj > 25.0 and perp <= self.config.interception_corridor_half_width_px:
                        self._flight.corridor_entered_by = p.track_id
                        break

            # Confirm interception when opposing player gains control
            if (
                possession.state == PossessionState.PLAYER_CONTROLLED
                and possession.possessor_id is not None
                and possession.possessor_id != self._flight.passer_id
            ):
                interceptor_id = possession.possessor_id
                interceptor_team = possession.team_id
                known_opponents = (
                    self._flight.passer_team != "UNKNOWN"
                    and interceptor_team != "UNKNOWN"
                    and interceptor_team != self._flight.passer_team
                )
                in_corridor = self._flight.corridor_entered_by == interceptor_id
                if self._flight.direction is not None and interceptor_id in player_map:
                    perp, proj = self._point_to_ray_distance(
                        player_map[interceptor_id].footpoint,
                        self._flight.origin,
                        self._flight.direction,
                    )
                    if proj > 25.0 and perp <= self.config.interception_corridor_half_width_px:
                        in_corridor = True

                if (
                    (known_opponents and (in_corridor or self._flight.peak_speed >= self.config.interception_min_ball_speed_px_s))
                    and (ball_state.timestamp - self._last_emitted_time) >= self.config.interception_cooldown_sec
                ):
                    conf = 0.72 if in_corridor else 0.56
                    events.append(
                        SoccerEvent(
                            event_type="INTERCEPTION",
                            timestamp=ball_state.timestamp,
                            actor_id=interceptor_id,
                            receiver_id=None,
                            team_id=interceptor_team,
                            outcome="INTERCEPTED",
                            confidence=conf,
                            status="CANDIDATE",
                            metadata={
                                "previous_possessor_id": self._flight.passer_id,
                                "previous_team_id": self._flight.passer_team,
                                "in_passing_corridor": in_corridor,
                            },
                        )
                    )
                    self._last_emitted_time = ball_state.timestamp
                self._flight = None

        if (
            possession.state == PossessionState.PLAYER_CONTROLLED
            and possession.possessor_id is not None
        ):
            self._last_possessor_id = possession.possessor_id
            self._last_possessor_team = possession.team_id
            if ball_state.status == "VISIBLE" and ball_state.position is not None:
                self._last_ball_pos = ball_state.position
        elif possession.state == PossessionState.UNKNOWN and self._flight is None:
            self._last_possessor_id = None

        return events
