"""Rule-based temporal pass candidate detector."""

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
class _ActivePass:
    passer_id: int
    passer_team: str
    release_timestamp: float
    release_pos: Tuple[float, float]
    max_speed_px_s: float
    last_ball_pos: Tuple[float, float]
    saw_free_ball: bool = False


class PassDetector(BaseEventDetector):
    """Detects ball release from a possessor and classifies pass outcomes."""

    def __init__(self, config: Optional[EventConfig] = None) -> None:
        self.config = config or EventConfig()
        self._last_possessor_id: Optional[int] = None
        self._last_possessor_team: str = "UNKNOWN"
        self._last_possessor_pos: Optional[Tuple[float, float]] = None
        self._active_pass: Optional[_ActivePass] = None
        self._last_emitted_time: float = -1e9

    def reset(self) -> None:
        self._last_possessor_id = None
        self._last_possessor_team = "UNKNOWN"
        self._last_possessor_pos = None
        self._active_pass = None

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

        # Close active pass on timeout
        if self._active_pass is not None:
            elapsed = ball_state.timestamp - self._active_pass.release_timestamp
            if ball_state.status == "VISIBLE" and ball_state.position is not None:
                self._active_pass.last_ball_pos = ball_state.position
                self._active_pass.max_speed_px_s = max(
                    self._active_pass.max_speed_px_s, ball_state.speed_px_s
                )
            if elapsed > self.config.pass_max_duration_sec:
                travel = math.hypot(
                    self._active_pass.last_ball_pos[0] - self._active_pass.release_pos[0],
                    self._active_pass.last_ball_pos[1] - self._active_pass.release_pos[1],
                )
                if (
                    travel >= self.config.pass_min_distance_px
                    and self._active_pass.max_speed_px_s >= self.config.pass_min_ball_speed_px_s
                ):
                    evt = self._build_timeout_pass(self._active_pass, ball_state)
                    if evt is not None:
                        events.append(evt)
                self._active_pass = None

        # Detect new release when possession leaves previous possessor
        if (
            self._active_pass is None
            and self._last_possessor_id is not None
            and possession.possessor_id != self._last_possessor_id
            and ball_state.status == "VISIBLE"
            and ball_state.position is not None
        ):
            release_pos = self._last_possessor_pos or ball_state.position
            if (
                possession.state == PossessionState.FREE_BALL
                and ball_state.speed_px_s >= self.config.pass_min_ball_speed_px_s
            ) or (
                possession.state == PossessionState.PLAYER_CONTROLLED
                and possession.possessor_id is not None
                and possession.possessor_id != self._last_possessor_id
            ):
                self._active_pass = _ActivePass(
                    passer_id=self._last_possessor_id,
                    passer_team=self._last_possessor_team,
                    release_timestamp=ball_state.timestamp,
                    release_pos=release_pos,
                    max_speed_px_s=ball_state.speed_px_s,
                    last_ball_pos=ball_state.position,
                    saw_free_ball=(possession.state == PossessionState.FREE_BALL),
                )

        # Evaluate active pass completion when a player gains control
        if self._active_pass is not None:
            if possession.state == PossessionState.FREE_BALL:
                self._active_pass.saw_free_ball = True
            elif (
                possession.state == PossessionState.PLAYER_CONTROLLED
                and possession.possessor_id is not None
            ):
                receiver_id = possession.possessor_id
                if receiver_id == self._active_pass.passer_id:
                    # Same player regained control quickly -> dribble/touch, not a pass.
                    if (ball_state.timestamp - self._active_pass.release_timestamp) < 0.8:
                        self._active_pass = None
                else:
                    rec_player = player_map.get(receiver_id)
                    rec_pos = rec_player.footpoint if rec_player else self._active_pass.last_ball_pos
                    travel = math.hypot(
                        rec_pos[0] - self._active_pass.release_pos[0],
                        rec_pos[1] - self._active_pass.release_pos[1],
                    )
                    if (
                        travel >= self.config.pass_min_distance_px
                        and (
                            self._active_pass.max_speed_px_s >= self.config.pass_min_ball_speed_px_s
                            or travel >= 1.5 * self.config.pass_min_distance_px
                        )
                        and (self._active_pass.release_timestamp - self._last_emitted_time)
                        >= self.config.pass_cooldown_sec
                    ):
                        outcome, conf = self._classify_outcome(
                            self._active_pass.passer_team,
                            possession.team_id,
                            travel,
                            self._active_pass.max_speed_px_s,
                        )
                        events.append(
                            SoccerEvent(
                                event_type="PASS",
                                timestamp=self._active_pass.release_timestamp,
                                end_timestamp=ball_state.timestamp,
                                actor_id=self._active_pass.passer_id,
                                receiver_id=receiver_id,
                                team_id=self._active_pass.passer_team,
                                outcome=outcome,
                                confidence=conf,
                                status="CANDIDATE",
                                metadata={
                                    "travel_px": round(travel, 1),
                                    "peak_ball_speed_px_s": round(self._active_pass.max_speed_px_s, 1),
                                },
                            )
                        )
                        self._last_emitted_time = self._active_pass.release_timestamp
                    self._active_pass = None

        # Track most recent possessor for next release
        if (
            possession.state == PossessionState.PLAYER_CONTROLLED
            and possession.possessor_id is not None
        ):
            self._last_possessor_id = possession.possessor_id
            self._last_possessor_team = possession.team_id
            p = player_map.get(possession.possessor_id)
            if ball_state.status == "VISIBLE" and ball_state.position is not None:
                self._last_possessor_pos = ball_state.position
            elif p is not None:
                self._last_possessor_pos = p.footpoint
        elif possession.state == PossessionState.UNKNOWN:
            self._last_possessor_id = None

        return events

    def _classify_outcome(
        self,
        passer_team: str,
        receiver_team: str,
        travel_px: float,
        peak_speed: float,
    ) -> Tuple[str, float]:
        speed_factor = min(0.25, peak_speed / 1200.0)
        dist_factor = min(0.20, travel_px / 900.0)
        if passer_team != "UNKNOWN" and receiver_team != "UNKNOWN":
            if passer_team == receiver_team:
                return "SUCCESSFUL", min(0.88, 0.52 + speed_factor + dist_factor)
            return "INTERCEPTED", min(0.82, 0.45 + speed_factor + dist_factor)
        return "UNCERTAIN", min(0.62, 0.35 + speed_factor + dist_factor)

    def _build_timeout_pass(
        self, active: _ActivePass, ball_state: GameBallState
    ) -> Optional[SoccerEvent]:
        if (active.release_timestamp - self._last_emitted_time) < self.config.pass_cooldown_sec:
            return None
        travel = math.hypot(
            active.last_ball_pos[0] - active.release_pos[0],
            active.last_ball_pos[1] - active.release_pos[1],
        )
        outcome = "UNSUCCESSFUL" if ball_state.status == "VISIBLE" else "UNCERTAIN"
        conf = 0.48 if outcome == "UNSUCCESSFUL" else 0.35
        self._last_emitted_time = active.release_timestamp
        return SoccerEvent(
            event_type="PASS",
            timestamp=active.release_timestamp,
            end_timestamp=ball_state.timestamp,
            actor_id=active.passer_id,
            receiver_id=None,
            team_id=active.passer_team,
            outcome=outcome,
            confidence=conf,
            status="CANDIDATE",
            metadata={
                "travel_px": round(travel, 1),
                "peak_ball_speed_px_s": round(active.max_speed_px_s, 1),
            },
        )
