"""Rule-based tackle and TACKLE_CANDIDATE detector."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional

from soccer_analytics.config import EventConfig
from soccer_analytics.events.base import BaseEventDetector, SoccerEvent
from soccer_analytics.game_state.ball_state import GameBallState
from soccer_analytics.game_state.possession import PossessionFrame, PossessionState
from soccer_analytics.tracking.player_tracker import TrackedPlayer


@dataclass
class _ChallengeWindow:
    carrier_id: int
    carrier_team: str
    challenger_id: int
    challenger_team: str
    start_time: float
    min_dist_px: float
    saw_contested: bool = False
    ball_speed_at_start: float = 0.0
    max_speed_delta: float = 0.0


class TackleDetector(BaseEventDetector):
    """Detects possession challenges between close opposing players.

    Does not classify every possession change as a tackle; requires close
    opposing-player challenge proximity and emits `TACKLE_CANDIDATE` when
    disruption evidence is partial.
    """

    def __init__(self, config: Optional[EventConfig] = None) -> None:
        self.config = config or EventConfig()
        self._active_challenge: Optional[_ChallengeWindow] = None
        self._last_carrier_id: Optional[int] = None
        self._last_carrier_team: str = "UNKNOWN"
        self._prev_ball_speed: float = 0.0
        self._last_emitted_time: float = -1e9

    def reset(self) -> None:
        self._active_challenge = None
        self._last_carrier_id = None
        self._last_carrier_team = "UNKNOWN"
        self._prev_ball_speed = 0.0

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
        speed_delta = abs(ball_state.speed_px_s - self._prev_ball_speed) if ball_state.status == "VISIBLE" else 0.0

        # Expire stale challenge window
        if self._active_challenge is not None:
            if (ball_state.timestamp - self._active_challenge.start_time) > self.config.tackle_max_exchange_sec:
                self._active_challenge = None

        # 1. Evaluate completion of any ongoing challenge BEFORE opening a new one
        if self._active_challenge is not None:
            self._active_challenge.max_speed_delta = max(
                self._active_challenge.max_speed_delta, speed_delta
            )
            if possession.state == PossessionState.CONTESTED:
                self._active_challenge.saw_contested = True
            elif (
                possession.state == PossessionState.PLAYER_CONTROLLED
                and possession.possessor_id is not None
                and possession.possessor_id != self._active_challenge.carrier_id
            ):
                winner_id = possession.possessor_id
                winner_team = possession.team_id
                is_opposing = (
                    self._active_challenge.carrier_team == "UNKNOWN"
                    or winner_team == "UNKNOWN"
                    or winner_team != self._active_challenge.carrier_team
                )
                if (
                    is_opposing
                    and (ball_state.timestamp - self._last_emitted_time) >= self.config.tackle_cooldown_sec
                ):
                    strong_evidence = (
                        self._active_challenge.saw_contested
                        or self._active_challenge.max_speed_delta >= self.config.tackle_min_speed_delta_px_s
                    )
                    evt_type = "TACKLE" if strong_evidence else "TACKLE_CANDIDATE"
                    conf = 0.68 if strong_evidence else 0.45
                    events.append(
                        SoccerEvent(
                            event_type=evt_type,
                            timestamp=ball_state.timestamp,
                            actor_id=winner_id,
                            receiver_id=self._active_challenge.carrier_id,
                            team_id=winner_team,
                            outcome="POSSESSION_WON",
                            confidence=conf,
                            status="CANDIDATE",
                            metadata={
                                "dispossessed_player_id": self._active_challenge.carrier_id,
                                "min_challenge_dist_px": round(self._active_challenge.min_dist_px, 1),
                                "saw_contested": self._active_challenge.saw_contested,
                            },
                        )
                    )
                    self._last_emitted_time = ball_state.timestamp
                self._active_challenge = None

        # 2. Detect close opposing player challenging current or immediate-prior possessor
        carrier_id = (
            possession.possessor_id
            if possession.state == PossessionState.PLAYER_CONTROLLED
            else (self._last_carrier_id if possession.state == PossessionState.CONTESTED else None)
        )
        if carrier_id is not None and carrier_id in player_map:
            carrier = player_map[carrier_id]
            closest_opp: Optional[TrackedPlayer] = None
            closest_dist = self.config.tackle_challenge_radius_px
            for other in players:
                if other.track_id == carrier.track_id:
                    continue
                if (
                    carrier.team_id != "UNKNOWN"
                    and other.team_id != "UNKNOWN"
                    and other.team_id == carrier.team_id
                ):
                    continue
                d = math.hypot(
                    other.footpoint[0] - carrier.footpoint[0],
                    other.footpoint[1] - carrier.footpoint[1],
                )
                if d <= closest_dist:
                    closest_dist = d
                    closest_opp = other

            if closest_opp is not None:
                if (
                    self._active_challenge is None
                    or self._active_challenge.carrier_id != carrier.track_id
                ):
                    self._active_challenge = _ChallengeWindow(
                        carrier_id=carrier.track_id,
                        carrier_team=carrier.team_id,
                        challenger_id=closest_opp.track_id,
                        challenger_team=closest_opp.team_id,
                        start_time=ball_state.timestamp,
                        min_dist_px=closest_dist,
                        saw_contested=(possession.state == PossessionState.CONTESTED),
                        ball_speed_at_start=ball_state.speed_px_s,
                        max_speed_delta=speed_delta,
                    )
                else:
                    self._active_challenge.min_dist_px = min(
                        self._active_challenge.min_dist_px, closest_dist
                    )
                    self._active_challenge.challenger_id = closest_opp.track_id
                    self._active_challenge.challenger_team = closest_opp.team_id
                    self._active_challenge.max_speed_delta = max(
                        self._active_challenge.max_speed_delta, speed_delta
                    )

        if (
            possession.state == PossessionState.PLAYER_CONTROLLED
            and possession.possessor_id is not None
        ):
            self._last_carrier_id = possession.possessor_id
            self._last_carrier_team = possession.team_id
        elif possession.state == PossessionState.UNKNOWN:
            self._last_carrier_id = None

        if ball_state.status == "VISIBLE":
            self._prev_ball_speed = ball_state.speed_px_s
        return events
