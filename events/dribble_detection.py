"""Rule-based dribble / ball-carry candidate detector."""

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
class _ActiveCarry:
    player_id: int
    team_id: str
    start_time: float
    last_time: float
    last_pos: Tuple[float, float]
    total_distance_px: float = 0.0
    controlled_frames: int = 1


class DribbleDetector(BaseEventDetector):
    """Tracks sustained ball control while a player moves across the pitch."""

    def __init__(self, config: Optional[EventConfig] = None) -> None:
        self.config = config or EventConfig()
        self._active: Optional[_ActiveCarry] = None
        self._last_emitted_time: float = -1e9

    def reset(self) -> None:
        self._active = None

    def flush(self) -> List[SoccerEvent]:
        events: List[SoccerEvent] = []
        if self._active is not None:
            evt = self._maybe_emit(self._active)
            if evt is not None:
                events.append(evt)
            self._active = None
        return events

    def _maybe_emit(self, carry: _ActiveCarry) -> Optional[SoccerEvent]:
        duration = carry.last_time - carry.start_time
        if (
            duration >= self.config.dribble_min_duration_sec
            and carry.total_distance_px >= self.config.dribble_min_distance_px
            and (carry.start_time - self._last_emitted_time) >= self.config.dribble_cooldown_sec
        ):
            self._last_emitted_time = carry.start_time
            conf = min(
                0.82,
                0.45
                + min(0.20, carry.total_distance_px / 400.0)
                + min(0.15, duration / 4.0),
            )
            return SoccerEvent(
                event_type="DRIBBLE",
                timestamp=carry.start_time,
                end_timestamp=carry.last_time,
                actor_id=carry.player_id,
                receiver_id=None,
                team_id=carry.team_id,
                outcome="DRIBBLE_CARRY_CANDIDATE",
                confidence=conf,
                status="CANDIDATE",
                metadata={
                    "distance_px": round(carry.total_distance_px, 1),
                    "duration_sec": round(duration, 2),
                    "controlled_frames": carry.controlled_frames,
                },
            )
        return None

    def update(
        self,
        ball_state: GameBallState,
        possession: PossessionFrame,
        players: List[TrackedPlayer],
    ) -> List[SoccerEvent]:
        if ball_state.is_camera_cut:
            flushed = self.flush()
            self.reset()
            return flushed

        events: List[SoccerEvent] = []
        player_map = {p.track_id: p for p in players}

        valid_carry = (
            possession.state == PossessionState.PLAYER_CONTROLLED
            and possession.possessor_id is not None
            and possession.possessor_id in player_map
            and (
                possession.ball_player_distance_px is None
                or possession.ball_player_distance_px <= self.config.dribble_max_ball_dist_px
            )
        )

        if not valid_carry:
            if self._active is not None:
                evt = self._maybe_emit(self._active)
                if evt is not None:
                    events.append(evt)
                self._active = None
            return events

        assert possession.possessor_id is not None
        player = player_map[possession.possessor_id]

        if self._active is None:
            self._active = _ActiveCarry(
                player_id=player.track_id,
                team_id=possession.team_id,
                start_time=ball_state.timestamp,
                last_time=ball_state.timestamp,
                last_pos=player.footpoint,
            )
            return events

        if self._active.player_id != player.track_id:
            evt = self._maybe_emit(self._active)
            if evt is not None:
                events.append(evt)
            self._active = _ActiveCarry(
                player_id=player.track_id,
                team_id=possession.team_id,
                start_time=ball_state.timestamp,
                last_time=ball_state.timestamp,
                last_pos=player.footpoint,
            )
            return events

        step = math.hypot(
            player.footpoint[0] - self._active.last_pos[0],
            player.footpoint[1] - self._active.last_pos[1],
        )
        # Guard against sudden camera pan jumps dominating player motion
        if step < 90.0:
            self._active.total_distance_px += step
        self._active.last_pos = player.footpoint
        self._active.last_time = ball_state.timestamp
        self._active.team_id = possession.team_id
        self._active.controlled_frames += 1
        return events
