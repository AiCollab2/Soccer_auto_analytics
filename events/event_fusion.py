"""Event fusion and deduplication engine across all temporal detectors."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from soccer_analytics.config import EventConfig
from soccer_analytics.events.base import BaseEventDetector, SoccerEvent
from soccer_analytics.events.dribble_detection import DribbleDetector
from soccer_analytics.events.goal_detection import GoalDetector
from soccer_analytics.events.interception_detection import InterceptionDetector
from soccer_analytics.events.pass_detection import PassDetector
from soccer_analytics.events.shot_detection import ShotDetector
from soccer_analytics.events.tackle_detection import TackleDetector
from soccer_analytics.game_state.ball_state import GameBallState
from soccer_analytics.game_state.possession import PossessionFrame
from soccer_analytics.tracking.player_tracker import TrackedPlayer


class EventFusionEngine:
    """Runs modular event detectors, deduplicates overlaps, and assigns event IDs."""

    def __init__(
        self,
        config: Optional[EventConfig] = None,
        detectors: Optional[List[BaseEventDetector]] = None,
    ) -> None:
        self.config = config or EventConfig()
        self.detectors: List[BaseEventDetector] = detectors or [
            PassDetector(self.config),
            InterceptionDetector(self.config),
            ShotDetector(self.config),
            GoalDetector(self.config),
            TackleDetector(self.config),
            DribbleDetector(self.config),
        ]
        self._event_counter: int = 0
        self._recent_keys: Dict[Tuple[str, Optional[int]], float] = {}
        self._events: List[SoccerEvent] = []

    @property
    def events(self) -> List[SoccerEvent]:
        return list(self._events)

    def reset(self) -> None:
        for det in self.detectors:
            det.reset()

    def update(
        self,
        ball_state: GameBallState,
        possession: PossessionFrame,
        players: List[TrackedPlayer],
    ) -> List[SoccerEvent]:
        raw_events: List[SoccerEvent] = []
        for det in self.detectors:
            raw_events.extend(det.update(ball_state, possession, players))
        return self._register_events(raw_events)

    def flush(self) -> List[SoccerEvent]:
        raw_events: List[SoccerEvent] = []
        for det in self.detectors:
            raw_events.extend(det.flush())
        return self._register_events(raw_events)

    def _register_events(self, candidates: List[SoccerEvent]) -> List[SoccerEvent]:
        accepted: List[SoccerEvent] = []
        for evt in candidates:
            key = (evt.event_type, evt.actor_id)
            prev_t = self._recent_keys.get(key)
            if prev_t is not None and abs(evt.timestamp - prev_t) < 0.75:
                continue
            self._event_counter += 1
            evt.event_id = f"EVT_{self._event_counter:03d}"
            self._recent_keys[key] = evt.timestamp
            self._events.append(evt)
            accepted.append(evt)
        return accepted
