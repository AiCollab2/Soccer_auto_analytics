"""Base types and interfaces for temporal soccer event detection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from soccer_analytics.game_state.ball_state import GameBallState
from soccer_analytics.game_state.possession import PossessionFrame
from soccer_analytics.tracking.player_tracker import TrackedPlayer


@dataclass
class SoccerEvent:
    """Structured soccer event candidate or verified event."""

    event_type: str
    timestamp: float
    actor_id: Optional[int] = None
    receiver_id: Optional[int] = None
    team_id: str = "UNKNOWN"
    outcome: str = "UNCERTAIN"
    confidence: float = 0.0
    status: str = "CANDIDATE"
    end_timestamp: Optional[float] = None
    event_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": round(self.timestamp, 3),
            "actor_id": self.actor_id,
            "receiver_id": self.receiver_id,
            "team_id": self.team_id,
            "outcome": self.outcome,
            "confidence": round(float(self.confidence), 3),
            "status": self.status,
        }
        if self.end_timestamp is not None:
            data["end_timestamp"] = round(self.end_timestamp, 3)
        if self.metadata:
            data["metadata"] = self.metadata
        return data


class BaseEventDetector(ABC):
    """Abstract base class for rule-based or learned temporal event detectors."""

    @abstractmethod
    def update(
        self,
        ball_state: GameBallState,
        possession: PossessionFrame,
        players: List[TrackedPlayer],
    ) -> List[SoccerEvent]:
        """Consume current temporal state and emit any newly detected events."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal sequence state (e.g. across camera cuts)."""

    def flush(self) -> List[SoccerEvent]:
        """Flush any open sequences at end of stream."""
        return []
