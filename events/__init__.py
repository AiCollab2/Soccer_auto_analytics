"""Temporal soccer event detection modules."""

from .base import BaseEventDetector, SoccerEvent
from .dribble_detection import DribbleDetector
from .event_fusion import EventFusionEngine
from .goal_detection import GoalDetector
from .interception_detection import InterceptionDetector
from .pass_detection import PassDetector
from .shot_detection import ShotDetector
from .tackle_detection import TackleDetector

__all__ = [
    "BaseEventDetector",
    "DribbleDetector",
    "EventFusionEngine",
    "GoalDetector",
    "InterceptionDetector",
    "PassDetector",
    "ShotDetector",
    "SoccerEvent",
    "TackleDetector",
]
