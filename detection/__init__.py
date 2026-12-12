"""Player and ball detection modules."""

from .ball_detection import (
    BallDetection,
    BaseBallDetector,
    YOLOBallDetector,
    resolve_ball_class_id,
)
from .jersey_number import JerseyNumberDetector, decode_parseq_confidence
from .player_detection import (
    JerseyTeamClassifier,
    PlayerDetection,
    PlayerDetector,
    bbox_iou,
    is_duplicate_bbox,
    resolve_player_class_ids,
)
from .rtdetr_detector import CommercialRTDETRDetector

__all__ = [
    "BallDetection",
    "BaseBallDetector",
    "CommercialRTDETRDetector",
    "JerseyNumberDetector",
    "JerseyTeamClassifier",
    "PlayerDetection",
    "PlayerDetector",
    "YOLOBallDetector",
    "bbox_iou",
    "decode_parseq_confidence",
    "is_duplicate_bbox",
    "resolve_ball_class_id",
    "resolve_player_class_ids",
]
