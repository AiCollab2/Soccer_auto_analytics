"""Ball possession estimation with temporal smoothing and hysteresis."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple

from soccer_analytics.config import PossessionConfig
from soccer_analytics.game_state.ball_state import GameBallState, PitchTransform
from soccer_analytics.tracking.player_tracker import TrackedPlayer


class PossessionState(str, Enum):
    PLAYER_CONTROLLED = "PLAYER_CONTROLLED"
    FREE_BALL = "FREE_BALL"
    CONTESTED = "CONTESTED"
    UNKNOWN = "UNKNOWN"


@dataclass
class PossessionFrame:
    """Possession estimate for a single sampled frame."""

    frame_id: int
    timestamp: float
    state: PossessionState
    possessor_id: Optional[int] = None
    team_id: str = "UNKNOWN"
    ball_player_distance_px: Optional[float] = None
    ball_player_distance_m: Optional[float] = None
    nearest_player_id: Optional[int] = None
    nearest_distance_px: Optional[float] = None
    candidate_contestants: List[int] = field(default_factory=list)
    confidence: float = 0.0


class PossessionEstimator:
    """Estimates ball possession using footpoint distance, motion, and hysteresis.

    When pitch calibration (`pitch_transform`) is unavailable, distances are
    measured in image-space pixels; perspective distortion means pixel thresholds
    are tighter on the far touchline than in the foreground.
    """

    def __init__(
        self,
        config: Optional[PossessionConfig] = None,
        pitch_transform: Optional[PitchTransform] = None,
    ) -> None:
        self.config = config or PossessionConfig()
        self.pitch_transform = pitch_transform

        self._confirmed_state: PossessionState = PossessionState.UNKNOWN
        self._confirmed_player_id: Optional[int] = None
        self._confirmed_team_id: str = "UNKNOWN"

        self._pending_state: Optional[PossessionState] = None
        self._pending_player_id: Optional[int] = None
        self._pending_count: int = 0
        self._missing_ball_frames: int = 0
        self._release_miss_count: int = 0
        self.team_possession_frames: Dict[str, int] = {"TEAM_A": 0, "TEAM_B": 0}

    def reset(self) -> None:
        self._confirmed_state = PossessionState.UNKNOWN
        self._confirmed_player_id = None
        self._confirmed_team_id = "UNKNOWN"
        self._pending_state = None
        self._pending_player_id = None
        self._pending_count = 0
        self._missing_ball_frames = 0
        self._release_miss_count = 0

    def get_team_possession_pct(self) -> Tuple[float, float]:
        """Return cumulative `(team_a_pct, team_b_pct)` (defaults to 50/50 before first touch)."""
        ta = self.team_possession_frames.get("TEAM_A", 0)
        tb = self.team_possession_frames.get("TEAM_B", 0)
        total = ta + tb
        if total <= 0:
            return 50.0, 50.0
        pct_a = round(100.0 * ta / total, 1)
        return pct_a, round(100.0 - pct_a, 1)

    @staticmethod
    def _bbox_edge_distance(
        bx: float, by: float, bbox_xyxy: Tuple[float, float, float, float]
    ) -> float:
        """Min-max clamp distance from ball center to nearest edge of player bbox (0 if inside)."""
        x1, y1, x2, y2 = bbox_xyxy
        cx = min(max(bx, x1), x2)
        cy = min(max(by, y1), y2)
        return math.hypot(bx - cx, by - cy)

    def _compute_distance(
        self,
        ball_state: GameBallState,
        player: TrackedPlayer,
    ) -> Tuple[float, Optional[float], float]:
        """Return `(effective_dist, dist_m, dist_px)` combining footpoint and nearest bbox edge."""
        assert ball_state.position is not None
        bx, by = ball_state.position
        fx, fy = player.footpoint
        foot_dist_px = math.hypot(bx - fx, by - fy)
        edge_dist_px = self._bbox_edge_distance(bx, by, player.bbox_xyxy)
        # Nearest-edge distance catches chest/thigh/head control while footpoint handles ground passes.
        dist_px = min(foot_dist_px, edge_dist_px)

        dist_m: Optional[float] = None
        if (
            self.config.use_pitch_coordinates
            and self.pitch_transform is not None
            and ball_state.pitch_position is not None
        ):
            px, py = self.pitch_transform(player.footpoint)
            dist_m = math.hypot(
                ball_state.pitch_position[0] - px,
                ball_state.pitch_position[1] - py,
            )
            return dist_m, dist_m, dist_px
        return dist_px, None, dist_px

    def _relative_ball_speed(
        self, ball_state: GameBallState, player: TrackedPlayer
    ) -> float:
        rvx = ball_state.velocity_px_s[0] - player.velocity_px_s[0]
        rvy = ball_state.velocity_px_s[1] - player.velocity_px_s[1]
        return math.hypot(rvx, rvy)

    def _is_moving_away(
        self, ball_state: GameBallState, player: TrackedPlayer
    ) -> bool:
        if ball_state.position is None or ball_state.speed_px_s < 110.0:
            return False
        dx = ball_state.position[0] - player.footpoint[0]
        dy = ball_state.position[1] - player.footpoint[1]
        vx, vy = ball_state.velocity_px_s
        return (dx * vx + dy * vy) > 0.0 and self._relative_ball_speed(ball_state, player) > 150.0

    def update(
        self,
        ball_state: GameBallState,
        players: List[TrackedPlayer],
    ) -> PossessionFrame:
        if ball_state.is_camera_cut:
            self.reset()
            return PossessionFrame(
                frame_id=ball_state.frame_id,
                timestamp=ball_state.timestamp,
                state=PossessionState.UNKNOWN,
            )

        if ball_state.status != "VISIBLE" or ball_state.position is None:
            self._missing_ball_frames += 1
            if self._missing_ball_frames > self.config.release_grace_frames:
                self._confirmed_state = PossessionState.UNKNOWN
                self._confirmed_player_id = None
                self._confirmed_team_id = "UNKNOWN"
                self._pending_state = None
                self._pending_player_id = None
                self._pending_count = 0
            return PossessionFrame(
                frame_id=ball_state.frame_id,
                timestamp=ball_state.timestamp,
                state=self._confirmed_state,
                possessor_id=self._confirmed_player_id,
                team_id=self._confirmed_team_id,
                confidence=0.25 if self._confirmed_state != PossessionState.UNKNOWN else 0.0,
            )

        self._missing_ball_frames = 0
        use_m = (
            self.config.use_pitch_coordinates
            and self.pitch_transform is not None
            and ball_state.pitch_position is not None
        )
        control_thresh = self.config.control_radius_m if use_m else self.config.control_radius_px
        release_thresh = self.config.release_radius_m if use_m else self.config.release_radius_px
        contested_thresh = self.config.contested_radius_m if use_m else self.config.contested_radius_px

        if not players:
            return self._transition(
                ball_state=ball_state,
                raw_state=PossessionState.FREE_BALL,
                raw_player=None,
                raw_team="UNKNOWN",
                nearest_id=None,
                nearest_px=None,
                contestants=[],
                raw_conf=0.5,
            )

        scored: List[Tuple[float, Optional[float], float, TrackedPlayer]] = []
        for p in players:
            eff_d, d_m, d_px = self._compute_distance(ball_state, p)
            scored.append((eff_d, d_m, d_px, p))
        scored.sort(key=lambda item: item[0])

        nearest_eff, nearest_m, nearest_px, nearest_player = scored[0]

        # Check for multiple players contesting the ball.
        close_players = [item[3] for item in scored if item[0] <= contested_thresh]
        contestants = [p.track_id for p in close_players]
        distinct_teams = {p.team_id for p in close_players if p.team_id != "UNKNOWN"}
        is_contested = False
        if len(close_players) >= self.config.contested_min_opponents:
            if len(distinct_teams) >= 2 or len(distinct_teams) == 0:
                is_contested = True

        if is_contested:
            return self._transition(
                ball_state=ball_state,
                raw_state=PossessionState.CONTESTED,
                raw_player=None,
                raw_team="UNKNOWN",
                nearest_id=nearest_player.track_id,
                nearest_px=nearest_px,
                contestants=contestants,
                raw_conf=0.65,
                dist_m=nearest_m,
            )

        # Evaluate control by nearest player (or current possessor with hysteresis).
        rel_speed = self._relative_ball_speed(ball_state, nearest_player)
        moving_away_fast = self._is_moving_away(ball_state, nearest_player) and nearest_eff > 0.55 * control_thresh

        if (
            nearest_eff <= control_thresh
            and rel_speed <= self.config.max_ball_relative_speed_px_s
            and not moving_away_fast
        ):
            conf = max(0.35, min(0.95, 1.0 - (nearest_eff / max(release_thresh, 1e-3)) * 0.55))
            return self._transition(
                ball_state=ball_state,
                raw_state=PossessionState.PLAYER_CONTROLLED,
                raw_player=nearest_player,
                raw_team=nearest_player.team_id,
                nearest_id=nearest_player.track_id,
                nearest_px=nearest_px,
                contestants=contestants,
                raw_conf=conf,
                dist_m=nearest_m,
                all_scored=scored,
                release_thresh=release_thresh,
            )

        return self._transition(
            ball_state=ball_state,
            raw_state=PossessionState.FREE_BALL,
            raw_player=None,
            raw_team="UNKNOWN",
            nearest_id=nearest_player.track_id,
            nearest_px=nearest_px,
            contestants=contestants,
            raw_conf=0.7,
            dist_m=nearest_m,
            all_scored=scored,
            release_thresh=release_thresh,
        )

    def _transition(
        self,
        ball_state: GameBallState,
        raw_state: PossessionState,
        raw_player: Optional[TrackedPlayer],
        raw_team: str,
        nearest_id: Optional[int],
        nearest_px: Optional[float],
        contestants: List[int],
        raw_conf: float,
        dist_m: Optional[float] = None,
        all_scored: Optional[List[Tuple[float, Optional[float], float, TrackedPlayer]]] = None,
        release_thresh: Optional[float] = None,
    ) -> PossessionFrame:
        raw_player_id = raw_player.track_id if raw_player is not None else None

        # Hysteresis: keep current possessor while within release radius or grace window.
        if (
            self._confirmed_state == PossessionState.PLAYER_CONTROLLED
            and self._confirmed_player_id is not None
        ):
            current_entry = None
            if all_scored:
                for item in all_scored:
                    if item[3].track_id == self._confirmed_player_id:
                        current_entry = item
                        break

            # Still inside wider release radius and not clearly out-distanced by a challenger
            if (
                current_entry is not None
                and release_thresh is not None
                and current_entry[0] <= release_thresh
                and raw_state != PossessionState.CONTESTED
                and not self._is_moving_away(ball_state, current_entry[3])
            ):
                if raw_player_id is None or raw_player_id == self._confirmed_player_id:
                    self._release_miss_count = 0
                    self._pending_state = None
                    self._pending_player_id = None
                    self._pending_count = 0
                    self._confirmed_team_id = current_entry[3].team_id
                    return PossessionFrame(
                        frame_id=ball_state.frame_id,
                        timestamp=ball_state.timestamp,
                        state=PossessionState.PLAYER_CONTROLLED,
                        possessor_id=self._confirmed_player_id,
                        team_id=self._confirmed_team_id,
                        ball_player_distance_px=current_entry[2],
                        ball_player_distance_m=current_entry[1],
                        nearest_player_id=nearest_id,
                        nearest_distance_px=nearest_px,
                        candidate_contestants=contestants,
                        confidence=raw_conf,
                    )

                # Another player is closer: enforce switch margin before switching.
                if (current_entry[2] - (nearest_px or current_entry[2])) < self.config.switch_distance_margin_px:
                    self._release_miss_count = 0
                    return PossessionFrame(
                        frame_id=ball_state.frame_id,
                        timestamp=ball_state.timestamp,
                        state=PossessionState.PLAYER_CONTROLLED,
                        possessor_id=self._confirmed_player_id,
                        team_id=self._confirmed_team_id,
                        ball_player_distance_px=current_entry[2],
                        ball_player_distance_m=current_entry[1],
                        nearest_player_id=nearest_id,
                        nearest_distance_px=nearest_px,
                        candidate_contestants=contestants,
                        confidence=raw_conf,
                    )

            # Grace frames before dropping possession to FREE_BALL
            if raw_state == PossessionState.FREE_BALL and self._release_miss_count < self.config.release_grace_frames:
                self._release_miss_count += 1
                return PossessionFrame(
                    frame_id=ball_state.frame_id,
                    timestamp=ball_state.timestamp,
                    state=PossessionState.PLAYER_CONTROLLED,
                    possessor_id=self._confirmed_player_id,
                    team_id=self._confirmed_team_id,
                    ball_player_distance_px=current_entry[2] if current_entry else nearest_px,
                    ball_player_distance_m=current_entry[1] if current_entry else dist_m,
                    nearest_player_id=nearest_id,
                    nearest_distance_px=nearest_px,
                    candidate_contestants=contestants,
                    confidence=max(0.3, raw_conf - 0.15),
                )

        if raw_state != PossessionState.FREE_BALL:
            self._release_miss_count = 0

        # Immediate match to existing confirmed state
        if raw_state == self._confirmed_state and raw_player_id == self._confirmed_player_id:
            self._release_miss_count = 0
            self._pending_state = None
            self._pending_player_id = None
            self._pending_count = 0
            if raw_player is not None:
                self._confirmed_team_id = raw_player.team_id
            if (
                self._confirmed_state == PossessionState.PLAYER_CONTROLLED
                and self._confirmed_team_id in self.team_possession_frames
            ):
                self.team_possession_frames[self._confirmed_team_id] += 1
            return PossessionFrame(
                frame_id=ball_state.frame_id,
                timestamp=ball_state.timestamp,
                state=self._confirmed_state,
                possessor_id=self._confirmed_player_id,
                team_id=self._confirmed_team_id,
                ball_player_distance_px=nearest_px if raw_player_id is not None else None,
                ball_player_distance_m=dist_m if raw_player_id is not None else None,
                nearest_player_id=nearest_id,
                nearest_distance_px=nearest_px,
                candidate_contestants=contestants,
                confidence=raw_conf,
            )

        # Require `min_confirm_frames` consecutive observations to switch state/player.
        if self._pending_state == raw_state and self._pending_player_id == raw_player_id:
            self._pending_count += 1
        else:
            self._pending_state = raw_state
            self._pending_player_id = raw_player_id
            self._pending_count = 1

        required = max(1, self.config.min_confirm_frames)
        if self._pending_count >= required:
            self._confirmed_state = raw_state
            self._confirmed_player_id = raw_player_id
            self._confirmed_team_id = raw_team if raw_player_id is not None else "UNKNOWN"
            self._pending_state = None
            self._pending_player_id = None
            self._pending_count = 0
            self._release_miss_count = 0

        if (
            self._confirmed_state == PossessionState.PLAYER_CONTROLLED
            and self._confirmed_team_id in self.team_possession_frames
        ):
            self.team_possession_frames[self._confirmed_team_id] += 1

        return PossessionFrame(
            frame_id=ball_state.frame_id,
            timestamp=ball_state.timestamp,
            state=self._confirmed_state,
            possessor_id=self._confirmed_player_id,
            team_id=self._confirmed_team_id,
            ball_player_distance_px=nearest_px if self._confirmed_player_id is not None else None,
            ball_player_distance_m=dist_m if self._confirmed_player_id is not None else None,
            nearest_player_id=nearest_id,
            nearest_distance_px=nearest_px,
            candidate_contestants=contestants,
            confidence=raw_conf,
        )
