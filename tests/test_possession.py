"""Unit tests for ball possession estimation and edge cases."""

from __future__ import annotations

from soccer_analytics.config import PossessionConfig
from soccer_analytics.game_state.ball_state import GameBallState
from soccer_analytics.game_state.possession import PossessionEstimator, PossessionState
from soccer_analytics.tracking.player_tracker import TrackedPlayer


def _player(tid: int, fx: float, fy: float, team: str = "TEAM_A") -> TrackedPlayer:
    return TrackedPlayer(
        frame_id=0,
        timestamp=0.0,
        track_id=tid,
        bbox_xyxy=(fx - 12.0, fy - 45.0, fx + 12.0, fy),
        confidence=0.85,
        center=(fx, fy - 22.5),
        footpoint=(fx, fy),
        team_id=team,
    )


def _ball(fid: int, ts: float, pos, speed: float = 10.0, status: str = "VISIBLE", cut: bool = False) -> GameBallState:
    return GameBallState(
        frame_id=fid,
        timestamp=ts,
        dt=0.2,
        status=status,
        position=pos,
        velocity_px_s=(speed, 0.0),
        speed_px_s=speed,
        direction_unit=(1.0, 0.0) if speed > 10.0 else None,
        is_camera_cut=cut,
    )


def test_possession_hysteresis_and_team_switch() -> None:
    cfg = PossessionConfig(
        control_radius_px=50.0,
        release_radius_px=75.0,
        min_confirm_frames=2,
        release_grace_frames=1,
    )
    est = PossessionEstimator(cfg)
    p1 = _player(1, 100.0, 300.0, "TEAM_A")
    p2 = _player(2, 400.0, 300.0, "TEAM_B")

    # Requires 2 consecutive frames to confirm TEAM_A player 1
    f0 = est.update(_ball(0, 0.0, (110.0, 300.0)), [p1, p2])
    assert f0.state == PossessionState.UNKNOWN
    f1 = est.update(_ball(6, 0.2, (112.0, 300.0)), [p1, p2])
    assert f1.state == PossessionState.PLAYER_CONTROLLED
    assert f1.possessor_id == 1
    assert f1.team_id == "TEAM_A"

    # Hysteresis: within release_radius (65px) keeps player 1
    f2 = est.update(_ball(12, 0.4, (165.0, 300.0)), [p1, p2])
    assert f2.state == PossessionState.PLAYER_CONTROLLED
    assert f2.possessor_id == 1

    # Ball travels free between players
    f3 = est.update(_ball(18, 0.6, (250.0, 300.0), speed=250.0), [p1, p2])
    # Grace frame holds 1 step, then drops to FREE_BALL
    f4 = est.update(_ball(24, 0.8, (290.0, 300.0), speed=250.0), [p1, p2])
    f5 = est.update(_ball(30, 1.0, (310.0, 300.0), speed=250.0), [p1, p2])
    assert f5.state == PossessionState.FREE_BALL

    # TEAM_B player 2 gains control after 2 consecutive frames
    est.update(_ball(36, 1.2, (395.0, 300.0), speed=20.0), [p1, p2])
    f7 = est.update(_ball(42, 1.4, (398.0, 300.0), speed=15.0), [p1, p2])
    assert f7.state == PossessionState.PLAYER_CONTROLLED
    assert f7.possessor_id == 2
    assert f7.team_id == "TEAM_B"


def test_contested_missing_ball_and_missing_players() -> None:
    cfg = PossessionConfig(min_confirm_frames=2, release_grace_frames=1, contested_radius_px=60.0)
    est = PossessionEstimator(cfg)
    p1 = _player(1, 200.0, 300.0, "TEAM_A")
    p2 = _player(2, 230.0, 300.0, "TEAM_B")

    # Contested by two opposing players close to ball
    est.update(_ball(0, 0.0, (215.0, 300.0)), [p1, p2])
    f1 = est.update(_ball(6, 0.2, (216.0, 300.0)), [p1, p2])
    assert f1.state == PossessionState.CONTESTED
    assert set(f1.candidate_contestants) == {1, 2}

    # Missing ball drops to UNKNOWN after grace frames
    est.update(_ball(12, 0.4, None, status="NOT_VISIBLE"), [p1, p2])
    f3 = est.update(_ball(18, 0.6, None, status="NOT_VISIBLE"), [p1, p2])
    assert f3.state == PossessionState.UNKNOWN
    assert f3.possessor_id is None

    # Missing player detections -> FREE_BALL
    est.update(_ball(24, 0.8, (220.0, 300.0)), [])
    f5 = est.update(_ball(30, 1.0, (225.0, 300.0)), [])
    assert f5.state == PossessionState.FREE_BALL


def test_camera_cut_resets_possession() -> None:
    cfg = PossessionConfig(min_confirm_frames=1)
    est = PossessionEstimator(cfg)
    p1 = _player(1, 100.0, 300.0, "TEAM_A")
    f0 = est.update(_ball(0, 0.0, (105.0, 300.0)), [p1])
    assert f0.state == PossessionState.PLAYER_CONTROLLED

    f1 = est.update(_ball(6, 0.2, (500.0, 500.0), cut=True), [])
    assert f1.state == PossessionState.UNKNOWN
    assert f1.possessor_id is None
