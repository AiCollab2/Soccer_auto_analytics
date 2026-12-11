"""Unit tests for all six soccer event detectors and event fusion."""

from __future__ import annotations

from soccer_analytics.config import EventConfig
from soccer_analytics.events import (
    DribbleDetector,
    EventFusionEngine,
    GoalDetector,
    InterceptionDetector,
    PassDetector,
    ShotDetector,
    TackleDetector,
)
from soccer_analytics.game_state.ball_state import GameBallState
from soccer_analytics.game_state.possession import PossessionFrame, PossessionState
from soccer_analytics.preprocessing.frame_processor import GoalRegion
from soccer_analytics.tracking.player_tracker import TrackedPlayer


def _player(tid: int, x: float, y: float, team: str) -> TrackedPlayer:
    return TrackedPlayer(
        frame_id=0,
        timestamp=0.0,
        track_id=tid,
        bbox_xyxy=(x - 10, y - 40, x + 10, y),
        confidence=0.9,
        center=(x, y - 20),
        footpoint=(x, y),
        team_id=team,
    )


def _ball(
    ts: float,
    pos,
    vel=(0.0, 0.0),
    speed=0.0,
    goals=None,
    cut=False,
) -> GameBallState:
    direction = None
    if speed > 1.0:
        direction = (vel[0] / speed, vel[1] / speed)
    return GameBallState(
        frame_id=int(ts * 30),
        timestamp=ts,
        dt=0.2,
        status="VISIBLE" if pos is not None else "NOT_VISIBLE",
        position=pos,
        velocity_px_s=vel,
        speed_px_s=speed,
        direction_unit=direction,
        visible_goals=goals or [],
        is_camera_cut=cut,
    )


def _poss(
    ts: float,
    state: PossessionState,
    pid=None,
    team="UNKNOWN",
    dist=10.0,
) -> PossessionFrame:
    return PossessionFrame(
        frame_id=int(ts * 30),
        timestamp=ts,
        state=state,
        possessor_id=pid,
        team_id=team,
        ball_player_distance_px=dist if pid is not None else None,
    )


def test_pass_successful_and_interception_distinguished_from_loose_ball() -> None:
    cfg = EventConfig()
    pass_det = PassDetector(cfg)
    int_det = InterceptionDetector(cfg)

    p1 = _player(1, 200.0, 400.0, "TEAM_A")
    p2 = _player(2, 420.0, 400.0, "TEAM_A")
    opp = _player(3, 320.0, 405.0, "TEAM_B")

    # 1. Successful pass from P1 -> P2 (TEAM_A)
    pass_det.update(_ball(0.0, (205.0, 400.0)), _poss(0.0, PossessionState.PLAYER_CONTROLLED, 1, "TEAM_A"), [p1, p2])
    pass_det.update(_ball(0.2, (280.0, 400.0), (350.0, 0.0), 350.0), _poss(0.2, PossessionState.FREE_BALL), [p1, p2])
    evts = pass_det.update(_ball(0.4, (415.0, 400.0), (50.0, 0.0), 50.0), _poss(0.4, PossessionState.PLAYER_CONTROLLED, 2, "TEAM_A"), [p1, p2])
    assert len(evts) == 1
    assert evts[0].event_type == "PASS"
    assert evts[0].outcome == "SUCCESSFUL"
    assert evts[0].actor_id == 1 and evts[0].receiver_id == 2

    # 2. Interception when opponent enters passing corridor and controls
    int_det.update(_ball(2.0, (205.0, 400.0)), _poss(2.0, PossessionState.PLAYER_CONTROLLED, 1, "TEAM_A"), [p1, p2, opp])
    int_det.update(_ball(2.2, (260.0, 400.0), (300.0, 0.0), 300.0), _poss(2.2, PossessionState.FREE_BALL), [p1, p2, opp])
    int_evts = int_det.update(_ball(2.4, (320.0, 404.0), (40.0, 0.0), 40.0), _poss(2.4, PossessionState.PLAYER_CONTROLLED, 3, "TEAM_B"), [p1, p2, opp])
    assert len(int_evts) == 1
    assert int_evts[0].event_type == "INTERCEPTION"
    assert int_evts[0].actor_id == 3

    # 3. Ordinary loose-ball pickup without prior possessor does NOT fire interception
    int_det.reset()
    assert int_det.update(_ball(4.0, (500.0, 400.0), (150.0, 0.0), 150.0), _poss(4.0, PossessionState.FREE_BALL), [opp]) == []
    assert int_det.update(_ball(4.2, (520.0, 400.0), (20.0, 0.0), 20.0), _poss(4.2, PossessionState.PLAYER_CONTROLLED, 3, "TEAM_B"), [opp]) == []


def test_shot_requires_goal_direction_and_goal_remains_candidate() -> None:
    cfg = EventConfig()
    shot_det = ShotDetector(cfg)
    goal_det = GoalDetector(cfg)
    right_goal = GoalRegion(side="RIGHT", bbox_xyxy=(1650.0, 300.0, 1880.0, 520.0), goal_line_x=1760.0, geometry_reliable=False)

    shooter = _player(5, 1400.0, 420.0, "TEAM_A")

    # Fast lateral ball movement NOT toward goal -> must NOT trigger SHOT
    shot_det.update(_ball(0.0, (1405.0, 420.0), goals=[right_goal]), _poss(0.0, PossessionState.PLAYER_CONTROLLED, 5, "TEAM_A"), [shooter])
    shot_det.update(_ball(0.2, (1405.0, 560.0), (0.0, 700.0), 700.0, goals=[right_goal]), _poss(0.2, PossessionState.FREE_BALL), [shooter])
    assert shot_det.update(_ball(0.4, (1405.0, 700.0), (0.0, 700.0), 700.0, goals=[right_goal]), _poss(0.4, PossessionState.PLAYER_CONTROLLED, 6, "TEAM_A"), [shooter]) == []

    # Fast shot toward visible right goal -> SHOT candidate; crossing uncalibrated line -> GOAL_CANDIDATE (not GOAL)
    shot_det.reset()
    shot_det.update(_ball(2.0, (1450.0, 420.0), goals=[right_goal]), _poss(2.0, PossessionState.PLAYER_CONTROLLED, 5, "TEAM_A"), [shooter])
    goal_det.update(_ball(2.0, (1450.0, 420.0), goals=[right_goal]), _poss(2.0, PossessionState.PLAYER_CONTROLLED, 5, "TEAM_A"), [shooter])

    shot_det.update(_ball(2.2, (1600.0, 415.0), (750.0, -25.0), 750.4, goals=[right_goal]), _poss(2.2, PossessionState.FREE_BALL), [shooter])
    goal_det.update(_ball(2.2, (1600.0, 415.0), (750.0, -25.0), 750.4, goals=[right_goal]), _poss(2.2, PossessionState.FREE_BALL), [shooter])

    shot_evts = shot_det.update(_ball(2.4, (1790.0, 410.0), (800.0, -20.0), 800.2, goals=[right_goal]), _poss(2.4, PossessionState.FREE_BALL), [shooter])
    # Wait until timeout or end of flight for shot
    if not shot_evts:
        shot_evts = shot_det.update(_ball(4.5, None, goals=[right_goal]), _poss(4.5, PossessionState.UNKNOWN), [shooter])
    assert len(shot_evts) == 1
    assert shot_evts[0].event_type == "SHOT"

    goal_evts = goal_det.update(_ball(2.4, (1790.0, 410.0), (800.0, -20.0), 800.2, goals=[right_goal]), _poss(2.4, PossessionState.FREE_BALL), [shooter])
    assert len(goal_evts) == 1
    assert goal_evts[0].event_type == "GOAL_CANDIDATE"
    assert goal_evts[0].outcome == "REQUIRES_VERIFICATION"


def test_tackle_dribble_and_fusion_dedup() -> None:
    cfg = EventConfig()
    fusion = EventFusionEngine(cfg)

    # Dribble by P1 moving 80px over 1.0s
    for i in range(6):
        ts = i * 0.2
        p1 = _player(1, 300.0 + i * 16.0, 500.0, "TEAM_A")
        fusion.update(_ball(ts, (305.0 + i * 16.0, 500.0), (80.0, 0.0), 80.0), _poss(ts, PossessionState.PLAYER_CONTROLLED, 1, "TEAM_A"), [p1])

    # Opposing challenger P9 closes in -> CONTESTED -> P9 wins ball -> DRIBBLE + TACKLE
    p1 = _player(1, 380.0, 500.0, "TEAM_A")
    p9 = _player(9, 405.0, 500.0, "TEAM_B")
    fusion.update(_ball(1.2, (390.0, 500.0), (50.0, 0.0), 50.0), _poss(1.2, PossessionState.CONTESTED), [p1, p9])
    fusion.update(_ball(1.4, (405.0, 500.0), (10.0, 0.0), 10.0), _poss(1.4, PossessionState.PLAYER_CONTROLLED, 9, "TEAM_B"), [p1, p9])

    types = {e.event_type for e in fusion.events}
    assert "DRIBBLE" in types
    assert "TACKLE" in types
    assert all(e.event_id.startswith("EVT_") for e in fusion.events)
