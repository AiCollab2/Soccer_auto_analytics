"""Unit tests for player tracking, ball tracking, occlusion, and camera cuts."""

from __future__ import annotations

import cv2
import numpy as np

from soccer_analytics.config import DetectionConfig, TrackingConfig
from soccer_analytics.detection.ball_detection import BallDetection, resolve_ball_class_id
from soccer_analytics.detection.jersey_number import (
    JerseyNumberDetector,
    decode_parseq_confidence,
    parse_jersey_digits,
)
from soccer_analytics.detection.player_detection import (
    PlayerDetection,
    PlayerDetector,
    resolve_player_class_ids,
)
from soccer_analytics.preprocessing.frame_processor import FramePreprocessor
from soccer_analytics.tracking.ball_tracker import BallTracker
from soccer_analytics.tracking.player_tracker import PlayerTracker


def _make_player_det(x: float, y: float, team: str = "TEAM_A", conf: float = 0.8) -> PlayerDetection:
    return PlayerDetection(
        bbox_xyxy=(x - 15.0, y - 50.0, x + 15.0, y),
        confidence=conf,
        class_id=0,
        center=(x, y - 25.0),
        footpoint=(x, y),
        team_id=team,
    )


def test_player_tracker_maintains_id_and_recovers_short_occlusion() -> None:
    cfg = TrackingConfig(track_buffer_sec=2.0, track_high_thresh=0.25, new_track_thresh=0.30)
    tracker = PlayerTracker(cfg, sample_fps=5.0)

    # Confirm track over initial frames
    ids_seen = []
    for idx in range(4):
        tracks = tracker.update(
            [_make_player_det(200.0 + idx * 5.0, 500.0, "TEAM_A")],
            frame_id=idx * 6,
            timestamp=idx * 0.2,
        )
        assert len(tracks) == 1
        ids_seen.append(tracks[0].track_id)

    initial_id = ids_seen[-1]
    assert len(set(ids_seen)) == 1

    # Simulate 2-frame occlusion (no detections)
    assert tracker.update([], frame_id=24, timestamp=0.8) == []
    assert tracker.update([], frame_id=30, timestamp=1.0) == []

    # Re-appear slightly moved -> same ByteTrack ID preserved
    recovered = tracker.update(
        [_make_player_det(225.0, 500.0, "TEAM_A")],
        frame_id=36,
        timestamp=1.2,
    )
    assert len(recovered) == 1
    assert recovered[0].track_id == initial_id
    assert recovered[0].player_identity is None


def test_player_tracker_resets_on_camera_cut() -> None:
    tracker = PlayerTracker(TrackingConfig(), sample_fps=5.0)
    t1 = tracker.update([_make_player_det(300.0, 400.0)], frame_id=0, timestamp=0.0)
    assert len(t1) == 1
    assert len(tracker.get_trajectory(t1[0].track_id)) == 1

    # Camera cut clears internal state so old trajectories don't leak across shots
    t2 = tracker.update(
        [_make_player_det(900.0, 600.0)],
        frame_id=6,
        timestamp=0.2,
        is_camera_cut=True,
    )
    assert len(t2) == 1
    assert len(tracker.get_trajectory(t2[0].track_id)) == 1


def test_ball_tracker_never_invents_missing_positions() -> None:
    tracker = BallTracker(TrackingConfig())

    # Before first detection: UNKNOWN and center is None
    s0 = tracker.update([], frame_id=0, timestamp=0.0)
    assert s0.status == "UNKNOWN"
    assert s0.center is None
    assert s0.bbox_xyxy is None

    # Visible detection
    det1 = BallDetection((98, 198, 108, 208), 0.65, (103.0, 203.0), 5.0)
    s1 = tracker.update([det1], frame_id=6, timestamp=0.2)
    assert s1.status == "VISIBLE"
    assert s1.center == (103.0, 203.0)

    # Next visible detection gives velocity & direction
    det2 = BallDetection((138, 198, 148, 208), 0.70, (143.0, 203.0), 5.0)
    s2 = tracker.update([det2], frame_id=12, timestamp=0.4)
    assert s2.status == "VISIBLE"
    assert abs(s2.velocity_px_s[0] - 200.0) < 1e-3
    assert s2.direction_unit is not None and s2.direction_unit[0] > 0.99

    # Missing detection: MUST report NOT_VISIBLE with center=None
    s3 = tracker.update([], frame_id=18, timestamp=0.6)
    assert s3.status == "NOT_VISIBLE"
    assert s3.center is None
    assert s3.bbox_xyxy is None


def test_frame_preprocessor_excludes_sideline_apron_bushes_and_non_pitch() -> None:
    fp = FramePreprocessor()

    # 1. Non-pitch frame (e.g. crowd/replay close-up) must NOT fall back to full-frame pitch
    gray_frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    empty_ctx = fp.analyze(gray_frame)
    assert not empty_ctx.is_point_on_pitch(320.0, 180.0, margin_px=0)

    # 2. Synthetic broadcast view: sky/track + thin green bushes at top, main green field,
    #    and a green sideline apron below a bright near white touchline.
    frame = np.full((360, 640, 3), (95, 95, 110), dtype=np.uint8)  # track/background
    # Thin green bushes above track (must not merge with main pitch)
    cv2.rectangle(frame, (40, 62), (600, 72), (35, 130, 40), -1)
    # Main green pitch + green sideline apron
    cv2.rectangle(frame, (0, 100), (640, 350), (40, 125, 45), -1)
    # Near white touchline separating playing ground from sideline apron
    cv2.line(frame, (0, 300), (640, 300), (240, 240, 240), 3)

    ctx = fp.analyze(frame)
    # Inside playing field -> ON pitch
    assert ctx.is_point_on_pitch(320.0, 200.0, margin_px=0)
    # On top bushes / track -> OFF pitch
    assert not ctx.is_point_on_pitch(320.0, 68.0, margin_px=0)
    assert not ctx.is_point_on_pitch(320.0, 86.0, margin_px=0)
    # On green sideline apron below near white touchline -> OFF pitch
    assert not ctx.is_point_on_pitch(320.0, 325.0, margin_px=0)


def test_single_bbox_deduplication_keeps_one_box_per_player() -> None:
    # 1. Detector-level deduplication suppresses nested/overlapping duplicate boxes
    det_cfg = DetectionConfig(enable_team_classification=False)
    detector = PlayerDetector.__new__(PlayerDetector)
    detector.config = det_cfg
    detector.team_classifier = None

    dup_a = _make_player_det(500.0, 600.0, conf=0.85)
    dup_b = PlayerDetection(
        bbox_xyxy=(487.0, 552.0, 514.0, 599.0),
        confidence=0.45,
        class_id=0,
        center=(500.5, 575.5),
        footpoint=(500.5, 599.0),
        team_id="TEAM_A",
    )
    other_player = _make_player_det(545.0, 600.0, conf=0.80)
    deduped = detector._deduplicate_detections([dup_b, dup_a, other_player])
    assert len(deduped) == 2
    assert deduped[0].confidence == 0.85

    # 2. Tracker-level deduplication ensures at most one active track per player
    tracker = PlayerTracker(TrackingConfig(), sample_fps=10.0)
    # Build two separate tracks then move one onto the exact same box
    t_init = tracker.update(
        [_make_player_det(300.0, 500.0, conf=0.9), _make_player_det(450.0, 500.0, conf=0.9)],
        frame_id=0,
        timestamp=0.0,
    )
    assert len(t_init) == 2

    # Manually verify _deduplicate_tracks drops overlapping duplicate track
    p1, p2 = t_init[0], t_init[1]
    p2_dup = type(p2)(
        frame_id=p2.frame_id,
        timestamp=p2.timestamp,
        track_id=p2.track_id,
        bbox_xyxy=p1.bbox_xyxy,
        confidence=0.40,
        center=p1.center,
        footpoint=p1.footpoint,
        team_id=p2.team_id,
    )
    unique_tracks = tracker._deduplicate_tracks([p1, p2_dup])
    assert len(unique_tracks) == 1
    assert unique_tracks[0].track_id == p1.track_id


def test_jersey_number_parsing_and_temporal_voting() -> None:
    assert parse_jersey_digits("10", 0.85) == ("10", 0.85)
    assert parse_jersey_digits("A12", 0.60) == ("12", 0.60)
    assert parse_jersey_digits("0", 0.90) is None
    assert parse_jersey_digits("105", 0.90) is None
    assert parse_jersey_digits("abc", 0.90) is None

    fake_frame = np.zeros((300, 300, 3), dtype=np.uint8)
    fake_ocr = lambda img: ([[[[0, 0], [10, 0], [10, 10], [0, 10]], "10", 0.88]], None)
    detector = JerseyNumberDetector(
        DetectionConfig(jersey_ocr_min_height_px=50.0),
        ocr_engine=fake_ocr,
    )
    res = detector.detect(fake_frame, (100.0, 100.0, 140.0, 180.0))
    assert res == ("10", 0.88)

    # Also verify modern rapidocr v2/v3 RapidOCROutput (.txts / .scores) format
    class _ModernOCRResult:
        txts = ("23",)
        scores = (0.91,)

    modern_detector = JerseyNumberDetector(
        DetectionConfig(jersey_ocr_min_height_px=50.0),
        ocr_engine=lambda img, **kwargs: _ModernOCRResult(),
    )
    assert modern_detector.detect(fake_frame, (100.0, 100.0, 140.0, 180.0)) == ("23", 0.91)

    tracker = PlayerTracker(TrackingConfig(jersey_min_votes=2), sample_fps=10.0)
    # Moderate confidence needs 2 votes; high confidence (>=0.78) confirms immediately
    assert tracker.update_jersey_number(7, "10", 0.65) is None
    assert tracker.update_jersey_number(7, "10", 0.68) == "10"
    assert tracker.has_confirmed_jersey(7)
    assert tracker.update_jersey_number(9, "88", 0.82) == "88"


def test_auto_class_id_resolution_for_coco_custom_and_roboflow_models() -> None:
    coco_names = {0: "person", 32: "sports ball"}
    assert resolve_player_class_ids(coco_names) == [0]
    assert resolve_ball_class_id(coco_names) == 32

    custom_best_names = {0: "player", 1: "football"}
    assert resolve_player_class_ids(custom_best_names) == [0]
    assert resolve_ball_class_id(custom_best_names) == 1

    roboflow_names = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    assert resolve_player_class_ids(roboflow_names) == [1, 2]
    assert resolve_ball_class_id(roboflow_names) == 0

    # Explicit overrides take precedence
    assert resolve_player_class_ids(roboflow_names, configured_ids=(2,)) == [2]
    assert resolve_ball_class_id(custom_best_names, configured_id=1) == 1


def test_jersey_autocorrection_superset_and_conflict_resolution() -> None:
    tracker = PlayerTracker(TrackingConfig(jersey_min_votes=2), sample_fps=10.0)
    tracker._active_track_ids = {1, 2}

    # 1. Single-frame wrong high-conf read (#28) auto-corrects to #23 once #23 builds consensus
    assert tracker.update_jersey_number(1, "28", 0.82, team_id="TEAM_A", bbox_height=70.0) == "28"
    tracker.update_jersey_number(1, "23", 0.78, team_id="TEAM_A", bbox_height=105.0)
    assert tracker.update_jersey_number(1, "23", 0.85, team_id="TEAM_A", bbox_height=110.0) == "23"
    assert any(c == (1, "28", "23") for c in tracker.jersey_corrections)

    # 2. Locked wrong number (#23) STILL auto-corrects if clearly stronger consensus (#12) arrives
    for _ in range(4):
        tracker.update_jersey_number(1, "12", 0.90, team_id="TEAM_A", bbox_height=115.0)
    assert tracker.get_confirmed_jersey(1) == "12"
    assert any(c == (1, "23", "12") for c in tracker.jersey_corrections)

    # 3. 1-digit partial read (#4) upgrades automatically to 2-digit superset (#14)
    tracker.update_jersey_number(2, "4", 0.75, team_id="TEAM_A", bbox_height=80.0)
    assert tracker.update_jersey_number(2, "4", 0.75, team_id="TEAM_A", bbox_height=80.0) == "4"
    tracker.update_jersey_number(2, "14", 0.80, team_id="TEAM_A", bbox_height=100.0)
    assert tracker.update_jersey_number(2, "14", 0.82, team_id="TEAM_A", bbox_height=100.0) == "14"

    # 4. Active same-team conflict: Track 3 builds stronger evidence for #14 -> Track 2 auto-corrected
    tracker._active_track_ids = {1, 2, 3}
    for _ in range(4):
        tracker.update_jersey_number(3, "14", 0.92, team_id="TEAM_A", bbox_height=120.0)
    assert tracker.get_confirmed_jersey(3) == "14"
    assert tracker.get_confirmed_jersey(2) != "14"


def test_appearance_reid_and_jersey_relink_maintain_consistent_id() -> None:
    cfg = TrackingConfig(
        track_buffer_sec=0.5,
        enable_appearance_reid=True,
        reid_max_lost_sec=8.0,
        reid_min_similarity=0.70,
        jersey_min_votes=2,
    )
    tracker = PlayerTracker(cfg, sample_fps=10.0)

    # Create a synthetic frame with a distinct red/white player torso+shorts at x=300, y=400
    def _frame_with_player(px: int, py: int) -> np.ndarray:
        img = np.full((600, 800, 3), (40, 120, 45), dtype=np.uint8)
        # Torso (red in BGR) + shorts (white)
        cv2.rectangle(img, (px - 15, py - 50), (px + 15, py - 24), (30, 35, 220), -1)
        cv2.rectangle(img, (px - 15, py - 24), (px + 15, py - 8), (235, 235, 235), -1)
        return img

    # Track player for 3 frames -> gets canonical ID
    first_id = None
    for i in range(3):
        f = _frame_with_player(300 + i * 2, 400)
        res = tracker.update([_make_player_det(300.0 + i * 2, 400.0, "TEAM_A")], frame_id=i * 3, timestamp=i * 0.1, frame_bgr=f)
        assert len(res) == 1
        first_id = res[0].track_id

    # Long occlusion exceeding track_buffer_sec (0.5s -> 1.2s gap = 12 empty frames)
    empty = np.full((600, 800, 3), (40, 120, 45), dtype=np.uint8)
    for k in range(12):
        tracker.update([], frame_id=10 + k * 3, timestamp=0.3 + k * 0.1, frame_bgr=empty)

    # Player reappears nearby with same appearance (2 frames for BoT-SORT track activation)
    recovered = []
    for j in range(2):
        f_back = _frame_with_player(345 + j * 2, 402)
        recovered = tracker.update(
            [_make_player_det(345.0 + j * 2, 402.0, "TEAM_A")],
            frame_id=50 + j * 3,
            timestamp=1.6 + j * 0.1,
            frame_bgr=f_back,
        )
    assert len(recovered) == 1
    assert recovered[0].track_id == first_id
    assert tracker.reid_merges >= 1

    # Also test jersey-based Re-ID relinking when an inactive player returns far away (>8s later)
    tracker.update_jersey_number(first_id, "7", 0.85, team_id="TEAM_A", bbox_height=100.0)
    assert tracker.update_jersey_number(first_id, "7", 0.88, team_id="TEAM_A", bbox_height=100.0) == "7"
    tracker._active_track_ids = {99}
    tracker.update_jersey_number(99, "7", 0.86, team_id="TEAM_A", bbox_height=100.0)
    tracker.update_jersey_number(99, "7", 0.89, team_id="TEAM_A", bbox_height=100.0)
    assert tracker.try_relink_by_jersey(99) == first_id
    assert tracker.jersey_reid_merges >= 1

    # Also test team hysteresis: 8 TEAM_A votes followed by 2 noisy TEAM_B votes stays TEAM_A
    for _ in range(8):
        assert tracker._resolve_team_id(first_id, "TEAM_A") == "TEAM_A"
    assert tracker._resolve_team_id(first_id, "TEAM_B") == "TEAM_A"
    assert tracker._resolve_team_id(first_id, "TEAM_B") == "TEAM_A"
    assert tracker.team_flips == 0


def test_commercial_parseq_confidence_and_zero_ultralytics_import() -> None:
    import sys
    import torch

    # Verify PARSeq character confidence tensor decoding excludes trailing <eos>
    assert abs(decode_parseq_confidence(torch.tensor([0.90, 0.80, 0.99])) - 0.85) < 1e-5
    assert abs(decode_parseq_confidence(torch.tensor([0.92])) - 0.92) < 1e-5
    assert decode_parseq_confidence(torch.tensor([])) == 0.0

    # Verify tracker works cleanly without any ultralytics module dependency
    assert "ultralytics.trackers" not in sys.modules


def test_clarity_driven_jersey_autocorrection_and_stale_vote_pruning() -> None:
    tracker = PlayerTracker(TrackingConfig(jersey_min_votes=2), sample_fps=10.0)
    tracker._active_track_ids = {5}

    # Two blurry distant false reads lock wrong number #11 (low clarity 0.28)
    tracker.update_jersey_number(5, "11", 0.72, team_id="TEAM_A", bbox_height=60.0, clarity=0.28)
    assert (
        tracker.update_jersey_number(5, "11", 0.74, team_id="TEAM_A", bbox_height=62.0, clarity=0.30)
        == "11"
    )
    assert tracker.has_confirmed_jersey(5)

    # Later player turns clearly to camera -> single crystal-clear close-up read (#24) auto-corrects immediately!
    assert (
        tracker.update_jersey_number(5, "24", 0.94, team_id="TEAM_A", bbox_height=118.0, clarity=0.86)
        == "24"
    )
    assert any(c == (5, "11", "24") for c in tracker.jersey_corrections)
    # Stale blurry #11 votes were pruned, so another noisy #11 read cannot flip it back
    assert (
        tracker.update_jersey_number(5, "11", 0.70, team_id="TEAM_A", bbox_height=60.0, clarity=0.28)
        == "24"
    )
