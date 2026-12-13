"""Centralized configuration for the commercial-safe soccer analytics pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_HF_MODEL_ID = "PekingU/rtdetr_v2_r50vd"
DEFAULT_MODEL_PATH = PACKAGE_DIR / "models" / "yolo26n.pt"


@dataclass
class VideoConfig:
    """Video reading and sampling parameters."""

    sample_fps: float = 10.0
    start_sec: float = 0.0
    max_duration_sec: Optional[float] = None
    camera_cut_mad_threshold: float = 38.0
    camera_cut_hist_corr_threshold: float = 0.55


@dataclass
class DetectionConfig:
    """Object detection parameters for players, ball, team, and jersey OCR."""

    # Commercial Apache-2.0 default backend: "rtdetr_v2" (HuggingFace PekingU/rtdetr_v2_r50vd)
    # Optional legacy backend: "yolo" (only if user explicitly requests a local .pt file)
    detector_backend: str = "rtdetr_v2"
    hf_model_id: str = DEFAULT_HF_MODEL_ID
    model_path: Path = DEFAULT_MODEL_PATH
    ball_model_path: Optional[Path] = None
    device: str = "cpu"
    use_fp16: bool = True
    batch_size: int = 1
    # Multi-tile inference for wide 1080p footage (full frame + overlapping pitch tiles)
    enable_pitch_tiling: bool = True
    player_imgsz: int = 960
    player_conf: float = 0.35
    player_iou: float = 0.45
    dedup_iou_thresh: float = 0.45
    dedup_contain_thresh: float = 0.85
    person_class_id: int = 0
    player_class_ids: Optional[Tuple[int, ...]] = None
    ball_class_id: Optional[int] = None
    min_player_height_px: float = 18.0
    max_player_height_px: float = 10000.0
    max_player_aspect_ratio: float = 3.0
    filter_off_pitch: bool = True
    pitch_margin_px: int = 12
    clip_near_touchline: bool = True
    pitch_green_min_ratio: float = 0.12
    # Jersey OCR (Apache-2.0 GPU PARSeq default with automatic RapidOCR fallback)
    enable_jersey_number_detection: bool = True
    jersey_ocr_backend: str = "parseq"  # "parseq", "rapidocr", or "auto"
    jersey_parseq_variant: str = "parseq"  # "parseq" or "parseq_tiny"
    jersey_ocr_min_height_px: float = 54.0
    jersey_ocr_min_conf: float = 0.65
    jersey_ocr_single_digit_min_conf: float = 0.80
    jersey_ocr_min_clarity: float = 0.22
    jersey_ocr_interval_frames: int = 5
    jersey_ocr_reverify_interval_frames: int = 20
    jersey_ocr_max_per_frame: int = 12
    jersey_ocr_multipass: bool = False
    jersey_ocr_min_sharpness: float = 14.0
    # Ball detector settings
    ball_conf: float = 0.22
    ball_roi_imgsz: int = 640
    ball_roi_size_px: int = 560
    ball_tile_scan_interval: int = 1
    ball_min_size_px: float = 5.0
    ball_max_size_px: float = 52.0
    ball_max_aspect_ratio: float = 2.0
    # Team classification (EMA-smoothed Lab K-Means)
    enable_team_classification: bool = True
    team_ema_alpha: float = 0.08


@dataclass
class TrackingConfig:
    """Standalone commercial multi-object player & ball tracking parameters."""

    # Deep-EIoU / ByteTrack two-stage thresholds
    track_high_thresh: float = 0.30
    track_low_thresh: float = 0.12
    new_track_thresh: float = 0.35
    track_buffer_sec: float = 6.0
    match_thresh: float = 0.85
    eiou_expand_ratio: float = 0.25
    fuse_score: bool = True
    dedup_iou_thresh: float = 0.45
    dedup_contain_thresh: float = 0.85
    # Standalone OpenCV camera motion compensation ("Virtual Tripod")
    enable_camera_compensation: bool = True
    assumed_player_height_m: float = 1.80
    speed_window_frames: int = 8
    speed_ema_alpha: float = 0.25
    speed_deadband_kmh: float = 1.2
    speed_max_kmh: float = 38.0
    # Kept for backward-compatible config inspection
    tracker_type: str = "deep_eiou"
    gmc_method: str = "sparseOptFlow"
    proximity_thresh: float = 0.50
    appearance_thresh: float = 0.25
    with_reid: bool = True
    max_history_frames: int = 60
    team_vote_window: int = 60
    jersey_vote_window: int = 30
    jersey_min_votes: int = 2
    jersey_autocorrect_margin: float = 1.15
    # Lightweight appearance + jersey Re-ID gallery across occlusions/pans
    enable_appearance_reid: bool = True
    reid_max_lost_sec: float = 10.0
    reid_min_similarity: float = 0.70
    reid_max_speed_px_s: float = 360.0
    # Ball tracker parameters (with short-gap occlusion interpolation)
    ball_max_jump_px_per_sec: float = 1500.0
    ball_roi_expand_px_per_sec: float = 380.0
    ball_max_lost_sec_for_roi: float = 1.5
    ball_max_interp_frames: int = 4
    ball_trajectory_history: int = 24


@dataclass
class PossessionConfig:
    """Ball possession estimation thresholds and hysteresis."""

    control_radius_px: float = 55.0
    bbox_edge_control_px: float = 42.0
    release_radius_px: float = 78.0
    contested_radius_px: float = 65.0
    contested_min_opponents: int = 2
    min_confirm_frames: int = 2
    release_grace_frames: int = 2
    switch_distance_margin_px: float = 12.0
    max_ball_relative_speed_px_s: float = 450.0
    use_pitch_coordinates: bool = False
    control_radius_m: float = 1.8
    release_radius_m: float = 2.6
    contested_radius_m: float = 2.2


@dataclass
class EventConfig:
    """Temporal thresholds for soccer event candidate detectors."""

    # Pass
    pass_min_ball_speed_px_s: float = 95.0
    pass_min_distance_px: float = 60.0
    pass_max_duration_sec: float = 4.5
    pass_cooldown_sec: float = 0.8
    # Interception
    interception_corridor_half_width_px: float = 65.0
    interception_max_duration_sec: float = 3.5
    interception_min_ball_speed_px_s: float = 85.0
    interception_cooldown_sec: float = 1.0
    # Shot
    shot_min_ball_speed_px_s: float = 280.0
    shot_min_travel_px: float = 90.0
    shot_goal_cone_half_angle_deg: float = 32.0
    shot_cooldown_sec: float = 2.0
    # Goal
    goal_candidate_zone_margin_px: float = 45.0
    goal_cooldown_sec: float = 5.0
    # Tackle
    tackle_challenge_radius_px: float = 62.0
    tackle_max_exchange_sec: float = 1.8
    tackle_min_speed_delta_px_s: float = 25.0
    tackle_cooldown_sec: float = 1.8
    # Dribble / carry
    dribble_min_duration_sec: float = 0.8
    dribble_min_distance_px: float = 55.0
    dribble_max_ball_dist_px: float = 65.0
    dribble_cooldown_sec: float = 1.5


@dataclass
class OutputConfig:
    """Output directory and export configuration."""

    match_id: str = "MATCH_001"
    output_dir: Path = PACKAGE_DIR / "results"
    save_video: bool = True
    show_video: bool = False
    save_json: bool = True
    save_csv: bool = True
    annotated_video_name: str = "annotated_match.mp4"
    events_json_name: str = "events.json"
    tracking_csv_name: str = "tracking.csv"


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating all pipeline stages."""

    video: VideoConfig = field(default_factory=VideoConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    possession: PossessionConfig = field(default_factory=PossessionConfig)
    events: EventConfig = field(default_factory=EventConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
